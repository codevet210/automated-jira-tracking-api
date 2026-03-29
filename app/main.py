import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .agent.chat_agent import ChatAgent
from .agent.tools import register_dependencies
from .config import settings
from .embeddings import TicketVectorStore
from .jira_client import JiraClient
from .notifications import NotificationService
from .database import init_db
from .routes import auth, chat, notifications, search, webhook


# ── Sync agent (the central orchestrator) ────────────────────────────────────

class SyncAgent:
    """
    Wires together JiraClient, TicketVectorStore, NotificationService, ChatAgent.
    Instantiated once at startup.
    """

    def __init__(self) -> None:
        self._jira = JiraClient(
            base_url=settings.jira_base_url,
            email=settings.jira_email,
            api_token=settings.jira_api_token,
        )
        self._store = TicketVectorStore()
        self._notifier = NotificationService()
        register_dependencies(self._store, self._jira)
        self.chat_agent = ChatAgent()

    # ── Webhook processing ────────────────────────────────────────────────

    async def handle_webhook_event(self, payload: dict) -> dict:
        event_type: str = payload.get("webhookEvent", "")
        issue_raw: dict = payload.get("issue", {})

        if not issue_raw:
            return {"action": "ignored", "reason": "no issue in payload"}

        ticket = self._jira.normalise_issue(issue_raw)
        key = ticket["key"]
        action_taken = "none"

        if event_type == "jira:issue_updated":
            items = payload.get("changelog", {}).get("items", [])
            status_change = next((i for i in items if i.get("field") == "status"), None)

            if status_change:
                new_status = status_change.get("toString", "")
                old_status = status_change.get("fromString", "")
                logging.getLogger(__name__).info(
                    "Status change on %s: '%s' → '%s'", key, old_status, new_status
                )
                if new_status in settings.jira_done_statuses:
                    await self._notifier.notify_done(ticket)
                    action_taken = f"notified (status: {new_status})"

            self._store.index_one(ticket)
            action_taken = action_taken if action_taken != "none" else "re-indexed"

        elif event_type == "jira:issue_created":
            self._store.index_one(ticket)
            action_taken = "indexed"

        elif event_type == "jira:issue_deleted":
            self._store.delete_ticket(key)
            action_taken = "deleted from index"

        return {"action": action_taken, "issue_key": key, "event": event_type}

    # ── Semantic search ───────────────────────────────────────────────────

    def semantic_search(self, query: str, top_k=None, status_filter=None) -> dict:
        from .agent.chat_agent import _SYSTEM_PROMPT  # noqa: F401 – just checking import
        from openai import OpenAI

        if not query or not query.strip():
            return {"query": query, "total_indexed": self._store.count(), "results": []}

        hits = self._store.search(query.strip(), top_k=top_k, status_filter=status_filter)

        if settings.search_llm_rerank and hits:
            hits = self._explain_results(query, hits)

        return {"query": query, "total_indexed": self._store.count(), "results": hits}

    def _explain_results(self, query: str, hits: list[dict]) -> list[dict]:
        from openai import OpenAI
        client = OpenAI(api_key=settings.openai_api_key)
        tickets_text = "\n".join(
            f"{i+1}. [{h['key']}] {h['summary']} (status: {h['status']})"
            for i, h in enumerate(hits)
        )
        try:
            resp = client.chat.completions.create(
                model=settings.openai_chat_model,
                messages=[
                    {"role": "system", "content": "You are a Jira assistant. For each ticket, write one sentence explaining its relevance to the query."},
                    {"role": "user", "content": f'Query: "{query}"\n\nTickets:\n{tickets_text}'},
                ],
                temperature=0.2,
                max_tokens=600,
            )
            raw = resp.choices[0].message.content or ""
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            reasons: dict[int, str] = {}
            for line in lines:
                for i in range(1, len(hits) + 1):
                    if line.startswith(f"{i}."):
                        reasons[i - 1] = line[len(f"{i}."):].strip()
                        break
            for idx, hit in enumerate(hits):
                hit["reason"] = reasons.get(idx, "")
        except Exception as exc:
            logging.getLogger(__name__).warning("LLM rerank failed: %s", exc)
        return hits

    def bulk_index_project(self, project_key=None) -> int:
        key = project_key or settings.jira_project_key
        raw_issues = self._jira.get_project_issues(key)
        tickets = [self._jira.normalise_issue(i) for i in raw_issues]
        self._store.index_tickets(tickets)
        return len(tickets)

    @property
    def indexed_count(self) -> int:
        return self._store.count()


# ── Lifespan ──────────────────────────────────────────────────────────────────

agent: SyncAgent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    logger = logging.getLogger(__name__)
    logger.info("Starting Jira Sync Agent …")

    init_db()  # create SQLite tables if they don't exist
    agent = SyncAgent()

    # Inject agent into all routers
    webhook.set_agent(agent)
    search.set_agent(agent)
    chat.set_chat_agent(agent.chat_agent)
    notifications.set_agent(agent)

    logger.info("Agent ready. Indexed tickets: %d", agent.indexed_count)
    yield
    logger.info("Shutdown complete.")


# ── App assembly ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="Jira Sync Agent API",
    description="AI-driven Jira ↔ Google Workspace bridge with semantic search and chat.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(webhook.router)
app.include_router(search.router)
app.include_router(chat.router)
app.include_router(notifications.router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.server_host,
        port=settings.server_port,
        reload=False,
        log_level=settings.log_level.lower(),
    )
