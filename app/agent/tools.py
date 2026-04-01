
import logging
from typing import Optional

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# These are set by the agent factory after store/client are initialised
_vector_store = None
_jira_client = None


def register_dependencies(vector_store, jira_client) -> None:
    """Inject shared singletons into this module's tool closures."""
    global _vector_store, _jira_client
    _vector_store = vector_store
    _jira_client = jira_client


@tool
def search_tickets(query: str) -> str:
    """Search Jira tickets by semantic similarity to the given query string."""
    if _vector_store is None:
        return "Vector store not initialised. Run index_tickets first."

    hits = _vector_store.search(query, top_k=5)
    if not hits:
        return "No relevant tickets found for that query."

    lines = [f"Found {len(hits)} relevant ticket(s):\n"]
    for h in hits:
        score_pct = int(h.get("score", 0) * 100)
        lines.append(
            f"• [{h['key']}] {h['summary']}\n"
            f"  Status: {h['status']} | Type: {h['issue_type']} | Priority: {h['priority']}\n"
            f"  Assignee: {h['assignee']} | Relevance: {score_pct}%\n"
            f"  URL: {h.get('url', 'N/A')}\n"
        )
    return "\n".join(lines)


@tool
def get_ticket_details(ticket_key: str) -> str:
    """Fetch full details of a specific Jira ticket by its key (e.g. KAN-4)."""
    if _jira_client is None:
        return "Jira client not initialised."

    try:
        raw = _jira_client.get_issue(ticket_key.upper().strip())
        t = _jira_client.normalise_issue(raw)
        desc = (t.get("description") or "").strip()
        return (
            f"Ticket: {t['key']}\n"
            f"Summary: {t['summary']}\n"
            f"Status: {t['status']}\n"
            f"Type: {t['issue_type']}\n"
            f"Priority: {t['priority']}\n"
            f"Assignee: {t['assignee']}\n"
            f"Labels: {', '.join(t.get('labels') or []) or 'none'}\n"
            f"Created: {t.get('created', 'N/A')}\n"
            f"Updated: {t.get('updated', 'N/A')}\n"
            f"URL: {t.get('url', 'N/A')}\n\n"
            f"Description:\n{desc or '(no description)'}"
        )
    except Exception as exc:
        return f"Could not retrieve {ticket_key}: {exc}"


@tool
def list_done_tickets(limit: int = 10) -> str:
    """List the most recently completed (Done/Closed/Resolved) Jira tickets."""
    if _jira_client is None:
        return "Jira client not initialised."

    limit = max(1, min(limit, 20))
    jql = 'status in ("Done", "Closed", "Resolved", "Complete") ORDER BY updated DESC'
    try:
        raw_issues = _jira_client.get_all_issues(
            jql,
            fields=["summary", "status", "assignee", "priority", "updated"],
        )[:limit]
        if not raw_issues:
            return "No completed tickets found."

        lines = [f"Last {len(raw_issues)} completed ticket(s):\n"]
        for raw in raw_issues:
            t = _jira_client.normalise_issue(raw)
            lines.append(f"• [{t['key']}] {t['summary']} ({t['status']}) — {t['assignee']}")
        return "\n".join(lines)
    except Exception as exc:
        return f"Error fetching done tickets: {exc}"


ALL_TOOLS = [search_tickets, get_ticket_details, list_done_tickets]
