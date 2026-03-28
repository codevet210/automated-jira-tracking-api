import logging
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from .config import settings

logger = logging.getLogger(__name__)


def build_ticket_text(ticket: dict) -> str:
    """Composite text fed to the embedding model for each ticket."""
    parts = [
        f"Title: {ticket.get('summary', '(No title)')}",
        f"Type: {ticket.get('issue_type', 'Task')}",
        f"Status: {ticket.get('status', 'Unknown')}",
        f"Priority: {ticket.get('priority', 'Medium')}",
    ]
    labels = ticket.get("labels") or []
    if labels:
        parts.append(f"Labels: {', '.join(labels)}")

    description = (ticket.get("description") or "").strip()
    parts.append(f"Description: {description[:2000]}" if description else "Description: (no description provided)")
    return "\n".join(parts)


class TicketVectorStore:
    """
    Wraps a LangChain Chroma vector store.

    The LangChain integration exposes a standard `as_retriever()` interface
    used by the LangChain agent tools, while still allowing raw upsert/delete
    operations for webhook-driven updates.
    """

    def __init__(self) -> None:
        self._embeddings = OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            openai_api_key=settings.openai_api_key,
        )
        self._store = Chroma(
            collection_name=settings.chroma_collection_name,
            embedding_function=self._embeddings,
            persist_directory=settings.chroma_persist_dir,
        )

    # ── Expose as LangChain retriever for agent tools ─────────────────────
    def as_retriever(self, k: int = 5):
        return self._store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )

    # ── Indexing ──────────────────────────────────────────────────────────

    def index_tickets(self, tickets: list[dict]) -> None:
        """Batch-embed and upsert tickets into ChromaDB."""
        batch_size = settings.openai_embedding_batch_size
        total = len(tickets)
        logger.info("Indexing %d tickets in batches of %d.", total, batch_size)

        for start in range(0, total, batch_size):
            batch = tickets[start : start + batch_size]
            docs = [
                Document(
                    page_content=build_ticket_text(t),
                    metadata={
                        "key": t["key"],
                        "summary": t["summary"][:500],
                        "status": t["status"],
                        "issue_type": t["issue_type"],
                        "priority": t["priority"],
                        "assignee": t["assignee"],
                        "url": t.get("url", ""),
                        "has_description": bool((t.get("description") or "").strip()),
                    },
                )
                for t in batch
            ]
            ids = [t["key"] for t in batch]

            try:
                # LangChain Chroma upsert: add_documents with ids is idempotent
                existing_ids = set(
                    self._store._collection.get(ids=ids, include=[])["ids"]
                )
                new_docs = [d for d, id_ in zip(docs, ids) if id_ not in existing_ids]
                update_docs = [d for d, id_ in zip(docs, ids) if id_ in existing_ids]
                update_ids = [id_ for id_ in ids if id_ in existing_ids]

                if new_docs:
                    new_ids = [id_ for id_, d in zip(ids, docs) if d in new_docs]
                    self._store.add_documents(new_docs, ids=new_ids)

                if update_docs:
                    self._store.update_documents(ids=update_ids, documents=update_docs)

            except Exception as exc:
                logger.error("Batch %d-%d failed: %s — trying bulk add.", start, start + len(batch), exc)
                try:
                    self._store.add_documents(docs, ids=ids)
                except Exception as exc2:
                    logger.error("Fallback add also failed: %s", exc2)
                    continue

            logger.info("Indexed %d – %d / %d.", start + 1, start + len(batch), total)

    def index_one(self, ticket: dict) -> None:
        self.index_tickets([ticket])

    def delete_ticket(self, key: str) -> None:
        try:
            self._store._collection.delete(ids=[key])
        except Exception as exc:
            logger.warning("Could not delete %s: %s", key, exc)

    # ── Search ────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        status_filter: Optional[str] = None,
    ) -> list[dict]:
        """
        Semantic search. Returns list of hit dicts with score included.
        """
        k = top_k or settings.search_top_k

        filter_dict = {"status": status_filter} if status_filter else None

        try:
            pairs = self._store.similarity_search_with_relevance_score(
                query, k=k, filter=filter_dict
            )
        except Exception as exc:
            logger.error("Vector search failed: %s", exc)
            return []

        hits = []
        for doc, score in pairs:
            meta = doc.metadata.copy()
            meta["score"] = round(float(score), 4)
            meta["document_snippet"] = doc.page_content[:400]
            hits.append(meta)
        return hits

    def count(self) -> int:
        try:
            return self._store._collection.count()
        except Exception:
            return 0
