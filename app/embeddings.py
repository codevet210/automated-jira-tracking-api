import logging
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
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


class _NumpyRetriever(BaseRetriever):
    """Minimal LangChain-compatible retriever backed by our numpy store."""

    store: Any
    k: int = 5

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        hits = self.store.search(query, top_k=self.k)
        return [
            Document(page_content=h.get("document_snippet", ""), metadata=h)
            for h in hits
        ]


class TicketVectorStore:
    """
    Pure-Python vector store backed by numpy + OpenAI embeddings.

    Replaces ChromaDB which segfaults on Python 3.13/Windows.
    All embeddings and metadata are persisted to a single pickle file.
    Cosine similarity is computed in-memory with numpy.
    """

    _PERSIST_FILE = "tickets.pkl"

    def __init__(self) -> None:
        self._embeddings = OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            openai_api_key=settings.openai_api_key,
        )
        persist_dir = Path(settings.chroma_persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._persist_path = persist_dir / self._PERSIST_FILE
        self._data = self._load()

    # ── Persistence ───────────────────────────────────────────────────────

    def _load(self) -> dict:
        if self._persist_path.exists():
            try:
                with open(self._persist_path, "rb") as fh:
                    data = pickle.load(fh)
                logger.info("Loaded %d tickets from %s.", len(data["ids"]), self._persist_path)
                return data
            except Exception as exc:
                logger.warning("Could not load vector store (%s) — starting fresh.", exc)
        return {"ids": [], "embeddings": [], "texts": [], "metadatas": []}

    def _save(self) -> None:
        try:
            with open(self._persist_path, "wb") as fh:
                pickle.dump(self._data, fh)
        except Exception as exc:
            logger.error("Could not persist vector store: %s", exc)

    # ── LangChain retriever ───────────────────────────────────────────────

    def as_retriever(self, k: int = 5) -> _NumpyRetriever:
        return _NumpyRetriever(store=self, k=k)

    # ── Indexing ──────────────────────────────────────────────────────────

    def index_tickets(self, tickets: list[dict]) -> None:
        if not tickets:
            return

        batch_size = settings.openai_embedding_batch_size
        total = len(tickets)
        logger.info("Indexing %d tickets in batches of %d.", total, batch_size)

        for start in range(0, total, batch_size):
            batch = tickets[start : start + batch_size]
            texts = [build_ticket_text(t) for t in batch]

            try:
                embeddings = self._embeddings.embed_documents(texts)
            except Exception as exc:
                logger.error("Embedding batch %d-%d failed: %s", start, start + len(batch), exc)
                continue

            for ticket, text, emb in zip(batch, texts, embeddings):
                key = ticket["key"]
                metadata = {
                    "key": key,
                    "summary": ticket["summary"][:500],
                    "status": ticket["status"],
                    "issue_type": ticket["issue_type"],
                    "priority": ticket["priority"],
                    "assignee": ticket["assignee"],
                    "url": ticket.get("url", ""),
                    "has_description": bool((ticket.get("description") or "").strip()),
                }
                if key in self._data["ids"]:
                    idx = self._data["ids"].index(key)
                    self._data["embeddings"][idx] = emb
                    self._data["texts"][idx] = text
                    self._data["metadatas"][idx] = metadata
                else:
                    self._data["ids"].append(key)
                    self._data["embeddings"].append(emb)
                    self._data["texts"].append(text)
                    self._data["metadatas"].append(metadata)

            self._save()
            logger.info("Indexed %d – %d / %d.", start + 1, start + len(batch), total)

    def index_one(self, ticket: dict) -> None:
        self.index_tickets([ticket])

    def delete_ticket(self, key: str) -> None:
        if key in self._data["ids"]:
            idx = self._data["ids"].index(key)
            for lst in ("ids", "embeddings", "texts", "metadatas"):
                self._data[lst].pop(idx)
            self._save()
            logger.info("Deleted %s from vector store.", key)

    # ── Search ────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        status_filter: Optional[str] = None,
    ) -> list[dict]:
        k = top_k or settings.search_top_k

        if not self._data["ids"]:
            return []

        try:
            query_emb = np.array(self._embeddings.embed_query(query), dtype=np.float32)
            matrix = np.array(self._data["embeddings"], dtype=np.float32)

            # Cosine similarity
            norms = np.linalg.norm(matrix, axis=1)
            query_norm = np.linalg.norm(query_emb)
            similarities = (matrix @ query_emb) / (norms * query_norm + 1e-10)
        except Exception as exc:
            logger.error("Vector search failed: %s", exc)
            return []

        indices = list(range(len(self._data["ids"])))
        if status_filter:
            indices = [i for i in indices if self._data["metadatas"][i].get("status") == status_filter]

        sorted_indices = sorted(indices, key=lambda i: float(similarities[i]), reverse=True)[:k]

        hits = []
        for i in sorted_indices:
            meta = self._data["metadatas"][i].copy()
            meta["score"] = round(float(similarities[i]), 4)
            meta["document_snippet"] = self._data["texts"][i][:400]
            hits.append(meta)
        return hits

    # ── Metadata ──────────────────────────────────────────────────────────

    def count(self) -> int:
        return len(self._data["ids"])
