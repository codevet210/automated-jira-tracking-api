import logging
import textwrap
from collections import deque
from datetime import datetime, timezone

import httpx
from fastapi import WebSocket
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import settings

logger = logging.getLogger(__name__)


# ── WebSocket connection manager ──────────────────────────────────────────────

class ConnectionManager:
    def __init__(self) -> None:
        self._connections: list[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.append(ws)
        logger.info("WS client connected. Total: %d", len(self._connections))

    def disconnect(self, ws: WebSocket) -> None:
        self._connections = [c for c in self._connections if c is not ws]
        logger.info("WS client disconnected. Total: %d", len(self._connections))

    async def broadcast(self, data: dict) -> None:
        dead: list[WebSocket] = []
        for ws in list(self._connections):
            try:
                await ws.send_json(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)

    @property
    def connection_count(self) -> int:
        return len(self._connections)


# ── In-memory notification store ──────────────────────────────────────────────

class NotificationStore:
    def __init__(self, max_size: int = 100) -> None:
        self._items: deque[dict] = deque(maxlen=max_size)

    def push(self, n: dict) -> None:
        self._items.appendleft(n)

    def all(self) -> list[dict]:
        return list(self._items)

    def clear(self) -> int:
        count = len(self._items)
        self._items.clear()
        return count

    def __len__(self) -> int:
        return len(self._items)


ws_manager        = ConnectionManager()
notification_store = NotificationStore(max_size=settings.notification_history_limit)


# ── Payload builders ──────────────────────────────────────────────────────────

def _build_notification(ticket: dict) -> dict:
    """Canonical dict for the dashboard WebSocket feed."""
    desc = (ticket.get("description") or "").strip()
    return {
        "id":                  f"{ticket.get('key','?')}-{int(datetime.now(timezone.utc).timestamp())}",
        "type":                "ticket_done",
        "timestamp":           datetime.now(timezone.utc).isoformat(),
        "key":                 ticket.get("key", ""),
        "summary":             ticket.get("summary", "(No title)"),
        "description_excerpt": textwrap.shorten(desc, 180, placeholder="…") if desc else "(no description provided)",
        "status":              ticket.get("status", "Done"),
        "issue_type":          ticket.get("issue_type", "Task"),
        "priority":            ticket.get("priority", "Medium"),
        "assignee":            ticket.get("assignee", "Unassigned"),
        "url":                 ticket.get("url", ""),
    }


def _build_make_payload(ticket: dict, to_email: str, to_name: str) -> dict:
    """
    Payload POSTed to Make.com for one recipient.
    Make.com maps these with {{1.key}}, {{1.to_name}}, etc.
    """
    desc = (ticket.get("description") or "").strip()
    return {
        # Recipient info — Make.com uses these in the To field and greeting
        "to_email": to_email,
        "to_name":  to_name,
        # Ticket fields
        "key":        ticket.get("key", ""),
        "summary":    ticket.get("summary", "(No title)"),
        "description": desc or "(no description provided)",
        "status":     ticket.get("status", "Done"),
        "issue_type": ticket.get("issue_type", "Task"),
        "priority":   ticket.get("priority", "Medium"),
        "assignee":   ticket.get("assignee", "Unassigned"),
        "url":        ticket.get("url", ""),
        "labels":     ", ".join(ticket.get("labels") or []) or "none",
        "timestamp":  datetime.now(timezone.utc).isoformat(),
    }


# ── Make.com HTTP dispatcher ──────────────────────────────────────────────────

class MakeComNotifier:
    def __init__(self, webhook_url: str) -> None:
        self._url = webhook_url

    @retry(
        retry=retry_if_exception_type(httpx.HTTPError),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _post(self, payload: dict) -> None:
        with httpx.Client(timeout=15) as client:
            client.post(self._url, json=payload).raise_for_status()

    def send(self, ticket: dict, to_email: str, to_name: str) -> None:
        payload = _build_make_payload(ticket, to_email, to_name)
        try:
            self._post(payload)
            logger.info("Make.com email queued for %s (%s)", to_name, to_email)
        except Exception as exc:
            logger.error("Make.com call failed for %s: %s", to_email, exc)


# ── Unified notification service ──────────────────────────────────────────────

class NotificationService:
    """
    On Done-event:
      1. Store + broadcast to dashboard.
      2. Query SQLite for all users with notify_on_done=True.
      3. Call Make.com once per user so each gets a personalised email.
    """

    def __init__(self) -> None:
        self._make: MakeComNotifier | None = None
        if settings.notification_webhook_url:
            self._make = MakeComNotifier(settings.notification_webhook_url)
            logger.info("Email notifications: ENABLED via webhook → %s", settings.notification_webhook_url[:40])
        else:
            logger.info(
                "Email notifications: DISABLED (set NOTIFICATION_WEBHOOK_URL in .env)"
            )

    def _get_notifiable_users(self) -> list[tuple[str, str]]:
        """
        Return list of (email, name) for all users who have opted in.
        Opens and closes its own DB session (called outside request context).
        """
        from .database import SessionLocal
        from .models import User

        db = SessionLocal()
        try:
            users = (
                db.query(User.email, User.name)
                .filter(User.notify_on_done == True)  # noqa: E712
                .all()
            )
            return [(u.email, u.name) for u in users]
        except Exception as exc:
            logger.error("Failed to query notifiable users: %s", exc)
            return []
        finally:
            db.close()

    async def notify_done(self, ticket: dict) -> None:
        # 1. Store + broadcast to dashboard
        notification = _build_notification(ticket)
        notification_store.push(notification)
        await ws_manager.broadcast({"event": "ticket_done", "data": notification})
        logger.info("Dashboard notified: %s — %s", ticket.get("key"), ticket.get("summary"))

        # 2. Email each opted-in user via Make.com
        if not self._make:
            return

        recipients = self._get_notifiable_users()
        if not recipients:
            logger.info(
                "No users with notify_on_done=True — skipping email for %s.",
                ticket.get("key"),
            )
            return

        for email, name in recipients:
            self._make.send(ticket, to_email=email, to_name=name)
