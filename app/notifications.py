import asyncio
import logging
import smtplib
import textwrap
from collections import deque
from datetime import datetime, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Optional

import httpx
from fastapi import WebSocket
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

from .config import settings

logger = logging.getLogger(__name__)


# ── WebSocket connection manager ──────────────────────────────────────────────

class ConnectionManager:
    """
    Tracks all active WebSocket connections and broadcasts JSON messages
    to every connected dashboard client.
    """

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
        """Send *data* (JSON-serialisable dict) to all live connections."""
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
    """Keeps the last N notifications so the dashboard can hydrate on connect."""

    def __init__(self, max_size: int = 100) -> None:
        self._items: deque[dict] = deque(maxlen=max_size)

    def push(self, notification: dict) -> None:
        self._items.appendleft(notification)

    def all(self) -> list[dict]:
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)


# Singletons shared across the application
ws_manager = ConnectionManager()
notification_store = NotificationStore(max_size=settings.notification_history_limit)


# ── Message formatting helpers ────────────────────────────────────────────────

def _truncate(text: str, max_chars: int = 200) -> str:
    text = text.strip()
    return textwrap.shorten(text, width=max_chars, placeholder="…") if text else "(no description provided)"


def _build_notification_payload(ticket: dict) -> dict:
    """Canonical notification dict stored + broadcast to the frontend."""
    return {
        "id": f"{ticket.get('key', 'unknown')}-{int(datetime.now(timezone.utc).timestamp())}",
        "type": "ticket_done",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "key": ticket.get("key", ""),
        "summary": ticket.get("summary", "(No title)"),
        "description_excerpt": _truncate(ticket.get("description", ""), 180),
        "status": ticket.get("status", "Done"),
        "issue_type": ticket.get("issue_type", "Task"),
        "priority": ticket.get("priority", "Medium"),
        "assignee": ticket.get("assignee", "Unassigned"),
        "url": ticket.get("url", ""),
    }


def _build_google_chat_card(ticket: dict) -> dict:
    key = ticket.get("key", "")
    url = ticket.get("url", "#")
    summary = ticket.get("summary", "(No title)")
    desc = _truncate(ticket.get("description", ""), 200)
    status = ticket.get("status", "Done")
    return {
        "cardsV2": [{
            "cardId": f"done-{key}",
            "card": {
                "header": {"title": f"✅ {key} moved to {status}", "subtitle": ticket.get("issue_type", "")},
                "sections": [{
                    "widgets": [
                        {"textParagraph": {"text": f"<b>{summary}</b>\n\n{desc}"}},
                        {"buttonList": {"buttons": [{"text": "Open in Jira", "onClick": {"openLink": {"url": url}}}]}},
                    ]
                }],
            },
        }]
    }


def _build_email_html(ticket: dict) -> tuple[str, str]:
    key = ticket.get("key", "")
    summary = ticket.get("summary", "(No title)")
    url = ticket.get("url", "#")
    desc = _truncate(ticket.get("description", ""), 300)
    status = ticket.get("status", "Done")
    issue_type = ticket.get("issue_type", "Task")
    priority = ticket.get("priority", "Medium")
    assignee = ticket.get("assignee", "Unassigned")

    subject = f"[Jira] {key} is {status}: {summary}"
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"></head>
<body style="font-family:Arial,sans-serif;color:#172b4d;max-width:600px;margin:auto;padding:20px">
  <div style="background:#0052cc;padding:16px 20px;border-radius:6px 6px 0 0">
    <h2 style="color:#fff;margin:0">✅ Ticket Completed</h2></div>
  <div style="border:1px solid #dfe1e6;border-top:none;padding:24px;border-radius:0 0 6px 6px">
    <p style="font-size:18px;font-weight:bold;margin:0 0 8px">{summary}</p>
    <table style="font-size:13px;color:#5e6c84;margin-bottom:16px">
      <tr><td style="padding-right:12px"><b>Key</b></td><td>{key}</td></tr>
      <tr><td><b>Status</b></td><td style="color:#00875a">{status}</td></tr>
      <tr><td><b>Type</b></td><td>{issue_type}</td></tr>
      <tr><td><b>Priority</b></td><td>{priority}</td></tr>
      <tr><td><b>Assignee</b></td><td>{assignee}</td></tr>
    </table>
    <p style="font-size:14px;line-height:1.6">{desc}</p>
    <a href="{url}" style="display:inline-block;background:#0052cc;color:#fff;padding:10px 20px;
       border-radius:4px;text-decoration:none;font-weight:bold;margin-top:12px">Open in Jira →</a>
  </div>
</body></html>"""
    return subject, html


# ── Channel dispatchers ───────────────────────────────────────────────────────

class GoogleChatNotifier:
    def __init__(self, url: str) -> None:
        self._url = url

    @retry(
        retry=retry_if_exception_type(httpx.HTTPError),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def send(self, payload: dict) -> None:
        with httpx.Client(timeout=15) as client:
            client.post(self._url, json=payload).raise_for_status()
        logger.info("Google Chat notification sent.")

    def notify_done(self, ticket: dict) -> None:
        self.send(_build_google_chat_card(ticket))


class EmailNotifier:
    def __init__(self, host: str, port: int, username: str, password: str, from_addr: str, to_addr: str) -> None:
        self._host = host
        self._port = port
        self._username = username
        self._password = password
        self._from = from_addr
        self._to = to_addr

    def notify_done(self, ticket: dict) -> None:
        subject, html = _build_email_html(ticket)
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = self._from
        msg["To"] = self._to
        msg.attach(MIMEText(html, "html", "utf-8"))
        with smtplib.SMTP(self._host, self._port, timeout=30) as smtp:
            smtp.ehlo()
            smtp.starttls()
            smtp.login(self._username, self._password)
            smtp.sendmail(self._from, [self._to], msg.as_string())
        logger.info("Email sent to %s.", self._to)


# ── Unified notification service ──────────────────────────────────────────────

class NotificationService:
    """
    Dispatches Done-alerts to:
      1. All connected WebSocket clients (dashboard)
      2. Google Chat (if configured)
      3. Email (if configured)
    """

    def __init__(self) -> None:
        self._channels: list = []

        if settings.google_chat_webhook_url:
            self._channels.append(GoogleChatNotifier(settings.google_chat_webhook_url))
            logger.info("Google Chat notifications: ENABLED")

        if all([settings.smtp_host, settings.smtp_username, settings.smtp_password, settings.notification_email]):
            self._channels.append(
                EmailNotifier(
                    host=settings.smtp_host,  # type: ignore[arg-type]
                    port=settings.smtp_port,
                    username=settings.smtp_username,  # type: ignore[arg-type]
                    password=settings.smtp_password,  # type: ignore[arg-type]
                    from_addr=settings.smtp_from_address or settings.smtp_username or "",
                    to_addr=settings.notification_email,  # type: ignore[arg-type]
                )
            )
            logger.info("Email notifications: ENABLED → %s", settings.notification_email)

    async def notify_done(self, ticket: dict) -> None:
        """Store notification, broadcast to dashboard, then fire external channels."""
        payload = _build_notification_payload(ticket)
        notification_store.push(payload)

        # Broadcast to all dashboard WebSocket clients
        await ws_manager.broadcast({"event": "ticket_done", "data": payload})

        # Fire external channels (Google Chat, email) in background
        for channel in self._channels:
            try:
                channel.notify_done(ticket)
            except Exception as exc:
                logger.error("Channel %s failed: %s", type(channel).__name__, exc, exc_info=True)
