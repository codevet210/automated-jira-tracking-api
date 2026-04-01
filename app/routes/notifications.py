import logging
from typing import Optional

from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect

from ..auth import get_current_user, verify_ws_token
from ..models import User
from ..notifications import notification_store, ws_manager

logger = logging.getLogger(__name__)
router = APIRouter(tags=["notifications"])

_agent = None


def set_agent(agent) -> None:
    global _agent
    _agent = agent


@router.get("/api/notifications", summary="Notification history")
async def get_notifications(
    limit: int = Query(default=50, ge=1, le=200),
    _: User = Depends(get_current_user),
):
    """Return the most recent Done-notifications stored in memory."""
    items = notification_store.all()
    return {"total": len(items), "notifications": items[:limit]}


@router.post("/api/notifications/clear", summary="Clear all notifications")
async def clear_notifications(_: User = Depends(get_current_user)):
    """Wipe the in-memory notification history."""
    count = notification_store.clear()
    return {"cleared": count}


@router.websocket("/ws/notifications")
async def ws_notifications(
    websocket: WebSocket,
    token: Optional[str] = Query(default=None),
):
    """
    Real-time Done-alert feed.

    Pass the JWT as a query parameter:
      ws://localhost:8000/ws/notifications?token=<jwt>

    On connect: server pushes the last 20 notifications for hydration.
    On Done-event: server broadcasts { event, data } to all clients.
    """
    user = verify_ws_token(token)
    if not user:
        await websocket.close(code=4001, reason="Unauthorized")
        return

    await ws_manager.connect(websocket)
    try:
        recent = notification_store.all()[:20]
        if recent:
            await websocket.send_json({"event": "history", "data": recent})

        while True:
            await websocket.receive_text()

    except WebSocketDisconnect:
        pass
    finally:
        ws_manager.disconnect(websocket)


@router.get("/api/health", summary="Health + stats")
async def health():
    """Public health endpoint — no auth required."""
    return {
        "status":               "ok",
        "indexed_tickets":      _agent.indexed_count if _agent else 0,
        "active_ws_connections": ws_manager.connection_count,
        "stored_notifications": len(notification_store),
        "active_chat_sessions": _agent.chat_agent.active_sessions() if _agent else 0,
    }
# reload
