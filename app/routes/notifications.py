import logging

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from ..notifications import notification_store, ws_manager

logger = logging.getLogger(__name__)
router = APIRouter(tags=["notifications"])

_agent = None


def set_agent(agent) -> None:
    global _agent
    _agent = agent


@router.get("/api/notifications", summary="Notification history")
async def get_notifications(limit: int = Query(default=50, ge=1, le=200)):
    """Return the most recent Done-notifications stored in memory."""
    all_items = notification_store.all()
    return {
        "total": len(all_items),
        "notifications": all_items[:limit],
    }


@router.websocket("/ws/notifications")
async def ws_notifications(websocket: WebSocket):
    """
    WebSocket endpoint for real-time Done-alerts.

    On connect the server immediately pushes the last 20 notifications so
    the dashboard can hydrate without a separate HTTP call.
    On each Done-event the server broadcasts a JSON message:
      { "event": "ticket_done", "data": { ...notification fields... } }
    """
    await ws_manager.connect(websocket)
    try:
        # Hydrate new client with recent history
        recent = notification_store.all()[:20]
        if recent:
            await websocket.send_json({"event": "history", "data": recent})

        # Keep connection alive; the client may send pings
        while True:
            await websocket.receive_text()

    except WebSocketDisconnect:
        pass
    finally:
        ws_manager.disconnect(websocket)


@router.get("/api/health", summary="Health + stats")
async def health():
    return {
        "status": "ok",
        "indexed_tickets": _agent.indexed_count if _agent else 0,
        "active_ws_connections": ws_manager.connection_count,
        "stored_notifications": len(notification_store),
        "jira_project": None if _agent is None else _agent._jira.base_url,
        "active_chat_sessions": _agent.chat_agent.active_sessions() if _agent else 0,
    }
