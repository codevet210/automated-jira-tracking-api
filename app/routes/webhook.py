import hmac
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request, status

from ..config import settings

logger = logging.getLogger(__name__)
router = APIRouter(tags=["webhook"])

# Injected at startup by main.py
_agent = None


def set_agent(agent) -> None:
    global _agent
    _agent = agent


def _verify_secret(secret: Optional[str]) -> None:
    configured = settings.jira_webhook_secret
    if not configured:
        return
    if not secret or not hmac.compare_digest(configured, secret):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid webhook secret")


@router.post("/webhook/jira", summary="Jira event receiver")
async def jira_webhook(
    request: Request,
    secret: Optional[str] = Query(default=None),
):
    """
    Receives Jira webhook events.

    Register in Jira as: `https://<host>/webhook/jira?secret=<JIRA_WEBHOOK_SECRET>`

    Handles:
    - `jira:issue_updated`  → Done transition → notify + re-index
    - `jira:issue_created`  → index new ticket
    - `jira:issue_deleted`  → remove from index
    """
    _verify_secret(secret)

    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Payload must be a JSON object")

    try:
        result = await _agent.handle_webhook_event(payload)
    except Exception as exc:
        logger.exception("Webhook processing error: %s", exc)
        raise HTTPException(status_code=500, detail="Internal processing error")

    return {"status": "ok", **result}
