import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..auth import get_current_user
from ..models import User

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])

_chat_agent = None


def set_chat_agent(agent) -> None:
    global _chat_agent
    _chat_agent = agent


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000, description="User's message to the AI agent")
    session_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Conversation session ID — reuse across turns to maintain history",
    )


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    tool_calls: list[str]


@router.post("/chat", response_model=ChatResponse, summary="Chat with the AI agent")
async def chat(body: ChatRequest, _: User = Depends(get_current_user)):
    """
    Send a message to the LangChain Jira assistant.

    The agent can search tickets, fetch ticket details, and list recently
    completed work.  Pass the same `session_id` across requests to maintain
    conversation context.
    """
    if _chat_agent is None:
        raise HTTPException(status_code=503, detail="Chat agent not ready")
    try:
        result = _chat_agent.chat(body.message, body.session_id)
    except Exception as exc:
        logger.exception("Chat error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
    return result


@router.delete("/chat/{session_id}", summary="Clear session history")
async def clear_session(session_id: str, _: User = Depends(get_current_user)):
    """Reset conversation history for the given session_id."""
    if _chat_agent:
        _chat_agent.clear_session(session_id)
    return {"cleared": session_id}
