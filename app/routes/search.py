import time
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..auth import get_current_user
from ..models import User

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["search"])

_agent = None


def set_agent(agent) -> None:
    global _agent
    _agent = agent


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    status_filter: Optional[str] = Field(default=None)


@router.post("/search", summary="Semantic ticket search")
async def search(body: SearchRequest, _: User = Depends(get_current_user)):
    """
    Find tickets semantically related to a natural-language query.

    Example: *"Did we fix the login lag on mobile?"* returns
    "Optimize OAuth handshake latency" even without keyword overlap.
    """
    t0 = time.perf_counter()
    try:
        result = _agent.semantic_search(
            query=body.query,
            top_k=body.top_k,
            status_filter=body.status_filter,
        )
    except Exception as exc:
        logger.exception("Search error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    return {**result, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
