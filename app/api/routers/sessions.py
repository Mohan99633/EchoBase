"""EchoBase Conversational Sessions Router."""

from typing import Any, Dict, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from app.memory.session_manager import get_session_manager

router = APIRouter(prefix="/api/v1/sessions", tags=["Sessions"])


class CreateSessionRequest(BaseModel):
    sliding_window_size: int = Field(default=5, ge=1, le=20)


class SessionSummaryResponse(BaseModel):
    session_id: str
    title: str
    created_at: float
    last_active: float
    turns_count: int
    active_entities: list[str]


class SessionResponse(BaseModel):
    session_id: str
    title: str
    created_at: float
    last_active: float
    turns_count: int
    active_entities: list[str]
    turns: list[Dict[str, Any]]


@router.get("", response_model=list[SessionSummaryResponse])
async def list_all_sessions() -> list[SessionSummaryResponse]:
    """List all active conversational sessions sorted by recency."""
    mgr = get_session_manager()
    summaries = mgr.list_sessions()
    return [SessionSummaryResponse(**s) for s in summaries]


@router.post("/new", response_model=SessionResponse)
async def create_new_session(req: Optional[CreateSessionRequest] = None) -> SessionResponse:
    """Create a new conversational session."""
    mgr = get_session_manager()
    window = req.sliding_window_size if req else 5
    sess = mgr.get_or_create_session(sliding_window=window)
    return SessionResponse(
        session_id=sess.session_id,
        title=sess.title,
        created_at=sess.created_at,
        last_active=sess.last_active,
        turns_count=len(sess.turns),
        active_entities=sess.active_entities,
        turns=[
            {
                "turn_id": t.turn_id,
                "role": t.role,
                "query": t.query,
                "rewritten_query": t.rewritten_query,
                "answer": t.answer,
                "language": t.language,
                "timestamp": t.timestamp,
            }
            for t in sess.turns
        ],
    )


@router.get("/{session_id}", response_model=SessionResponse)
async def get_session_history(session_id: str) -> SessionResponse:
    """Retrieve full history and active entity context for a session."""
    mgr = get_session_manager()
    sess = mgr.get_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return SessionResponse(
        session_id=sess.session_id,
        title=sess.title,
        created_at=sess.created_at,
        last_active=sess.last_active,
        turns_count=len(sess.turns),
        active_entities=sess.active_entities,
        turns=[
            {
                "turn_id": t.turn_id,
                "role": t.role,
                "query": t.query,
                "rewritten_query": t.rewritten_query,
                "answer": t.answer,
                "language": t.language,
                "timestamp": t.timestamp,
            }
            for t in sess.turns
        ],
    )


@router.post("/{session_id}/clear")
async def clear_session_turns(session_id: str) -> Dict[str, Any]:
    """Clear conversation turns in a session while keeping the session active."""
    mgr = get_session_manager()
    success = mgr.clear_session(session_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return {"status": "cleared", "session_id": session_id}


@router.delete("/{session_id}")
async def delete_session(session_id: str) -> Dict[str, Any]:
    """Delete a session by ID."""
    mgr = get_session_manager()
    success = mgr.delete_session(session_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return {"status": "deleted", "session_id": session_id}

