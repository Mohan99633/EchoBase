"""EchoBase Multi-Turn Conversational Session Memory Manager.

Provides thread-safe session registry, sliding-window conversation turns,
and entity context persistence for cross-lingual multi-turn dialogue.
"""

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import uuid

logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    """A single dialogue turn within a conversational session."""
    turn_id: str
    role: str  # "user" or "assistant"
    query: str
    rewritten_query: Optional[str] = None
    answer: Optional[str] = None
    language: str = "en"
    retrieved_chunk_ids: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    extracted_entities: List[str] = field(default_factory=list)


@dataclass
class SessionMemory:
    """Session state holding conversation history and active topic entities."""
    session_id: str
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)
    turns: List[ConversationTurn] = field(default_factory=list)
    active_entities: List[str] = field(default_factory=list)
    sliding_window_size: int = 5

    def add_turn(self, turn: ConversationTurn) -> None:
        """Append a new turn and enforce sliding-window retention."""
        self.turns.append(turn)
        self.last_active = time.time()
        
        # Track entities in active context
        if turn.extracted_entities:
            for entity in turn.extracted_entities:
                if entity not in self.active_entities:
                    self.active_entities.append(entity)
            # Keep top 10 most recent entities
            self.active_entities = self.active_entities[-10:]

        # Prune older turns if beyond sliding window
        if len(self.turns) > (self.sliding_window_size * 2):
            self.turns = self.turns[-(self.sliding_window_size * 2):]

    def get_recent_context(self, max_turns: int = 3) -> List[ConversationTurn]:
        """Get the most recent turns up to max_turns."""
        return self.turns[-max_turns:]

    def get_last_subject_or_entity(self) -> Optional[str]:
        """Return the most recently mentioned topic or subject entity."""
        if self.active_entities:
            return self.active_entities[-1]
        
        # Fallback to scanning recent user queries
        for turn in reversed(self.turns):
            if turn.role == "user" and turn.query:
                # Basic noun extraction heuristic
                words = turn.query.strip().split()
                if len(words) >= 2:
                    return " ".join(words[:4])
        return None

    @property
    def title(self) -> str:
        """Derive a friendly, concise conversation title."""
        for turn in self.turns:
            if turn.role == "user" and turn.query:
                clean = turn.query.strip().replace("\n", " ")
                if len(clean) > 35:
                    return clean[:32] + "..."
                return clean
        if self.active_entities:
            return self.active_entities[0]
        return f"Session {self.session_id[:8]}"

    def clear(self) -> None:
        """Reset conversation turns and entity history."""
        self.turns.clear()
        self.active_entities.clear()
        self.last_active = time.time()


class SessionManager:
    """Thread-safe singleton registry for conversational sessions."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._sessions: Dict[str, SessionMemory] = {}
                    cls._instance._registry_lock = threading.Lock()
        return cls._instance

    def get_or_create_session(
        self, session_id: Optional[str] = None, sliding_window: int = 5
    ) -> SessionMemory:
        """Retrieve existing session or create a new one."""
        with self._registry_lock:
            sid = session_id or str(uuid.uuid4())
            if sid not in self._sessions:
                self._sessions[sid] = SessionMemory(
                    session_id=sid, sliding_window_size=sliding_window
                )
            return self._sessions[sid]

    def get_session(self, session_id: str) -> Optional[SessionMemory]:
        """Retrieve an existing session by ID."""
        with self._registry_lock:
            return self._sessions.get(session_id)

    def list_sessions(self) -> List[Dict[str, any]]:
        """List all active sessions sorted by recency."""
        with self._registry_lock:
            sorted_sessions = sorted(
                self._sessions.values(), key=lambda s: s.last_active, reverse=True
            )
            return [
                {
                    "session_id": s.session_id,
                    "title": s.title,
                    "created_at": s.created_at,
                    "last_active": s.last_active,
                    "turns_count": len(s.turns),
                    "active_entities": s.active_entities,
                }
                for s in sorted_sessions
            ]

    def delete_session(self, session_id: str) -> bool:
        """Delete session by ID."""
        with self._registry_lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
                return True
            return False

    def clear_session(self, session_id: str) -> bool:
        """Clear conversation turns for a session without removing the session."""
        with self._registry_lock:
            if session_id in self._sessions:
                self._sessions[session_id].clear()
                return True
            return False

    def cleanup_inactive_sessions(self, max_idle_seconds: float = 3600.0) -> int:
        """Purge sessions inactive longer than max_idle_seconds."""
        with self._registry_lock:
            now = time.time()
            to_delete = [
                sid for sid, sess in self._sessions.items()
                if (now - sess.last_active) > max_idle_seconds
            ]
            for sid in to_delete:
                del self._sessions[sid]
            return len(to_delete)


# Singleton accessor
def get_session_manager() -> SessionManager:
    return SessionManager()

