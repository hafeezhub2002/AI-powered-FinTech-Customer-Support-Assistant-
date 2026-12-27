"""In-memory session history and standalone follow-up query rewriting.

Important rule:
- Conversation history is ONLY used to understand pronouns / missing context
  in follow-up questions (e.g. "What about senior citizens?").
- It is NEVER used as a source of financial facts; every turn runs a fresh
  retrieval against the FinBase knowledge base.
"""

from __future__ import annotations

import threading
from typing import Callable

from backend.app.config import settings


class ConversationMemory:
    """Thread-safe, capped per-session chat history stored in memory."""

    def __init__(self, max_turns: int | None = None) -> None:
        self.max_turns = max_turns if max_turns is not None else settings.max_history_turns
        self._lock = threading.Lock()
        self._sessions: dict[str, list[dict[str, str]]] = {}

    def get_history(self, conversation_id: str | None) -> list[dict[str, str]]:
        if not conversation_id:
            return []
        with self._lock:
            return list(self._sessions.get(conversation_id, []))

    def add_turn(self, conversation_id: str | None, user_msg: str, assistant_msg: str) -> None:
        if not conversation_id:
            return
        with self._lock:
            msgs = self._sessions.setdefault(conversation_id, [])
            msgs.append({"role": "user", "content": user_msg})
            msgs.append({"role": "assistant", "content": assistant_msg})
            # Cap at max_turns pairs (user + assistant)
            max_msgs = self.max_turns * 2
            if len(msgs) > max_msgs:
                self._sessions[conversation_id] = msgs[-max_msgs:]

    def reset(self, conversation_id: str) -> bool:
        """Delete a conversation's history. Returns True if it existed."""
        with self._lock:
            return self._sessions.pop(conversation_id, None) is not None


def format_history(history: list[dict[str, str]]) -> str:
    lines = []
    for msg in history:
        label = "Customer" if msg["role"] == "user" else "Assistant"
        lines.append(f"{label}: {msg['content']}")
    return "\n".join(lines)


def rewrite_followup_query(
    question: str,
    history: list[dict[str, str]],
    rewrite_fn: Callable[[str, str], str] | None,
) -> str:
    """Turn a follow-up question into a standalone search query using history.

    Falls back safely to the original question if history is empty or rewriting fails.
    """
    if not history or rewrite_fn is None:
        return question
    try:
        rewritten = rewrite_fn(format_history(history), question).strip()
        # Sanity check: ignore empty or wildly long rewrites
        if not rewritten or len(rewritten) > 400:
            return question
        return rewritten
    except Exception:
        return question
