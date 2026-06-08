"""
MemoryManager
Handles both short-term (in-session) and long-term (SQLite) memory.

Short-term : sliding window of last N messages in RAM
Long-term  : SQLite DB storing user profiles + conversation summaries
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = os.getenv("MEMORY_DB_PATH", "data/memory.db")
MAX_SHORT_TERM = 10   # max messages kept in short-term memory
MAX_SUMMARY_LEN = 600 # max chars per summary stored


# ── Database setup ────────────────────────────────────────────────────────────

def _get_conn() -> sqlite3.Connection:
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create tables if they don't exist."""
    with _get_conn() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            user_id     TEXT PRIMARY KEY,
            name        TEXT,
            preferences TEXT DEFAULT '{}',
            created_at  TEXT,
            updated_at  TEXT
        );

        CREATE TABLE IF NOT EXISTS summaries (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     TEXT NOT NULL,
            summary     TEXT NOT NULL,
            session_id  TEXT,
            created_at  TEXT,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        );
        """)


# ── Short-term memory ─────────────────────────────────────────────────────────

class ShortTermMemory:
    """
    Sliding window of the last MAX_SHORT_TERM messages in the current session.
    Stored in RAM — cleared when session ends.
    """

    def __init__(self, max_messages: int = MAX_SHORT_TERM):
        self._max = max_messages
        self._messages: List[Dict[str, str]] = []

    def add(self, role: str, content: str) -> None:
        self._messages.append({"role": role, "content": content})
        if len(self._messages) > self._max:
            # Drop oldest pair (user + assistant) to maintain context coherence
            self._messages = self._messages[-self._max:]

    def get_history(self) -> List[Dict[str, str]]:
        return list(self._messages)

    def clear(self) -> None:
        self._messages = []

    def to_text(self) -> str:
        """Format history as readable text for summarisation."""
        lines = []
        for m in self._messages:
            role = "User" if m["role"] == "user" else "Assistant"
            lines.append(f"{role}: {m['content'][:200]}")
        return "\n".join(lines)

    @property
    def message_count(self) -> int:
        return len(self._messages)


# ── Long-term memory ──────────────────────────────────────────────────────────

class LongTermMemory:
    """
    Persists user profile (name + preferences) and conversation summaries
    to a local SQLite database.
    """

    def __init__(self):
        init_db()

    # ── User profile ─────────────────────────────────────────────────────────

    def get_or_create_user(self, user_id: str) -> Dict[str, Any]:
        with _get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE user_id = ?", (user_id,)
            ).fetchone()
            if row:
                return dict(row)
            now = datetime.utcnow().isoformat()
            conn.execute(
                "INSERT INTO users (user_id, name, preferences, created_at, updated_at) VALUES (?,?,?,?,?)",
                (user_id, None, "{}", now, now),
            )
            return {"user_id": user_id, "name": None, "preferences": "{}", "created_at": now}

    def update_user_name(self, user_id: str, name: str) -> None:
        now = datetime.utcnow().isoformat()
        with _get_conn() as conn:
            conn.execute(
                "UPDATE users SET name = ?, updated_at = ? WHERE user_id = ?",
                (name, now, user_id),
            )

    def get_preferences(self, user_id: str) -> Dict[str, Any]:
        with _get_conn() as conn:
            row = conn.execute(
                "SELECT preferences FROM users WHERE user_id = ?", (user_id,)
            ).fetchone()
            if row:
                try:
                    return json.loads(row["preferences"])
                except Exception:
                    return {}
            return {}

    def update_preference(self, user_id: str, key: str, value: Any) -> None:
        prefs = self.get_preferences(user_id)
        prefs[key] = value
        now = datetime.utcnow().isoformat()
        with _get_conn() as conn:
            conn.execute(
                "UPDATE users SET preferences = ?, updated_at = ? WHERE user_id = ?",
                (json.dumps(prefs), now, user_id),
            )

    # ── Summaries ─────────────────────────────────────────────────────────────

    def save_summary(self, user_id: str, summary: str, session_id: str = "") -> None:
        now = datetime.utcnow().isoformat()
        with _get_conn() as conn:
            conn.execute(
                "INSERT INTO summaries (user_id, summary, session_id, created_at) VALUES (?,?,?,?)",
                (user_id, summary[:MAX_SUMMARY_LEN], session_id, now),
            )

    def get_recent_summaries(self, user_id: str, limit: int = 5) -> List[str]:
        with _get_conn() as conn:
            rows = conn.execute(
                "SELECT summary FROM summaries WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
            return [r["summary"] for r in rows]

    # ── Context builder ───────────────────────────────────────────────────────

    def build_context_string(self, user_id: str) -> str:
        """
        Build a memory context string to prepend to every LLM call.
        Includes user name, preferences, and recent summaries.
        """
        user = self.get_or_create_user(user_id)
        parts: List[str] = []

        name = user.get("name")
        if name:
            parts.append(f"User's name: {name}")

        prefs = self.get_preferences(user_id)
        if prefs:
            pref_str = ", ".join(f"{k}: {v}" for k, v in prefs.items())
            parts.append(f"User preferences: {pref_str}")

        summaries = self.get_recent_summaries(user_id, limit=3)
        if summaries:
            parts.append("Recent conversation summaries:")
            for s in summaries:
                parts.append(f"  - {s}")

        if not parts:
            return ""

        return "=== Long-term memory about this user ===\n" + "\n".join(parts) + "\n========================================\n"
