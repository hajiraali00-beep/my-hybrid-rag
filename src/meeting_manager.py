"""
Meeting Manager
---------------
Saves meetings to a local SQLite database.
Each meeting has: title, date, time, and a note.
All meetings are sent to the fixed office members list.
"""

import sqlite3
import os
from datetime import datetime
from pathlib import Path

# ─────────────────────────────────────────────
# 👥 OFFICE MEMBERS — Add your team's emails here
# ─────────────────────────────────────────────
OFFICE_MEMBERS = [
    "hajira.ali00@gmail.com",
    "hanya.aly21@gmail.com",
    "Thisisme0057@gmail.com",
    # Add more emails here
]

# Database file location
DB_PATH = Path(__file__).parent.parent / "data" / "meetings.db"


def _get_connection():
    """Connect to the SQLite database and create table if it doesn't exist."""
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS meetings (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            title       TEXT NOT NULL,
            date        TEXT NOT NULL,
            time        TEXT NOT NULL,
            note        TEXT,
            created_at  TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn


def save_meeting(title: str, date: str, time: str, note: str = "") -> int:
    """
    Save a meeting to the database.
    Returns the new meeting ID.
    """
    conn = _get_connection()
    cursor = conn.execute(
        "INSERT INTO meetings (title, date, time, note, created_at) VALUES (?, ?, ?, ?, ?)",
        (title, date, time, note, datetime.now().strftime("%Y-%m-%d %H:%M"))
    )
    conn.commit()
    meeting_id = cursor.lastrowid
    conn.close()
    return meeting_id


def get_all_meetings() -> list:
    """Return all upcoming meetings sorted by date and time."""
    conn = _get_connection()
    rows = conn.execute(
        "SELECT id, title, date, time, note FROM meetings ORDER BY date, time"
    ).fetchall()
    conn.close()
    return [
        {"id": r[0], "title": r[1], "date": r[2], "time": r[3], "note": r[4]}
        for r in rows
    ]


def delete_meeting(meeting_id: int) -> bool:
    """Delete a meeting by ID. Returns True if deleted."""
    conn = _get_connection()
    cursor = conn.execute("DELETE FROM meetings WHERE id = ?", (meeting_id,))
    conn.commit()
    deleted = cursor.rowcount > 0
    conn.close()
    return deleted


def format_meetings_list(meetings: list) -> str:
    """Format meetings into a clean readable message."""
    if not meetings:
        return "📅 No meetings scheduled yet."

    lines = ["📅 **Scheduled Meetings:**\n"]
    for m in meetings:
        lines.append(
            f"**#{m['id']} — {m['title']}**\n"
            f"  📆 Date: {m['date']}\n"
            f"  🕐 Time: {m['time']}\n"
            + (f"  📝 Note: {m['note']}\n" if m['note'] else "")
        )
    return "\n".join(lines)
