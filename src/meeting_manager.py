"""
Meeting Manager
---------------
Saves meetings to Supabase PostgreSQL (works on Hugging Face Spaces).
Falls back to SQLite if Supabase is not configured.
"""

import os
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")

# ─────────────────────────────────────────────
# 👥 OFFICE MEMBERS — Add your team's emails here
# ─────────────────────────────────────────────
OFFICE_MEMBERS = [
    "hajira.ali00@gmail.com",
    "hanya.aly21@gmail.com",
    "Thisisme0057@gmail.com",
]

DATABASE_URL = os.getenv("SUPABASE_DB_URL")


def _get_connection():
    """Connect to Supabase PostgreSQL or fallback to SQLite."""
    if DATABASE_URL:
        import psycopg2
        conn = psycopg2.connect(DATABASE_URL)
        conn.autocommit = False
        # Create table if not exists
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS meetings (
                    id          SERIAL PRIMARY KEY,
                    title       TEXT NOT NULL,
                    date        TEXT NOT NULL,
                    time        TEXT NOT NULL,
                    note        TEXT,
                    created_at  TEXT NOT NULL
                )
            """)
        conn.commit()
        return conn, "pg"
    else:
        import sqlite3
        DB_PATH = Path(__file__).parent.parent / "data" / "meetings.db"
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
        return conn, "sqlite"


def save_meeting(title: str, date: str, time: str, note: str = "") -> int:
    """Save a meeting to the database. Returns the new meeting ID."""
    conn, db_type = _get_connection()
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    if db_type == "pg":
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO meetings (title, date, time, note, created_at) VALUES (%s, %s, %s, %s, %s) RETURNING id",
                (title, date, time, note, now)
            )
            meeting_id = cur.fetchone()[0]
        conn.commit()
        conn.close()
    else:
        cursor = conn.execute(
            "INSERT INTO meetings (title, date, time, note, created_at) VALUES (?, ?, ?, ?, ?)",
            (title, date, time, note, now)
        )
        conn.commit()
        meeting_id = cursor.lastrowid
        conn.close()
    return meeting_id


def get_all_meetings() -> list:
    """Return all meetings sorted by date and time."""
    conn, db_type = _get_connection()
    if db_type == "pg":
        with conn.cursor() as cur:
            cur.execute("SELECT id, title, date, time, note FROM meetings ORDER BY date, time")
            rows = cur.fetchall()
        conn.close()
    else:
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
    conn, db_type = _get_connection()
    if db_type == "pg":
        with conn.cursor() as cur:
            cur.execute("DELETE FROM meetings WHERE id = %s", (meeting_id,))
            deleted = cur.rowcount > 0
        conn.commit()
        conn.close()
    else:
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
