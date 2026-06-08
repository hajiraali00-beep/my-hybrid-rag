"""
Meeting Handler
---------------
Understands natural language commands for scheduling meetings.
Called from app.py when the user's message is about meetings.

Supported commands (examples):
  "schedule a meeting tomorrow at 3pm about project review"
  "set a meeting on 25 May at 10am titled Budget Discussion"
  "show my meetings"
  "show all meetings"
  "cancel meeting #3"
  "delete meeting 2"
"""

import re
from datetime import datetime, timedelta
from src.meeting_manager import save_meeting, get_all_meetings, delete_meeting, format_meetings_list, OFFICE_MEMBERS
from src.email_notifier import send_meeting_notification
from src.reminder_scheduler import schedule_reminders_for_meeting, cancel_reminders_for_meeting


# ─────────────────────────────────────────────
# Detect if a message is about meetings
# ─────────────────────────────────────────────

SCHEDULE_KEYWORDS = ["schedule", "set a meeting", "book a meeting", "create a meeting", "add a meeting", "arrange a meeting"]
SHOW_KEYWORDS = ["show meetings", "show my meetings", "list meetings", "my meetings", "all meetings", "upcoming meetings"]
CANCEL_KEYWORDS = ["cancel meeting", "delete meeting", "remove meeting"]


def is_meeting_command(message: str) -> bool:
    """Returns True if the message is a meeting-related command."""
    msg = message.lower()
    return (
        any(k in msg for k in SCHEDULE_KEYWORDS) or
        any(k in msg for k in SHOW_KEYWORDS) or
        any(k in msg for k in CANCEL_KEYWORDS)
    )


# ─────────────────────────────────────────────
# Parse date from natural language
# ─────────────────────────────────────────────

def _parse_date(text: str) -> str:
    """Extract a date from natural language text."""
    text = text.lower()
    today = datetime.today()

    if "today" in text:
        return today.strftime("%Y-%m-%d")
    if "tomorrow" in text:
        return (today + timedelta(days=1)).strftime("%Y-%m-%d")
    if "day after tomorrow" in text:
        return (today + timedelta(days=2)).strftime("%Y-%m-%d")

    months = {"jan":1,"feb":2,"mar":3,"apr":4,"may":5,"jun":6,
              "jul":7,"aug":8,"sep":9,"oct":10,"nov":11,"dec":12}

    match = re.search(r'(\d{1,2})\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)', text)
    if match:
        day, mon = int(match.group(1)), months[match.group(2)]
        return datetime(today.year, mon, day).strftime("%Y-%m-%d")

    match = re.search(r'(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s+(\d{1,2})', text)
    if match:
        mon, day = months[match.group(1)], int(match.group(2))
        return datetime(today.year, mon, day).strftime("%Y-%m-%d")

    match = re.search(r'(\d{1,2})[/-](\d{1,2})', text)
    if match:
        d, m = int(match.group(1)), int(match.group(2))
        return datetime(today.year, m, d).strftime("%Y-%m-%d")

    return today.strftime("%Y-%m-%d")


def _parse_time(text: str) -> str:
    """Extract time from natural language text."""
    text = text.lower()

    match = re.search(r'(\d{1,2})(?::(\d{2}))?\s*(am|pm)', text)
    if match:
        hour = int(match.group(1))
        minute = int(match.group(2)) if match.group(2) else 0
        period = match.group(3)
        if period == "pm" and hour != 12:
            hour += 12
        if period == "am" and hour == 12:
            hour = 0
        return f"{hour:02d}:{minute:02d}"

    match = re.search(r'(\d{2}):(\d{2})', text)
    if match:
        return f"{match.group(1)}:{match.group(2)}"

    return "09:00"


def _parse_title(text: str) -> str:
    """Extract meeting title/topic from message."""
    text_lower = text.lower()

    for keyword in ["about", "titled", "title", "topic", "regarding", "for", "re:"]:
        if keyword in text_lower:
            idx = text_lower.index(keyword) + len(keyword)
            title = text[idx:].strip().split("\n")[0].strip(" .,")
            title = re.sub(r'\b(at|on|tomorrow|today|\d{1,2}(am|pm|:\d{2}))\b', '', title, flags=re.IGNORECASE).strip()
            if len(title) > 3:
                return title.title()

    return "Team Meeting"


# ─────────────────────────────────────────────
# Handle meeting commands
# ─────────────────────────────────────────────

def handle_meeting_command(message: str) -> str:
    """Process a meeting command and return a response string."""
    msg = message.lower()

    # ── Show all meetings ──
    if any(k in msg for k in SHOW_KEYWORDS):
        meetings = get_all_meetings()
        return format_meetings_list(meetings)

    # ── Cancel / delete a meeting ──
    if any(k in msg for k in CANCEL_KEYWORDS):
        match = re.search(r'#?(\d+)', message)
        if match:
            meeting_id = int(match.group(1))
            success = delete_meeting(meeting_id)
            if success:
                cancel_reminders_for_meeting(meeting_id)
                return f"✅ Meeting #{meeting_id} has been cancelled and all reminders removed."
            else:
                return f"❌ No meeting found with ID #{meeting_id}. Use 'show meetings' to see all IDs."
        return "❌ Please specify the meeting ID. Example: *cancel meeting #3*"

    # ── Schedule a new meeting ──
    if any(k in msg for k in SCHEDULE_KEYWORDS):
        date = _parse_date(message)
        time = _parse_time(message)
        title = _parse_title(message)

        note = ""
        for kw in ["note:", "notes:", "details:"]:
            if kw in msg:
                idx = msg.index(kw) + len(kw)
                note = message[idx:].strip()

        # Save to database
        meeting_id = save_meeting(title, date, time, note)

        # Send email notifications to office members
        email_success, email_msg = send_meeting_notification(
            title=title,
            date=date,
            time=time,
            note=note,
            recipients=OFFICE_MEMBERS,
        )

        # Schedule reminders
        reminder_success, reminder_msg = schedule_reminders_for_meeting(
            meeting_id, title, date, time
        )

        # Build response
        response = (
            f"✅ **Meeting Scheduled!**\n\n"
            f"📌 **Title:** {title}\n"
            f"📆 **Date:** {date}\n"
            f"🕐 **Time:** {time}\n"
            + (f"📝 **Note:** {note}\n" if note else "")
            + f"🆔 **Meeting ID:** #{meeting_id}\n\n"
            f"---\n"
            f"📧 **Notifications:** {email_msg}\n\n"
            f"⏰ **Reminders:** {reminder_msg}"
        )
        return response

    return "I didn't understand that meeting command. Try:\n- *schedule a meeting tomorrow at 3pm about project review*\n- *show my meetings*\n- *cancel meeting #2*"
