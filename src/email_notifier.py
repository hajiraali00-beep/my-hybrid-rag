"""
Email Notifier
--------------
Sends meeting notifications using Resend API (works on Hugging Face Spaces).
"""

import os
import resend
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")


def send_meeting_notification(
    title: str,
    date: str,
    time: str,
    note: str,
    recipients: list,
) -> tuple[bool, str]:
    """
    Send a meeting notification email to all recipients via Resend.
    Returns (success: bool, message: str)
    """
    api_key = os.getenv("RESEND_API_KEY")
    sender_email = os.getenv("RESEND_SENDER", "onboarding@resend.dev")

    if not api_key:
        return False, (
            "❌ Resend API key not configured.\n"
            "Please add RESEND_API_KEY to your .env file."
        )

    if not recipients:
        return False, "❌ No office members configured."

    resend.api_key = api_key

    subject = f"📅 New Meeting: {title} on {date} at {time}"
    body = f"""
Hello Team,

A new meeting has been scheduled. Here are the details:

━━━━━━━━━━━━━━━━━━━━━━━━
📌 Title  : {title}
📆 Date   : {date}
🕐 Time   : {time}
{"📝 Note   : " + note if note else ""}
━━━━━━━━━━━━━━━━━━━━━━━━

Please mark your calendar.

Best regards,
Hybrid RAG Assistant
    """.strip()

    try:
        sent_to = []
        for recipient in recipients:
            resend.Emails.send({
                "from": sender_email,
                "to": recipient,
                "subject": subject,
                "text": body,
            })
            sent_to.append(recipient)

        return True, f"✅ Notifications sent to {len(sent_to)} members: {', '.join(sent_to)}"

    except Exception as e:
        return False, f"❌ Failed to send email: {str(e)}"
