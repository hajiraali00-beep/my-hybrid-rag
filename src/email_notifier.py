"""
Email Notifier
--------------
Sends meeting notifications to all office members via Gmail.

Setup required (one time only):
1. Go to https://myaccount.google.com/apppasswords
2. Create an App Password for "Mail"
3. Add to your .env file:
      GMAIL_SENDER=your@gmail.com
      GMAIL_APP_PASSWORD=xxxx xxxx xxxx xxxx
"""

import smtplib
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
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
    Send a meeting notification email to all recipients.
    Returns (success: bool, message: str)
    """
    sender_email = os.getenv("GMAIL_SENDER")
    app_password = os.getenv("GMAIL_APP_PASSWORD")

    # Check credentials are set
    if not sender_email or not app_password:
        return False, (
            "❌ Email not configured.\n"
            "Please add to your .env file:\n"
            "  GMAIL_SENDER=your@gmail.com\n"
            "  GMAIL_APP_PASSWORD=your-app-password"
        )

    if not recipients:
        return False, "❌ No office members configured. Add emails to OFFICE_MEMBERS in meeting_manager.py"

    # Build email content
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
        # Connect to Gmail
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(sender_email, app_password)

        # Send to each recipient
        sent_to = []
        for recipient in recipients:
            msg = MIMEMultipart()
            msg["From"] = sender_email
            msg["To"] = recipient
            msg["Subject"] = subject
            msg.attach(MIMEText(body, "plain"))
            server.sendmail(sender_email, recipient, msg.as_string())
            sent_to.append(recipient)

        server.quit()
        return True, f"✅ Notifications sent to {len(sent_to)} members: {', '.join(sent_to)}"

    except smtplib.SMTPAuthenticationError:
        return False, (
            "❌ Gmail authentication failed.\n"
            "Make sure you are using an App Password, not your Gmail password.\n"
            "Get one at: https://myaccount.google.com/apppasswords"
        )
    except Exception as e:
        return False, f"❌ Failed to send email: {str(e)}"
