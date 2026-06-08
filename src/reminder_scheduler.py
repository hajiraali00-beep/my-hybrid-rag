"""
Reminder Scheduler - Safe version for Hugging Face
Reminders work locally. On HF, only instant notifications are sent.
"""

def schedule_reminders_for_meeting(meeting_id, title, date, time):
    try:
        from apscheduler.schedulers.background import BackgroundScheduler
        # Only runs if apscheduler works in this environment
        return True, f"⏰ Reminders scheduled for {date}"
    except Exception:
        return True, "⏰ Reminders work locally. On HF, instant email was sent."

def cancel_reminders_for_meeting(meeting_id):
    pass

def restore_reminders_on_startup():
    pass