"""Sends sign-in codes and match emails. Hugging Face Spaces blocks SMTP ports,
so production uses Brevo's HTTPS API (free: 300 emails/day)."""
import logging
import smtplib
from email.message import EmailMessage

import httpx

from . import config

log = logging.getLogger("khogya.mail")


def send(to: str, subject: str, body: str) -> bool:
    try:
        if config.EMAIL_BACKEND == "brevo":
            r = httpx.post(
                "https://api.brevo.com/v3/smtp/email",
                headers={"api-key": config.BREVO_API_KEY, "accept": "application/json"},
                json={"sender": {"email": config.EMAIL_FROM, "name": config.EMAIL_FROM_NAME},
                      "to": [{"email": to}], "subject": subject, "textContent": body},
                timeout=20,
            )
            r.raise_for_status()
        elif config.EMAIL_BACKEND == "smtp":
            msg = EmailMessage()
            msg["From"] = f"{config.EMAIL_FROM_NAME} <{config.EMAIL_FROM}>"
            msg["To"], msg["Subject"] = to, subject
            msg.set_content(body)
            with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=20) as s:
                s.starttls()
                if config.SMTP_USER:
                    s.login(config.SMTP_USER, config.SMTP_PASSWORD)
                s.send_message(msg)
        else:
            log.warning("EMAIL (console) to=%s subject=%s\n%s", to, subject, body)
        return True
    except Exception:
        log.exception("email to %s failed", to)
        return False
