"""Email backends.

``DiscardEmailBackend`` is what a deployed app (DEBUG off) uses while no real
email provider is configured. Django's console backend writes every message to
stdout — recipient address, subject and body, which for a password reset or an
email verification includes the one-time link. On Heroku stdout is the log
stream, so the console backend would hand addresses and working reset links to
the log drain. This backend drops the message and logs only how many were
dropped.
"""
from __future__ import annotations

import logging

from django.core.mail.backends.base import BaseEmailBackend

logger = logging.getLogger(__name__)


class DiscardEmailBackend(BaseEmailBackend):
    """Drop every message; log the count, never an address, subject or body."""

    def send_messages(self, email_messages):
        count = len(list(email_messages or []))
        if count:
            logger.info(
                "Email sending is not configured: discarded %d message(s)", count
            )
        return count
