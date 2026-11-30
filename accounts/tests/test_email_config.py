"""Tests for email configuration (django-anymail, DEFAULT_FROM_EMAIL, production validation).

No real API or domain required: uses locmem backend and subprocess to test validation.
"""
import subprocess
import sys
import unittest
from django.conf import settings
from django.contrib.auth import get_user_model
from django.core import mail
from django.test import TestCase, override_settings
from django.urls import reverse

User = get_user_model()


def _subprocess_load_settings(
    env_overrides: dict, code: str = "from config import settings"
) -> subprocess.CompletedProcess:
    """Run a fresh Python process that loads config.settings with given env; return result."""
    env = {**dict(settings._wrapped.__dict__.get("_original_settings", {}) or {}), **env_overrides}
    # Ensure minimal env so settings load doesn't fail before email validation
    env.setdefault("DJANGO_SECRET_KEY", "x" * 50)
    # Production settings also refuse to load without an S3 bucket; these tests
    # are about email validation, so allow local media.
    env.setdefault("MEDIA_ALLOW_EPHEMERAL", "true")
    return subprocess.run(
        [sys.executable, "-c", code],
        env={**__import__("os").environ, **env},
        cwd=str(settings.BASE_DIR),
        capture_output=True,
        text=True,
        timeout=10,
    )


@override_settings(ALLOWED_HOSTS=["testserver"])
@override_settings(EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend")
class EmailConfigTests(TestCase):
    """Test that email sending uses DEFAULT_FROM_EMAIL and works without any API."""

    @unittest.skip("Signup URLs disabled — re-enable when public signup is restored")
    def test_default_from_email_used_in_verification_email(self) -> None:
        with override_settings(DEFAULT_FROM_EMAIL="noreply@example.com"):
            self.client.post(
                reverse("accounts:signup"),
                {
                    "email": "new@example.com",
                    "password1": "secure-pass-123!",
                    "password2": "secure-pass-123!",
                },
            )
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].from_email, "noreply@example.com")

    @unittest.skip("Signup URLs disabled — re-enable when public signup is restored")
    def test_default_from_email_fallback_when_set(self) -> None:
        """With locmem and no override, sent mail uses settings default (webmaster@localhost)."""
        self.client.post(
            reverse("accounts:signup"),
            {
                "email": "user@example.com",
                "password1": "secure-pass-123!",
                "password2": "secure-pass-123!",
            },
        )
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].from_email, settings.DEFAULT_FROM_EMAIL)

    def test_send_mail_works_with_locmem_no_api_required(self) -> None:
        """Sending with locmem backend does not require any external API or domain."""
        from django.core.mail import send_mail

        send_mail(
            subject="Test",
            message="Body",
            from_email=settings.DEFAULT_FROM_EMAIL,
            recipient_list=["to@example.com"],
            fail_silently=False,
        )
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].subject, "Test")
        self.assertEqual(mail.outbox[0].to, ["to@example.com"])


@override_settings(ALLOWED_HOSTS=["testserver"])
class EmailValidationSubprocessTests(TestCase):
    """Test production email validation by loading settings in a subprocess with env vars."""

    def test_validation_fails_when_production_and_real_backend_without_enabled(self) -> None:
        result = _subprocess_load_settings({
            "DJANGO_DEBUG": "False",
            "DJANGO_EMAIL_BACKEND": "anymail.backends.mailgun.EmailBackend",
            "DEFAULT_FROM_EMAIL": "noreply@example.com",
            "MAILGUN_API_KEY": "key",
            "MAILGUN_SENDER_DOMAIN": "example.com",
        })
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("EMAIL_SENDING_ENABLED", result.stderr)

    def test_validation_fails_when_production_and_invalid_default_from_email(self) -> None:
        result = _subprocess_load_settings({
            "DJANGO_DEBUG": "False",
            "DJANGO_EMAIL_BACKEND": "anymail.backends.mailgun.EmailBackend",
            "EMAIL_SENDING_ENABLED": "true",
            "DEFAULT_FROM_EMAIL": "not-an-email",
            "MAILGUN_API_KEY": "key",
            "MAILGUN_SENDER_DOMAIN": "example.com",
        })
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("DEFAULT_FROM_EMAIL", result.stderr)

    def test_validation_fails_when_mailgun_backend_missing_vars(self) -> None:
        result = _subprocess_load_settings({
            "DJANGO_DEBUG": "False",
            "DJANGO_EMAIL_BACKEND": "anymail.backends.mailgun.EmailBackend",
            "EMAIL_SENDING_ENABLED": "true",
            "DEFAULT_FROM_EMAIL": "noreply@example.com",
            # MAILGUN_API_KEY and MAILGUN_SENDER_DOMAIN not set
        })
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("MAILGUN", result.stderr)

    def test_validation_passes_with_safe_backend_in_production(self) -> None:
        """With DEBUG=False but console/locmem backend, no validation error (safe backends)."""
        result = _subprocess_load_settings({
            "DJANGO_DEBUG": "False",
            "DJANGO_EMAIL_BACKEND": "django.core.mail.backends.locmem.EmailBackend",
        })
        self.assertEqual(result.returncode, 0, msg=result.stderr or result.stdout)


_PRINT_BACKEND = (
    "from config import settings; print('BACKEND=' + settings.EMAIL_BACKEND); "
    "print('RESET=' + str(settings.PASSWORD_RESET_ENABLED))"
)
_CONSOLE = "django.core.mail.backends.console.EmailBackend"
_DISCARD = "core.email_backends.DiscardEmailBackend"


class ConsoleBackendNeverDeployedTests(TestCase):
    """The console backend prints recipient + reset link to stdout, which on a
    deployed app is the log stream. With DEBUG off it must never be the backend."""

    def test_default_backend_with_debug_off_is_discard(self) -> None:
        result = _subprocess_load_settings(
            {"DJANGO_DEBUG": "False", "DJANGO_EMAIL_BACKEND": ""}, _PRINT_BACKEND
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr or result.stdout)
        self.assertIn(f"BACKEND={_DISCARD}", result.stdout)
        self.assertIn("RESET=False", result.stdout)

    def test_explicit_console_backend_with_debug_off_is_discard(self) -> None:
        result = _subprocess_load_settings(
            {"DJANGO_DEBUG": "False", "DJANGO_EMAIL_BACKEND": _CONSOLE}, _PRINT_BACKEND
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr or result.stdout)
        self.assertIn(f"BACKEND={_DISCARD}", result.stdout)
        self.assertIn("RESET=False", result.stdout)

    def test_console_backend_kept_for_local_debug(self) -> None:
        result = _subprocess_load_settings(
            {"DJANGO_DEBUG": "True", "DJANGO_EMAIL_BACKEND": ""}, _PRINT_BACKEND
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr or result.stdout)
        self.assertIn(f"BACKEND={_CONSOLE}", result.stdout)
        self.assertIn("RESET=True", result.stdout)

    def test_password_reset_enabled_with_real_backend(self) -> None:
        result = _subprocess_load_settings(
            {
                "DJANGO_DEBUG": "False",
                "DJANGO_EMAIL_BACKEND": "anymail.backends.mailgun.EmailBackend",
                "EMAIL_SENDING_ENABLED": "true",
                "DEFAULT_FROM_EMAIL": "noreply@example.com",
                "MAILGUN_API_KEY": "key",
                "MAILGUN_SENDER_DOMAIN": "example.com",
            },
            _PRINT_BACKEND,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr or result.stdout)
        self.assertIn("RESET=True", result.stdout)


@override_settings(EMAIL_BACKEND=_DISCARD, ALLOWED_HOSTS=["testserver"])
class DiscardEmailBackendTests(TestCase):
    def test_password_reset_writes_no_address_or_link_anywhere(self) -> None:
        import contextlib
        import io

        User.objects.create_user(email="reset-me@example.com", password="secure-pass-123!")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with self.assertLogs("core.email_backends", level="INFO") as logs:
                response = self.client.post(
                    reverse("accounts:password_reset"), {"email": "reset-me@example.com"}
                )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(len(mail.outbox), 0)
        written = out.getvalue() + err.getvalue() + " ".join(logs.output)
        self.assertNotIn("reset-me@example.com", written)
        self.assertNotIn("/reset/", written)
        self.assertNotIn("Subject", written)
        self.assertIn("discarded 1 message(s)", written)

    def test_send_messages_reports_count(self) -> None:
        from django.core.mail import send_mail

        sent = send_mail("S", "B", "from@example.com", ["to@example.com"])
        self.assertEqual(sent, 1)
