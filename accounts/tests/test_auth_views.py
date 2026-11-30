import time
from urllib.parse import urlparse

from django.contrib.auth import get_user_model
from django.core import mail
from django.test import TestCase, override_settings
from django.urls import reverse


@override_settings(ALLOWED_HOSTS=["testserver"])
class AuthViewsTests(TestCase):
    def setUp(self) -> None:
        self.password = "test-pass-123"
        self.user = get_user_model().objects.create_user(
            email="tester@example.com",
            password=self.password,
        )
        self.user.email_verified = True
        self.user.save(update_fields=["email_verified"])

    def test_login_and_logout_flow(self) -> None:
        response = self.client.get(reverse("accounts:login"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'name="username"')
        self.assertContains(response, 'name="password"')

        response = self.client.post(
            reverse("accounts:login"),
            {"username": self.user.email, "password": self.password},
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.wsgi_request.user.is_authenticated)

        response = self.client.post(reverse("accounts:logout"), follow=True)
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.wsgi_request.user.is_authenticated)

    def test_login_page_renders_split_layout(self) -> None:
        response = self.client.get(reverse("accounts:login"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Log in to your workspace")
        self.assertContains(response, 'name="remember_me"')
        self.assertContains(response, "Keep me signed in")

    def test_remember_me_checked_keeps_session_persistent(self) -> None:
        self.client.post(
            reverse("accounts:login"),
            {"username": self.user.email, "password": self.password, "remember_me": "on"},
            follow=True,
        )
        self.assertTrue(self.client.session.session_key)
        self.assertFalse(self.client.session.get_expire_at_browser_close())

    def test_remember_me_unchecked_expires_at_browser_close(self) -> None:
        self.client.post(
            reverse("accounts:login"),
            {"username": self.user.email, "password": self.password},
            follow=True,
        )
        self.assertTrue(self.client.session.session_key)
        self.assertTrue(self.client.session.get_expire_at_browser_close())

    def test_signup_like_flow_creates_user(self) -> None:
        user = get_user_model().objects.create_user(
            email="newuser@example.com",
            password="signup-pass-123",
        )
        user.email_verified = True
        user.save(update_fields=["email_verified"])
        self.assertIsNotNone(user.pk)
        logged_in = self.client.login(email=user.email, password="signup-pass-123")
        self.assertTrue(logged_in)

    def test_password_change_flow(self) -> None:
        self.client.login(email=self.user.email, password=self.password)

        response = self.client.get(reverse("accounts:password_change"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'name="old_password"')
        self.assertContains(response, 'name="new_password1"')
        self.assertContains(response, 'name="new_password2"')

        response = self.client.post(
            reverse("accounts:password_change"),
            {
                "old_password": self.password,
                "new_password1": "new-pass-456",
                "new_password2": "new-pass-456",
            },
            follow=True,
        )
        self.assertEqual(response.status_code, 200)

        self.client.logout()
        logged_in = self.client.login(email=self.user.email, password="new-pass-456")
        self.assertTrue(logged_in)

    @override_settings(EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend")
    def test_password_reset_flow(self) -> None:
        response = self.client.get(reverse("accounts:password_reset"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'name="email"')

        response = self.client.post(
            reverse("accounts:password_reset"),
            {"email": self.user.email},
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(mail.outbox), 1)

        #time.sleep(5)

        reset_url = next(line.strip() for line in mail.outbox[0].body.splitlines() if "://" in line)
        reset_path = urlparse(reset_url).path

        response = self.client.get(reset_path, follow=True)
        self.assertEqual(response.status_code, 200)
        confirm_path = response.request["PATH_INFO"]
        self.assertContains(response, 'name="new_password1"')
        self.assertContains(response, 'name="new_password2"')

        response = self.client.post(
            confirm_path,
            {"new_password1": "reset-pass-789", "new_password2": "reset-pass-789"},
            follow=True,
        )
        self.assertEqual(response.status_code, 200)

        self.client.logout()
        logged_in = self.client.login(email=self.user.email, password="reset-pass-789")
        self.assertTrue(logged_in)

    def test_password_reset_invalid_link_shows_message(self) -> None:
        response = self.client.get(
            reverse("accounts:password_reset_confirm", kwargs={"uidb64": "invalid", "token": "invalid-token"}),
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "This reset link didn't work")


@override_settings(
    ALLOWED_HOSTS=["testserver"],
    EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend",
)
class PasswordResetDisabledTests(TestCase):
    """While no email leaves the app the reset-by-email URLs answer 404."""

    def setUp(self) -> None:
        self.password = "test-pass-123"
        self.user = get_user_model().objects.create_user(
            email="tester@example.com", password=self.password
        )
        self.user.email_verified = True
        self.user.save(update_fields=["email_verified"])

    def _valid_confirm_path(self) -> str:
        from django.contrib.auth.tokens import default_token_generator
        from django.utils.encoding import force_bytes
        from django.utils.http import urlsafe_base64_encode

        return reverse(
            "accounts:password_reset_confirm",
            kwargs={
                "uidb64": urlsafe_base64_encode(force_bytes(self.user.pk)),
                "token": default_token_generator.make_token(self.user),
            },
        )

    def _reset_paths(self) -> list[str]:
        return [
            reverse("accounts:password_reset"),
            reverse("accounts:password_reset_done"),
            self._valid_confirm_path(),
            reverse("accounts:password_reset_complete"),
        ]

    def test_paths_are_the_documented_ones(self) -> None:
        self.assertEqual(reverse("accounts:password_reset"), "/accounts/password_reset/")
        self.assertEqual(reverse("accounts:password_reset_done"), "/accounts/password_reset/done/")
        self.assertEqual(reverse("accounts:password_reset_complete"), "/accounts/reset/done/")
        self.assertTrue(self._valid_confirm_path().startswith("/accounts/reset/"))

    @override_settings(PASSWORD_RESET_ENABLED=False)
    def test_all_four_urls_404_on_get_and_post(self) -> None:
        for path in self._reset_paths():
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)
                self.assertEqual(
                    self.client.post(path, {"email": self.user.email}).status_code, 404
                )
        self.assertEqual(len(mail.outbox), 0)

    @override_settings(PASSWORD_RESET_ENABLED=False)
    def test_valid_token_cannot_set_a_password(self) -> None:
        response = self.client.post(
            self._valid_confirm_path(),
            {"new_password1": "reset-pass-789", "new_password2": "reset-pass-789"},
            follow=True,
        )
        self.assertEqual(response.status_code, 404)
        self.assertTrue(self.client.login(email=self.user.email, password=self.password))
        self.client.logout()
        self.assertFalse(self.client.login(email=self.user.email, password="reset-pass-789"))

    def test_all_four_urls_served_when_enabled(self) -> None:
        for path in self._reset_paths():
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path, follow=True).status_code, 200)

    @override_settings(PASSWORD_RESET_ENABLED=False)
    def test_login_logout_and_password_change_unaffected(self) -> None:
        self.assertEqual(self.client.get(reverse("accounts:login")).status_code, 200)
        self.assertTrue(self.client.login(email=self.user.email, password=self.password))
        self.assertEqual(self.client.get(reverse("accounts:password_change")).status_code, 200)
        response = self.client.post(
            reverse("accounts:password_change"),
            {
                "old_password": self.password,
                "new_password1": "new-pass-456",
                "new_password2": "new-pass-456",
            },
        )
        self.assertRedirects(response, reverse("accounts:password_change_done"))
        self.assertEqual(
            reverse("accounts:password_change_done"), "/accounts/password_change/done/"
        )
        response = self.client.post(reverse("accounts:logout"))
        self.assertEqual(response.status_code, 302)
        self.assertNotIn("_auth_user_id", self.client.session)
