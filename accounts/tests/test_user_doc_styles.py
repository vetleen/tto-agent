"""Personal document styles: a member's per-field overrides of the org's export
styles, their own header logo and their own fonts (Settings → Document styles)."""
import io
import json
import shutil
import tempfile
from pathlib import Path

from django.core.files.base import ContentFile
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import IntegrityError, transaction
from django.test import TestCase, override_settings
from django.urls import reverse

from accounts.models import FontAsset, Membership, Organization, User, UserSettings
from core import fonts as core_fonts
from core.styles import (
    STYLE_DEFAULTS,
    compute_user_overrides,
    get_effective_styles,
    get_org_styles,
    resolve_export_logo,
)

FONTS_DIR = Path(core_fonts.__file__).resolve().parent / "assets" / "fonts"
MEDIA = tempfile.mkdtemp()


def _renamed_font(family):
    from fontTools.ttLib import TTFont

    font = TTFont(io.BytesIO((FONTS_DIR / "Carlito" / "Carlito-Regular.ttf").read_bytes()))
    for rec in font["name"].names:
        if rec.nameID in (1, 16):
            rec.string = family
    buf = io.BytesIO()
    font.save(buf)
    return buf.getvalue()


def _png(w=200, h=100, color=(10, 120, 200, 255)):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGBA", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def _full_payload(**over):
    data = dict(STYLE_DEFAULTS)
    data.update(over)
    return data


@override_settings(MEDIA_ROOT=MEDIA)
class _Base(TestCase):
    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(MEDIA, ignore_errors=True)

    def setUp(self):
        self.org = Organization.objects.create(name="StyleOrg", slug="styleorg")
        self.org.preferences = {"styles": {"body_font": "Georgia", "heading_color": "#112233"}}
        self.org.save(update_fields=["preferences"])
        self.user = User.objects.create_user(email="member@example.com", password="pw-123456")
        Membership.objects.create(user=self.user, org=self.org, role=Membership.Role.MEMBER)
        self.client.force_login(self.user)

    def _prefs(self):
        return UserSettings.objects.get(user=self.user).preferences

    def _set_user_styles(self, overrides):
        settings_row = UserSettings.objects.get(user=self.user)
        settings_row.preferences = {**settings_row.preferences, "styles": overrides}
        settings_row.save(update_fields=["preferences"])
        self.user = User.objects.get(pk=self.user.pk)  # drop the memoized prefs


class EffectiveStylesTests(_Base):
    def test_no_overrides_is_the_org(self):
        self.assertEqual(get_effective_styles(self.org, self.user), get_org_styles(self.org))

    def test_user_override_wins_per_field(self):
        self._set_user_styles({"body_size": 14, "heading_color": "#FF0000"})
        styles = get_effective_styles(self.org, self.user)
        self.assertEqual(styles["body_size"], 14)
        self.assertEqual(styles["heading_color"], "#FF0000")
        self.assertEqual(styles["body_font"], "Georgia")  # still the org's

    def test_untouched_field_follows_a_later_org_change(self):
        self._set_user_styles({"body_size": 14})
        self.org.preferences["styles"]["body_font"] = "Cambria"
        self.org.save(update_fields=["preferences"])
        styles = get_effective_styles(self.org, self.user)
        self.assertEqual(styles["body_font"], "Cambria")
        self.assertEqual(styles["body_size"], 14)

    def test_unknown_and_null_keys_ignored(self):
        self._set_user_styles({"bogus": 1, "body_size": None})
        self.assertEqual(get_effective_styles(self.org, self.user)["body_size"], STYLE_DEFAULTS["body_size"])
        self.assertNotIn("bogus", get_effective_styles(self.org, self.user))

    def test_user_without_org_layers_over_defaults(self):
        self._set_user_styles({"body_font": "Arial"})
        styles = get_effective_styles(None, self.user)
        self.assertEqual(styles["body_font"], "Arial")
        self.assertEqual(styles["body_size"], STYLE_DEFAULTS["body_size"])

    def test_compute_overrides_keeps_only_differences(self):
        org_styles = get_org_styles(self.org)
        clean = dict(org_styles, body_size=15)
        self.assertEqual(compute_user_overrides(clean, org_styles), {"body_size": 15})


class StylesEndpointTests(_Base):
    url = reverse("accounts:preferences_styles_update")

    def _post(self, payload):
        return self.client.post(self.url, json.dumps(payload), content_type="application/json")

    def test_member_saves_only_differences(self):
        org_styles = get_org_styles(self.org)
        resp = self._post(dict(org_styles, body_size=14, footer_text="Mine"))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(self._prefs()["styles"], {"body_size": 14, "footer_text": "Mine"})
        data = resp.json()
        self.assertEqual(data["styles"]["body_size"], 14)
        self.assertEqual(data["styles"]["body_font"], "Georgia")
        self.assertEqual(data["org_styles"]["body_size"], STYLE_DEFAULTS["body_size"])
        self.assertEqual(data["overrides"], {"body_size": 14, "footer_text": "Mine"})

    def test_setting_back_to_org_value_drops_the_override(self):
        self._set_user_styles({"body_size": 14})
        resp = self._post(get_org_styles(self.org))
        self.assertEqual(resp.status_code, 200)
        self.assertNotIn("styles", self._prefs())

    def test_invalid_payload_rejected_and_nothing_stored(self):
        resp = self._post(_full_payload(heading_color="nope"))
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("styles", self._prefs())

    def test_org_styles_untouched(self):
        self._post(_full_payload(body_size=20))
        self.org.refresh_from_db()
        self.assertEqual(self.org.preferences["styles"], {"body_font": "Georgia", "heading_color": "#112233"})

    def test_login_required(self):
        self.client.logout()
        resp = self._post(_full_payload())
        self.assertEqual(resp.status_code, 302)


class ResetTests(_Base):
    def test_reset_drops_overrides_and_logo_but_keeps_fonts(self):
        self._set_user_styles({"body_size": 14})
        settings_row = UserSettings.objects.get(user=self.user)
        settings_row.export_logo.save("u.png", ContentFile(_png()), save=True)
        core_fonts.ingest_uploaded_font(user=self.user, filename="a.ttf", data=_renamed_font("Mine Sans"))

        resp = self.client.post(reverse("accounts:preferences_styles_reset"))
        self.assertEqual(resp.status_code, 200)
        self.assertNotIn("styles", self._prefs())
        self.assertFalse(UserSettings.objects.get(user=self.user).export_logo)
        self.assertEqual(FontAsset.objects.filter(user=self.user).count(), 1)
        self.assertEqual(resp.json()["styles"], get_org_styles(self.org))


class UserFontTests(_Base):
    def test_upload_and_delete_personal_font(self):
        resp = self.client.post(
            reverse("accounts:preferences_fonts_upload"),
            {"file": SimpleUploadedFile("m.ttf", _renamed_font("Mine Sans"), content_type="font/ttf")},
        )
        self.assertEqual(resp.status_code, 200, resp.content)
        self.assertEqual([f["family"] for f in resp.json()["fonts"]], ["Mine Sans"])
        asset = FontAsset.objects.get(user=self.user)
        self.assertIsNone(asset.organization_id)

        resp = self.client.post(
            reverse("accounts:preferences_fonts_delete"),
            json.dumps({"family_norm": "mine sans"}), content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertFalse(FontAsset.objects.filter(user=self.user).exists())

    def test_personal_fonts_invisible_to_org_and_other_users(self):
        core_fonts.ingest_uploaded_font(user=self.user, filename="a.ttf", data=_renamed_font("Mine Sans"))
        other = User.objects.create_user(email="other@example.com", password="pw-123456")
        self.assertEqual(core_fonts.org_font_families(self.org), [])
        self.assertEqual(core_fonts.user_font_families(other), [])
        res = core_fonts.resolve_font("Mine Sans", org=self.org, user=other)
        self.assertNotEqual(res.fidelity, "exact")
        res = core_fonts.resolve_font("Mine Sans", org=self.org)
        self.assertNotEqual(res.fidelity, "exact")

    def test_user_delete_cannot_touch_org_fonts(self):
        core_fonts.ingest_uploaded_font(self.org, filename="o.ttf", data=_renamed_font("Org Sans"))
        self.client.post(
            reverse("accounts:preferences_fonts_delete"),
            json.dumps({"family_norm": "org sans"}), content_type="application/json",
        )
        self.assertTrue(FontAsset.objects.filter(organization=self.org).exists())

    def test_user_font_resolves_before_org_font_of_same_name(self):
        core_fonts.ingest_uploaded_font(self.org, filename="o.ttf", data=_renamed_font("Brand Sans"))
        core_fonts.ingest_uploaded_font(user=self.user, filename="u.ttf", data=_renamed_font("Brand Sans"))
        res = core_fonts.resolve_font("Brand Sans", org=self.org, user=self.user)
        self.assertEqual(res.fidelity, "exact")
        self.assertTrue(res.css_family.startswith(f"wf-user-{self.user.pk}-"))
        res = core_fonts.resolve_font("Brand Sans", org=self.org)
        self.assertTrue(res.css_family.startswith(f"wf-org-{self.org.id}-"))

    def test_same_bytes_for_org_and_user_are_separate_rows(self):
        data = _renamed_font("Brand Sans")
        core_fonts.ingest_uploaded_font(self.org, filename="o.ttf", data=data)
        core_fonts.ingest_uploaded_font(user=self.user, filename="u.ttf", data=data)
        self.assertEqual(FontAsset.objects.filter(organization=self.org).count(), 1)
        self.assertEqual(FontAsset.objects.filter(user=self.user).count(), 1)

    def test_single_owner_constraint(self):
        with self.assertRaises(IntegrityError), transaction.atomic():
            FontAsset.objects.create(
                organization=self.org, user=self.user, family="X", family_norm="x",
                blob="fonts/x.ttf",
            )

    def test_deleting_the_user_removes_personal_fonts(self):
        core_fonts.ingest_uploaded_font(user=self.user, filename="a.ttf", data=_renamed_font("Mine Sans"))
        name = FontAsset.objects.get(user=self.user).blob.name
        storage = FontAsset.objects.get(user=self.user).blob.storage
        self.user.delete()
        self.assertFalse(FontAsset.objects.filter(family="Mine Sans").exists())
        self.assertFalse(storage.exists(name))


class UserLogoTests(_Base):
    def _upload(self):
        return self.client.post(
            reverse("accounts:preferences_logo_upload"),
            {"logo": SimpleUploadedFile("l.png", _png(), content_type="image/png")},
        )

    def test_upload_and_delete(self):
        resp = self._upload()
        self.assertEqual(resp.status_code, 200, resp.content)
        settings_row = UserSettings.objects.get(user=self.user)
        self.assertTrue(settings_row.export_logo)
        self.org.refresh_from_db()
        self.assertFalse(self.org.logo)  # the org's logo is untouched

        resp = self.client.post(reverse("accounts:preferences_logo_delete"))
        self.assertEqual(resp.status_code, 200)
        self.assertFalse(UserSettings.objects.get(user=self.user).export_logo)

    def test_reupload_replaces_old_blob(self):
        self._upload()
        first = UserSettings.objects.get(user=self.user).export_logo
        first_name, storage = first.name, first.storage
        with self.captureOnCommitCallbacks(execute=True):
            self._upload()
        second_name = UserSettings.objects.get(user=self.user).export_logo.name
        self.assertNotEqual(first_name, second_name)
        self.assertFalse(storage.exists(first_name))
        self.assertTrue(storage.exists(second_name))

    def test_non_image_rejected(self):
        resp = self.client.post(
            reverse("accounts:preferences_logo_upload"),
            {"logo": SimpleUploadedFile("l.png", b"not an image", content_type="image/png")},
        )
        self.assertEqual(resp.status_code, 400)

    def test_user_logo_wins_then_falls_back_to_org(self):
        self.org.logo.save("o.png", ContentFile(_png(100, 100, (255, 0, 0, 255))), save=True)
        styles = dict(get_org_styles(self.org), header_logo_position="right")
        org_logo = resolve_export_logo(styles, self.org, self.user)
        self.assertAlmostEqual(org_logo.aspect, 1.0)
        self.assertEqual(org_logo.position, "right")

        settings_row = UserSettings.objects.get(user=self.user)
        settings_row.export_logo.save("u.png", ContentFile(_png(300, 100)), save=True)
        mine = resolve_export_logo(styles, self.org, self.user)
        self.assertAlmostEqual(mine.aspect, 3.0)

    def test_position_none_means_no_logo(self):
        settings_row = UserSettings.objects.get(user=self.user)
        settings_row.export_logo.save("u.png", ContentFile(_png()), save=True)
        self.assertIsNone(resolve_export_logo(get_org_styles(self.org), self.org, self.user))

    def test_deleting_the_user_removes_logo_blob(self):
        settings_row = UserSettings.objects.get(user=self.user)
        settings_row.export_logo.save("u.png", ContentFile(_png()), save=True)
        name, storage = settings_row.export_logo.name, settings_row.export_logo.storage
        self.user.delete()
        self.assertFalse(storage.exists(name))


class SettingsPagesRenderTests(_Base):
    def test_personal_settings_page_shows_section(self):
        self._set_user_styles({"body_size": 14})
        resp = self.client.get(reverse("accounts:settings"))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, 'id="document-styles"')
        self.assertContains(resp, "Reset to your organization&#x27;s styles")
        self.assertContains(resp, 'id="doc-styles-config"')
        cfg = resp.context["ds"]["config"]
        self.assertEqual(cfg["scope"], "user")
        self.assertEqual(cfg["styles"]["body_size"], 14)
        self.assertEqual(cfg["org_styles"]["body_size"], STYLE_DEFAULTS["body_size"])

    def test_font_pickers_list_org_fonts_first_then_personal(self):
        core_fonts.ingest_uploaded_font(self.org, filename="o.ttf", data=_renamed_font("Org Sans"))
        core_fonts.ingest_uploaded_font(user=self.user, filename="u.ttf", data=_renamed_font("Mine Sans"))
        html = self.client.get(reverse("accounts:settings")).content.decode()
        org_at = html.index('label="Organization fonts"')
        mine_at = html.index('label="Your fonts"')
        curated_at = html.index('label="Sans-serif"')
        self.assertLess(org_at, mine_at)
        self.assertLess(mine_at, curated_at)

    def test_org_settings_page_still_renders_editor(self):
        admin = User.objects.create_user(email="admin@example.com", password="pw-123456")
        Membership.objects.create(user=admin, org=self.org, role=Membership.Role.ADMIN)
        self.client.force_login(admin)
        resp = self.client.get(reverse("accounts:org_settings"))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, 'id="styles"')
        self.assertEqual(resp.context["ds"]["config"]["scope"], "org")
        self.assertEqual(resp.context["ds"]["config"]["urls"]["save"], reverse("accounts:org_styles_update"))
