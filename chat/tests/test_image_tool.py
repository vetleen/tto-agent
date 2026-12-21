"""Tests for the chat_generate_image tool and thread-owned Asset.

The image-generation service is faked; no Gemini SDK or network is touched.
"""

from __future__ import annotations

import json
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings

from chat.assets import image_token, store_thread_image
from chat.image_tools import ChatGenerateImageTool
from chat.models import ChatThread, Asset
from llm.service.image_generation_service import (
    ImageCapacityError,
    ImageGenerationError,
    ImageGenerationResult,
)
from llm.types.context import RunContext

User = get_user_model()


class _FakeService:
    def __init__(self, result=None, exc=None):
        self.calls = []
        self._result = result
        self._exc = exc

    def generate(
        self,
        prompt,
        model_id,
        context=None,
        input_images=None,
        aspect_ratio=None,
        image_size=None,
        background=None,
        thinking_level=None,
    ):
        self.calls.append({
            "prompt": prompt,
            "input_images": list(input_images or []),
            "aspect_ratio": aspect_ratio,
            "image_size": image_size,
            "background": background,
            "thinking_level": thinking_level,
        })
        if self._exc:
            raise self._exc
        return self._result or ImageGenerationResult(
            img_bytes=b"PNGBYTES",
            media_type="image/png",
            model=model_id,
            width=1024,
            height=1024,
            cost_usd=Decimal("0.039"),
            is_edit=bool(input_images),
        )


_ENABLED_PREFS = SimpleNamespace(
    image_model="gemini/gemini-3.1-flash-lite-image",
    allowed_image_models=["gemini/gemini-3.1-flash-lite-image"],
)

_NB3_PREFS = SimpleNamespace(
    image_model="gemini/gemini-nano-banana-3",
    allowed_image_models=["gemini/gemini-nano-banana-3"],
)


def _patch_prefs(prefs=_ENABLED_PREFS):
    return patch("core.preferences.get_preferences", return_value=prefs)


def _patch_service(fake):
    return patch(
        "llm.service.image_generation_service.get_image_generation_service",
        return_value=fake,
    )


class ChatGenerateImageToolTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="gen@test.com", password="pass")
        self.thread = ChatThread.objects.create(created_by=self.user)
        self.ctx = RunContext.create(user_id=self.user.pk, conversation_id=str(self.thread.id))

    def _invoke(self, args):
        tool = ChatGenerateImageTool()
        tool.set_context(self.ctx)
        return json.loads(tool.invoke(args))

    def test_happy_path_creates_thread_asset(self):
        fake = _FakeService()
        with _patch_prefs(), _patch_service(fake):
            result = self._invoke({"prompt": "a friendly robot"})

        self.assertEqual(result["status"], "ok")
        self.assertIn("[[image:", result["token"])
        self.assertFalse(result["is_edit"])
        self.assertEqual(Asset.objects.filter(thread=self.thread).count(), 1)
        asset = Asset.objects.get(thread=self.thread)
        self.assertTrue(asset.blob)
        self.assertEqual(asset.created_by, self.user)
        # The timeline row shows the image as a thumbnail.
        self.assertEqual(ChatGenerateImageTool().result_image_ids(result), [str(asset.id)])
        # The image is surfaced to the model for this turn.
        self.assertEqual(len(self.ctx.pending_native_assets), 1)
        self.assertEqual(self.ctx.pending_native_assets[0]["media_type"], "image/png")

    def test_budget_exhausted_skips_preview_but_stays_ok(self):
        from llm.types.context import native_asset_pool_bytes

        self.ctx._b64_used_by_pathway["dataroom"] = native_asset_pool_bytes()
        fake = _FakeService()
        with _patch_prefs(), _patch_service(fake):
            result = self._invoke({"prompt": "a friendly robot"})

        self.assertEqual(result["status"], "ok")
        self.assertIn("[[image:", result["token"])
        self.assertIn("Inline preview not attached", result["message"])
        self.assertEqual(Asset.objects.filter(thread=self.thread).count(), 1)
        self.assertEqual(self.ctx.pending_native_assets, [])

    def test_disabled_returns_error(self):
        disabled = SimpleNamespace(image_model="", allowed_image_models=[])
        with _patch_prefs(disabled):
            result = self._invoke({"prompt": "x"})
        self.assertEqual(result["status"], "error")
        self.assertIn("not enabled", result["message"].lower())
        self.assertEqual(Asset.objects.filter(thread=self.thread).count(), 0)

    def test_provider_error_returns_error(self):
        fake = _FakeService(exc=ImageGenerationError("blocked by safety filters"))
        with _patch_prefs(), _patch_service(fake):
            result = self._invoke({"prompt": "x"})
        self.assertEqual(result["status"], "error")
        self.assertIn("blocked", result["message"].lower())
        self.assertEqual(Asset.objects.filter(thread=self.thread).count(), 0)
        self.assertEqual(ChatGenerateImageTool().result_image_ids(result), [])

    def test_provider_at_capacity_tells_the_agent_not_to_retry_at_once(self):
        fake = _FakeService(exc=ImageCapacityError("at capacity (429) on all 5 attempts"))
        with _patch_prefs(), _patch_service(fake):
            result = self._invoke({"prompt": "x"})
        self.assertEqual(result["status"], "error")
        self.assertTrue(result["retryable"])
        self.assertIn("at capacity", result["message"])
        self.assertIn("Do not call again immediately", result["message"])
        self.assertNotIn("429", result["message"])
        self.assertEqual(Asset.objects.filter(thread=self.thread).count(), 0)

    def test_new_aspect_ratio_passes_through(self):
        fake = _FakeService()
        with _patch_prefs(), _patch_service(fake):
            result = self._invoke({"prompt": "a panorama", "aspect_ratio": "21:9"})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(fake.calls[0]["aspect_ratio"], "21:9")

    def test_unsupported_aspect_ratio_returns_error(self):
        fake = _FakeService()
        with _patch_prefs(), _patch_service(fake):
            result = self._invoke({"prompt": "x", "aspect_ratio": "7:3"})
        self.assertEqual(result["status"], "error")
        self.assertIn("7:3", result["message"])
        self.assertIn("21:9", result["message"])
        self.assertEqual(fake.calls, [])

    def test_options_pass_through_normalized(self):
        fake = _FakeService()
        with _patch_prefs(_NB3_PREFS), _patch_service(fake):
            result = self._invoke({
                "prompt": "a logo", "size": "2k", "background": "Transparent", "effort": "HIGH",
            })
        self.assertEqual(result["status"], "ok")
        call = fake.calls[0]
        self.assertEqual(call["image_size"], "2K")
        self.assertEqual(call["background"], "transparent")
        self.assertEqual(call["thinking_level"], "high")

    def test_no_options_sends_none(self):
        fake = _FakeService()
        with _patch_prefs(_NB3_PREFS), _patch_service(fake):
            result = self._invoke({"prompt": "a logo", "background": "opaque"})
        self.assertEqual(result["status"], "ok")
        call = fake.calls[0]
        self.assertIsNone(call["image_size"])
        self.assertIsNone(call["background"])
        self.assertIsNone(call["thinking_level"])

    def test_bad_option_values_return_errors(self):
        cases = [
            ({"size": "8K"}, "1K, 2K, 4K"),
            ({"background": "green"}, "transparent"),
            ({"effort": "xhigh"}, "minimal, medium, high"),
        ]
        for extra, expected in cases:
            with self.subTest(**extra):
                fake = _FakeService()
                with _patch_prefs(_NB3_PREFS), _patch_service(fake):
                    result = self._invoke({"prompt": "x", **extra})
                self.assertEqual(result["status"], "error")
                self.assertIn(expected, result["message"])
                self.assertEqual(fake.calls, [])

    def test_size_capped_by_setting(self):
        fake = _FakeService()
        with override_settings(IMAGE_MAX_SIZE="2K"), _patch_prefs(_NB3_PREFS), _patch_service(fake):
            blocked = self._invoke({"prompt": "x", "size": "4K"})
            allowed = self._invoke({"prompt": "x", "size": "2K"})
        self.assertEqual(blocked["status"], "error")
        self.assertIn("1K, 2K", blocked["message"])
        self.assertNotIn("4K.", blocked["message"])
        self.assertEqual(allowed["status"], "ok")
        self.assertEqual(len(fake.calls), 1)

    def test_model_without_options(self):
        # The 3.1 models: a larger size or transparency is an error the agent
        # can act on; "1K" and an effort hint are simply not sent.
        for extra in ({"size": "2K"}, {"background": "transparent"}):
            with self.subTest(**extra):
                fake = _FakeService()
                with _patch_prefs(), _patch_service(fake):
                    result = self._invoke({"prompt": "x", **extra})
                self.assertEqual(result["status"], "error")
                self.assertIn("Omit", result["message"])
                self.assertEqual(fake.calls, [])
        fake = _FakeService()
        with _patch_prefs(), _patch_service(fake):
            result = self._invoke({"prompt": "x", "size": "1K", "effort": "high"})
        self.assertEqual(result["status"], "ok")
        self.assertIsNone(fake.calls[0]["image_size"])
        self.assertIsNone(fake.calls[0]["thinking_level"])

    def test_too_many_input_images_returns_error(self):
        fake = _FakeService()
        refs = [f"[[image:00000000-0000-0000-0000-{i:012d}|]]" for i in range(15)]
        with _patch_prefs(), _patch_service(fake):
            result = self._invoke({"prompt": "x", "input_images": refs})
        self.assertEqual(result["status"], "error")
        self.assertIn("at most 14", result["message"])
        self.assertEqual(fake.calls, [])

    def test_input_images_access_control(self):
        # One asset the user owns, one owned by someone else.
        mine = store_thread_image(
            self.thread, img_bytes=b"mine", content_type="image/png", created_by=self.user
        )
        other_user = User.objects.create_user(email="other@test.com", password="pass")
        other_thread = ChatThread.objects.create(created_by=other_user)
        theirs = store_thread_image(
            other_thread, img_bytes=b"theirs", content_type="image/png", created_by=other_user
        )

        fake = _FakeService()
        with _patch_prefs(), _patch_service(fake):
            result = self._invoke(
                {
                    "prompt": "restyle these",
                    "input_images": [image_token(mine.id, ""), image_token(theirs.id, "")],
                }
            )

        self.assertEqual(result["status"], "ok")
        # Only the accessible image is forwarded to the model.
        self.assertEqual(len(fake.calls[0]["input_images"]), 1)
        self.assertTrue(result["is_edit"])


class AssetConstraintTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="c@test.com", password="pass")
        self.thread = ChatThread.objects.create(created_by=self.user)

    def test_thread_owner_allowed(self):
        asset = Asset.objects.create(thread=self.thread, content_type="image/png")
        self.assertIsNotNone(asset.pk)

    def test_zero_owner_rejected(self):
        from django.db import IntegrityError, transaction

        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                Asset.objects.create(content_type="image/png")
