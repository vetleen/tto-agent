"""Tests for the image-generation registry, cost calc, and service.

The Gemini SDK is never called for real here — ``_call_gemini`` is patched (or
the pure response-parsing helpers are exercised with fake response objects), so
these run without ``google-genai`` installed or any network access.
"""

from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from django.test import SimpleTestCase, TestCase, override_settings

from llm.image_generation_registry import (
    IMAGE_MODEL_REPLACEMENTS,
    ImageGenModelInfo,
    canonical_image_model_id,
    get_image_generation_model_info,
    get_image_generation_models,
    get_system_image_allowed_models,
    get_system_image_default_model,
    normalize_image_model_ids,
)
from llm.service.image_generation_service import (
    ImageGenerationError,
    ImageGenerationService,
    InputImage,
    _extract_image,
    _extract_usage,
    _no_image_reason,
)
from llm.service.pricing import calculate_image_generation_cost
from llm.types.context import RunContext


class RegistryTests(TestCase):
    def test_known_model(self):
        info = get_image_generation_model_info("gemini/gemini-3.1-flash-lite-image")
        self.assertIsNotNone(info)
        self.assertEqual(info.provider, "google_genai")
        self.assertEqual(info.api_model, "gemini-3.1-flash-lite-image")
        self.assertTrue(info.supports_editing)

    def test_unknown_model(self):
        self.assertIsNone(get_image_generation_model_info("nope/nope"))

    def test_registry_listing(self):
        models = get_image_generation_models()
        self.assertIn("gemini/gemini-3.1-flash-lite-image", models)
        self.assertIn("gemini/gemini-3.1-flash-image", models)
        self.assertNotIn("gemini/gemini-2.5-flash-image", models)

    def test_gemini_31_capabilities(self):
        for model_id in ("gemini/gemini-3.1-flash-lite-image", "gemini/gemini-3.1-flash-image"):
            with self.subTest(model_id=model_id):
                info = get_image_generation_model_info(model_id)
                self.assertTrue(info.supports_editing)
                self.assertEqual(info.max_input_images, 14)
                self.assertIn("21:9", info.supported_aspect_ratios)
                self.assertIn("1:8", info.supported_aspect_ratios)
                self.assertEqual(len(info.supported_aspect_ratios), 14)

    def test_retired_model_resolves_to_replacement(self):
        info = get_image_generation_model_info("gemini/gemini-2.5-flash-image")
        self.assertIsNotNone(info)
        self.assertEqual(info.api_model, "gemini-3.1-flash-lite-image")

    def test_nano_banana_3(self):
        info = get_image_generation_model_info("gemini/gemini-nano-banana-3")
        self.assertIsNotNone(info)
        self.assertEqual(info.provider, "google_genai")
        self.assertEqual(info.api_model, "gemini-nano-banana-3")
        self.assertEqual(info.display_name, "Nano Banana 3")
        self.assertTrue(info.supports_editing)
        self.assertEqual(info.max_input_images, 14)
        self.assertEqual(len(info.supported_aspect_ratios), 14)
        self.assertEqual(
            calculate_image_generation_cost("gemini/gemini-nano-banana-3"), Decimal("0.045")
        )
        # A new line beside the 3.1 models, not a successor that retires one.
        self.assertNotIn("gemini/gemini-nano-banana-3", IMAGE_MODEL_REPLACEMENTS.values())
        self.assertIn("gemini/gemini-3.1-flash-image", get_image_generation_models())


class ReplacementTests(SimpleTestCase):
    def test_replacement_targets_are_registered(self):
        models = get_image_generation_models()
        for old, new in IMAGE_MODEL_REPLACEMENTS.items():
            with self.subTest(old=old):
                self.assertNotIn(old, models)
                self.assertIn(new, models)

    def test_canonical_id(self):
        expected = {
            "gemini/gemini-2.5-flash-image": "gemini/gemini-3.1-flash-lite-image",
            " gemini/gemini-3.1-flash-image ": "gemini/gemini-3.1-flash-image",
            "nope/nope": None,
            "": None,
            None: None,
        }
        for raw, canonical in expected.items():
            with self.subTest(raw=raw):
                self.assertEqual(canonical_image_model_id(raw), canonical)

    def test_normalize_dedupes_and_drops_unknown(self):
        self.assertEqual(
            normalize_image_model_ids([
                "gemini/gemini-2.5-flash-image",
                "nope/nope",
                "gemini/gemini-3.1-flash-lite-image",
                "gemini/gemini-3.1-flash-image",
            ]),
            ["gemini/gemini-3.1-flash-lite-image", "gemini/gemini-3.1-flash-image"],
        )

    @override_settings(
        IMAGE_ALLOWED_MODELS=["gemini/gemini-2.5-flash-image", "nope/nope"],
        IMAGE_DEFAULT_MODEL="gemini/gemini-2.5-flash-image",
    )
    def test_system_settings_canonicalized(self):
        self.assertEqual(get_system_image_allowed_models(), ["gemini/gemini-3.1-flash-lite-image"])
        self.assertEqual(get_system_image_default_model(), "gemini/gemini-3.1-flash-lite-image")


class CostTests(TestCase):
    def test_per_image_price(self):
        self.assertEqual(
            calculate_image_generation_cost("gemini/gemini-3.1-flash-lite-image"), Decimal("0.035")
        )
        self.assertEqual(
            calculate_image_generation_cost("gemini/gemini-3.1-flash-image"), Decimal("0.07")
        )

    def test_per_image_multiple(self):
        cost = calculate_image_generation_cost("gemini/gemini-3.1-flash-lite-image", n_images=3)
        self.assertEqual(cost, Decimal("0.105"))

    def test_retired_model_priced_as_replacement(self):
        cost = calculate_image_generation_cost("gemini/gemini-2.5-flash-image")
        self.assertEqual(cost, Decimal("0.035"))

    def test_unknown_model_none(self):
        self.assertIsNone(calculate_image_generation_cost("nope/nope"))

    def test_token_based_path(self):
        fake = ImageGenModelInfo(
            display_name="Token Model",
            provider="openai",
            api_model="gpt-image-2",
            price_per_image=None,
            input_price_per_1m_tokens=Decimal("5.00"),
            output_image_price_per_1m_tokens=Decimal("30.00"),
        )
        with patch(
            "llm.image_generation_registry.get_image_generation_model_info",
            return_value=fake,
        ):
            cost = calculate_image_generation_cost(
                "openai/gpt-image-2", input_tokens=1_000_000, output_tokens=1_000_000
            )
        self.assertEqual(cost, Decimal("35.00"))


class ResponseHelperTests(TestCase):
    def test_extract_image(self):
        part = SimpleNamespace(inline_data=SimpleNamespace(data=b"abc", mime_type="image/png"))
        response = SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])
        data, mime = _extract_image(response)
        self.assertEqual(data, b"abc")
        self.assertEqual(mime, "image/png")

    def test_extract_image_none_when_only_text(self):
        part = SimpleNamespace(inline_data=None, text="hello")
        response = SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])
        data, mime = _extract_image(response)
        self.assertIsNone(data)

    def test_no_image_reason_safety(self):
        response = SimpleNamespace(
            prompt_feedback=SimpleNamespace(block_reason="SAFETY"), candidates=[]
        )
        self.assertIn("safety", _no_image_reason(response).lower())

    def test_extract_usage(self):
        usage = SimpleNamespace(
            prompt_token_count=10, candidates_token_count=1290, total_token_count=1300
        )
        self.assertEqual(_extract_usage(usage), (10, 1290, 1300))

    def test_extract_usage_none(self):
        self.assertEqual(_extract_usage(None), (None, None, None))


class ServiceTests(TestCase):
    def _usage(self):
        return SimpleNamespace(
            prompt_token_count=10, candidates_token_count=1290, total_token_count=1300
        )

    def test_generate_success_logs_call(self):
        from llm.models import LLMCallLog

        svc = ImageGenerationService()
        ctx = RunContext.create()
        with patch.object(
            ImageGenerationService,
            "_call_gemini",
            return_value=(b"PNGBYTES", "image/png", self._usage()),
        ):
            result = svc.generate("a cat", "gemini/gemini-3.1-flash-lite-image", context=ctx)

        self.assertEqual(result.media_type, "image/png")
        self.assertEqual(result.cost_usd, Decimal("0.035"))
        self.assertFalse(result.is_edit)
        log = LLMCallLog.objects.filter(run_id=ctx.run_id).first()
        self.assertIsNotNone(log)
        self.assertEqual(log.status, LLMCallLog.Status.SUCCESS)
        self.assertEqual(log.cost_usd, Decimal("0.035"))

    def test_retired_model_logged_as_replacement(self):
        from llm.models import LLMCallLog

        svc = ImageGenerationService()
        ctx = RunContext.create()
        with patch.object(
            ImageGenerationService,
            "_call_gemini",
            return_value=(b"PNGBYTES", "image/png", self._usage()),
        ) as call:
            result = svc.generate("a cat", "gemini/gemini-2.5-flash-image", context=ctx)

        self.assertEqual(call.call_args.args[0].api_model, "gemini-3.1-flash-lite-image")
        self.assertEqual(result.model, "gemini/gemini-3.1-flash-lite-image")
        log = LLMCallLog.objects.get(run_id=ctx.run_id)
        self.assertEqual(log.model, "gemini/gemini-3.1-flash-lite-image")

    def test_generate_edit_flag(self):
        svc = ImageGenerationService()
        with patch.object(
            ImageGenerationService,
            "_call_gemini",
            return_value=(b"PNGBYTES", "image/png", self._usage()),
        ):
            result = svc.generate(
                "make it blue",
                "gemini/gemini-3.1-flash-lite-image",
                input_images=[InputImage(data=b"x", mime_type="image/png")],
            )
        self.assertTrue(result.is_edit)

    def test_generate_safety_block_logs_error(self):
        from llm.models import LLMCallLog

        svc = ImageGenerationService()
        ctx = RunContext.create()
        with patch.object(
            ImageGenerationService,
            "_call_gemini",
            side_effect=ImageGenerationError("blocked by safety"),
        ):
            with self.assertRaises(ImageGenerationError):
                svc.generate("bad prompt", "gemini/gemini-3.1-flash-lite-image", context=ctx)
        log = LLMCallLog.objects.filter(run_id=ctx.run_id).first()
        self.assertIsNotNone(log)
        self.assertEqual(log.status, LLMCallLog.Status.ERROR)

    def test_unknown_model_raises(self):
        svc = ImageGenerationService()
        with self.assertRaises(ValueError):
            svc.generate("x", "nope/nope")


class ClientAuthTests(TestCase):
    """_client() picks Vertex AI when a service account is configured, else the
    Gemini Developer API key."""

    def test_uses_vertex_when_configured(self):
        creds = object()
        cfg = {
            "vertexai": True,
            "project": "wilfred-505110",
            "location": "eu",
            "credentials": creds,
        }
        with patch("llm.core.google_auth.get_vertex_config", return_value=cfg), patch(
            "google.genai.Client"
        ) as mock_client:
            mock_client.return_value = MagicMock()
            ImageGenerationService()._client()

        _, kwargs = mock_client.call_args
        self.assertTrue(kwargs["vertexai"])
        self.assertEqual(kwargs["project"], "wilfred-505110")
        self.assertEqual(kwargs["location"], "eu")
        self.assertIs(kwargs["credentials"], creds)
        self.assertNotIn("api_key", kwargs)

    @patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}, clear=False)
    def test_uses_api_key_when_not_configured(self):
        with patch("llm.core.google_auth.get_vertex_config", return_value=None), patch(
            "google.genai.Client"
        ) as mock_client:
            mock_client.return_value = MagicMock()
            ImageGenerationService()._client()

        _, kwargs = mock_client.call_args
        self.assertEqual(kwargs["api_key"], "test-key")
        self.assertNotIn("vertexai", kwargs)

    def test_raises_when_no_auth_configured(self):
        from llm.service.errors import LLMProviderError

        import os

        with patch("llm.core.google_auth.get_vertex_config", return_value=None), patch.dict(
            "os.environ", {}, clear=False
        ):
            os.environ.pop("GEMINI_API_KEY", None)
            os.environ.pop("GOOGLE_API_KEY", None)
            with self.assertRaises(LLMProviderError):
                ImageGenerationService()._client()
