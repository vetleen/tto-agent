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
    ImageCapacityError,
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


NB3 = "gemini/gemini-nano-banana-3"
LITE = "gemini/gemini-3.1-flash-lite-image"


class OptionRegistryTests(SimpleTestCase):
    def test_nano_banana_3_options(self):
        info = get_image_generation_model_info(NB3)
        self.assertEqual(info.supported_image_sizes, ("1K", "2K", "4K"))
        self.assertTrue(info.supports_transparency)
        self.assertEqual(info.thinking_levels, ("minimal", "medium", "high"))
        # The 1K size price is the flat price: an unsized call costs the same.
        self.assertEqual(info.price_per_image_by_size["1K"], info.price_per_image)

    def test_31_models_offer_no_options(self):
        for model_id in (LITE, "gemini/gemini-3.1-flash-image"):
            with self.subTest(model=model_id):
                info = get_image_generation_model_info(model_id)
                self.assertEqual(info.supported_image_sizes, ())
                self.assertFalse(info.supports_transparency)
                self.assertEqual(info.thinking_levels, ())
                self.assertFalse(info.supports_mask)
                self.assertFalse(info.supports_upscale)

    def test_image_size_allowed(self):
        from llm.image_generation_registry import image_size_allowed

        self.assertTrue(image_size_allowed("2K", "4K"))
        self.assertTrue(image_size_allowed("2K", "2K"))
        self.assertFalse(image_size_allowed("4K", "2K"))
        self.assertFalse(image_size_allowed("8K", "4K"))
        # A cap we don't recognise doesn't block anything.
        self.assertTrue(image_size_allowed("4K", "huge"))


class SizeCostTests(SimpleTestCase):
    def test_price_by_size(self):
        self.assertEqual(calculate_image_generation_cost(NB3, image_size="1K"), Decimal("0.045"))
        self.assertEqual(calculate_image_generation_cost(NB3, image_size="2K"), Decimal("0.06"))
        self.assertEqual(calculate_image_generation_cost(NB3, image_size="4K"), Decimal("0.125"))
        self.assertEqual(
            calculate_image_generation_cost(NB3, n_images=2, image_size="2K"), Decimal("0.12")
        )

    def test_unlisted_size_falls_back_to_flat_price(self):
        self.assertEqual(calculate_image_generation_cost(NB3, image_size="8K"), Decimal("0.045"))
        self.assertEqual(calculate_image_generation_cost(LITE, image_size="2K"), Decimal("0.035"))


def _image_response():
    part = SimpleNamespace(inline_data=SimpleNamespace(data=b"IMG", mime_type="image/png"))
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))],
        usage_metadata=None,
    )


class OptionServiceTests(TestCase):
    """Options reach the service's log row and cost, and are checked per model."""

    def _generate(self, model_id=NB3, **kwargs):
        svc = ImageGenerationService()
        ctx = RunContext.create()
        with patch.object(
            ImageGenerationService, "_call_gemini", return_value=(b"IMG", "image/png", None)
        ) as call:
            result = svc.generate("a leaf", model_id, context=ctx, **kwargs)
        return result, call, ctx

    def test_options_passed_priced_and_logged(self):
        from llm.models import LLMCallLog

        result, call, ctx = self._generate(
            image_size="4K", background="transparent", thinking_level="high"
        )
        self.assertEqual(
            call.call_args.kwargs,
            {"image_size": "4K", "background": "transparent", "thinking_level": "high", "task": None},
        )
        self.assertEqual(result.cost_usd, Decimal("0.125"))
        log = LLMCallLog.objects.get(run_id=ctx.run_id)
        self.assertEqual(log.cost_usd, Decimal("0.125"))
        self.assertEqual(log.response_metadata["image_size"], "4K")
        self.assertEqual(log.response_metadata["background"], "transparent")
        self.assertEqual(log.response_metadata["thinking_level"], "high")

    def test_no_options_is_unchanged(self):
        from llm.models import LLMCallLog

        result, call, ctx = self._generate()
        self.assertEqual(
            call.call_args.kwargs,
            {"image_size": None, "background": None, "thinking_level": None, "task": None},
        )
        self.assertEqual(result.cost_usd, Decimal("0.045"))
        self.assertIsNone(LLMCallLog.objects.get(run_id=ctx.run_id).response_metadata["image_size"])

    def test_unsupported_options_raise_before_the_call(self):
        cases = [
            (LITE, {"image_size": "2K"}),
            (LITE, {"background": "transparent"}),
            (LITE, {"thinking_level": "high"}),
            (NB3, {"image_size": "8K"}),
            (NB3, {"background": "green"}),
            (NB3, {"thinking_level": "xhigh"}),
        ]
        for model_id, kwargs in cases:
            with self.subTest(model=model_id, **kwargs):
                svc = ImageGenerationService()
                with patch.object(ImageGenerationService, "_call_gemini") as call:
                    with self.assertRaises(ValueError):
                        svc.generate("x", model_id, **kwargs)
                call.assert_not_called()


class RequestShapeTests(SimpleTestCase):
    """What ``_call_gemini`` hands the SDK for each option (client faked)."""

    def _config(self, aspect_ratio=None, **kwargs):
        client = MagicMock()
        client.models.generate_content.return_value = _image_response()
        info = get_image_generation_model_info(NB3)
        with patch.object(ImageGenerationService, "_client", return_value=client):
            ImageGenerationService()._call_gemini(info, "a leaf", [], aspect_ratio, **kwargs)
        return client.models.generate_content.call_args.kwargs["config"]

    def test_plain_call_sends_no_options(self):
        config = self._config()
        self.assertIsNone(config.image_config)
        self.assertIsNone(config.thinking_config)
        self.assertIsNone(config.http_options)

    def test_size_and_aspect_ratio(self):
        config = self._config("16:9", image_size="2K")
        self.assertEqual(config.image_config.image_size, "2K")
        self.assertEqual(config.image_config.aspect_ratio, "16:9")
        self.assertIsNone(config.http_options)

    def test_4k_gets_the_long_timeout(self):
        config = self._config(image_size="4K")
        self.assertEqual(config.image_config.image_size, "4K")
        self.assertEqual(config.http_options.timeout, 300_000)
        self.assertIsNone(config.http_options.extra_body)

    def test_thinking_level(self):
        config = self._config(thinking_level="minimal")
        self.assertEqual(config.thinking_config.thinking_level.value, "MINIMAL")

    def test_transparent_background_is_raw_body_json(self):
        config = self._config("1:1", background="transparent")
        self.assertEqual(
            config.http_options.extra_body,
            {"generationConfig": {"imageConfig": {"background": "TRANSPARENT"}}},
        )
        # The per-request options must not drop the client's timeout.
        self.assertEqual(config.http_options.timeout, 120_000)
        self.assertEqual(config.image_config.aspect_ratio, "1:1")

    def test_transparent_4k_keeps_the_long_timeout(self):
        config = self._config(image_size="4K", background="transparent")
        self.assertEqual(config.http_options.timeout, 300_000)
        self.assertIsNotNone(config.http_options.extra_body)


def _api_error(code, status):
    from google.genai import errors

    cls = errors.ClientError if code < 500 else errors.ServerError
    return cls(code, {"error": {"code": code, "status": status, "message": "nope"}})


class CapacityRetryTests(TestCase):
    """429 / 503 are retried with backoff; nothing else is."""

    def _run(self, side_effect):
        """Call ``_call_gemini`` on a fake client; returns ``(client, sleep)``
        and the outcome (result tuple or the raised exception)."""
        client = MagicMock()
        client.models.generate_content.side_effect = side_effect
        info = get_image_generation_model_info(NB3)
        with patch.object(ImageGenerationService, "_client", return_value=client), patch(
            "llm.service.image_generation_service.time.sleep"
        ) as sleep:
            try:
                outcome = ImageGenerationService()._call_gemini(info, "a leaf", [], None)
            except Exception as exc:  # noqa: BLE001 - the outcome under test
                outcome = exc
        return client.models.generate_content, sleep, outcome

    def test_busy_then_success_is_retried(self):
        for code, status in ((429, "RESOURCE_EXHAUSTED"), (503, "UNAVAILABLE")):
            with self.subTest(code=code):
                call, sleep, outcome = self._run([_api_error(code, status), _image_response()])
                self.assertEqual(outcome[0], b"IMG")
                self.assertEqual(call.call_count, 2)
                self.assertEqual(sleep.call_count, 1)
                delay = sleep.call_args.args[0]
                self.assertGreaterEqual(delay, 1.5)
                self.assertLessEqual(delay, 2.5)
                # The retry sends the identical request.
                self.assertEqual(call.call_args_list[0], call.call_args_list[1])

    def test_delays_back_off(self):
        errors_ = [_api_error(429, "RESOURCE_EXHAUSTED")] * 4
        call, sleep, outcome = self._run(errors_ + [_image_response()])
        self.assertEqual(outcome[0], b"IMG")
        self.assertEqual(call.call_count, 5)
        delays = [c.args[0] for c in sleep.call_args_list]
        for delay, base in zip(delays, (2, 4, 8, 16), strict=True):
            self.assertGreaterEqual(delay, base * 0.75)
            self.assertLessEqual(delay, base * 1.25)

    def test_still_busy_raises_capacity_error(self):
        call, sleep, outcome = self._run([_api_error(429, "RESOURCE_EXHAUSTED")] * 5)
        self.assertIsInstance(outcome, ImageCapacityError)
        self.assertEqual(outcome.__cause__.code, 429)
        self.assertEqual(call.call_count, 5)
        self.assertEqual(sleep.call_count, 4)

    def test_other_failures_are_not_retried(self):
        import httpx

        failures = [
            _api_error(400, "INVALID_ARGUMENT"),
            _api_error(500, "INTERNAL"),
            _api_error(504, "DEADLINE_EXCEEDED"),
            httpx.ReadTimeout("timed out"),
        ]
        for failure in failures:
            with self.subTest(failure=type(failure).__name__, code=getattr(failure, "code", None)):
                call, sleep, outcome = self._run([failure, _image_response()])
                self.assertIs(outcome, failure)
                self.assertEqual(call.call_count, 1)
                sleep.assert_not_called()

    def test_generate_logs_and_does_not_wrap_the_capacity_error(self):
        from llm.models import LLMCallLog

        client = MagicMock()
        client.models.generate_content.side_effect = [_api_error(429, "RESOURCE_EXHAUSTED")] * 5
        ctx = RunContext.create()
        with patch.object(ImageGenerationService, "_client", return_value=client), patch(
            "llm.service.image_generation_service.time.sleep"
        ):
            with self.assertRaises(ImageCapacityError):
                ImageGenerationService().generate("a leaf", NB3, context=ctx)
        log = LLMCallLog.objects.get(run_id=ctx.run_id)
        self.assertEqual(log.status, LLMCallLog.Status.ERROR)
        self.assertEqual(log.error_type, "ImageCapacityError")


def _masked_inputs():
    return [
        InputImage(data=b"BASE", mime_type="image/jpeg", role="base"),
        InputImage(data=b"MASK", mime_type="image/png", role="mask"),
    ]


class MaskAndUpscaleServiceTests(TestCase):
    def _generate(self, prompt, model_id=NB3, **kwargs):
        svc = ImageGenerationService()
        ctx = RunContext.create()
        with patch.object(
            ImageGenerationService, "_call_gemini", return_value=(b"IMG", "image/png", None)
        ) as call:
            result = svc.generate(prompt, model_id, context=ctx, **kwargs)
        return result, call, ctx

    def test_masked_edit_is_flagged_and_logged(self):
        from llm.models import LLMCallLog

        result, call, ctx = self._generate("add a ladybug", input_images=_masked_inputs())
        self.assertTrue(result.is_edit)
        self.assertTrue(result.masked)
        log = LLMCallLog.objects.get(run_id=ctx.run_id)
        self.assertTrue(log.response_metadata["masked"])
        self.assertIsNone(log.response_metadata["task"])

    def test_masked_edit_validation(self):
        base, mask = _masked_inputs()
        cases = [
            (NB3, {"input_images": [mask]}),  # no base
            (NB3, {"input_images": [base]}),  # base without a mask
            (NB3, {"input_images": [base, mask, mask]}),
            (NB3, {"input_images": [base, mask], "image_size": "4K"}),
            (LITE, {"input_images": [base, mask]}),
        ]
        for model_id, kwargs in cases:
            with self.subTest(model=model_id, n=len(kwargs["input_images"])):
                with patch.object(ImageGenerationService, "_call_gemini") as call:
                    with self.assertRaises(ValueError):
                        ImageGenerationService().generate("x", model_id, **kwargs)
                call.assert_not_called()

    def test_upscale(self):
        from llm.models import LLMCallLog

        svc = ImageGenerationService()
        ctx = RunContext.create()
        with patch.object(
            ImageGenerationService, "_call_gemini", return_value=(b"IMG", "image/jpeg", None)
        ) as call:
            result = svc.upscale(
                InputImage(data=b"SRC", mime_type="image/jpeg"), NB3, context=ctx, image_size="4K"
            )
        self.assertEqual(result.task, "upscale")
        self.assertFalse(result.is_edit)
        self.assertEqual(result.cost_usd, Decimal("0.125"))
        self.assertEqual(call.call_args.args[1], "")  # no prompt
        self.assertEqual(call.call_args.kwargs["task"], "upscale")
        self.assertEqual(call.call_args.kwargs["image_size"], "4K")
        log = LLMCallLog.objects.get(run_id=ctx.run_id)
        self.assertEqual(log.response_metadata["task"], "upscale")
        self.assertIn("image upscale", log.prompt[0]["content"])

    def test_upscale_validation(self):
        src = [InputImage(data=b"SRC", mime_type="image/jpeg")]
        cases = [
            (NB3, "", {"input_images": src}),  # no target size
            (NB3, "", {"image_size": "2K"}),  # no image
            (NB3, "sharper please", {"input_images": src, "image_size": "2K"}),
            (NB3, "", {"input_images": src, "image_size": "2K", "aspect_ratio": "16:9"}),
            (NB3, "", {"input_images": src, "image_size": "2K", "background": "transparent"}),
            (LITE, "", {"input_images": src, "image_size": "2K"}),
        ]
        for model_id, prompt, kwargs in cases:
            with self.subTest(model=model_id, prompt=prompt, keys=sorted(kwargs)):
                with patch.object(ImageGenerationService, "_call_gemini") as call:
                    with self.assertRaises(ValueError):
                        ImageGenerationService().generate(
                            prompt, model_id, task="upscale", **kwargs
                        )
                call.assert_not_called()


class MaskAndUpscaleRequestShapeTests(SimpleTestCase):
    def _call(self, prompt, images, **kwargs):
        client = MagicMock()
        client.models.generate_content.return_value = _image_response()
        info = get_image_generation_model_info(NB3)
        with patch.object(ImageGenerationService, "_client", return_value=client):
            ImageGenerationService()._call_gemini(info, prompt, images, None, **kwargs)
        return client.models.generate_content.call_args.kwargs

    def test_masked_edit_tags_base_and_mask(self):
        import base64

        ref = InputImage(data=b"REF", mime_type="image/png")
        kwargs = self._call("add a ladybug", _masked_inputs() + [ref])
        body = kwargs["config"].http_options.extra_body
        parts = body["contents"][0]["parts"]
        self.assertEqual(parts[0], {"text": "add a ladybug"})
        self.assertEqual(parts[1]["imageMetadata"], {"referenceType": "BASE_IMAGE"})
        self.assertEqual(parts[1]["inlineData"]["mimeType"], "image/jpeg")
        self.assertEqual(base64.b64decode(parts[1]["inlineData"]["data"]), b"BASE")
        self.assertEqual(parts[2]["imageMetadata"], {"referenceType": "MASK"})
        self.assertNotIn("imageMetadata", parts[3])
        self.assertNotIn("generationConfig", body)
        self.assertEqual(kwargs["config"].http_options.timeout, 120_000)

    def test_plain_edit_keeps_typed_contents(self):
        kwargs = self._call("make it blue", [InputImage(data=b"REF", mime_type="image/png")])
        self.assertIsNone(kwargs["config"].http_options)
        self.assertEqual(kwargs["contents"][0], "make it blue")
        self.assertEqual(len(kwargs["contents"]), 2)

    def test_upscale_sends_task_and_no_text(self):
        kwargs = self._call(
            "", [InputImage(data=b"SRC", mime_type="image/jpeg")], image_size="4K", task="upscale"
        )
        self.assertEqual(len(kwargs["contents"]), 1)  # the image only
        self.assertNotIsInstance(kwargs["contents"][0], str)
        config = kwargs["config"]
        self.assertEqual(config.image_config.image_size, "4K")
        self.assertEqual(
            config.http_options.extra_body,
            {"generationConfig": {"imageConfig": {"task": "UPSCALE"}}},
        )
        self.assertEqual(config.http_options.timeout, 300_000)
