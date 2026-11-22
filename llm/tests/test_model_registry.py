"""Tests for the curated model registry."""

from datetime import date
from decimal import Decimal
from unittest.mock import patch

from django.test import SimpleTestCase

from llm.model_registry import (
    TIER_CHEAP,
    TIER_FLAGSHIP,
    TIER_MEDIUM,
    TIER_STANDARD,
    MODEL_REPLACEMENTS,
    ModelInfo,
    canonical_model_id,
    get_model_info,
    get_model_tier,
    get_models_by_tier,
    get_models_for_slot,
    get_registered_model_ids,
    model_fits_slot,
    normalize_model_ids,
)


EXPECTED_IDS = [
    "openai/gpt-6.2-astra",
    "openai/gpt-6.2-sol",
    "openai/gpt-6.1-terra",
    "openai/gpt-6-luna",
    "anthropic/claude-fable-5-2",
    "anthropic/claude-opus-5-5",
    "anthropic/claude-sonnet-5-5",
    "anthropic/claude-haiku-5-5",
    "gemini/gemini-4-carbon",
    "gemini/gemini-4-argon",
    "gemini/gemini-4-neon",
    "gemini/gemini-3.1-pro-preview",
    "gemini/gemini-4-hydrogen",
    "gemini/gemini-3.5-flash-lite",
]


class RegistryTests(SimpleTestCase):
    def test_curated_set_is_exact(self):
        self.assertEqual(get_registered_model_ids(), EXPECTED_IDS)

    def test_every_model_has_complete_core_metadata(self):
        for model_id in EXPECTED_IDS:
            with self.subTest(model=model_id):
                info = get_model_info(model_id)
                self.assertIsNotNone(info)
                self.assertIn(
                    info.tier,
                    (TIER_CHEAP, TIER_MEDIUM, TIER_STANDARD, TIER_FLAGSHIP),
                )
                # Every curated model must land in at least one category.
                self.assertTrue(info.tiers)
                self.assertGreater(info.context_window, 0)
                self.assertGreater(info.max_output_tokens, 0)
                self.assertIn("text", info.input_modalities)
                self.assertTrue(info.supports_vision)
                self.assertIsNotNone(info.input_price)
                self.assertIsNotNone(info.output_price)
                self.assertIn(info.default_reasoning_level, info.reasoning_levels)

    def test_decisions_api_support_is_luna_only(self):
        with_decisions = [m for m in EXPECTED_IDS if get_model_info(m).supports_decisions_api]
        self.assertEqual(with_decisions, ["openai/gpt-6-luna"])

    def test_exact_reasoning_capabilities(self):
        expected = {
            "openai/gpt-6.2-astra": (("low", "medium", "high", "xhigh", "max"), "medium"),
            "openai/gpt-6.2-sol": (("low", "medium", "high", "xhigh", "max"), "medium"),
            "openai/gpt-6.1-terra": (("none", "low", "medium", "high", "xhigh", "max"), "medium"),
            "openai/gpt-6-luna": (("none", "low", "medium", "high", "xhigh", "max"), "high"),
            "anthropic/claude-fable-5-2": (("low", "medium", "high", "xhigh", "max"), "high"),
            "anthropic/claude-opus-5-5": (("low", "medium", "high", "xhigh", "max"), "medium"),
            "anthropic/claude-sonnet-5-5": (("low", "medium", "high", "xhigh", "max"), "high"),
            "anthropic/claude-haiku-5-5": (("off", "low", "medium", "high", "xhigh", "max"), "medium"),
            "gemini/gemini-4-carbon": (("low", "medium", "high"), "medium"),
            "gemini/gemini-4-argon": (("low", "medium", "high"), "medium"),
            "gemini/gemini-4-neon": (("low", "medium", "high"), "high"),
            "gemini/gemini-3.1-pro-preview": (("low", "medium", "high"), "high"),
            # Google also offers "xhigh"; the pinned SDK cannot send it yet.
            "gemini/gemini-4-hydrogen": (("low", "medium", "high"), "high"),
            "gemini/gemini-3.5-flash-lite": (("minimal", "low", "medium", "high"), "minimal"),
        }
        self.assertEqual(list(expected), EXPECTED_IDS)
        for model_id, (levels, default) in expected.items():
            with self.subTest(model=model_id):
                info = get_model_info(model_id)
                self.assertEqual(info.reasoning_levels, levels)
                self.assertEqual(info.default_reasoning_level, default)

    def test_context_and_output_limits(self):
        self.assertEqual(get_model_info("gpt-6.2-sol").context_window, 1_050_000)
        self.assertEqual(get_model_info("gpt-6.2-sol").max_output_tokens, 128_000)
        self.assertEqual(get_model_info("gpt-6-luna").context_window, 1_050_000)
        self.assertEqual(get_model_info("claude-haiku-5-5").max_output_tokens, 128_000)
        self.assertEqual(get_model_info("gemini-4-hydrogen").context_window, 1_048_576)

    def test_flagship_pricing_is_present(self):
        info = get_model_info("openai/gpt-6.2-astra")
        self.assertEqual(info.display_name, "GPT-6.2 Astra")
        self.assertEqual(info.api_model, "gpt-6.2-astra")
        self.assertEqual(info.input_price, Decimal("8.00"))
        # Cache reads are 0.05x input on GPT-6.2 Astra (GPT-6 Astra: 0.1x).
        self.assertEqual(info.cached_input_price, Decimal("0.40"))
        self.assertEqual(info.cache_write_price, Decimal("10.00"))
        self.assertEqual(info.output_price, Decimal("40.00"))
        self.assertEqual(info.long_context_threshold, 272_000)
        self.assertEqual(info.long_context_output_price, Decimal("60.00"))

    def test_fable_5_2_metadata(self):
        info = get_model_info("anthropic/claude-fable-5-2")
        self.assertEqual(info.display_name, "Claude Fable 5.2")
        self.assertEqual(info.api_model, "claude-fable-5-2")
        self.assertEqual(info.stars, 5)
        self.assertTrue(info.flagship)
        self.assertEqual(info.input_price, Decimal("8.00"))
        self.assertEqual(info.output_price, Decimal("40.00"))
        # Fable 5.2 cache reads are 0.025x the input price, not the usual 0.1x.
        self.assertEqual(info.cached_input_price, Decimal("0.20"))
        self.assertEqual(info.cache_write_price, Decimal("10.00"))
        self.assertEqual(info.cache_write_1h_price, Decimal("16.00"))
        self.assertEqual(info.context_window, 1_000_000)
        self.assertEqual(info.max_output_tokens, 128_000)
        self.assertEqual(info.thinking_mode, "adaptive")
        # Released after 2026-10-01: preserved thinking is enforced.
        self.assertTrue(info.binds_thinking_to_prefix)
        # Earlier Fable generations forward to it.
        self.assertEqual(get_model_info("anthropic/claude-fable-5-1"), info)
        self.assertEqual(get_model_info("anthropic/claude-fable-5"), info)

    def test_haiku_5_5_metadata(self):
        info = get_model_info("anthropic/claude-haiku-5-5")
        self.assertEqual(info.api_model, "claude-haiku-5-5")
        self.assertEqual(info.thinking_mode, "adaptive")
        self.assertTrue(info.binds_thinking_to_prefix)
        self.assertEqual(info.context_window, 1_000_000)
        self.assertEqual(info.max_output_tokens, 128_000)
        self.assertEqual(info.input_price, Decimal("0.10"))
        self.assertEqual(info.long_context_threshold, 100_000)
        self.assertEqual(info.long_context_cache_write_1h_price, Decimal("1.00"))
        # Typical contexts exceed 100K, so display uses the long-context band.
        self.assertEqual(info.display_input_price, Decimal("0.50"))
        self.assertEqual(info.display_output_price, Decimal("2.50"))

    def test_display_price_defaults_to_base_band(self):
        # Long-context models without the display flag show their base price.
        info = get_model_info("openai/gpt-6-luna")
        self.assertEqual(info.display_input_price, Decimal("0.10"))
        self.assertEqual(info.display_output_price, Decimal("0.50"))

    def test_gemini_4_hydrogen_metadata(self):
        info = get_model_info("gemini/gemini-4-hydrogen")
        self.assertEqual(info.display_name, "Gemini 4 Hydrogen")
        self.assertEqual(info.api_model, "gemini-4-hydrogen")
        self.assertEqual(info.provider, "google_genai")
        self.assertEqual(info.stars, 3)
        self.assertFalse(info.flagship)
        self.assertIsNone(info.warning)
        self.assertEqual(info.request_timeout_seconds, 300)
        self.assertEqual(info.context_window, 1_048_576)
        self.assertEqual(info.max_output_tokens, 65_536)
        # Flat pricing: no introductory price, no long-context band, and
        # implicit caching only (no cache-write charge).
        self.assertEqual(info.input_price, Decimal("1.50"))
        self.assertEqual(info.cached_input_price, Decimal("0.075"))
        self.assertEqual(info.output_price, Decimal("7.50"))
        self.assertIsNone(info.cache_write_price)
        self.assertIsNone(info.long_context_threshold)
        self.assertEqual(info.price_changes, ())
        # Every retired Flash generation forwards to it.
        for retired in (
            "gemini/gemini-3.8-flash", "gemini/gemini-3.7-flash", "gemini/gemini-3.5-flash",
        ):
            self.assertEqual(get_model_info(retired), info)

    def test_gemini_4_neon_metadata(self):
        # A new line between Hydrogen and Carbon: it retires nothing.
        info = get_model_info("gemini/gemini-4-neon")
        self.assertEqual(info.display_name, "Gemini 4 Neon")
        self.assertEqual(info.api_model, "gemini-4-neon")
        self.assertEqual(info.provider, "google_genai")
        self.assertEqual(info.stars, 4)
        self.assertFalse(info.flagship)
        self.assertEqual(info.context_window, 1_048_576)
        self.assertEqual(info.max_output_tokens, 65_536)
        self.assertEqual(info.input_price, Decimal("3.00"))
        self.assertEqual(info.cached_input_price, Decimal("0.15"))
        self.assertEqual(info.output_price, Decimal("15.00"))
        self.assertIsNone(info.long_context_threshold)
        self.assertNotIn("gemini/gemini-4-neon", MODEL_REPLACEMENTS.values())

    def test_gemini_4_argon_metadata(self):
        info = get_model_info("gemini/gemini-4-argon")
        self.assertEqual(info.api_model, "gemini-4-argon")
        self.assertEqual(info.provider, "google_genai")
        # One flagship per vendor: Carbon holds Google's.
        self.assertEqual(info.stars, 4)
        self.assertFalse(info.flagship)
        # Unified 1M input+output window; 64K output per request.
        self.assertEqual(info.context_window, 1_048_576)
        self.assertEqual(info.max_output_tokens, 65_536)
        self.assertEqual(info.input_price, Decimal("2.00"))
        self.assertEqual(info.cached_input_price, Decimal("0.10"))
        self.assertEqual(info.output_price, Decimal("10.00"))
        self.assertIsNone(info.cache_write_price)
        self.assertIsNone(info.long_context_threshold)
        # Introductory pricing doubles on 2026-12-01.
        (change,) = info.price_changes
        self.assertEqual(change.starts_on, date(2026, 12, 1))
        self.assertEqual(change.input_price, Decimal("4.00"))
        self.assertEqual(change.cached_input_price, Decimal("0.20"))
        self.assertEqual(change.output_price, Decimal("20.00"))

    def test_gemini_4_carbon_metadata(self):
        info = get_model_info("gemini/gemini-4-carbon")
        self.assertEqual(info.display_name, "Gemini 4 Carbon")
        self.assertEqual(info.api_model, "gemini-4-carbon")
        self.assertEqual(info.provider, "google_genai")
        self.assertEqual(info.stars, 5)
        self.assertTrue(info.flagship)
        # Google's guidance: a client timeout of at least 15 minutes.
        self.assertEqual(info.request_timeout_seconds, 900)
        self.assertEqual(info.context_window, 1_048_576)
        self.assertEqual(info.max_output_tokens, 65_536)
        self.assertEqual(info.input_price, Decimal("2.00"))
        self.assertEqual(info.cached_input_price, Decimal("0.10"))
        self.assertEqual(info.output_price, Decimal("10.00"))
        self.assertIsNone(info.cache_write_price)
        self.assertIsNone(info.long_context_threshold)
        # Introductory pricing doubles on 2026-12-01.
        (change,) = info.price_changes
        self.assertEqual(change.starts_on, date(2026, 12, 1))
        self.assertEqual(change.input_price, Decimal("4.00"))
        self.assertEqual(change.cached_input_price, Decimal("0.20"))
        self.assertEqual(change.output_price, Decimal("20.00"))

    def test_anthropic_thinking_transport_is_explicit(self):
        for model_id in EXPECTED_IDS:
            info = get_model_info(model_id)
            if info.provider == "anthropic":
                self.assertIn(info.thinking_mode, ("adaptive", "extended"))
        self.assertEqual(get_model_info("claude-opus-5-5").thinking_mode, "adaptive")
        self.assertEqual(get_model_info("claude-haiku-5-5").thinking_mode, "adaptive")

    def test_every_model_has_manual_stars(self):
        # Curated models must not rely on the price-derived fallback, which
        # promo pricing can silently demote (that's how Sol lost a star once).
        for model_id in EXPECTED_IDS:
            with self.subTest(model=model_id):
                self.assertIn(get_model_info(model_id).stars, (1, 2, 3, 4, 5))

    def test_unknown_model_returns_none(self):
        self.assertIsNone(get_model_info("unknown/model"))


class ReplacementTests(SimpleTestCase):
    def test_retired_models_map_to_approved_replacements(self):
        expected = {
            # Forwarded through later retirements (chains resolve to the end).
            "openai/gpt-5.5": "openai/gpt-6.2-sol",
            "openai/gpt-5.4": "openai/gpt-6.1-terra",
            "openai/gpt-5.4-mini": "openai/gpt-6-luna",
            "openai/gpt-5.6-sol": "openai/gpt-6.2-sol",
            "openai/gpt-6-sol": "openai/gpt-6.2-sol",
            "openai/gpt-6.1-sol": "openai/gpt-6.2-sol",
            "openai/gpt-6-astra": "openai/gpt-6.2-astra",
            "openai/gpt-5.6-terra": "openai/gpt-6.1-terra",
            "anthropic/claude-opus-4-7": "anthropic/claude-opus-5-5",
            "gemini/gemini-3.5-flash": "gemini/gemini-4-hydrogen",
            "openai/gpt-5.6-luna": "openai/gpt-6-luna",
            "anthropic/claude-opus-5": "anthropic/claude-opus-5-5",
            "openai/gpt-5.4-nano": "openai/gpt-6-luna",
            "anthropic/claude-opus-4-8": "anthropic/claude-opus-5-5",
            "anthropic/claude-opus-4-6": "anthropic/claude-opus-5-5",
            "anthropic/claude-sonnet-4-6": "anthropic/claude-sonnet-5-5",
            "anthropic/claude-sonnet-5": "anthropic/claude-sonnet-5-5",
            "anthropic/claude-haiku-4-5": "anthropic/claude-haiku-5-5",
            "anthropic/claude-fable-5": "anthropic/claude-fable-5-2",
            "anthropic/claude-fable-5-1": "anthropic/claude-fable-5-2",
            "gemini/gemini-3.7-flash": "gemini/gemini-4-hydrogen",
            "gemini/gemini-3.8-flash": "gemini/gemini-4-hydrogen",
            "gemini/gemini-3.1-flash-lite": "gemini/gemini-3.5-flash-lite",
        }
        self.assertEqual(set(expected), set(MODEL_REPLACEMENTS))
        for retired, replacement in expected.items():
            with self.subTest(model=retired):
                self.assertEqual(canonical_model_id(retired), replacement)
                self.assertEqual(get_model_info(retired), get_model_info(replacement))

    def test_bare_names_are_normalized(self):
        self.assertEqual(canonical_model_id("gpt-6.1-terra"), "openai/gpt-6.1-terra")
        self.assertEqual(canonical_model_id("claude-opus-5-5"), "anthropic/claude-opus-5-5")
        self.assertEqual(canonical_model_id("gemini-4-hydrogen"), "gemini/gemini-4-hydrogen")
        self.assertEqual(canonical_model_id("gemini-3.8-flash"), "gemini/gemini-4-hydrogen")
        # Bare retired names forward too.
        self.assertEqual(canonical_model_id("claude-opus-4-6"), "anthropic/claude-opus-5-5")
        self.assertEqual(canonical_model_id("claude-fable-5"), "anthropic/claude-fable-5-2")
        self.assertEqual(canonical_model_id("gpt-5.6-sol"), "openai/gpt-6.2-sol")

    def test_every_replacement_resolves_to_a_live_model(self):
        registered = set(get_registered_model_ids())
        for retired in MODEL_REPLACEMENTS:
            with self.subTest(model=retired):
                # A retired ID must not also be live, or it would shadow itself.
                self.assertNotIn(retired, registered)
                self.assertIn(canonical_model_id(retired), registered)

    def test_chains_resolve_transitively_and_cycles_fail_closed(self):
        chain = {
            "openai/a": "openai/b",
            "openai/b": "openai/c",
            "openai/c": "openai/gpt-6.2-sol",
            "openai/x": "openai/y",
            "openai/y": "openai/x",
        }
        with patch.dict(MODEL_REPLACEMENTS, chain):
            self.assertEqual(canonical_model_id("openai/a"), "openai/gpt-6.2-sol")
            self.assertIsNone(canonical_model_id("openai/x"))

    def test_list_normalization_deduplicates_replacements(self):
        self.assertEqual(
            normalize_model_ids(
                ["openai/gpt-5.5", "openai/gpt-5.6-sol", "openai/gpt-6.2-sol", "bogus"]
            ),
            ["openai/gpt-6.2-sol"],
        )


class TierTests(SimpleTestCase):
    def test_capability_stars_price_fallback(self):
        def unstarred(price, flagship=False):
            return ModelInfo(
                display_name="X", provider="openai", api_model="x",
                flagship=flagship,
                input_price=Decimal(price) if price is not None else None,
            )

        self.assertEqual(unstarred("0.50").capability_stars, 1)
        self.assertEqual(unstarred("0.51").capability_stars, 2)
        self.assertEqual(unstarred("1.50").capability_stars, 2)
        self.assertEqual(unstarred("1.51").capability_stars, 3)
        self.assertEqual(unstarred("4.99").capability_stars, 3)
        self.assertEqual(unstarred("5.00").capability_stars, 4)
        self.assertEqual(unstarred(None).capability_stars, 3)
        # Flagship adds a star (a $10 unstarred flagship reads as 5).
        self.assertEqual(unstarred("10.00", flagship=True).capability_stars, 5)

    def test_manual_stars_beat_price(self):
        # Luna's curated 2 stars keep it mid-grade despite its low price.
        luna = get_model_info("openai/gpt-6-luna")
        self.assertEqual(luna.capability_stars, 2)
        self.assertEqual(luna.tiers, frozenset({TIER_CHEAP, TIER_MEDIUM}))
        self.assertEqual(get_model_tier("openai/gpt-6-luna"), TIER_MEDIUM)

    def test_haiku_5_5_not_cheap_at_display_price(self):
        # $0.10 base but $0.50 above 100K; tiers follow the displayed band.
        haiku = get_model_info("anthropic/claude-haiku-5-5")
        self.assertEqual(haiku.tiers, frozenset({TIER_MEDIUM}))

    def test_tier_sets(self):
        self.assertEqual(
            get_models_by_tier(TIER_CHEAP),
            [
                "openai/gpt-6-luna",
                "gemini/gemini-3.5-flash-lite",
            ],
        )
        self.assertEqual(
            get_models_by_tier(TIER_MEDIUM),
            [
                "openai/gpt-6.1-terra",
                "openai/gpt-6-luna",
                "anthropic/claude-sonnet-5-5",
                "anthropic/claude-haiku-5-5",
                "gemini/gemini-3.1-pro-preview",
                "gemini/gemini-4-hydrogen",
            ],
        )
        self.assertEqual(
            get_models_by_tier(TIER_STANDARD),
            [
                "openai/gpt-6.2-sol",
                "anthropic/claude-opus-5-5",
                "gemini/gemini-4-argon",
                "gemini/gemini-4-neon",
            ],
        )
        self.assertEqual(
            get_models_by_tier(TIER_FLAGSHIP),
            [
                "openai/gpt-6.2-astra",
                "anthropic/claude-fable-5-2",
                "gemini/gemini-4-carbon",
            ],
        )

    def test_slot_fit(self):
        # Fit only steers automatic picks; explicit defaults may be any model.
        self.assertTrue(model_fits_slot("gemini/gemini-3.5-flash-lite", "cheap"))
        self.assertTrue(model_fits_slot("openai/gpt-6-luna", "cheap"))
        # Luna's 2 stars now clear the mid slot's floor (overlap is intended).
        self.assertTrue(model_fits_slot("openai/gpt-6-luna", "medium"))
        self.assertFalse(model_fits_slot("gemini/gemini-3.5-flash-lite", "medium"))
        self.assertTrue(model_fits_slot("openai/gpt-6.1-terra", "medium"))
        # Primary requires 3 stars: Sonnet-class models stay eligible.
        self.assertTrue(model_fits_slot("openai/gpt-6.1-terra", "primary"))
        self.assertFalse(model_fits_slot("openai/gpt-6.1-terra", "cheap"))
        self.assertTrue(model_fits_slot("anthropic/claude-sonnet-5-5", "primary"))
        self.assertTrue(model_fits_slot("openai/gpt-6.2-sol", "primary"))
        self.assertTrue(model_fits_slot("openai/gpt-6.2-astra", "primary"))
        self.assertTrue(model_fits_slot("anthropic/claude-fable-5-2", "primary"))
        self.assertTrue(model_fits_slot("gemini/gemini-4-carbon", "primary"))
        self.assertFalse(model_fits_slot("gemini/gemini-4-carbon", "cheap"))
        self.assertFalse(model_fits_slot("openai/gpt-6-luna", "primary"))
        self.assertFalse(model_fits_slot("anthropic/claude-haiku-5-5", "primary"))
        # Haiku 5.5 displays at its >100K band ($0.50 input), so it isn't cheap.
        self.assertFalse(model_fits_slot("anthropic/claude-haiku-5-5", "cheap"))
        self.assertTrue(model_fits_slot("gemini/gemini-4-argon", "primary"))
        self.assertFalse(model_fits_slot("gemini/gemini-4-argon", "cheap"))

    def test_get_models_for_slot_canonicalizes_filter(self):
        allowed = ["openai/gpt-5.4-nano", "openai/gpt-5.4"]
        self.assertEqual(get_models_for_slot("cheap", allowed), ["openai/gpt-6-luna"])
        self.assertEqual(get_models_for_slot("primary", allowed), ["openai/gpt-6.1-terra"])

    def test_flagships(self):
        flagships = [
            model_id
            for model_id in EXPECTED_IDS
            if get_model_info(model_id).flagship
        ]
        self.assertEqual(
            flagships,
            [
                "openai/gpt-6.2-astra",
                "anthropic/claude-fable-5-2",
                "gemini/gemini-4-carbon",
            ],
        )
        # Exactly one flagship per vendor, and only flagships have 5 stars.
        providers = [get_model_info(m).provider for m in flagships]
        self.assertEqual(len(providers), len(set(providers)))
        five_star = [m for m in EXPECTED_IDS if get_model_info(m).stars == 5]
        self.assertEqual(five_star, flagships)
