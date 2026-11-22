"""Curated LLM model registry.

This is the single source of truth for model IDs, capabilities, reasoning
controls, context limits, and token prices shown to users and used for billing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

TIER_CHEAP = "cheap"
TIER_MEDIUM = "medium"
TIER_STANDARD = "standard"
TIER_FLAGSHIP = "flagship"
TIER_ORDER = {
    TIER_CHEAP: 0,
    TIER_MEDIUM: 1,
    TIER_STANDARD: 2,
    TIER_FLAGSHIP: 3,
}

# Star floors a model must meet to be AUTO-picked for a slot (see
# model_fits_slot). The cheap slot has no star floor — it is price-defined (a
# model qualifies via the cheap category). Explicit admin choices ignore these.
SLOT_MIN_STARS: dict[str, int] = {
    "medium": 2,
    "primary": 3,
}

# Star rating → tier category. 1-star models categorize only as cheap (via
# price); any model may additionally be cheap when priced below $0.50.
_STARS_TO_TIER = {
    2: TIER_MEDIUM,
    3: TIER_MEDIUM,
    4: TIER_STANDARD,
    5: TIER_FLAGSHIP,
}


@dataclass(frozen=True)
class PriceChange:
    """A complete set of token prices that takes effect on ``starts_on``."""

    starts_on: date
    input_price: Decimal
    cached_input_price: Decimal
    cache_write_price: Decimal | None
    cache_write_1h_price: Decimal | None
    output_price: Decimal


MODEL_WARNING_ICONS = ("warning", "clock")


@dataclass(frozen=True)
class ModelWarning:
    """A user-facing caution shown under the chat's model picker while the
    model is selected: one-line ``summary`` (states the effect on the user),
    optional ``detail`` behind a "More" link, and an icon from
    ``MODEL_WARNING_ICONS``."""

    summary: str
    detail: str | None = None
    icon: str = "warning"


@dataclass(frozen=True)
class ModelInfo:
    display_name: str
    provider: str  # "openai" | "anthropic" | "google_genai"
    api_model: str
    # Manually curated 1-5 picker star rating. When None, capability_stars
    # falls back to an input-price rating (+1 for flagship) — set them
    # explicitly so promo pricing can't demote a model's standing (e.g. Sol's
    # 2026 promo price).
    stars: int | None = None
    # Only the very best current model of each vendor is a flagship: exactly
    # one per provider, with 5 stars (tooltip label; also the fifth star in
    # the price-derived fallback).
    flagship: bool = False
    # Exact values accepted by the provider for this model, in UX order.
    reasoning_levels: tuple[str, ...] = ()
    default_reasoning_level: str | None = None
    # Anthropic transport: adaptive or extended. Other providers leave this None.
    thinking_mode: str | None = None
    # Anthropic "preserved thinking" enforcement: the model binds each thinking
    # block to the exact request prefix before it (system, tools, earlier
    # messages) and rejects/drops it if that prefix was edited. Mandatory on all
    # accounts for Claude models released after 2026-10-01. When True, the
    # Anthropic adapter opts into the beta header + drop_block so an edit point
    # degrades (reasoning dropped) instead of failing with a 400. False for the
    # models released before that date: our pre-2026-08-31 account isn't
    # enforced on them.
    binds_thinking_to_prefix: bool = False
    # Provider-billed input tokens ÷ our tiktoken (cl100k_base) estimate. Budget
    # ceilings are divided by it (llm.context_budget.request_input_ceiling) so
    # every decision made in estimate units matches what the provider counts.
    # Measured from prod LLMCallLog (sum estimated_input_tokens / sum
    # input_tokens, 21 days to 2026-10-20): Claude 5-family tokenizes ~40-45%
    # more than cl100k; OpenAI and Gemini are within ~15% (left at 1.0).
    token_estimate_factor: float = 1.0
    # Per-request timeout (s); None = the provider default
    # (llm.core.model_factory). On Gemini it is also Google's deadline for the
    # WHOLE generation (X-Server-Timeout), so it must cover the slowest
    # legitimate request, not just the wait for the first byte.
    request_timeout_seconds: int | None = None
    # User-facing caution shown under the chat's model picker while this model
    # is selected, e.g. a known slowness. None = no note.
    warning: ModelWarning | None = None
    uses_responses_api: bool = False
    # Accepted by OpenAI's Decisions endpoint (POST /v1/decisions) — the "quick"
    # pathway of llm.service.decisions_service. GPT-6 Luna only, today.
    supports_decisions_api: bool = False
    input_modalities: tuple[str, ...] = ("text",)
    output_modalities: tuple[str, ...] = ("text",)
    context_window: int = 128_000
    max_output_tokens: int = 16_384
    input_price: Decimal | None = None
    cached_input_price: Decimal | None = None
    cache_write_price: Decimal | None = None
    cache_write_1h_price: Decimal | None = None
    output_price: Decimal | None = None
    # Some providers price the entire request at a higher rate once its input
    # crosses a threshold. The corresponding long-context fields hold that band.
    long_context_threshold: int | None = None
    long_context_input_price: Decimal | None = None
    long_context_cached_input_price: Decimal | None = None
    long_context_cache_write_price: Decimal | None = None
    long_context_cache_write_1h_price: Decimal | None = None
    long_context_output_price: Decimal | None = None
    # Show the long-context band in user-facing prices and tiers. For models
    # whose threshold sits below our typical context size (Haiku 5.5: 100K),
    # the base band would understate what most requests actually cost.
    display_long_context_price: bool = False
    price_changes: tuple[PriceChange, ...] = ()

    @property
    def display_input_price(self) -> Decimal | None:
        if self.display_long_context_price and self.long_context_input_price is not None:
            return self.long_context_input_price
        return self.input_price

    @property
    def display_output_price(self) -> Decimal | None:
        if self.display_long_context_price and self.long_context_output_price is not None:
            return self.long_context_output_price
        return self.output_price

    @property
    def supports_thinking(self) -> bool:
        return bool(self.reasoning_levels)

    @property
    def supports_max_effort(self) -> bool:
        """Backward-compatible capability accessor."""
        return "max" in self.reasoning_levels

    @property
    def supports_vision(self) -> bool:
        return "image" in self.input_modalities

    @property
    def capability_stars(self) -> int:
        """Manual picker stars, falling back to a price-derived rating."""
        if self.stars is not None:
            return self.stars
        price = self.display_input_price
        if price is None:
            base = 3
        elif price <= Decimal("0.50"):
            base = 1
        elif price <= Decimal("1.50"):
            base = 2
        elif price < Decimal("5.00"):
            base = 3
        else:
            base = 4
        return min(base + (1 if self.flagship else 0), 5)

    @property
    def tiers(self) -> frozenset[str]:
        """Every performance category the model belongs to (may overlap)."""
        result: set[str] = set()
        price = self.display_input_price
        if price is not None and price < Decimal("0.50"):
            result.add(TIER_CHEAP)
        star_tier = _STARS_TO_TIER.get(self.capability_stars)
        if star_tier:
            result.add(star_tier)
        return frozenset(result)

    @property
    def tier(self) -> str:
        """Highest-ranked category, for ordinal consumers and display."""
        if not self.tiers:
            return TIER_STANDARD
        return max(self.tiers, key=TIER_ORDER.__getitem__)


_GPT56_LEVELS = ("none", "low", "medium", "high", "xhigh", "max")
_MULTIMODAL = ("text", "image", "pdf")

# Keyed only by the models that may appear in the curated picker. Retired IDs
# are forwarded by MODEL_REPLACEMENTS so stored preferences resolve to a live
# model without putting retired models back into the allow-list.
_MODELS: dict[str, ModelInfo] = {
    # OpenAI
    "openai/gpt-6.2-astra": ModelInfo(
        display_name="GPT-6.2 Astra", provider="openai", api_model="gpt-6.2-astra",
        stars=5, flagship=True,
        # No "none" (or "minimal") effort, unlike the GPT-5.6 family. OpenAI
        # states no default for 6.2 and recommends starting at medium. Cache
        # reads are 0.05x input (GPT-6 Astra: 0.1x).
        reasoning_levels=("low", "medium", "high", "xhigh", "max"),
        default_reasoning_level="medium",
        uses_responses_api=True, input_modalities=_MULTIMODAL,
        context_window=1_050_000, max_output_tokens=128_000,
        input_price=Decimal("8.00"), cached_input_price=Decimal("0.40"),
        cache_write_price=Decimal("10.00"), output_price=Decimal("40.00"),
        long_context_threshold=272_000,
        long_context_input_price=Decimal("16.00"),
        long_context_cached_input_price=Decimal("0.80"),
        long_context_cache_write_price=Decimal("20.00"),
        long_context_output_price=Decimal("60.00"),
    ),
    "openai/gpt-6.2-sol": ModelInfo(
        display_name="GPT-6.2 Sol", provider="openai", api_model="gpt-6.2-sol",
        stars=4,
        # Like Astra, no "none" effort. Cache reads are 0.05x input, not 0.1x.
        # Same prices as GPT-6.1 Sol.
        reasoning_levels=("low", "medium", "high", "xhigh", "max"),
        default_reasoning_level="medium",
        uses_responses_api=True, input_modalities=_MULTIMODAL,
        context_window=1_050_000, max_output_tokens=128_000,
        input_price=Decimal("2.00"), cached_input_price=Decimal("0.10"),
        cache_write_price=Decimal("2.50"), output_price=Decimal("10.00"),
        long_context_threshold=272_000,
        long_context_input_price=Decimal("4.00"),
        long_context_cached_input_price=Decimal("0.20"),
        long_context_cache_write_price=Decimal("5.00"),
        long_context_output_price=Decimal("15.00"),
    ),
    "openai/gpt-6.1-terra": ModelInfo(
        display_name="GPT-6.1 Terra", provider="openai", api_model="gpt-6.1-terra",
        stars=3,
        # Keeps "none", unlike GPT-6.2 Sol. Cache reads are 0.05x input.
        reasoning_levels=_GPT56_LEVELS, default_reasoning_level="medium",
        uses_responses_api=True, input_modalities=_MULTIMODAL,
        context_window=1_050_000, max_output_tokens=128_000,
        input_price=Decimal("1.00"), cached_input_price=Decimal("0.05"),
        cache_write_price=Decimal("1.25"), output_price=Decimal("5.00"),
        long_context_threshold=272_000,
        long_context_input_price=Decimal("2.00"),
        long_context_cached_input_price=Decimal("0.10"),
        long_context_cache_write_price=Decimal("2.50"),
        long_context_output_price=Decimal("7.50"),
    ),
    "openai/gpt-6-luna": ModelInfo(
        display_name="GPT-6 Luna", provider="openai", api_model="gpt-6-luna",
        stars=2,
        # Product choice: high effort (provider default is medium; xhigh
        # benchmarks only marginally better at ~20% more tokens).
        reasoning_levels=_GPT56_LEVELS, default_reasoning_level="high",
        uses_responses_api=True, supports_decisions_api=True,
        input_modalities=_MULTIMODAL,
        context_window=1_050_000, max_output_tokens=128_000,
        input_price=Decimal("0.10"), cached_input_price=Decimal("0.01"),
        cache_write_price=Decimal("0.125"), output_price=Decimal("0.50"),
        long_context_threshold=272_000,
        long_context_input_price=Decimal("0.20"),
        long_context_cached_input_price=Decimal("0.02"),
        long_context_cache_write_price=Decimal("0.25"),
        long_context_output_price=Decimal("0.75"),
    ),
    # Anthropic
    "anthropic/claude-fable-5-2": ModelInfo(
        display_name="Claude Fable 5.2", provider="anthropic",
        api_model="claude-fable-5-2", stars=5, flagship=True,
        # Thinking is always on (no "off"); provider default effort is high.
        reasoning_levels=("low", "medium", "high", "xhigh", "max"),
        default_reasoning_level="high", thinking_mode="adaptive",
        token_estimate_factor=1.4,  # unmeasured; same tokenizer family
        # Released 2026-11-09: preserved thinking is enforced on every account.
        binds_thinking_to_prefix=True,
        input_modalities=_MULTIMODAL, context_window=1_000_000,
        max_output_tokens=128_000, input_price=Decimal("8.00"),
        # Anthropic prices Fable cache reads at 0.025x, not the usual 0.1x.
        cached_input_price=Decimal("0.20"), cache_write_price=Decimal("10.00"),
        cache_write_1h_price=Decimal("16.00"), output_price=Decimal("40.00"),
    ),
    "anthropic/claude-opus-5-5": ModelInfo(
        display_name="Claude Opus 5.5", provider="anthropic",
        api_model="claude-opus-5-5", stars=4,
        # Thinking is always on (no "off"); provider default effort is medium.
        reasoning_levels=("low", "medium", "high", "xhigh", "max"),
        default_reasoning_level="medium", thinking_mode="adaptive",
        token_estimate_factor=1.39,  # prod est/actual 0.72
        input_modalities=_MULTIMODAL, context_window=1_000_000,
        max_output_tokens=128_000, input_price=Decimal("4.00"),
        # Cache reads are 0.05x input, not the usual 0.1x.
        cached_input_price=Decimal("0.20"), cache_write_price=Decimal("5.00"),
        cache_write_1h_price=Decimal("8.00"), output_price=Decimal("20.00"),
    ),
    "anthropic/claude-sonnet-5-5": ModelInfo(
        display_name="Claude Sonnet 5.5", provider="anthropic",
        api_model="claude-sonnet-5-5", stars=3,
        # No "off": thinking.type "disabled" 400s (the lowest setting is
        # "between_tools", which we don't use). Provider default effort is high.
        reasoning_levels=("low", "medium", "high", "xhigh", "max"),
        default_reasoning_level="high", thinking_mode="adaptive",
        token_estimate_factor=1.45,  # prod est/actual 0.69
        input_modalities=_MULTIMODAL, context_window=1_000_000,
        max_output_tokens=128_000, input_price=Decimal("2.00"),
        # Cache reads are 0.05x input, not the usual 0.1x.
        cached_input_price=Decimal("0.10"), cache_write_price=Decimal("2.50"),
        cache_write_1h_price=Decimal("4.00"), output_price=Decimal("10.00"),
    ),
    "anthropic/claude-haiku-5-5": ModelInfo(
        display_name="Claude Haiku 5.5", provider="anthropic", api_model="claude-haiku-5-5",
        stars=2,
        # Thinking can be disabled at effort <= high. "off" sends disabled with
        # no effort (provider default medium), so it is always valid.
        reasoning_levels=("off", "low", "medium", "high", "xhigh", "max"),
        default_reasoning_level="medium", thinking_mode="adaptive",
        token_estimate_factor=1.4,  # unmeasured; same tokenizer family
        # Released 2026-10-07: preserved thinking is enforced on it.
        binds_thinking_to_prefix=True,
        input_modalities=_MULTIMODAL, context_window=1_000_000,
        max_output_tokens=128_000,
        # Two bands split at 100K prompt tokens. Most of our requests exceed
        # that, so display and tiers use the >100K band.
        input_price=Decimal("0.10"), cached_input_price=Decimal("0.01"),
        cache_write_price=Decimal("0.125"), cache_write_1h_price=Decimal("0.20"),
        output_price=Decimal("0.50"),
        long_context_threshold=100_000,
        long_context_input_price=Decimal("0.50"),
        long_context_cached_input_price=Decimal("0.05"),
        long_context_cache_write_price=Decimal("0.625"),
        long_context_cache_write_1h_price=Decimal("1.00"),
        long_context_output_price=Decimal("2.50"),
        display_long_context_price=True,
    ),
    # Google Gemini
    "gemini/gemini-4-carbon": ModelInfo(
        display_name="Gemini 4 Carbon", provider="google_genai",
        api_model="gemini-4-carbon", stars=5, flagship=True,
        # Same request schema as Argon: no off/minimal, provider default medium,
        # one 1M window shared by input and output.
        reasoning_levels=("low", "medium", "high"), default_reasoning_level="medium",
        input_modalities=_MULTIMODAL, context_window=1_048_576,
        max_output_tokens=65_536,
        # Carbon thinks longer per turn than Argon; Google's guidance is a
        # client timeout of at least 15 minutes.
        request_timeout_seconds=900,
        warning=ModelWarning(
            summary="Gemini 4 Carbon can be slow",
            detail=(
                "Gemini 4 Carbon has sometimes been very slow to reply in Wilfred. Large "
                "requests regularly take 5–10 minutes, so we allow up to 10 minutes "
                "before timing out. If you find yourself waiting too long, or it times "
                "out repeatedly, consider switching to another model."
            ),
            icon="clock",
        ),
        # Introductory pricing through 2026-11-30; no long-context band.
        input_price=Decimal("2.00"), cached_input_price=Decimal("0.10"),
        output_price=Decimal("10.00"),
        price_changes=(PriceChange(
            starts_on=date(2026, 12, 1), input_price=Decimal("4.00"),
            cached_input_price=Decimal("0.20"), cache_write_price=None,
            cache_write_1h_price=None, output_price=Decimal("20.00"),
        ),),
    ),
    "gemini/gemini-4-argon": ModelInfo(
        display_name="Gemini 4 Argon", provider="google_genai",
        # One flagship per vendor: Carbon is Google's. Argon stays beside it
        # at 4 stars.
        api_model="gemini-4-argon", stars=4,
        # No off/minimal; provider default is medium. The 1M window is shared
        # by input and output.
        reasoning_levels=("low", "medium", "high"), default_reasoning_level="medium",
        input_modalities=_MULTIMODAL, context_window=1_048_576,
        max_output_tokens=65_536,
        # Requests of 150-200k tokens average ~400 s per round in prod; 300 s cut
        # off 10 of 132 turns in the 14 days to 2026-10-29 (WILFRED-9M).
        request_timeout_seconds=600,
        warning=ModelWarning(
            summary="Gemini 4 Argon can be slow",
            detail=(
                "Gemini 4 Argon has sometimes been very slow to reply in Wilfred. Large "
                "requests regularly take 5–10 minutes, so we allow up to 10 minutes "
                "before timing out. If you find yourself waiting too long, or it times "
                "out repeatedly, consider switching to another model."
            ),
            icon="clock",
        ),
        # Introductory pricing through 2026-11-30; no long-context band.
        input_price=Decimal("2.00"), cached_input_price=Decimal("0.10"),
        output_price=Decimal("10.00"),
        price_changes=(PriceChange(
            starts_on=date(2026, 12, 1), input_price=Decimal("4.00"),
            cached_input_price=Decimal("0.20"), cache_write_price=None,
            cache_write_1h_price=None, output_price=Decimal("20.00"),
        ),),
    ),
    "gemini/gemini-4-neon": ModelInfo(
        display_name="Gemini 4 Neon", provider="google_genai",
        api_model="gemini-4-neon", stars=4,
        # A new line between Hydrogen and Carbon (Google names no predecessor,
        # so it retires nothing). Provider default is high. Google also offers
        # "xhigh", which the pinned langchain-google-genai cannot send (see
        # Hydrogen): add it with the SDK bump.
        reasoning_levels=("low", "medium", "high"), default_reasoning_level="high",
        input_modalities=_MULTIMODAL, context_window=1_048_576,
        max_output_tokens=65_536,
        request_timeout_seconds=600,  # same class as Argon until we have our own timings
        # Flat across the 1M window; implicit caching only (no cache writes).
        # Paid tier only.
        input_price=Decimal("3.00"), cached_input_price=Decimal("0.15"),
        output_price=Decimal("15.00"),
    ),
    "gemini/gemini-3.1-pro-preview": ModelInfo(
        display_name="Gemini 3.1 Pro Preview", provider="google_genai",
        api_model="gemini-3.1-pro-preview", stars=3,
        reasoning_levels=("low", "medium", "high"), default_reasoning_level="high",
        input_modalities=_MULTIMODAL, context_window=1_048_576,
        request_timeout_seconds=600,  # same class as Argon (WILFRED-9M)
        max_output_tokens=65_536, input_price=Decimal("2.00"),
        cached_input_price=Decimal("0.20"), output_price=Decimal("12.00"),
        long_context_threshold=200_000,
        long_context_input_price=Decimal("4.00"),
        long_context_cached_input_price=Decimal("0.40"),
        long_context_output_price=Decimal("18.00"),
    ),
    "gemini/gemini-4-hydrogen": ModelInfo(
        display_name="Gemini 4 Hydrogen", provider="google_genai",
        api_model="gemini-4-hydrogen", stars=3,
        # The Flash line's successor (Google: "recommended upgrade from Gemini
        # 3.8 Flash"). No minimal; provider default is high. Google also offers
        # "xhigh", which the pinned langchain-google-genai cannot send (its
        # thinking level is a Literal up to "high"): add it with the SDK bump.
        # Sampling parameters (temperature, top_p, top_k) are ignored.
        reasoning_levels=("low", "medium", "high"), default_reasoning_level="high",
        input_modalities=_MULTIMODAL, context_window=1_048_576,
        max_output_tokens=65_536,
        request_timeout_seconds=300,
        # Flat across the 1M window; implicit caching only (no cache writes).
        input_price=Decimal("1.50"), cached_input_price=Decimal("0.075"),
        output_price=Decimal("7.50"),
    ),
    "gemini/gemini-3.5-flash-lite": ModelInfo(
        display_name="Gemini 3.5 Flash-Lite", provider="google_genai",
        api_model="gemini-3.5-flash-lite", stars=1,
        reasoning_levels=("minimal", "low", "medium", "high"),
        default_reasoning_level="minimal", input_modalities=_MULTIMODAL,
        request_timeout_seconds=120,
        context_window=1_048_576, max_output_tokens=65_536,
        input_price=Decimal("0.30"), cached_input_price=Decimal("0.03"),
        output_price=Decimal("2.50"),
    ),
}


# Forwarding for retired models. To retire a model: delete its _MODELS entry and
# add one row here pointing at its successor. Rows are never repointed — lookups
# follow the chain (A → B, later B → C, so A resolves to C). To un-retire a
# model, delete its own row here.
#
# One live model per line: when a newer generation of the SAME line ships
# (Fable 5.1 → 5.2, GPT-6 Sol → 6.1 Sol, Gemini 3.8 Flash → Gemini 4 Hydrogen:
# the vendor's named upgrade counts, whatever the line is now called), the older
# one is retired and forwarded.
# A different line is never a successor (Gemini 3.1 Pro stays next to Gemini 4;
# Sonnet never forwards to Opus).
#
# Every time a model is added or retired, update llm/model_benchmarks.py too:
# look up the new model's real scores and delete the retired model's rows (a
# model a source has not measured stays unranked there; see that module's
# docstring).
MODEL_REPLACEMENTS: dict[str, str] = {
    "openai/gpt-5.5": "openai/gpt-5.6-sol",
    "openai/gpt-5.4": "openai/gpt-5.6-terra",
    "openai/gpt-5.4-mini": "openai/gpt-5.6-luna",
    "openai/gpt-5.6-luna": "openai/gpt-6-luna",
    "openai/gpt-5.6-sol": "openai/gpt-6-sol",
    "openai/gpt-6-sol": "openai/gpt-6.1-sol",
    "openai/gpt-6.1-sol": "openai/gpt-6.2-sol",
    "openai/gpt-6-astra": "openai/gpt-6.2-astra",
    "openai/gpt-5.6-terra": "openai/gpt-6.1-terra",
    # OpenAI's small tier: Luna is cheaper per token than Nano was.
    "openai/gpt-5.4-nano": "openai/gpt-6-luna",
    "anthropic/claude-opus-4-7": "anthropic/claude-opus-5",
    "anthropic/claude-opus-4-6": "anthropic/claude-opus-5-5",
    "anthropic/claude-opus-4-8": "anthropic/claude-opus-5-5",
    "anthropic/claude-opus-5": "anthropic/claude-opus-5-5",
    "anthropic/claude-sonnet-4-6": "anthropic/claude-sonnet-5",
    "anthropic/claude-sonnet-5": "anthropic/claude-sonnet-5-5",
    "anthropic/claude-haiku-4-5": "anthropic/claude-haiku-5-5",
    "anthropic/claude-fable-5": "anthropic/claude-fable-5-1",
    "anthropic/claude-fable-5-1": "anthropic/claude-fable-5-2",
    "gemini/gemini-3.5-flash": "gemini/gemini-3.7-flash",
    "gemini/gemini-3.7-flash": "gemini/gemini-3.8-flash",
    "gemini/gemini-3.8-flash": "gemini/gemini-4-hydrogen",
    "gemini/gemini-3.1-flash-lite": "gemini/gemini-3.5-flash-lite",
}

_PROVIDER_PREFIXES = ("openai/", "anthropic/", "gemini/")


def _with_inferred_prefix(model_id: str) -> str:
    if "/" in model_id:
        return model_id
    if model_id.startswith(("gpt-", "o1", "o3", "o4")):
        return f"openai/{model_id}"
    if model_id.startswith("claude-"):
        return f"anthropic/{model_id}"
    if model_id.startswith("gemini-"):
        return f"gemini/{model_id}"
    return model_id


def canonical_model_id(model_id: str | None) -> str | None:
    """Return the current canonical ID for a registered or retired model."""
    if not model_id:
        return None
    candidate = _with_inferred_prefix(model_id.strip())
    seen: set[str] = set()
    while candidate in MODEL_REPLACEMENTS:
        if candidate in seen:  # a cycle would otherwise loop forever
            return None
        seen.add(candidate)
        candidate = MODEL_REPLACEMENTS[candidate]
    return candidate if candidate in _MODELS else None


def normalize_model_ids(model_ids: list[str]) -> list[str]:
    """Canonicalize, de-duplicate, and drop unknown IDs while preserving order."""
    result: list[str] = []
    for model_id in model_ids:
        canonical = canonical_model_id(model_id)
        if canonical and canonical not in result:
            result.append(canonical)
    return result


def get_model_info(model_id: str) -> ModelInfo | None:
    key = canonical_model_id(model_id)
    return _MODELS.get(key) if key else None


def get_registered_model_ids() -> list[str]:
    return list(_MODELS)


def all_reasoning_levels() -> frozenset[str]:
    """Every reasoning level some registered model offers (provider values)."""
    return frozenset(level for info in _MODELS.values() for level in info.reasoning_levels)


def get_model_tier(model_id: str) -> str | None:
    info = get_model_info(model_id)
    return info.tier if info else None


def get_models_by_tier(tier: str) -> list[str]:
    return [mid for mid, info in _MODELS.items() if tier in info.tiers]


def model_fits_slot(model_id: str, slot: str) -> bool:
    """Whether the model suits a slot (cheap by price, others by stars).

    A preference for automatic picks only: an admin may set any allowed model
    as any slot or feature default.
    """
    info = get_model_info(model_id)
    if info is None:
        return False
    if slot == "cheap":
        return TIER_CHEAP in info.tiers
    floor = SLOT_MIN_STARS.get(slot)
    return floor is None or info.capability_stars >= floor


def get_models_for_slot(slot: str, allowed_models: list[str] | None = None) -> list[str]:
    candidates = normalize_model_ids(allowed_models) if allowed_models else list(_MODELS)
    return [m for m in candidates if model_fits_slot(m, slot)]


__all__ = [
    "ModelInfo", "PriceChange", "MODEL_REPLACEMENTS",
    "TIER_CHEAP", "TIER_MEDIUM", "TIER_STANDARD", "TIER_FLAGSHIP", "TIER_ORDER",
    "SLOT_MIN_STARS", "canonical_model_id", "normalize_model_ids",
    "get_model_info", "get_registered_model_ids", "get_model_tier",
    "get_models_by_tier", "model_fits_slot", "get_models_for_slot",
]
