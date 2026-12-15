"""Model pricing data and cost calculation.

Maps model names to per-1M-token prices and provides helpers to compute
the USD cost of a single LLM call.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Optional, Tuple

from llm.model_registry import get_model_info

_ONE_MILLION = Decimal("1000000")


def _effective_prices(
    model: str,
    *,
    input_tokens: int | None = None,
    as_of: date | None = None,
) -> tuple[Decimal, Decimal, Decimal, Decimal | None, Decimal] | None:
    """Resolve dated and long-context pricing for one request."""
    info = get_model_info(model)
    if info is None or info.input_price is None:
        return None

    effective_date = as_of or date.today()
    inp = info.input_price
    cached = info.cached_input_price or Decimal("0")
    write = info.cache_write_price or inp
    write_1h = info.cache_write_1h_price
    out = info.output_price or Decimal("0")

    for change in sorted(info.price_changes, key=lambda item: item.starts_on):
        if change.starts_on > effective_date:
            break
        inp = change.input_price
        cached = change.cached_input_price
        write = change.cache_write_price or inp
        write_1h = change.cache_write_1h_price
        out = change.output_price

    if (
        input_tokens is not None
        and info.long_context_threshold is not None
        and input_tokens > info.long_context_threshold
    ):
        inp = info.long_context_input_price or inp
        cached = info.long_context_cached_input_price or cached
        write = info.long_context_cache_write_price or inp
        write_1h = info.long_context_cache_write_1h_price
        out = info.long_context_output_price or out

    return inp, cached, write, write_1h, out


def get_model_pricing(
    model: str,
    input_tokens: int | None = None,
    *,
    as_of: date | None = None,
) -> Optional[Tuple[Decimal, Decimal, Decimal, Decimal]]:
    """Return effective ``(input, cached, cache_write, output)`` prices per 1M."""
    prices = _effective_prices(model, input_tokens=input_tokens, as_of=as_of)
    if prices is None:
        return None
    inp, cached, write, _write_1h, out = prices
    return inp, cached, write, out


def get_display_pricing(
    model: str,
) -> Optional[Tuple[Decimal, Decimal, Decimal, Decimal]]:
    """User-facing ``(input, cached, cache_write, output)`` prices per 1M.

    The long-context band for models flagged ``display_long_context_price``,
    otherwise the base band; dated price changes apply either way.
    """
    info = get_model_info(model)
    if (
        info is not None
        and info.display_long_context_price
        and info.long_context_threshold is not None
    ):
        return get_model_pricing(model, input_tokens=info.long_context_threshold + 1)
    return get_model_pricing(model)


def calculate_cost(
    model: str,
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    cached_input_tokens: Optional[int] = None,
    cache_write_tokens: Optional[int] = None,
    *,
    cache_write_1h_tokens: Optional[int] = None,
    as_of: date | None = None,
) -> Optional[Decimal]:
    """Compute the USD cost of a call, or *None* if pricing is unknown.

    Handles partial data gracefully: missing token counts are treated as 0.

    ``cache_write_1h_tokens`` is the 1h-TTL portion of ``cache_write_tokens``
    (Anthropic bills 1h writes at 2x input vs 1.25x for 5m writes). When the
    breakdown is absent — or the model has no 1h rate configured — all cache
    writes bill at the 5m rate, matching the pre-breakdown behavior.
    """
    prices = _effective_prices(model, input_tokens=input_tokens, as_of=as_of)
    if prices is None:
        return None

    inp_price, cached_price, write_price, write_1h_configured, out_price = prices
    inp = Decimal(input_tokens or 0)
    out = Decimal(output_tokens or 0)
    cached = Decimal(cached_input_tokens or 0)
    written = Decimal(cache_write_tokens or 0)

    written_1h = Decimal(0)
    write_1h_price = Decimal(0)
    if cache_write_1h_tokens and write_1h_configured is not None:
        # Clamp to the total write count in case of inconsistent data.
        written_1h = min(Decimal(cache_write_1h_tokens), written)
        write_1h_price = write_1h_configured
    written_5m = written - written_1h

    # Cache reads and writes are subsets of input tokens, each billed at
    # their own rate.  The remainder is regular input.
    regular_input = inp - cached - written
    cost = (
        regular_input * inp_price / _ONE_MILLION
        + written_5m * write_price / _ONE_MILLION
        + written_1h * write_1h_price / _ONE_MILLION
        + cached * cached_price / _ONE_MILLION
        + out * out_price / _ONE_MILLION
    )
    return cost


def calculate_transcription_cost(
    model: str,
    audio_duration_seconds: float,
    *,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
) -> Optional[Decimal]:
    """Compute the USD cost of a transcription call.

    Uses token-based billing only when the caller supplies both
    ``input_tokens`` and ``output_tokens`` AND the model has per-token prices
    configured. The current models (``gpt-transcribe``,
    ``gpt-live-transcribe``) bill per minute and report ``usage`` as a
    duration, so they take the per-minute path:
    ``audio_duration_seconds * price_per_minute``. Retired IDs are priced as
    their successor.

    Returns *None* for unknown models or when neither pricing path is
    configured.
    """
    from llm.transcription_registry import get_transcription_model_info

    info = get_transcription_model_info(model)
    if info is None:
        return None

    # Token-based path: both tokens and both rates present.
    if (
        input_tokens is not None
        and output_tokens is not None
        and info.input_price_per_1m_tokens is not None
        and info.output_price_per_1m_tokens is not None
    ):
        inp = Decimal(input_tokens) * info.input_price_per_1m_tokens / _ONE_MILLION
        out = Decimal(output_tokens) * info.output_price_per_1m_tokens / _ONE_MILLION
        return inp + out

    # Duration fallback.
    if info.price_per_minute is None:
        return None
    minutes = Decimal(str(audio_duration_seconds)) / Decimal("60")
    return info.price_per_minute * minutes


def calculate_image_generation_cost(
    model: str,
    n_images: int = 1,
    *,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    image_size: Optional[str] = None,
) -> Optional[Decimal]:
    """Compute the USD cost of an image-generation call, or *None* if unknown.

    ``image_size`` (``"2K"``, ``"4K"`` ...) selects the model's per-size price
    when it has one; without it, or for a size the model doesn't list, the
    flat 1K ``price_per_image`` applies.

    Prefers the flat per-image price when the model defines one — Gemini's
    "Nano Banana" family bills a fixed amount per generated image, so
    ``price_per_image * n_images`` is exact. Falls back to token-based billing
    (input tokens + image-output tokens) for models that report ``usage``
    (e.g. OpenAI ``gpt-image-*``).

    Returns *None* for unknown models or when neither pricing path is
    configured (so the call is still logged, just without a cost).
    """
    from llm.image_generation_registry import get_image_generation_model_info

    info = get_image_generation_model_info(model)
    if info is None:
        return None

    # Per-size path: larger outputs carry more image tokens.
    if image_size and image_size in info.price_per_image_by_size:
        return info.price_per_image_by_size[image_size] * Decimal(n_images)

    # Per-image path (exact for flat-priced models).
    if info.price_per_image is not None:
        return info.price_per_image * Decimal(n_images)

    # Token-based path: both token counts and both rates present.
    if (
        input_tokens is not None
        and output_tokens is not None
        and info.input_price_per_1m_tokens is not None
        and info.output_image_price_per_1m_tokens is not None
    ):
        inp = Decimal(input_tokens) * info.input_price_per_1m_tokens / _ONE_MILLION
        out = Decimal(output_tokens) * info.output_image_price_per_1m_tokens / _ONE_MILLION
        return inp + out

    return None


def calculate_decisions_cost(
    model: str,
    input_tokens: Optional[int],
    cached_input_tokens: Optional[int] = None,
    cache_write_tokens: Optional[int] = None,
) -> Optional[Decimal]:
    """Compute the USD cost of one Decisions endpoint call, or *None* if unknown.

    The endpoint bills input only (its ``output_tokens`` is always 0), so this is
    ``calculate_cost`` with no output: the model's registry input, cached-input
    and cache-write rates apply, long-context band included. OpenAI has not
    published a separate cache-read rate for the endpoint; the chat rate stands
    in until it does.
    """
    if input_tokens is None:
        return None
    return calculate_cost(model, input_tokens, 0, cached_input_tokens, cache_write_tokens)


__all__ = [
    "get_model_pricing",
    "calculate_cost",
    "calculate_transcription_cost",
    "calculate_image_generation_cost",
    "calculate_decisions_cost",
]
