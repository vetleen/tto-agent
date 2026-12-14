"""Third-party benchmark scores for the models in the registry.

Feeds the "What model should I pick?" guide. One score per (model, effort)
where the source publishes one — a model's effort variants are separate rows.

Rules for adding a score: it must appear on the benchmark's ``source_url``
(no estimates, no reading values off a different leaderboard); keep the
source's own name for the variant in ``source_label``. ``effort`` is our
reasoning level (see ``ModelInfo.reasoning_levels``; "none"/"off" = thinking
disabled) or None when the source doesn't state it. A registry model with no
row is reported by ``missing_models``.

Our practice when the registry changes (do this EVERY time a model is added or
retired, see ``MODEL_REPLACEMENTS``):

1. Check every benchmark's source for the new model's real scores and add them.
2. A model the source has not measured stays unranked on that benchmark. A
   score measured on another model is never shown for it, a retired
   predecessor included (we tried such stand-ins until 2026-11-14).
3. Delete a retired model's rows outright.
4. Re-check the sources for every model ``missing_models`` reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from llm.model_registry import canonical_model_id, get_registered_model_ids

BENCHMARK_GDPVAL = "gdpval_aa"
BENCHMARK_ARENA_BUSINESS = "arena_business"
BENCHMARK_GDP_PDF = "gdp_pdf"
BENCHMARK_LIVEBENCH_IF = "livebench_if"
BENCHMARK_OMNISCIENCE = "omniscience_hallucination"
BENCHMARK_RESPONSE_TIME = "response_time_100k"


@dataclass(frozen=True)
class BenchmarkScore:
    model_id: str
    effort: str | None
    score: float
    source_label: str
    # Half-width of the 95% CI, when the source publishes one.
    ci: float | None = None
    # True when the model's own vendor produced the number (incl. a
    # vendor-run leaderboard scoring its own model).
    self_reported: bool = False
    note: str | None = None


@dataclass(frozen=True)
class Benchmark:
    key: str
    name: str
    # Plain-language heading and the question the benchmark answers, for
    # users who don't know the benchmark by name.
    title: str
    question: str
    metric: str
    description: str
    source_url: str
    # Date the source's data is current to (the page's own date when it
    # states one, otherwise the day we fetched it).
    as_of: date
    scores: tuple[BenchmarkScore, ...]
    higher_is_better: bool = True
    caveat: str | None = None
    # How the guide formats and scales scores: "elo" (relative, no zero),
    # "percent" (0-100, shown with %), "score" (0-100, shown bare),
    # "seconds" (a duration, lower is better; bars relative to the fastest).
    scale: str = "elo"


def _row(model_id, effort, score, source_label, ci=None, note=None):
    return BenchmarkScore(model_id, effort, score, source_label, ci=ci, note=note)


# Artificial Analysis rows are parsed from the model data embedded in
# artificialanalysis.ai pages (the model object's gdpval, gdpPdfAllPass and
# omniscienceHallucinationRate); source_label is AA's slug. Every AA row of
# the three benchmarks below was re-read from one snapshot of each slug's
# /models/<slug> page on 2026-12-14, when GPT-6.3 Astra was added and Gemini 4
# Argon retired (GDP.pdf and Omniscience had not moved since 2026-11-22;
# every GDPval Elo had, by 1 to 5 points). A
# metric the page no longer shows keeps its earlier value (Omniscience:
# Gemini 3.1 Pro). GDPval Elo is relative and drifts as AA adds
# models, so all GDPval rows are re-read together from one snapshot whenever a
# model is added. Unsuffixed OpenAI/Anthropic slugs are the max-effort runs;
# unsuffixed Gemini slugs are "high", except gemini-4-hydrogen and
# gemini-4-neon, which are the xhigh runs (a level we do not offer yet, so
# they have no row). GDPval coverage on 2026-12-14: none for GPT-6.3 Astra,
# Neon or Hydrogen, GPT-6.2 Sol at max only, Carbon at high only.
_AA_SCORES = {
    BENCHMARK_GDPVAL: (
        _row("openai/gpt-6.2-sol", "max", 1549, "gpt-6-2-sol"),
        _row("openai/gpt-6.1-terra", "none", 1291, "gpt-6-1-terra-non-reasoning"),
        _row("openai/gpt-6.1-terra", "low", 1207, "gpt-6-1-terra-low"),
        _row("openai/gpt-6.1-terra", "medium", 1327, "gpt-6-1-terra-medium"),
        _row("openai/gpt-6.1-terra", "high", 1354, "gpt-6-1-terra-high"),
        _row("openai/gpt-6.1-terra", "xhigh", 1417, "gpt-6-1-terra-xhigh"),
        _row("openai/gpt-6.1-terra", "max", 1476, "gpt-6-1-terra"),
        _row("openai/gpt-6-luna", "none", 1056, "gpt-6-luna-non-reasoning"),
        _row("openai/gpt-6-luna", "low", 1043, "gpt-6-luna-low"),
        _row("openai/gpt-6-luna", "medium", 1274, "gpt-6-luna-medium"),
        _row("openai/gpt-6-luna", "high", 1353, "gpt-6-luna-high"),
        _row("openai/gpt-6-luna", "xhigh", 1378, "gpt-6-luna-xhigh"),
        _row("openai/gpt-6-luna", "max", 1446, "gpt-6-luna"),
        _row("anthropic/claude-fable-5-2", "low", 1548, "claude-fable-5-2-low"),
        _row("anthropic/claude-fable-5-2", "medium", 1595, "claude-fable-5-2-medium"),
        _row("anthropic/claude-fable-5-2", "high", 1719, "claude-fable-5-2-high"),
        _row("anthropic/claude-fable-5-2", "xhigh", 1754, "claude-fable-5-2-xhigh"),
        _row("anthropic/claude-fable-5-2", "max", 1833, "claude-fable-5-2"),
        _row("anthropic/claude-opus-5-5", "low", 1242, "claude-opus-5-5-low"),
        _row("anthropic/claude-opus-5-5", "medium", 1592, "claude-opus-5-5-medium"),
        _row("anthropic/claude-opus-5-5", "high", 1710, "claude-opus-5-5-high"),
        _row("anthropic/claude-opus-5-5", "xhigh", 1839, "claude-opus-5-5-xhigh"),
        _row("anthropic/claude-opus-5-5", "max", 1866, "claude-opus-5-5"),
        _row("anthropic/claude-sonnet-5-5", "low", 1185, "claude-sonnet-5-5-low"),
        _row("anthropic/claude-sonnet-5-5", "medium", 1329, "claude-sonnet-5-5-medium"),
        _row("anthropic/claude-sonnet-5-5", "high", 1552, "claude-sonnet-5-5-high"),
        _row("anthropic/claude-sonnet-5-5", "xhigh", 1745, "claude-sonnet-5-5-xhigh"),
        _row("anthropic/claude-sonnet-5-5", "max", 1838, "claude-sonnet-5-5"),
        _row("anthropic/claude-haiku-5-5", "low", 1133, "claude-haiku-5-5-low"),
        _row("anthropic/claude-haiku-5-5", "medium", 1286, "claude-haiku-5-5-medium"),
        _row("anthropic/claude-haiku-5-5", "high", 1427, "claude-haiku-5-5-high"),
        _row("anthropic/claude-haiku-5-5", "xhigh", 1523, "claude-haiku-5-5-xhigh"),
        _row("anthropic/claude-haiku-5-5", "max", 1629, "claude-haiku-5-5"),
        _row("gemini/gemini-4-carbon", "high", 1733, "gemini-4-carbon"),
        _row("gemini/gemini-3.1-pro-preview", None, 801, "gemini-3-1-pro-preview"),
        _row("gemini/gemini-3.5-flash-lite", None, 998, "gemini-3-5-flash-lite"),
    ),
    BENCHMARK_GDP_PDF: (
        _row("openai/gpt-6.3-astra", "low", 33.4, "gpt-6-3-astra-low"),
        _row("openai/gpt-6.3-astra", "medium", 32.4, "gpt-6-3-astra-medium"),
        _row("openai/gpt-6.3-astra", "high", 32.0, "gpt-6-3-astra-high"),
        _row("openai/gpt-6.3-astra", "xhigh", 33.2, "gpt-6-3-astra-xhigh"),
        _row("openai/gpt-6.3-astra", "max", 31.6, "gpt-6-3-astra"),
        _row("openai/gpt-6.2-sol", "low", 28.6, "gpt-6-2-sol-low"),
        _row("openai/gpt-6.2-sol", "medium", 29.2, "gpt-6-2-sol-medium"),
        _row("openai/gpt-6.2-sol", "high", 28.8, "gpt-6-2-sol-high"),
        _row("openai/gpt-6.2-sol", "xhigh", 28.4, "gpt-6-2-sol-xhigh"),
        _row("openai/gpt-6.2-sol", "max", 30.0, "gpt-6-2-sol"),
        _row("openai/gpt-6.1-terra", "none", 23.2, "gpt-6-1-terra-non-reasoning"),
        _row("openai/gpt-6.1-terra", "low", 25.6, "gpt-6-1-terra-low"),
        _row("openai/gpt-6.1-terra", "medium", 28.4, "gpt-6-1-terra-medium"),
        _row("openai/gpt-6.1-terra", "high", 28.0, "gpt-6-1-terra-high"),
        _row("openai/gpt-6.1-terra", "xhigh", 26.6, "gpt-6-1-terra-xhigh"),
        _row("openai/gpt-6.1-terra", "max", 28.6, "gpt-6-1-terra"),
        _row("openai/gpt-6-luna", "none", 5.8, "gpt-6-luna-non-reasoning"),
        _row("openai/gpt-6-luna", "low", 9.0, "gpt-6-luna-low"),
        _row("openai/gpt-6-luna", "medium", 13.8, "gpt-6-luna-medium"),
        _row("openai/gpt-6-luna", "high", 18.2, "gpt-6-luna-high"),
        _row("openai/gpt-6-luna", "xhigh", 18.6, "gpt-6-luna-xhigh"),
        _row("openai/gpt-6-luna", "max", 22.8, "gpt-6-luna"),
        _row("anthropic/claude-fable-5-2", "low", 26.8, "claude-fable-5-2-low"),
        _row("anthropic/claude-fable-5-2", "medium", 23.8, "claude-fable-5-2-medium"),
        _row("anthropic/claude-fable-5-2", "high", 21.8, "claude-fable-5-2-high"),
        _row("anthropic/claude-fable-5-2", "xhigh", 21.4, "claude-fable-5-2-xhigh"),
        _row("anthropic/claude-fable-5-2", "max", 24.2, "claude-fable-5-2"),
        _row("anthropic/claude-opus-5-5", "low", 25.6, "claude-opus-5-5-low"),
        _row("anthropic/claude-opus-5-5", "medium", 25.6, "claude-opus-5-5-medium"),
        _row("anthropic/claude-opus-5-5", "high", 28.8, "claude-opus-5-5-high"),
        _row("anthropic/claude-opus-5-5", "xhigh", 26.6, "claude-opus-5-5-xhigh"),
        _row("anthropic/claude-opus-5-5", "max", 26.2, "claude-opus-5-5"),
        _row("anthropic/claude-sonnet-5-5", "low", 16.0, "claude-sonnet-5-5-low"),
        _row("anthropic/claude-sonnet-5-5", "medium", 20.2, "claude-sonnet-5-5-medium"),
        _row("anthropic/claude-sonnet-5-5", "high", 25.2, "claude-sonnet-5-5-high"),
        _row("anthropic/claude-sonnet-5-5", "xhigh", 24.6, "claude-sonnet-5-5-xhigh"),
        _row("anthropic/claude-sonnet-5-5", "max", 25.8, "claude-sonnet-5-5"),
        _row("anthropic/claude-haiku-5-5", "low", 11.2, "claude-haiku-5-5-low"),
        _row("anthropic/claude-haiku-5-5", "medium", 15.2, "claude-haiku-5-5-medium"),
        _row("anthropic/claude-haiku-5-5", "high", 17.2, "claude-haiku-5-5-high"),
        _row("anthropic/claude-haiku-5-5", "xhigh", 18.2, "claude-haiku-5-5-xhigh"),
        _row("anthropic/claude-haiku-5-5", "max", 20.8, "claude-haiku-5-5"),
        _row("gemini/gemini-4-carbon", "low", 28.6, "gemini-4-carbon-low"),
        _row("gemini/gemini-4-carbon", "medium", 29.6, "gemini-4-carbon-medium"),
        _row("gemini/gemini-4-carbon", "high", 28.4, "gemini-4-carbon"),
        _row("gemini/gemini-4-neon", "low", 31.4, "gemini-4-neon-low"),
        _row("gemini/gemini-4-neon", "medium", 32.8, "gemini-4-neon-medium"),
        _row("gemini/gemini-4-neon", "high", 33.4, "gemini-4-neon-high"),
        _row("gemini/gemini-3.1-pro-preview", None, 17.8, "gemini-3-1-pro-preview"),
        _row("gemini/gemini-4-hydrogen", "low", 28.2, "gemini-4-hydrogen-low"),
        _row("gemini/gemini-4-hydrogen", "medium", 32.8, "gemini-4-hydrogen-medium"),
        _row("gemini/gemini-4-hydrogen", "high", 30.0, "gemini-4-hydrogen-high"),
        _row("gemini/gemini-3.5-flash-lite", None, 13.6, "gemini-3-5-flash-lite"),
    ),
    BENCHMARK_OMNISCIENCE: (
        _row("openai/gpt-6.3-astra", "low", 51.2, "gpt-6-3-astra-low"),
        _row("openai/gpt-6.3-astra", "medium", 50.0, "gpt-6-3-astra-medium"),
        _row("openai/gpt-6.3-astra", "high", 53.0, "gpt-6-3-astra-high"),
        _row("openai/gpt-6.3-astra", "xhigh", 58.2, "gpt-6-3-astra-xhigh"),
        _row("openai/gpt-6.3-astra", "max", 64.0, "gpt-6-3-astra"),
        _row("openai/gpt-6.2-sol", "low", 65.8, "gpt-6-2-sol-low"),
        _row("openai/gpt-6.2-sol", "medium", 61.1, "gpt-6-2-sol-medium"),
        _row("openai/gpt-6.2-sol", "high", 60.0, "gpt-6-2-sol-high"),
        _row("openai/gpt-6.2-sol", "xhigh", 56.2, "gpt-6-2-sol-xhigh"),
        _row("openai/gpt-6.2-sol", "max", 55.4, "gpt-6-2-sol"),
        _row("openai/gpt-6.1-terra", "none", 77.1, "gpt-6-1-terra-non-reasoning"),
        _row("openai/gpt-6.1-terra", "low", 41.6, "gpt-6-1-terra-low"),
        _row("openai/gpt-6.1-terra", "medium", 39.6, "gpt-6-1-terra-medium"),
        _row("openai/gpt-6.1-terra", "high", 37.0, "gpt-6-1-terra-high"),
        _row("openai/gpt-6.1-terra", "xhigh", 36.8, "gpt-6-1-terra-xhigh"),
        _row("openai/gpt-6.1-terra", "max", 34.5, "gpt-6-1-terra"),
        _row("openai/gpt-6-luna", "none", 80.0, "gpt-6-luna-non-reasoning"),
        _row("openai/gpt-6-luna", "low", 84.8, "gpt-6-luna-low"),
        _row("openai/gpt-6-luna", "medium", 85.3, "gpt-6-luna-medium"),
        _row("openai/gpt-6-luna", "high", 84.9, "gpt-6-luna-high"),
        _row("openai/gpt-6-luna", "xhigh", 84.0, "gpt-6-luna-xhigh"),
        _row("openai/gpt-6-luna", "max", 79.3, "gpt-6-luna"),
        _row("anthropic/claude-fable-5-2", "low", 56.4, "claude-fable-5-2-low"),
        _row("anthropic/claude-fable-5-2", "medium", 58.5, "claude-fable-5-2-medium"),
        _row("anthropic/claude-fable-5-2", "high", 58.0, "claude-fable-5-2-high"),
        _row("anthropic/claude-fable-5-2", "xhigh", 60.4, "claude-fable-5-2-xhigh"),
        _row("anthropic/claude-fable-5-2", "max", 59.3, "claude-fable-5-2"),
        _row("anthropic/claude-opus-5-5", "low", 66.3, "claude-opus-5-5-low"),
        _row("anthropic/claude-opus-5-5", "medium", 66.9, "claude-opus-5-5-medium"),
        _row("anthropic/claude-opus-5-5", "high", 63.9, "claude-opus-5-5-high"),
        _row("anthropic/claude-opus-5-5", "xhigh", 65.0, "claude-opus-5-5-xhigh"),
        _row("anthropic/claude-opus-5-5", "max", 50.3, "claude-opus-5-5"),
        _row("anthropic/claude-sonnet-5-5", "low", 47.7, "claude-sonnet-5-5-low"),
        _row("anthropic/claude-sonnet-5-5", "medium", 50.0, "claude-sonnet-5-5-medium"),
        _row("anthropic/claude-sonnet-5-5", "high", 63.6, "claude-sonnet-5-5-high"),
        _row("anthropic/claude-sonnet-5-5", "xhigh", 61.7, "claude-sonnet-5-5-xhigh"),
        _row("anthropic/claude-sonnet-5-5", "max", 43.3, "claude-sonnet-5-5"),
        _row("anthropic/claude-haiku-5-5", "low", 40.5, "claude-haiku-5-5-low"),
        _row("anthropic/claude-haiku-5-5", "medium", 40.4, "claude-haiku-5-5-medium"),
        _row("anthropic/claude-haiku-5-5", "high", 38.9, "claude-haiku-5-5-high"),
        _row("anthropic/claude-haiku-5-5", "xhigh", 39.2, "claude-haiku-5-5-xhigh"),
        _row("anthropic/claude-haiku-5-5", "max", 34.2, "claude-haiku-5-5"),
        _row("gemini/gemini-4-carbon", "low", 19.8, "gemini-4-carbon-low"),
        _row("gemini/gemini-4-carbon", "medium", 4.2, "gemini-4-carbon-medium"),
        _row("gemini/gemini-4-carbon", "high", 11.4, "gemini-4-carbon"),
        _row("gemini/gemini-4-neon", "low", 18.8, "gemini-4-neon-low"),
        _row("gemini/gemini-4-neon", "medium", 16.2, "gemini-4-neon-medium"),
        _row("gemini/gemini-4-neon", "high", 13.9, "gemini-4-neon-high"),
        _row("gemini/gemini-3.1-pro-preview", None, 50.9, "gemini-3-1-pro-preview"),
        _row("gemini/gemini-4-hydrogen", "low", 18.8, "gemini-4-hydrogen-low"),
        _row("gemini/gemini-4-hydrogen", "medium", 12.5, "gemini-4-hydrogen-medium"),
        _row("gemini/gemini-4-hydrogen", "high", 8.7, "gemini-4-hydrogen-high"),
        _row("gemini/gemini-3.5-flash-lite", None, 26.7, "gemini-3-5-flash-lite"),
    ),
}

# LMArena rows are all read from one snapshot of the board ("Ranking updated
# Nov 22, 2026", 420 models; whole points; read 2026-12-14). The board page
# itself lists only the top 15, so each row is read from the model's own page
# under the board (its link there ends in a hash, <slug>-<4 chars>), which
# states its rank, score, +/- and votes in this category. LMArena rates one
# effort per model. Rows with fewer than 1,000 votes carry a "Preliminary"
# note. No row for GPT-6.3 Astra (not on the board yet), nor for Gemini 4 Neon
# and Hydrogen: the board's only entry for each is the xHigh run, a level we
# do not offer (until 2026-12-14 those two were listed here as "high").
_ARENA_SCORES = (
    _row(
        "openai/gpt-6.2-sol", "max", 1454, "gpt-6.2-sol-max", ci=20,
        note="Preliminary: only 923 votes so far.",
    ),
    _row("openai/gpt-6.1-terra", "max", 1459, "gpt-6.1-terra-max", ci=16),
    _row("openai/gpt-6-luna", "max", 1439, "gpt-6-luna-max", ci=6),
    _row("anthropic/claude-fable-5-2", "max", 1480, "claude-fable-5.2-max", ci=18),
    _row("anthropic/claude-opus-5-5", "high", 1495, "claude-opus-5.5-high", ci=11),
    _row("anthropic/claude-sonnet-5-5", "xhigh", 1473, "claude-sonnet-5.5-xhigh", ci=12),
    _row("anthropic/claude-haiku-5-5", "high", 1423, "claude-haiku-5.5-high", ci=12),
    _row(
        "gemini/gemini-4-carbon", "high", 1511, "gemini-4-carbon-high", ci=23,
        note="Preliminary: only 709 votes so far.",
    ),
    _row("gemini/gemini-3.1-pro-preview", None, 1478, "gemini-3.1-pro-preview", ci=5),
    _row("gemini/gemini-3.5-flash-lite", None, 1454, "gemini-3.5-flash-lite", ci=8),
)

# LiveBench release 2026-06-25 (livebench.ai/table_2026_06_25.csv): the IF
# category is the mean of paraphrase, simplify, story_generation and summarize.
# All rows share one question set. It is still the newest release with the IF
# table (checked 2026-12-14; LiveBench 2.0 has replaced it on the site and
# the CSV is only in the LiveBench/livebench.github.io repo, public/), so
# models released after it (GPT-6.1 Terra, GPT-6.2, GPT-6.3, Fable 5.2,
# Gemini 4) have no row.
_LIVEBENCH_IF_SCORES = (
    _row("openai/gpt-6-luna", "max", 55.93, "gpt-6-luna-max"),
    _row("anthropic/claude-opus-5-5", "xhigh", 67.05, "claude-opus-5-5-xhigh-effort"),
    _row("anthropic/claude-opus-5-5", "max", 65.74, "claude-opus-5-5-max-effort"),
    _row("anthropic/claude-sonnet-5-5", "xhigh", 70.52, "claude-sonnet-5-5-xhigh-effort"),
    _row("anthropic/claude-sonnet-5-5", "max", 56.79, "claude-sonnet-5-5-max-effort"),
    _row("anthropic/claude-haiku-5-5", "xhigh", 66.47, "claude-haiku-5-5-xhigh-effort"),
    _row("anthropic/claude-haiku-5-5", "max", 54.66, "claude-haiku-5-5-max-effort"),
    _row("gemini/gemini-3.1-pro-preview", "high", 79.10, "gemini-3.1-pro-preview-high"),
    _row("gemini/gemini-3.5-flash-lite", "high", 67.24, "gemini-3.5-flash-lite-high"),
)

# Artificial Analysis time to first token for its 100K-token workload: seconds
# from sending the request until the answer starts, thinking included (the
# number grows with the effort level, and AA's headline timeToFirstToken equals
# its timeToFirstAnswerToken). It is workloads["100k"].timeToFirstToken in the
# model object embedded in each artificialanalysis.ai/models/<slug> page; all
# rows were read together on 2026-12-14 (the medians move from one read to
# the next, often by a third or more). Until 2026-11-03 this
# benchmark was AA's end-to-end response time (a complete 500-token answer),
# which the pages stopped carrying on 2026-11-11. Slug-to-effort mapping as for
# _AA_SCORES. Re-read all rows together whenever a model is added.
_RESPONSE_TIME_SCORES = (
    _row("openai/gpt-6.3-astra", "low", 3.7, "gpt-6-3-astra-low"),
    _row("openai/gpt-6.3-astra", "medium", 4.1, "gpt-6-3-astra-medium"),
    _row("openai/gpt-6.3-astra", "high", 27.0, "gpt-6-3-astra-high"),
    _row("openai/gpt-6.3-astra", "xhigh", 74.2, "gpt-6-3-astra-xhigh"),
    _row("openai/gpt-6.3-astra", "max", 303.9, "gpt-6-3-astra"),
    _row("openai/gpt-6.2-sol", "low", 1.8, "gpt-6-2-sol-low"),
    _row("openai/gpt-6.2-sol", "medium", 4.8, "gpt-6-2-sol-medium"),
    _row("openai/gpt-6.2-sol", "high", 25.8, "gpt-6-2-sol-high"),
    _row("openai/gpt-6.2-sol", "xhigh", 86.6, "gpt-6-2-sol-xhigh"),
    _row("openai/gpt-6.2-sol", "max", 251.8, "gpt-6-2-sol"),
    _row("openai/gpt-6.1-terra", "none", 2.2, "gpt-6-1-terra-non-reasoning"),
    _row("openai/gpt-6.1-terra", "low", 4.2, "gpt-6-1-terra-low"),
    _row("openai/gpt-6.1-terra", "medium", 7.1, "gpt-6-1-terra-medium"),
    _row("openai/gpt-6.1-terra", "high", 21.4, "gpt-6-1-terra-high"),
    _row("openai/gpt-6.1-terra", "xhigh", 72.6, "gpt-6-1-terra-xhigh"),
    _row("openai/gpt-6.1-terra", "max", 449.3, "gpt-6-1-terra"),
    _row("openai/gpt-6-luna", "none", 1.9, "gpt-6-luna-non-reasoning"),
    _row("openai/gpt-6-luna", "low", 2.6, "gpt-6-luna-low"),
    _row("openai/gpt-6-luna", "medium", 8.4, "gpt-6-luna-medium"),
    _row("openai/gpt-6-luna", "high", 17.8, "gpt-6-luna-high"),
    _row("openai/gpt-6-luna", "xhigh", 23.9, "gpt-6-luna-xhigh"),
    _row("openai/gpt-6-luna", "max", 119.0, "gpt-6-luna"),
    _row("anthropic/claude-fable-5-2", "low", 23.0, "claude-fable-5-2-low"),
    _row("anthropic/claude-fable-5-2", "medium", 24.4, "claude-fable-5-2-medium"),
    _row("anthropic/claude-fable-5-2", "high", 75.3, "claude-fable-5-2-high"),
    _row("anthropic/claude-fable-5-2", "xhigh", 228.6, "claude-fable-5-2-xhigh"),
    _row("anthropic/claude-fable-5-2", "max", 743.0, "claude-fable-5-2"),
    _row("anthropic/claude-opus-5-5", "low", 10.1, "claude-opus-5-5-low"),
    _row("anthropic/claude-opus-5-5", "medium", 33.9, "claude-opus-5-5-medium"),
    _row("anthropic/claude-opus-5-5", "high", 64.8, "claude-opus-5-5-high"),
    _row("anthropic/claude-opus-5-5", "xhigh", 349.0, "claude-opus-5-5-xhigh"),
    _row("anthropic/claude-opus-5-5", "max", 883.3, "claude-opus-5-5"),
    _row("anthropic/claude-sonnet-5-5", "low", 10.0, "claude-sonnet-5-5-low"),
    _row("anthropic/claude-sonnet-5-5", "medium", 15.3, "claude-sonnet-5-5-medium"),
    _row("anthropic/claude-sonnet-5-5", "high", 25.8, "claude-sonnet-5-5-high"),
    _row("anthropic/claude-sonnet-5-5", "xhigh", 112.4, "claude-sonnet-5-5-xhigh"),
    _row("anthropic/claude-sonnet-5-5", "max", 675.1, "claude-sonnet-5-5"),
    _row("anthropic/claude-haiku-5-5", "low", 10.9, "claude-haiku-5-5-low"),
    _row("anthropic/claude-haiku-5-5", "medium", 24.2, "claude-haiku-5-5-medium"),
    _row("anthropic/claude-haiku-5-5", "high", 47.4, "claude-haiku-5-5-high"),
    _row("anthropic/claude-haiku-5-5", "xhigh", 104.9, "claude-haiku-5-5-xhigh"),
    _row("anthropic/claude-haiku-5-5", "max", 350.8, "claude-haiku-5-5"),
    _row("gemini/gemini-4-carbon", "low", 4.2, "gemini-4-carbon-low"),
    _row("gemini/gemini-4-carbon", "medium", 52.4, "gemini-4-carbon-medium"),
    _row("gemini/gemini-4-carbon", "high", 148.5, "gemini-4-carbon"),
    _row("gemini/gemini-4-neon", "low", 22.8, "gemini-4-neon-low"),
    _row("gemini/gemini-4-neon", "medium", 32.3, "gemini-4-neon-medium"),
    _row("gemini/gemini-4-neon", "high", 45.3, "gemini-4-neon-high"),
    _row("gemini/gemini-3.1-pro-preview", None, 26.8, "gemini-3-1-pro-preview"),
    _row("gemini/gemini-4-hydrogen", "low", 11.2, "gemini-4-hydrogen-low"),
    _row("gemini/gemini-4-hydrogen", "medium", 23.7, "gemini-4-hydrogen-medium"),
    _row("gemini/gemini-4-hydrogen", "high", 30.4, "gemini-4-hydrogen-high"),
    _row("gemini/gemini-3.5-flash-lite", None, 8.6, "gemini-3-5-flash-lite"),
)

_FETCHED = date(2026, 12, 14)
_RESPONSE_TIME_FETCHED = date(2026, 12, 14)


BENCHMARKS: dict[str, Benchmark] = {
    b.key: b for b in (
        Benchmark(
            key=BENCHMARK_GDPVAL,
            name="GDPval-AA",
            title="General office work",
            question=(
                "How good is the model at real knowledge work, such as reports, "
                "memos and analyses, as judged by people?"
            ),
            metric="Elo",
            description=(
                "Real knowledge-work deliverables (reports, memos, analyses, "
                "slides and spreadsheets) for 220 tasks across 44 occupations, "
                "compared head to head by blind graders."
            ),
            source_url="https://artificialanalysis.ai/evaluations/gdpval-aa",
            as_of=_FETCHED,
            scores=_AA_SCORES[BENCHMARK_GDPVAL],
        ),
        Benchmark(
            key=BENCHMARK_ARENA_BUSINESS,
            name="LMArena: Business, Management & Financial Ops",
            title="Business questions",
            question=(
                "Whose answers do people prefer on business, management and "
                "finance questions?"
            ),
            metric="Elo",
            description=(
                "Which answer people prefer, in blind side-by-side votes on "
                "business, management and finance prompts."
            ),
            source_url=(
                "https://arena.ai/leaderboard/text/"
                "industry-business-and-management-and-financial-operations"
            ),
            as_of=date(2026, 11, 22),
            scores=_ARENA_SCORES,
            caveat="Measures preference on business topics, not writing quality as such.",
        ),
        Benchmark(
            key=BENCHMARK_GDP_PDF,
            name="GDP.pdf",
            title="Working with PDFs",
            question=(
                "How reliably can the model answer questions from real "
                "professional PDFs?"
            ),
            metric="Tasks fully correct (%)",
            description=(
                "Answering questions about real professional PDFs (4,592 pages): "
                "tables, charts, cross-references, and knowing when the "
                "document doesn't say."
            ),
            source_url="https://artificialanalysis.ai/evaluations/gdp-pdf",
            as_of=_FETCHED,
            scores=_AA_SCORES[BENCHMARK_GDP_PDF],
            scale="percent",
        ),
        Benchmark(
            key=BENCHMARK_LIVEBENCH_IF,
            name="LiveBench — Instruction Following",
            title="Following instructions",
            question=(
                "How precisely does the model follow explicit instructions on "
                "format, length and content?"
            ),
            metric="Score (0–100)",
            description=(
                "Rewriting tasks (paraphrasing, simplifying, summarizing and "
                "story writing) under explicit constraints, graded automatically "
                "against those constraints rather than by an AI judge."
            ),
            source_url="https://livebench.ai/",
            as_of=date(2026, 6, 25),
            scores=_LIVEBENCH_IF_SCORES,
            scale="score",
        ),
        Benchmark(
            key=BENCHMARK_OMNISCIENCE,
            name="AA-Omniscience",
            title="Admitting what it doesn't know",
            question=(
                "When the model doesn't know the answer, how often does it make "
                "one up?"
            ),
            metric="Hallucination rate (%)",
            description=(
                "When the model doesn't know the answer, how often it makes "
                "one up instead of saying so."
            ),
            source_url="https://artificialanalysis.ai/evaluations/omniscience",
            as_of=_FETCHED,
            scores=_AA_SCORES[BENCHMARK_OMNISCIENCE],
            higher_is_better=False,
            scale="percent",
            caveat=(
                "Tested without documents (from memory), which is not the same "
                "as sticking to sources you provide."
            ),
        ),
        Benchmark(
            key=BENCHMARK_RESPONSE_TIME,
            name="AA Time to First Token (100K)",
            title="Speed",
            question="How long do you wait for a reply to start in a long conversation?",
            metric="Seconds",
            description=(
                "Seconds from sending a request with about 100,000 tokens of "
                "context (a long chat with documents) until the answer starts "
                "to arrive, thinking time included. Measured on the model "
                "maker's own service."
            ),
            source_url="https://artificialanalysis.ai/models",
            as_of=_RESPONSE_TIME_FETCHED,
            scores=_RESPONSE_TIME_SCORES,
            higher_is_better=False,
            scale="seconds",
            caveat=(
                "Times the wait until one reply starts, not until it is "
                "finished. When the assistant uses tools, such as searching "
                "or reading documents, it makes several calls, so the full "
                "wait is longer."
            ),
        ),
    )
}


def get_benchmark(key: str) -> Benchmark | None:
    return BENCHMARKS.get(key)


def get_scores(key: str, model_id: str | None = None) -> list[BenchmarkScore]:
    """A benchmark's rows (registered models only), optionally for one model."""
    bench = BENCHMARKS.get(key)
    if bench is None:
        return []
    registered = set(get_registered_model_ids())
    wanted = canonical_model_id(model_id) if model_id else None
    return [
        s for s in bench.scores
        if s.model_id in registered and (wanted is None or s.model_id == wanted)
    ]


def missing_models(key: str) -> list[str]:
    """Registered models with no score on the benchmark, in registry order."""
    covered = {s.model_id for s in get_scores(key)}
    return [m for m in get_registered_model_ids() if m not in covered]


def build_model_guide(allowed_models: list[str]) -> dict:
    """JSON-ready data for the chat "What model should I pick?" modal.

    ``allowed_models`` are the user's enabled (canonical) model IDs; only
    their scores are included.
    """
    from llm.display import get_capability_level, get_display_name, get_price_level

    allowed = [m for m in allowed_models if canonical_model_id(m) == m]
    allowed_set = set(allowed)
    benchmarks = []
    for bench in BENCHMARKS.values():
        rows = [s for s in bench.scores if s.model_id in allowed_set]
        covered = {s.model_id for s in rows}
        benchmarks.append({
            "key": bench.key,
            "name": bench.name,
            "title": bench.title,
            "question": bench.question,
            "metric": bench.metric,
            "description": bench.description,
            "caveat": bench.caveat,
            "source_url": bench.source_url,
            "as_of": bench.as_of.isoformat(),
            "higher_is_better": bench.higher_is_better,
            "scale": bench.scale,
            "rows": [
                {
                    "model_id": s.model_id,
                    "effort": s.effort,
                    "score": s.score,
                    "ci": s.ci,
                    "note": s.note,
                    "source_label": s.source_label,
                    "self_reported": s.self_reported,
                }
                for s in rows
            ],
            "missing": [m for m in allowed if m not in covered],
        })
    return {
        "benchmarks": benchmarks,
        "models": [
            {
                "id": m,
                "display_name": get_display_name(m),
                "price_level": get_price_level(m),
                "capability_level": get_capability_level(m),
            }
            for m in allowed
        ],
    }


__all__ = [
    "Benchmark", "BenchmarkScore", "BENCHMARKS",
    "BENCHMARK_GDPVAL", "BENCHMARK_ARENA_BUSINESS",
    "BENCHMARK_GDP_PDF", "BENCHMARK_LIVEBENCH_IF", "BENCHMARK_OMNISCIENCE",
    "BENCHMARK_RESPONSE_TIME", "get_benchmark", "get_scores", "missing_models", "build_model_guide",
]
