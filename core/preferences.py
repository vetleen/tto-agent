"""Cascading preferences resolver: System -> Organization -> User."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from django.conf import settings as django_settings

logger = logging.getLogger(__name__)

# Tools that call the image model: withheld when no image model resolves.
IMAGE_MODEL_TOOLS = frozenset({"chat_generate_image", "chat_upscale_image"})

DEFAULT_MAX_CONTEXT_TOKENS = 200_000
# Floor: below this a single tool result (document_read ~6k tok, a search window,
# a native asset) can consume the whole budget → constant summarization thrash and
# a context-starved assistant. 50k leaves room for a few tool results + real history.
MIN_CONTEXT_TOKENS = 50_000
# Upper bound for org/user max_context_tokens settings — generous headroom
# above today's largest real context windows, low enough that a typo'd value
# can't poison downstream token math.
MAX_CONTEXT_TOKENS = 2_000_000

# Live transcription runtime modes. Every session resolves to
# "realtime_with_fallback" (tries the OpenAI Realtime session, falls back to the
# HTTP /v1/audio/transcriptions chunked path on connect failure) — there is no
# user- or org-facing choice. "chunked" and "realtime" remain valid downstream
# runtime values (e.g. a session that has fallen back reports "chunked").
LIVE_TRANSCRIPTION_MODES = ("chunked", "realtime", "realtime_with_fallback")

# Text size (Accessibility settings): a per-user scale in percent for the chat's
# reading/writing text and, separately, the canvas. Chrome never scales. Stored
# in UserSettings.preferences only when it differs from the default.
FONT_SCALE_LEVELS = ((100, "Default"), (125, "Large"), (150, "Larger"), (175, "Largest"))
DEFAULT_FONT_SCALE = 100
FONT_SCALE_PREFS = ("chat_font_scale", "canvas_font_scale")
_FONT_SCALE_VALUES = frozenset(value for value, _ in FONT_SCALE_LEVELS)


def is_font_scale(value) -> bool:
    """True for exactly one of the offered levels (an int; never a bool or float)."""
    return type(value) is int and value in _FONT_SCALE_VALUES


def valid_font_scale(value) -> int:
    """A stored scale as one of the offered levels; anything else is the default."""
    return value if is_font_scale(value) else DEFAULT_FONT_SCALE


@dataclass
class ResolvedPreferences:
    top_model: str
    medium_model: str
    cheap_model: str
    allowed_models: list[str] = field(default_factory=list)
    allowed_tools: list[str] = field(default_factory=list)
    # Always-on chat tools a sub-agent may run (audience subagent/shared, minus
    # org-disabled). The sub-agent base set, analogous to ``allowed_tools`` for
    # the main agent.
    allowed_subagent_tools: list[str] = field(default_factory=list)
    allowed_skills: list[dict] = field(default_factory=list)
    # Sub-agent "specializations": the sub-agent-audience analogue of
    # ``allowed_skills``. Each dict mirrors an allowed_skills entry
    # (id/slug/name/emoji/description/tool_names).
    allowed_specializations: list[dict] = field(default_factory=list)
    theme: str = "system"
    parallel_subagents: bool = True
    # Per-tier sub-agent context-token budgets (org-only). Keys are
    # SubAgentRun.model_tier values (SUBAGENT_TIERS); each value is the aim handed
    # to the mid-turn pruner for that tier. Absent/0 = unlimited (model window).
    subagent_context_budgets: dict[str, int] = field(default_factory=dict)
    # Per-tier sub-agent reasoning levels (org-only), keyed by tier. Each entry
    # is {"model": <model the level was chosen for>, "level": <level>}; it only
    # applies while the tier still runs on that model (see
    # chat.subagent_service.subagent_thinking_level). Absent = registry default.
    subagent_reasoning: dict[str, dict] = field(default_factory=dict)
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS
    transcription_model: str = ""
    allowed_transcription_models: list[str] = field(default_factory=list)
    # Capability-specific defaults. ``transcription_model_live`` is the one
    # used when starting a live recording; ``transcription_model_upload`` is
    # used for uploaded audio files. The generic ``transcription_model``
    # above is the fallback when neither is set — kept for backwards compat.
    transcription_model_live: str = ""
    transcription_model_upload: str = ""
    # Image generation. ``image_model`` is the resolved default ("" = disabled,
    # which also withholds the chat_generate_image tool). ``allowed_image_models``
    # is the org-filtered list available to image-generation features.
    image_model: str = ""
    allowed_image_models: list[str] = field(default_factory=list)
    live_transcription_mode: str = "realtime_with_fallback"
    # Default transcription language (system → org → user). Always resolves to a
    # concrete value: "auto" (auto-detect, the system default) or a code like "no".
    transcription_language: str = "auto"
    allow_agent_attach_skills: bool = True
    # Play the chime when a chat turn ends while the user is in another tab.
    reply_sound_enabled: bool = True
    # Text size in percent (FONT_SCALE_LEVELS), user-only.
    chat_font_scale: int = DEFAULT_FONT_SCALE
    canvas_font_scale: int = DEFAULT_FONT_SCALE
    feature_models: dict[str, str] = field(default_factory=dict)
    # Raw org reasoning pins, prefs["feature_reasoning"]: {feature_key: {"model",
    # "level"}}. Read through resolve_org_feature_reasoning-style checks (the
    # pin applies only while the feature still runs on that model).
    feature_reasoning: dict[str, dict] = field(default_factory=dict)
    # Org default chat model is "Automatic" (CHAT_AUTO_DEFAULT_PREF). The
    # concrete feature_models["chat"] still resolves as usual.
    chat_auto_default: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FeatureDefault:
    """Per-feature model-selection policy.

    default_slot: tier used by default ("primary", "medium", "cheap"). An org
        override may be any allowed model, whatever its stars.
    scope: "org" exposes a dedicated organization override (every feature
        today); "user" would mark one that only follows the organization's tier
        defaults. Chat also allows an individual thread override, stored on the
        thread rather than in user settings.
    required_modality: when set (e.g. "image"), only models whose input
        modalities include it are eligible, and the feature is *unavailable*
        when the effective allow-list has no capable model.
    required_capability: when set (e.g. "decisions"), only models the registry
        marks with that capability are eligible (llm.display.supports_capability);
        like a modality, the feature is unavailable without a capable model.
    reasoning_control: the org may pin a reasoning level for the feature's
        model — prefs["feature_reasoning"][key] = {"model", "level"}, read by
        resolve_org_feature_reasoning(); a model change resets it.
    reasoning_default: "lowest" runs the feature at its model's lowest level
        unless the org pinned another (the settings row recommends it); None
        leaves an unpinned call on the registry default (feature_reasoning_level).
    """

    default_slot: str
    scope: str
    required_modality: str | None = None
    required_capability: str | None = None
    reasoning_control: bool = False
    reasoning_default: str | None = None

    @property
    def gated(self) -> bool:
        """Whether only some models can serve the feature (modality or capability)."""
        return bool(self.required_modality or self.required_capability)


def feature_model_pool(fdef: FeatureDefault, allowed: list[str]) -> list[str]:
    """The models in *allowed* that can serve *fdef*.

    Narrowed to the feature's required modality and capability (if any);
    features without either may use any allowed model. An empty pool means the
    feature is unavailable. Every eligibility decision — resolution, the
    settings rows, override validation — goes through here so they agree.
    """
    if not fdef.gated:
        return list(allowed)
    from llm.display import supports_capability, supports_modality

    return [
        m for m in allowed
        if (not fdef.required_modality or supports_modality(m, fdef.required_modality))
        and (not fdef.required_capability or supports_capability(m, fdef.required_capability))
    ]


# Per-feature model catalog.
FEATURE_DEFAULTS: dict[str, FeatureDefault] = {
    "chat": FeatureDefault("primary", "org"),
    # Every override below except chat (the composer picks), the sub-agent tiers
    # (their own subagents.reasoning store) and decisions_quick (no reasoning
    # parameter) takes a pinned reasoning level (feature_reasoning_level).
    "thread_title": FeatureDefault("cheap", "org", reasoning_control=True),
    "thread_emoji": FeatureDefault("cheap", "org", reasoning_control=True),
    "canvas_title": FeatureDefault("cheap", "org", reasoning_control=True),
    # Describes pictures in chat and meeting attachments; needs vision
    # (chat.services.resolve_vision_model falls back through the tiers).
    # Transcribing a picture is mechanical: lowest reasoning by default.
    "image_description": FeatureDefault(
        "cheap", "org", required_modality="image",
        reasoning_control=True, reasoning_default="lowest",
    ),
    "message_summary": FeatureDefault("medium", "org", reasoning_control=True),
    "guardrails_classifier": FeatureDefault("cheap", "org", reasoning_control=True),
    "guardrails_reviewer": FeatureDefault("primary", "org", reasoning_control=True),
    "document_description": FeatureDefault("medium", "org", reasoning_control=True),
    # Describes images uploaded to data rooms; needs a vision-capable model.
    "document_image_description": FeatureDefault(
        "medium", "org", required_modality="image",
        reasoning_control=True, reasoning_default="lowest",
    ),
    # Describes spreadsheet sheets + adjudicates header rows from a rendered
    # tile; needs vision. Unlike images, spreadsheets degrade (heuristic
    # headers, no descriptions) instead of blocking upload when unavailable.
    "spreadsheet_description": FeatureDefault(
        "medium", "org", required_modality="image", reasoning_control=True,
    ),
    "skill_emoji": FeatureDefault("cheap", "org", reasoning_control=True),
    "guardrail_chunk_scan": FeatureDefault("cheap", "org", reasoning_control=True),
    "guardrail_web_scan": FeatureDefault("cheap", "org", reasoning_control=True),
    # Two-stage PII scan: the cheap classifier only raises Art. 9/10 candidate
    # flags; the primary-model reviewer makes the final quarantine decision
    # (documents/services/pii_review.py). Ordinary-category tags stay
    # classifier-only.
    "pii_scan": FeatureDefault("cheap", "org", reasoning_control=True),
    "pii_reviewer": FeatureDefault("primary", "org", reasoning_control=True),
    # Per-tier model for sub-agent runs, keyed to SubAgentRun.model_tier
    # (SUBAGENT_TIERS). "No override" resolves to the org's cheap / medium / top
    # slot model (see chat.subagent_service.resolve_subagent_model).
    "subagent_low": FeatureDefault("cheap", "org"),
    "subagent_medium": FeatureDefault("medium", "org"),
    "subagent_high": FeatureDefault("primary", "org"),
    # Decisions (llm/service/decisions_service.py): structured yes/no, choice and
    # score questions. "quick" = OpenAI's Decisions endpoint — only models with
    # that capability (GPT-6 Luna); "" when none is allowed. "structured" = the
    # structured-output pathway: the only pathway while the org's quick toggle
    # (DECISIONS_QUICK_PREF) is off, the fallback when quick fails.
    "decisions_quick": FeatureDefault("cheap", "org", required_capability="decisions"),
    "decisions_structured": FeatureDefault("cheap", "org", reasoning_control=True),
    # Automatic model choice (chat/auto_model.py): one feature per routing
    # category, each with a pinned reasoning level. Keys are
    # f"auto_{category}" for chat.auto_model.AUTO_CATEGORIES.
    "auto_cheap": FeatureDefault("cheap", "org", reasoning_control=True),
    "auto_medium": FeatureDefault("medium", "org", reasoning_control=True),
    "auto_top": FeatureDefault("primary", "org", reasoning_control=True),
    "auto_short_writing": FeatureDefault("primary", "org", reasoning_control=True),
    "auto_writing": FeatureDefault("primary", "org", reasoning_control=True),
    "auto_light_reading": FeatureDefault("medium", "org", reasoning_control=True),
    "auto_difficult_reading": FeatureDefault("primary", "org", reasoning_control=True),
    "auto_light_analysis": FeatureDefault("medium", "org", reasoning_control=True),
    "auto_complex_analysis": FeatureDefault("primary", "org", reasoning_control=True),
    "auto_research": FeatureDefault("medium", "org", reasoning_control=True),
    "auto_slide_design": FeatureDefault("primary", "org", reasoning_control=True),
}

# Org pref (flat key in Organization.preferences): new chats default to the
# "Automatic" model choice. feature_models["chat"] stays a concrete model so
# every other consumer of the chat default is unaffected.
CHAT_AUTO_DEFAULT_PREF = "chat_auto_default"

# Org pref (flat key in Organization.preferences): route decisions through the
# quick pathway when a capable model is allowed. Default on.
DECISIONS_QUICK_PREF = "decisions_quick_enabled"

# Sub-agent model-quality tiers (SubAgentRun.model_tier), lowest first. Not to
# be confused with the slot vocabulary ("primary"/"medium"/"cheap") above.
SUBAGENT_TIERS = ("low", "medium", "high")
DEFAULT_SUBAGENT_TIER = "medium"
SUBAGENT_TIER_FEATURES = {tier: f"subagent_{tier}" for tier in SUBAGENT_TIERS}

_SLOT_TO_ATTR = {"primary": "top_model", "medium": "medium_model", "cheap": "cheap_model"}

# Map a model's registry tier to the preference slot used for fallback.
_TIER_TO_SLOT = {
    "flagship": "primary",
    "standard": "primary",
    "medium": "medium",
    "cheap": "cheap",
}


def _canonical_model_choice(value: str | None) -> str | None:
    """Map stored legacy model IDs to their curated replacements."""
    if not value:
        return value
    from llm.model_registry import canonical_model_id

    return canonical_model_id(value) or value


def _match_allowed_model(value: str | None, allowed: list[str]) -> str | None:
    """Return the representation of *value* present in an allow-list.

    Real policy output is canonical. Keeping the direct-match branch also makes
    callers that inject a legacy allow-list migrate coherently as one unit.
    """
    if not value:
        return value
    if value in allowed:
        return value
    canonical = _canonical_model_choice(value)
    return canonical if canonical in allowed else value


def resolve_transcription_model(stored_model: str | None, prefs, *, path: str) -> str:
    """Return the transcription model a meeting should use on ``path``.

    ``path`` is ``"live"`` (realtime socket) or ``"file"`` (uploads, the chunked
    fallback). The meeting's stored choice wins when it (or its counterpart
    for this path) is allowed; then the user's resolved default for the path;
    then the first allowed model for it; ``""`` when the path has none.
    Retired IDs resolve to their successor.
    """
    from llm.transcription_registry import (
        canonical_transcription_model_id,
        partition_transcription_models,
    )

    live_pool, file_pool = partition_transcription_models(
        getattr(prefs, "allowed_transcription_models", None) or []
    )
    pool = live_pool if path == "live" else file_pool
    default = (
        getattr(prefs, "transcription_model_live", "") if path == "live"
        else getattr(prefs, "transcription_model_upload", "") or getattr(prefs, "transcription_model", "")
    )
    for candidate in (stored_model, default):
        resolved = canonical_transcription_model_id(candidate, path=path)
        if resolved and resolved in pool:
            return resolved
    return pool[0] if pool else ""


def resolve_thread_model(stored_model: str | None, prefs: ResolvedPreferences) -> str:
    """Return the model a thread (chat or loop) should run on.

    - If the thread's stored model is still allowed, honor it.
    - If it's set but no longer allowed (e.g. the org removed it), fall back to
      the organization's current model for the same tier.
    - If the thread has no stored model, use the organization's chat default.
    """
    stored_model = _match_allowed_model(stored_model, prefs.allowed_models)
    if stored_model and stored_model in prefs.allowed_models:
        return stored_model
    if stored_model:
        from llm.model_registry import get_model_tier

        slot = _TIER_TO_SLOT.get(get_model_tier(stored_model) or "")
        if slot:
            return getattr(prefs, _SLOT_TO_ATTR[slot])
    return prefs.feature_models.get("chat", prefs.top_model)


def _get_system_model_defaults() -> dict[str, str]:
    """Return system-level default model for each tier from Django settings."""
    return {
        "primary": getattr(django_settings, "LLM_DEFAULT_MODEL", "") or "",
        "medium": getattr(django_settings, "LLM_DEFAULT_MEDIUM_MODEL", "") or "",
        "cheap": getattr(django_settings, "LLM_DEFAULT_CHEAP_MODEL", "") or "",
    }


def get_preferences(user) -> ResolvedPreferences:
    """Resolve effective preferences for a user.

    Model choices resolve System -> Organization. Personal preferences still
    apply to non-model settings such as theme, language, and context limits.
    """
    from llm.service.policies import get_allowed_models
    from llm.tools.registry import get_tool_registry

    # --- System level ---
    system_allowed = get_allowed_models()
    sys_models = _get_system_model_defaults()

    registry = get_tool_registry()
    all_tools_dict = registry.list_tools()
    # Always-on chat tools, split by audience. The main agent gets
    # main/shared; sub-agents get subagent/shared. A tool's audience is
    # orthogonal to its section (see ContextAwareTool.audience). Sub-agents
    # honor ``subagent_section`` (falling back to ``section``) so a tool can be
    # skills-gated for the main agent yet always-on for sub-agents.
    chat_tools = [
        n for n, t in all_tools_dict.items()
        if getattr(t, "section", "chat") == "chat"
        and getattr(t, "audience", "shared") in ("main", "shared")
    ]
    subagent_chat_tools = [
        n for n, t in all_tools_dict.items()
        if (getattr(t, "subagent_section", None) or getattr(t, "section", "chat")) == "chat"
        and getattr(t, "audience", "shared") in ("subagent", "shared")
    ]

    # --- Organization level ---
    org_prefs = _get_org_preferences(user)
    org_allowed = org_prefs.get("allowed_models")
    org_models = org_prefs.get("models", {})
    org_tools = org_prefs.get("tools", {})

    # Effective allowed models: org restricts to a subset of system
    if org_allowed and isinstance(org_allowed, list):
        effective_allowed = []
        for model_id in org_allowed:
            matched = _match_allowed_model(model_id, system_allowed)
            if matched in system_allowed and matched not in effective_allowed:
                effective_allowed.append(matched)
    else:
        effective_allowed = list(system_allowed)

    # --- User level ---
    user_prefs = _get_user_preferences(user)
    user_theme = user_prefs.get("theme", "system")
    allow_agent_attach_skills = bool(user_prefs.get("allow_agent_attach_skills", True))
    reply_sound_enabled = bool(user_prefs.get("reply_sound_enabled", True))

    # Resolve each model tier with cascade
    from llm.model_registry import get_models_for_slot

    top_model = _resolve_tier(
        user_choice=None,
        org_default=org_models.get("primary"),
        system_default=sys_models["primary"],
        effective_allowed=effective_allowed,
        system_allowed=system_allowed,
        slot="primary",
    )
    medium_model = _resolve_tier(
        user_choice=None,
        org_default=org_models.get("medium"),
        system_default=sys_models["medium"],
        effective_allowed=effective_allowed,
        system_allowed=system_allowed,
        slot="medium",
    )
    cheap_model = _resolve_tier(
        user_choice=None,
        org_default=org_models.get("cheap"),
        system_default=sys_models["cheap"],
        effective_allowed=effective_allowed,
        system_allowed=system_allowed,
        slot="cheap",
    )

    # Fallback: if no model available for a tier, fall up to the next tier
    warnings: list[str] = []
    if not cheap_model and medium_model:
        cheap_model = medium_model
        warnings.append("No cheap-tier models in your organization's allowed list. Cheap-tier features will use a more expensive model.")
    if not medium_model and top_model:
        medium_model = top_model
        warnings.append("No medium-tier models in your organization's allowed list. Medium-tier features will use the primary model.")
    if not get_models_for_slot("primary", effective_allowed):
        warnings.append("No standard-grade models (3 stars or better) in your organization's allowed list. Chat and primary features may not work correctly.")

    # --- Transcription model cascade ---
    # IDs are canonicalized on every side (retired gpt-4o IDs -> the current
    # file/live models, llm/transcription_registry.py) so stored org prefs and
    # config vars naming a retired model keep resolving.
    from llm.transcription_registry import (
        canonical_transcription_model_id,
        normalize_transcription_model_ids,
        partition_transcription_models,
    )

    system_transcription_allowed = normalize_transcription_model_ids(
        getattr(django_settings, "TRANSCRIPTION_ALLOWED_MODELS", [])
    )
    raw_system_default = getattr(django_settings, "TRANSCRIPTION_DEFAULT_MODEL", "") or ""

    org_transcription_allowed = org_prefs.get("allowed_transcription_models") if org_prefs else None
    org_transcription_models = org_prefs.get("transcription_models", {}) if org_prefs else {}
    if not isinstance(org_transcription_models, dict):
        org_transcription_models = {}

    # Org restricts to subset of system; explicitly empty list = disabled
    if org_transcription_allowed is not None and isinstance(org_transcription_allowed, list):
        org_normalized = normalize_transcription_model_ids(org_transcription_allowed)
        effective_transcription_allowed = [m for m in org_normalized if m in system_transcription_allowed]
    else:
        # None/missing = inherit all system models
        effective_transcription_allowed = list(system_transcription_allowed)

    # Each path has its own pool: the allow-list filtered by capability.
    live_capable, upload_capable = partition_transcription_models(effective_transcription_allowed)

    def _resolve_for_pool(pool: list[str], org_default, system_default: str, path: str) -> str:
        if not pool:
            return ""
        return _resolve_tier(
            user_choice=None,
            org_default=canonical_transcription_model_id(org_default, path=path),
            system_default=canonical_transcription_model_id(system_default, path=path) or "",
            effective_allowed=pool,
            system_allowed=system_transcription_allowed,
        )

    # The generic default serves the file path (its direct consumer is
    # data-room audio); empty allowed list = transcription disabled.
    transcription_model = _resolve_for_pool(
        upload_capable, org_transcription_models.get("default"), raw_system_default, "file",
    )

    # Per-path system defaults. The env vars let ops pin a model per path
    # without touching the generic TRANSCRIPTION_DEFAULT_MODEL (the ultimate
    # fallback). Without an org "live" override or TRANSCRIPTION_DEFAULT_MODEL_LIVE,
    # live follows the org's general default — resolved to its live counterpart.
    system_default_live = (
        getattr(django_settings, "TRANSCRIPTION_DEFAULT_MODEL_LIVE", "")
        or org_transcription_models.get("default")
        or raw_system_default
    )
    system_default_upload = (
        getattr(django_settings, "TRANSCRIPTION_DEFAULT_MODEL_UPLOAD", "")
        or raw_system_default
    )
    transcription_model_live = _resolve_for_pool(
        live_capable, org_transcription_models.get("live"), system_default_live, "live",
    )
    transcription_model_upload = _resolve_for_pool(
        upload_capable, org_transcription_models.get("upload"), system_default_upload, "file",
    )

    # --- Image generation model cascade ---
    # Mirrors transcription but single-kind (one "default"). Empty effective
    # allow-list (system unset, or org set an empty list) = capability disabled.
    # IDs are canonicalized (retired -> replacement) on every side so stored
    # org prefs naming a retired model don't silently disable the capability.
    from llm.image_generation_registry import (
        canonical_image_model_id,
        get_system_image_allowed_models,
        get_system_image_default_model,
        normalize_image_model_ids,
    )

    system_image_allowed = get_system_image_allowed_models()
    system_image_default = get_system_image_default_model()

    org_image_allowed = org_prefs.get("allowed_image_models") if org_prefs else None
    org_image_models = org_prefs.get("image_models", {}) if org_prefs else {}

    if org_image_allowed is not None and isinstance(org_image_allowed, list):
        effective_image_allowed = [
            m for m in normalize_image_model_ids(org_image_allowed) if m in system_image_allowed
        ]
    else:
        effective_image_allowed = list(system_image_allowed)

    if effective_image_allowed:
        image_model = _resolve_tier(
            user_choice=None,
            org_default=canonical_image_model_id(org_image_models.get("default")),
            system_default=system_image_default,
            effective_allowed=effective_image_allowed,
            system_allowed=system_image_allowed,
        )
    else:
        image_model = ""

    # --- Live transcription mode (fixed) ---
    # Always realtime-with-fallback: realtime when it connects, legacy chunked
    # otherwise. There is no user or org override — the picker was removed
    # because the default serves everyone. Any stale stored value is ignored.
    resolved_live_mode = "realtime_with_fallback"

    # --- Default transcription language (user override → org default → system) ---
    # Empty/absent at a layer means "not set here" → inherit. "auto" is an
    # explicit auto-detect choice (a user can pick it to override an org language
    # default). Invalid values are ignored so a stale/garbage entry can't wedge
    # the cascade. Falls through to the system default ("auto").
    from core.languages import (
        DEFAULT_TRANSCRIPTION_LANGUAGE,
        VALID_TRANSCRIPTION_LANGUAGE_VALUES,
    )

    def _valid_language(value):
        if isinstance(value, str):
            value = value.strip().lower()
            if value and value in VALID_TRANSCRIPTION_LANGUAGE_VALUES:
                return value
        return None

    resolved_language = (
        _valid_language(user_prefs.get("transcription_language"))
        or _valid_language(org_prefs.get("transcription_language"))
        or DEFAULT_TRANSCRIPTION_LANGUAGE
    )

    # Resolve tools: base chat-section tools filtered by org toggles. One org
    # tool toggle governs a tool everywhere it appears (a shared tool disabled
    # under the main-agent tools section is also withheld from sub-agents).
    base_allowed = [t for t in chat_tools if org_tools.get(t, True) is not False]
    allowed_subagent_tools = [
        t for t in subagent_chat_tools if org_tools.get(t, True) is not False
    ]

    # Resolve allowed skills — skill-section tools are gated by the skill's
    # tool_names field, so they only appear in a chat when the active skill
    # declares them.  They are further filtered by org per-skill tool toggles
    # and by the org-level tool toggles. Sub-agent "specializations" resolve
    # the same way against the sub-agent-audience skill list.
    from agent_skills.resources import bulk_skill_approval
    from agent_skills.services import (
        filter_to_skill_tools,
        get_available_skills,
        get_subagent_skills,
        skill_enabled_by_default,
        skill_requires,
        skill_subagents,
        specialization_always_available,
        unmet_requirements,
    )

    org_skills_prefs = org_prefs.get("skills", {})

    def _resolve_skill_entries(skills, *, with_requires: bool) -> list[dict]:
        skills = list(skills)
        # Safety-scan verdict per skill (one resource prefetch + a memoized
        # per-org config resolve). The chat catalogue and picker render from
        # it so the agent is never offered a skill chat_skill_attach refuses.
        approval = bulk_skill_approval(user, skills)
        entries = []
        for skill in skills:
            skill_pref = org_skills_prefs.get(skill.slug, {})
            if skill_pref.get("enabled", skill_enabled_by_default(skill)) is False:
                continue
            verdict = approval.get(str(skill.id)) or {
                "approved": True, "scan_state": skill.scan_state,
            }
            # Allow-list to skills-section tools (audience-compatible with the
            # carrying skill) first so a dirty stored row can't smuggle a
            # non-skill or wrong-audience tool, then apply org toggles.
            tool_toggles = skill_pref.get("tools", {})
            filtered_tools = [
                t for t in filter_to_skill_tools(
                    skill.tool_names, skill_audience=skill.audience
                )
                if tool_toggles.get(t, True) is not False
                and org_tools.get(t, True) is not False
            ]
            # The resource-view tools are always granted to a main/shared skill,
            # so the agent can read whatever a skill's manifest advertises the
            # moment the skill is attached — the author never has to add them by
            # hand, and there's no dependence on a resource existing yet. They are
            # main-only (section=skills, audience=main); honour org tool toggles.
            if skill.audience in ("main", "shared"):
                for t in ("skill_resource_view", "skill_resource_load"):
                    if t not in filtered_tools and org_tools.get(t, True) is not False:
                        filtered_tools.append(t)
            entries.append({
                "id": str(skill.id),
                "slug": skill.slug,
                "name": skill.name,
                "emoji": skill.emoji,
                "description": skill.description,
                "tool_names": filtered_tools,
                "approved": bool(verdict["approved"]),
                "scan_state": verdict["scan_state"],
                # Toolkits (kind) unlock tool groups; ``requires`` names the
                # skills (toolkits) attached automatically with this one.
                "kind": skill.kind,
                "requires": skill_requires(skill),
                "requires_unmet": [],
                # Playbooks: the specializations listed while it is attached.
                # Specializations: whether they're listed without one
                # (agent_skills.services.visible_specializations).
                "subagents": skill_subagents(skill),
                "always_available": specialization_always_available(skill),
                # Automatic model category (chat/auto_model.py); a
                # specialization with one runs on it, ignoring model_tier.
                "preferred_model_category": skill.preferred_model_category,
            })
        # Why a skill can't be attached because of what it requires — a
        # requirement that isn't in this list (org/user-disabled, missing) or
        # hasn't passed the safety scan. The catalogue skips such a skill, the
        # picker greys it out with the reason, the attach paths refuse it.
        # Sub-agent specializations never carry requirements.
        if with_requires and entries:
            by_id = {e["id"]: e for e in entries}
            kept = [s for s in skills if str(s.id) in by_id]
            unmet = unmet_requirements(
                kept, kept, approved={e["id"]: e["approved"] for e in entries},
            )
            for sid, lst in unmet.items():
                by_id[sid]["requires_unmet"] = lst
        return entries

    allowed_skills = _resolve_skill_entries(get_available_skills(user), with_requires=True)
    allowed_specializations = _resolve_skill_entries(
        get_subagent_skills(user), with_requires=False
    )

    allowed_tools = base_allowed
    # The image tools live behind the image_generation_tools skill
    # (section="skills"), but still require a configured image model. Strip
    # them from any enabled skill's resolved tools when no model resolves, so an
    # active skill can't surface a dead tool. Org tool toggles above still apply.
    if not image_model:
        for _entry in allowed_skills:
            _entry["tool_names"] = [
                t for t in _entry["tool_names"] if t not in IMAGE_MODEL_TOOLS
            ]

    # Resolve subagent settings
    org_subagent_prefs = org_prefs.get("subagents", {})
    parallel_subagents = org_subagent_prefs.get("parallel", True)
    # Per-tier sub-agent context budgets (org-only). Keep only positive ints;
    # 0 / absent / invalid means unlimited for that tier.
    raw_budgets = org_subagent_prefs.get("context_budget", {}) or {}
    subagent_context_budgets = {
        tier: v
        for tier in SUBAGENT_TIERS
        if isinstance((v := raw_budgets.get(tier)), int) and v > 0
    }
    raw_reasoning = org_subagent_prefs.get("reasoning", {}) or {}
    subagent_reasoning = {
        tier: {"model": e["model"], "level": e["level"]}
        for tier in SUBAGENT_TIERS
        if isinstance((e := raw_reasoning.get(tier)), dict)
        and isinstance(e.get("model"), str) and e.get("model")
        and isinstance(e.get("level"), str) and e.get("level")
    }

    # Resolve max context tokens: org-only. The individual-user override was
    # removed — the organization's limit governs every member.
    org_max_ctx = org_prefs.get("max_context_tokens")
    org_max_ctx = org_max_ctx if isinstance(org_max_ctx, int) else DEFAULT_MAX_CONTEXT_TOKENS
    max_context_tokens = max(org_max_ctx, MIN_CONTEXT_TOKENS)

    # Resolve per-feature model overrides
    slot_model = {"primary": top_model, "medium": medium_model, "cheap": cheap_model}
    org_feature_prefs = org_prefs.get("feature_models") or {}

    feature_models: dict[str, str] = {}
    for fkey, fdef in FEATURE_DEFAULTS.items():
        # Eligible pool: the effective allow-list, narrowed to the feature's
        # required modality/capability (if any).
        pool = feature_model_pool(fdef, effective_allowed)

        override = org_feature_prefs.get(fkey)

        override = _match_allowed_model(override, pool)
        if override and override in pool:
            feature_models[fkey] = override
            continue

        default_model = slot_model.get(fdef.default_slot, top_model)
        if fdef.gated and default_model not in pool:
            # The tier model can't serve the feature — fall to the first
            # capable model, or "" when none qualifies (feature disabled).
            default_model = pool[0] if pool else ""
        feature_models[fkey] = default_model

    return ResolvedPreferences(
        top_model=top_model,
        medium_model=medium_model,
        cheap_model=cheap_model,
        allowed_models=effective_allowed,
        allowed_tools=allowed_tools,
        allowed_subagent_tools=allowed_subagent_tools,
        allowed_skills=allowed_skills,
        allowed_specializations=allowed_specializations,
        theme=user_theme,
        parallel_subagents=parallel_subagents,
        subagent_context_budgets=subagent_context_budgets,
        subagent_reasoning=subagent_reasoning,
        max_context_tokens=max_context_tokens,
        transcription_model=transcription_model,
        allowed_transcription_models=effective_transcription_allowed,
        transcription_model_live=transcription_model_live,
        transcription_model_upload=transcription_model_upload,
        image_model=image_model,
        allowed_image_models=effective_image_allowed,
        live_transcription_mode=resolved_live_mode,
        transcription_language=resolved_language,
        allow_agent_attach_skills=allow_agent_attach_skills,
        reply_sound_enabled=reply_sound_enabled,
        chat_font_scale=valid_font_scale(user_prefs.get("chat_font_scale")),
        canvas_font_scale=valid_font_scale(user_prefs.get("canvas_font_scale")),
        feature_models=feature_models,
        feature_reasoning={
            k: v for k, v in (org_prefs.get("feature_reasoning") or {}).items()
            if isinstance(v, dict)
        },
        chat_auto_default=bool(org_prefs.get(CHAT_AUTO_DEFAULT_PREF, False)),
        warnings=warnings,
    )


def _resolve_tier(
    user_choice: Optional[str],
    org_default: Optional[str],
    system_default: str,
    effective_allowed: list[str],
    system_allowed: list[str],
    slot: str | None = None,
) -> str:
    """Resolve a single model tier using the cascade.

    ``user_choice`` remains for internal compatibility, but normal preference
    resolution intentionally passes ``None``: persistent model selection is
    organization-managed. Resolution order is org default, system default,
    first allowed model that fits ``slot``, then empty string. Explicit
    defaults may be any allowed model; only the automatic pick looks at fit.
    """
    from llm.model_registry import model_fits_slot

    user_choice = _match_allowed_model(user_choice, effective_allowed)
    org_default = _match_allowed_model(org_default, effective_allowed)
    system_default = _match_allowed_model(system_default, effective_allowed) or ""

    def _valid(model_id: str | None) -> bool:
        return bool(model_id) and model_id in effective_allowed

    if _valid(user_choice):
        return user_choice

    if _valid(org_default):
        return org_default

    if _valid(system_default):
        return system_default

    for m in effective_allowed:
        if slot is None or model_fits_slot(m, slot):
            return m

    # No fitting model in the effective allowed list (get_preferences then
    # borrows the next slot up). Do NOT fall back to the
    # system default here — that would bypass org-level restrictions when the
    # org's allowed_models list has no overlap with the system list.
    return ""


def get_tier_defaults(user) -> dict[str, str]:
    """Return each organization-resolved tier default.

    Cascade: organization default → system default → first allowed.
    """
    from llm.service.policies import get_allowed_models

    system_allowed = get_allowed_models()
    sys_models = _get_system_model_defaults()

    org_prefs = _get_org_preferences(user)
    org_allowed = org_prefs.get("allowed_models")
    org_models = org_prefs.get("models", {})

    if org_allowed and isinstance(org_allowed, list):
        effective_allowed = []
        for model_id in org_allowed:
            matched = _match_allowed_model(model_id, system_allowed)
            if matched in system_allowed and matched not in effective_allowed:
                effective_allowed.append(matched)
    else:
        effective_allowed = list(system_allowed)

    return {
        "primary": _resolve_tier(None, org_models.get("primary"), sys_models["primary"], effective_allowed, system_allowed, slot="primary"),
        "medium": _resolve_tier(None, org_models.get("medium"), sys_models["medium"], effective_allowed, system_allowed, slot="medium"),
        "cheap": _resolve_tier(None, org_models.get("cheap"), sys_models["cheap"], effective_allowed, system_allowed, slot="cheap"),
    }


def get_system_defaults() -> dict[str, str]:
    """Return the system-level default model for each tier (env vars / first allowed)."""
    from llm.service.policies import get_allowed_models

    system_allowed = get_allowed_models()
    sys_models = _get_system_model_defaults()

    return {
        "primary": _resolve_tier(None, None, sys_models["primary"], system_allowed, system_allowed, slot="primary"),
        "medium": _resolve_tier(None, None, sys_models["medium"], system_allowed, system_allowed, slot="medium"),
        "cheap": _resolve_tier(None, None, sys_models["cheap"], system_allowed, system_allowed, slot="cheap"),
    }


def _get_org_preferences(user) -> dict:
    """Get the organization preferences for a user, or empty dict if no org."""
    from accounts.models import get_membership

    membership = get_membership(user)
    if membership and membership.org:
        return membership.org.preferences or {}
    return {}


def _get_user_preferences(user) -> dict:
    """Get the user preferences dict from UserSettings, or empty dict if missing.

    Memoized on the user instance — see accounts.models.get_user_preferences_dict.
    """
    from accounts.models import get_user_preferences_dict

    return get_user_preferences_dict(user)


def resolve_org_feature_model(org_id: int | None, feature_key: str) -> str:
    """Resolve a feature model from org preferences, falling back to system env vars.

    Used by org-scoped features (guardrails, document processing) that run in
    Celery tasks or system contexts where only the org ID is available.
    """
    from accounts.models import Organization

    org_prefs = None
    if org_id:
        try:
            org_prefs = Organization.objects.get(pk=org_id).preferences or {}
        except Organization.DoesNotExist:
            pass
    return resolve_feature_model_from_prefs(org_prefs, feature_key)


def resolve_feature_model_from_prefs(org_prefs: dict | None, feature_key: str) -> str:
    """``resolve_org_feature_model`` for an already-loaded org preferences dict.

    ``None`` means no organization (system defaults only). Lets a caller that
    reads several features resolve them from one Organization fetch.
    """
    from llm.service.policies import get_allowed_models

    feature_def = FEATURE_DEFAULTS.get(feature_key)
    if not feature_def:
        return getattr(django_settings, "LLM_DEFAULT_MODEL", "") or ""

    default_slot = feature_def.default_slot
    sys_models = _get_system_model_defaults()

    # Narrow to models that can serve the feature (modality/capability) so
    # every downstream pick — override, org/system default, first-allowed — is
    # capability-safe. An empty result means no eligible model (feature off).
    system_allowed = feature_model_pool(feature_def, get_allowed_models())

    # System-level default for this feature's tier — matched into the allow-list
    # so a retired alias in LLM_DEFAULT_* (e.g. openai/gpt-5.6-luna) resolves to
    # its replacement instead of falling through to the first allowed model, as
    # _resolve_tier already does on the org path.
    sys_default = _match_allowed_model(
        sys_models.get(default_slot, sys_models.get("primary", "")), system_allowed
    ) or ""

    if org_prefs is None:
        return sys_default if sys_default in system_allowed else (system_allowed[0] if system_allowed else "")

    org_allowed = org_prefs.get("allowed_models")
    if org_allowed and isinstance(org_allowed, list):
        effective_allowed = []
        for model_id in org_allowed:
            matched = _match_allowed_model(model_id, system_allowed)
            if matched in system_allowed and matched not in effective_allowed:
                effective_allowed.append(matched)
    else:
        effective_allowed = list(system_allowed)

    # Check org-level feature override
    override = _match_allowed_model(
        (org_prefs.get("feature_models") or {}).get(feature_key), effective_allowed
    )
    if override and override in effective_allowed:
        return override

    # Fall back to org's tier default → system tier default
    org_models = org_prefs.get("models", {})
    resolved = _resolve_tier(
        user_choice=None,
        org_default=org_models.get(default_slot),
        system_default=sys_default,
        effective_allowed=effective_allowed,
        system_allowed=system_allowed,
        slot=default_slot,
    )
    if not resolved and feature_def.gated and effective_allowed:
        # A gated pool already holds only the models able to serve the feature;
        # slot fit must not veto the only capable ones. Matches get_preferences,
        # which falls to pool[0] for gated features.
        resolved = effective_allowed[0]
    return resolved


def resolve_org_feature_reasoning(org_prefs: dict | None, feature_key: str, model: str) -> str | None:
    """The org's pinned reasoning level for *feature_key* running on *model*.

    A level is stored with the model it was chosen for
    (``prefs["feature_reasoning"][key] = {"model", "level"}``) and applies only
    while the feature still resolves to that exact model and the level is one
    the model offers — any model change (override, slot default, allow-list
    fallback, retirement) reverts to the registry default. Mirrors
    chat.subagent_service.subagent_thinking_level. None = the model's default.
    """
    entry = ((org_prefs or {}).get("feature_reasoning") or {}).get(feature_key)
    if not isinstance(entry, dict) or not model or entry.get("model") != model:
        return None
    from llm.model_registry import get_model_info

    info = get_model_info(model)
    level = entry.get("level")
    if not info or level not in info.reasoning_levels:
        return None
    return level


def feature_reasoning_level(feature_reasoning: dict | None, feature_key: str, model: str) -> str | None:
    """The reasoning level a call for *feature_key* on *model* should send.

    The org's pin (``feature_reasoning`` = ``prefs["feature_reasoning"]``), else
    the model's lowest level for a ``reasoning_default="lowest"`` feature, else
    None — the caller sends no level and the service applies the registry
    default. Callers set ``params["thinking_level"]`` only when this is truthy.
    """
    pinned = resolve_org_feature_reasoning(
        {"feature_reasoning": feature_reasoning or {}}, feature_key, model,
    )
    if pinned:
        return pinned
    fdef = FEATURE_DEFAULTS.get(feature_key)
    if fdef is not None and fdef.reasoning_default == "lowest" and model:
        from llm.display import get_minimal_thinking_level

        return get_minimal_thinking_level(model)
    return None


def resolve_org_feature_model_and_reasoning(org_id: int | None, feature_key: str) -> tuple[str, str | None]:
    """``resolve_org_feature_model`` plus ``feature_reasoning_level`` — for
    org-scoped call sites that only have an org id. The model goes through
    ``resolve_org_feature_model`` itself (one place to resolve, and to patch)."""
    model = resolve_org_feature_model(org_id, feature_key)
    return model, org_feature_reasoning_level(org_id, feature_key, model)


def org_feature_reasoning_level(org_id: int | None, feature_key: str, model: str) -> str | None:
    """``feature_reasoning_level`` for an org id (one small Organization read)."""
    from accounts.models import Organization

    feature_reasoning = None
    if org_id and model:
        feature_reasoning = (
            Organization.objects.filter(pk=org_id)
            .values_list("preferences__feature_reasoning", flat=True)
            .first()
        )
    return feature_reasoning_level(feature_reasoning, feature_key, model)


def org_feature_reasoning_params(org_id: int | None, feature_key: str, model: str) -> dict:
    """``ChatRequest.params`` for an org feature call: ``{"thinking_level": …}``
    when the org pinned one (or the feature defaults to lowest), else {} so the
    service applies the registry default."""
    level = org_feature_reasoning_level(org_id, feature_key, model)
    return {"thinking_level": level} if level else {}


@dataclass(frozen=True)
class DecisionsSettings:
    """An org's effective decisions configuration (llm.service.decisions_service)."""

    quick_enabled: bool  # the "Quick decisions via OpenAI" toggle
    quick_model: str  # "" when no allowed model has the decisions capability
    structured_model: str  # "" only when the org may use no model at all
    structured_thinking_level: str | None  # None = the model's registry default


def resolve_decisions_settings(org_id: int | None) -> DecisionsSettings:
    """Resolve the quick toggle, both pathway models and the pinned reasoning
    level from one Organization fetch. ``org_id`` None → system defaults."""
    from accounts.models import Organization

    org_prefs: dict | None = None
    if org_id:
        try:
            org_prefs = Organization.objects.get(pk=org_id).preferences or {}
        except Organization.DoesNotExist:
            pass
    structured_model = resolve_feature_model_from_prefs(org_prefs, "decisions_structured")
    return DecisionsSettings(
        quick_enabled=bool((org_prefs or {}).get(DECISIONS_QUICK_PREF, True)),
        quick_model=resolve_feature_model_from_prefs(org_prefs, "decisions_quick"),
        structured_model=structured_model,
        structured_thinking_level=resolve_org_feature_reasoning(
            org_prefs, "decisions_structured", structured_model
        ),
    )


def feature_is_available(user, feature_key: str) -> bool:
    """Whether *feature_key* can run for *user*.

    A gated feature (``required_modality`` / ``required_capability``) is
    available only when the user's effective allow-list contains at least one
    model that can serve it. Ungated features are always available.

    Used by upload validation and the settings UI so both agree on whether a
    capability-gated feature (e.g. image description) is offered.
    """
    fdef = FEATURE_DEFAULTS.get(feature_key)
    if not fdef or not fdef.gated:
        return True
    prefs = get_preferences(user)
    return bool(feature_model_pool(fdef, prefs.allowed_models))
