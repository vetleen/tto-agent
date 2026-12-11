import json
import logging
import math

from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.http import HttpResponseForbidden, JsonResponse
from django.shortcuts import redirect, render
from django.views.decorators.http import require_GET, require_POST
from django_ratelimit.decorators import ratelimit

from django.conf import settings as django_settings

from accounts.models import UserSettings, invalidate_user_preferences_cache
from accounts.services import update_org_preferences, update_user_preferences
from accounts.views._builders import (
    build_feature_rows,
    build_tier_rows,
    partition_transcription_models,
)
from accounts.views._helpers import org_admin_required
from core.http import parse_json_object
from chat.auto_model import AUTO_CATEGORIES, AUTO_MODEL_ID
from chat.auto_model import AUTO_FEATURE_KEYS as _AUTO_FEATURE_KEYS
from core.preferences import (
    CHAT_AUTO_DEFAULT_PREF,
    DECISIONS_QUICK_PREF,
    DEFAULT_FONT_SCALE,
    FONT_SCALE_LEVELS,
    FONT_SCALE_PREFS,
    SUBAGENT_TIER_FEATURES,
    SUBAGENT_TIERS,
    is_font_scale,
    valid_font_scale,
)

logger = logging.getLogger(__name__)


def _parse_json_body(request):
    """Parse a JSON object request body. Returns (dict, None) or (None, 400).

    Thin wrapper over core.http.parse_json_object (kept for the many call sites
    in this module); rejects non-object bodies so handlers can call data.get().
    """
    return parse_json_object(request)


def _str_field(data, key, default=""):
    """Read a string field from a parsed JSON object, tolerating null/non-string.

    Returns the stripped string for a string value, else ``default``. This keeps
    ``{"key": null}`` / ``{"key": 5}`` from crashing ``.strip()`` (AttributeError
    -> 500) and stops non-strings being coerced into junk like ``"None"``.
    """
    value = data.get(key, default)
    return value.strip() if isinstance(value, str) else default


def _reject_oversized_request(request, max_bytes, message="File is too large."):
    """Return a 413 response if Content-Length exceeds ``max_bytes``, else None.

    Rejects oversized uploads before ``request.FILES`` spools the whole multipart
    body to disk. Residual: a chunked-transfer request that omits Content-Length
    parses as 0 and slips past — Django still spools file parts to disk regardless,
    so a hard cap needs a proxy/router-level body limit. This covers well-behaved
    clients (the common case).
    """
    try:
        content_length = int(request.META.get("CONTENT_LENGTH") or 0)
    except (TypeError, ValueError):
        content_length = 0
    if content_length > max_bytes:
        return JsonResponse({"error": message}, status=413)
    return None


def _delete_stored_file_on_commit(storage, name):
    """Delete a stored file after the current transaction commits.

    Used when replacing an image/logo blob so the old file is removed only once
    the new DB reference is durable — a storage/DB failure then leaves the old
    (working) file referenced instead of a dangling pointer.
    """
    if not name:
        return

    def _cleanup():
        try:
            storage.delete(name)
        except Exception:
            logger.exception("Failed to delete replaced file %s", name)

    transaction.on_commit(_cleanup)


@login_required
@require_POST
def theme_update(request):
    theme_value = (request.POST.get("theme") or "").strip().lower()
    if theme_value not in UserSettings.Theme.values:
        return JsonResponse({"error": "Invalid theme"}, status=400)
    # Dual-write: keep the legacy CharField and preferences["theme"] in sync.
    # Inline (not update_user_preferences) because it writes both fields; same
    # locking discipline as the helper.
    with transaction.atomic():
        settings, _ = UserSettings.objects.select_for_update().get_or_create(user=request.user)
        settings.theme = theme_value
        prefs = settings.preferences or {}
        prefs["theme"] = theme_value
        settings.preferences = prefs
        settings.save(update_fields=["theme", "preferences"])
    invalidate_user_preferences_cache(request.user)
    return JsonResponse({"theme": theme_value})


# ---- User Settings Page ----


@login_required
@require_GET
def settings_page(request):
    from core.preferences import get_preferences

    prefs = get_preferences(request.user)
    user_settings, _ = UserSettings.objects.get_or_create(user=request.user)

    from core.preferences import _get_org_preferences

    org_prefs = _get_org_preferences(request.user)

    # Default transcription language: the user's raw override (blank = inherit),
    # and the label of what they'd inherit (org default, else system auto-detect)
    # to show on the inherit option.
    from core.languages import (
        DEFAULT_TRANSCRIPTION_LANGUAGE,
        TRANSCRIPTION_LANGUAGE_CHOICES,
        language_label,
    )
    user_transcription_language = (user_settings.preferences or {}).get("transcription_language", "")
    org_default_language = org_prefs.get("transcription_language") or DEFAULT_TRANSCRIPTION_LANGUAGE
    org_default_language_label = language_label(org_default_language)

    from accounts.models import get_user_org

    return render(request, "accounts/settings.html", {
        "ds": _doc_styles_context("user", get_user_org(request.user), request.user),
        "resolved": prefs,
        "allowed_transcription_models": prefs.allowed_transcription_models,
        "user_transcription_language": user_transcription_language or "",
        "org_default_language_label": org_default_language_label,
        "transcription_language_choices": TRANSCRIPTION_LANGUAGE_CHOICES,
        "resolved_transcription_language": prefs.transcription_language,
        "allow_agent_attach_skills": prefs.allow_agent_attach_skills,
        "reply_sound_enabled": prefs.reply_sound_enabled,
        "font_scale_groups": [
            {
                "key": "chat_font_scale",
                "title": "Chat text size",
                "help": "Messages and the message box.",
                "sample": "Here is a short summary of the invention disclosure and the next steps.",
                "mono": False,
                "current": prefs.chat_font_scale,
            },
            {
                "key": "canvas_font_scale",
                "title": "Canvas text size",
                "help": "The canvas editor and its preview.",
                "sample": "## Next steps for the patent application",
                "mono": True,
                "current": prefs.canvas_font_scale,
            },
        ],
        "font_scale_levels": FONT_SCALE_LEVELS,
        "assistant_name": django_settings.ASSISTANT_NAME,
        "preference_warnings": prefs.warnings,
    })


@login_required
@require_POST
def preferences_models_update(request):
    """Reject obsolete persistent model overrides."""
    return JsonResponse(
        {"error": "Model defaults are managed by your organization."}, status=403
    )


@login_required
@require_POST
def preferences_transcription_model_update(request):
    """Reject obsolete persistent transcription-model overrides."""
    return JsonResponse(
        {"error": "Model defaults are managed by your organization."}, status=403
    )


@login_required
@require_POST
def preferences_image_model_update(request):
    """Reject obsolete persistent image-model overrides."""
    return JsonResponse(
        {"error": "Model defaults are managed by your organization."}, status=403
    )


@login_required
@require_POST
def preferences_transcription_language_update(request):
    """Update the user's default transcription language override.

    Values: ``""`` clears the override (inherit the org/system default),
    ``"auto"`` forces per-utterance auto-detect, or a whitelisted language code
    (e.g. ``"no"``). Cascade resolution lives in ``core.preferences``.
    """
    from core.languages import VALID_TRANSCRIPTION_LANGUAGE_VALUES

    data, err = _parse_json_body(request)
    if err:
        return err

    language = (data.get("language") or "").strip().lower()
    if language not in VALID_TRANSCRIPTION_LANGUAGE_VALUES:
        return JsonResponse({"error": f"Unsupported language '{language}'."}, status=400)

    def mutate(prefs):
        if language:
            prefs["transcription_language"] = language
        else:
            prefs.pop("transcription_language", None)

    update_user_preferences(request.user, mutate)

    return JsonResponse({"ok": True, "language": language})


@login_required
@require_POST
def preferences_agent_attach_skills_update(request):
    """Toggle whether the assistant may autonomously attach skills to a thread."""
    data, err = _parse_json_body(request)
    if err:
        return err
    enabled = bool(data.get("enabled", True))

    def mutate(prefs):
        prefs["allow_agent_attach_skills"] = enabled

    update_user_preferences(request.user, mutate)
    return JsonResponse({"ok": True, "enabled": enabled})


@login_required
@require_POST
def preferences_reply_sound_update(request):
    """Toggle the chime played when a chat turn ends while the user is away."""
    data, err = _parse_json_body(request)
    if err:
        return err
    enabled = bool(data.get("enabled", True))

    def mutate(prefs):
        prefs["reply_sound_enabled"] = enabled

    update_user_preferences(request.user, mutate)
    return JsonResponse({"ok": True, "enabled": enabled})


@login_required
@require_POST
def preferences_font_scale_update(request):
    """Set the user's text size for chat and/or canvas (Accessibility).

    Body: ``{"chat_font_scale": 125}`` and/or ``{"canvas_font_scale": 150}``,
    each one of ``FONT_SCALE_LEVELS`` (percent). The default is stored as the
    absence of the key.
    """
    data, err = _parse_json_body(request)
    if err:
        return err

    changes = {key: data[key] for key in FONT_SCALE_PREFS if key in data}
    if not changes:
        return JsonResponse({"error": "No text size given."}, status=400)
    if not all(is_font_scale(value) for value in changes.values()):
        return JsonResponse({"error": "Unsupported text size."}, status=400)

    saved = {}

    def mutate(prefs):
        for key, value in changes.items():
            if value == DEFAULT_FONT_SCALE:
                prefs.pop(key, None)
            else:
                prefs[key] = value
        for key in FONT_SCALE_PREFS:
            saved[key] = valid_font_scale(prefs.get(key))

    update_user_preferences(request.user, mutate)
    return JsonResponse({"ok": True, **saved})


@login_required
@require_POST
def preferences_feature_model_update(request):
    """Reject obsolete persistent feature-model overrides."""
    return JsonResponse(
        {"error": "Model defaults are managed by your organization."}, status=403
    )


# ---- Organization Settings Page ----


@login_required
@require_GET
@org_admin_required
def org_settings_page(request):
    from agent_skills.models import AgentSkill
    from core.preferences import get_system_defaults
    from llm.service.policies import get_allowed_models
    from llm.tools.registry import get_tool_registry

    membership = request.org_membership

    org = membership.org
    org_prefs = org.preferences or {}
    org_allowed = org_prefs.get("allowed_models") or []
    org_models = org_prefs.get("models", {})
    org_tools = org_prefs.get("tools", {})
    org_skills_prefs = org_prefs.get("skills", {})

    SECTION_META = {
        "chat": {
            "label": f"{django_settings.ASSISTANT_NAME} tools",
            "description": (
                f"Tools available to {django_settings.ASSISTANT_NAME} and "
                "sub-agents during chat conversations."
            ),
        },
        "subagent": {
            "label": "Sub-agent tools",
            "description": (
                f"Tools available to sub-agents of {django_settings.ASSISTANT_NAME}. "
                "Some (document and web tools) are also used by skills — disabling "
                "one here disables it everywhere it appears."
            ),
        },
        "document_processing": {
            "label": "Document Processing",
            "description": "Tools used during automated document processing.",
        },
    }
    TOOL_NOTES = {}

    system_models = get_allowed_models()
    from llm.model_registry import get_model_info
    system_models_data = []
    for mid in system_models:
        info = get_model_info(mid)
        price = ""
        if info and info.display_input_price is not None and info.display_output_price is not None:
            price = f"${info.display_input_price} / ${info.display_output_price}"
        system_models_data.append({"id": mid, "price": price})
    system_defaults = get_system_defaults()
    all_tools = get_tool_registry().list_tools()

    # Group tools by section (skip "skills" — managed in Skills section). The
    # always-on "chat" section is further split by audience: shared/main tools
    # under the main-agent group, sub-agent-only tools under "Sub-agent tools".
    # Both are pre-seeded (in display order) so the sub-agent group shows even
    # when no sub-agent-only tools exist yet.
    tool_sections = {}
    for key in ("chat", "subagent"):
        meta = SECTION_META[key]
        tool_sections[key] = {
            "label": meta["label"], "description": meta["description"], "tools": [],
        }
    for name, tool in sorted(all_tools.items()):
        section_key = getattr(tool, "section", "chat")
        audience = getattr(tool, "audience", "shared")
        subagent_section = getattr(tool, "subagent_section", None)
        if section_key == "skills":
            # Skills-section tools are managed under Skills — EXCEPT those that are
            # always-on for sub-agents (subagent_section="chat"), which otherwise
            # have no control surface here. Surface those under "Sub-agent tools";
            # their org_tools toggle is the same global gate the resolver applies.
            if subagent_section == "chat" and audience in ("subagent", "shared"):
                bucket = "subagent"
            else:
                continue
        elif section_key == "chat":
            bucket = "subagent" if audience == "subagent" else "chat"
        else:
            bucket = section_key
        if bucket not in tool_sections:
            meta = SECTION_META.get(bucket, {"label": bucket.replace("_", " ").title(), "description": ""})
            tool_sections[bucket] = {
                "label": meta["label"],
                "description": meta["description"],
                "tools": [],
            }
        tool_sections[bucket]["tools"].append({
            "name": name,
            "description": tool.description,
            "enabled": org_tools.get(name, True) is not False,
            "note": TOOL_NOTES.get(name, ""),
        })

    # Build skills data for the settings page, split by audience into the
    # main-agent skills and the sub-agent specializations subsections.
    from agent_skills.services import skill_enabled_by_default

    visible_skills = list(
        AgentSkill.objects.filter(level="system", is_active=True)
    ) + list(
        AgentSkill.objects.filter(level="org", organization=org, is_active=True)
    )
    skills_data = []
    subagent_skills_data = []
    toolkit_skills_data = []
    for skill in sorted(visible_skills, key=lambda s: s.name):
        sp = org_skills_prefs.get(skill.slug, {})
        tool_toggles = sp.get("tools", {})
        entry = {
            "slug": skill.slug,
            "name": skill.name,
            "emoji": skill.emoji,
            "description": skill.description,
            "tool_names": skill.tool_names or [],
            "enabled": sp.get("enabled", skill_enabled_by_default(skill)) is not False,
            "tools": {t: tool_toggles.get(t, True) is not False for t in (skill.tool_names or [])},
        }
        if getattr(skill, "audience", "main") == "subagent":
            subagent_skills_data.append(entry)
        elif skill.kind == AgentSkill.Kind.TOOLKIT:
            toolkit_skills_data.append(entry)
        else:
            # main + shared playbooks
            skills_data.append(entry)

    org_subagent_prefs = org_prefs.get("subagents", {})
    parallel_subagents = org_subagent_prefs.get("parallel", True)
    pii_scan_enabled = org_prefs.get("pii_scan_enabled", True)
    pii_quarantine_enabled = org_prefs.get("pii_quarantine_enabled", True)

    from core.preferences import DEFAULT_MAX_CONTEXT_TOKENS

    org_max_context_tokens = org_prefs.get("max_context_tokens", DEFAULT_MAX_CONTEXT_TOKENS)
    if not isinstance(org_max_context_tokens, int):
        org_max_context_tokens = DEFAULT_MAX_CONTEXT_TOKENS

    # Per-tier sub-agent context budgets (0 = unlimited), one row per tier.
    stored_budgets = org_subagent_prefs.get("context_budget", {}) or {}
    subagent_budget_rows = [
        {
            "tier": tier,
            "label": _SUBAGENT_TIER_LABELS[tier],
            "value": v if isinstance((v := stored_budgets.get(tier)), int) else 0,
        }
        for tier in SUBAGENT_TIERS
    ]

    from llm.transcription_registry import (
        canonical_transcription_model_id,
        get_all_transcription_models,
        normalize_transcription_model_ids,
    )

    # Retired IDs (stored prefs, config vars) are shown as their successors so
    # checkboxes and selects match what get_preferences resolves.
    system_transcription_models = normalize_transcription_model_ids(
        getattr(django_settings, "TRANSCRIPTION_ALLOWED_MODELS", [])
    )
    org_allowed_transcription = org_prefs.get("allowed_transcription_models")
    if isinstance(org_allowed_transcription, list):
        org_allowed_transcription = normalize_transcription_model_ids(org_allowed_transcription)
    org_transcription_models = org_prefs.get("transcription_models", {})
    if not isinstance(org_transcription_models, dict):
        org_transcription_models = {}
    transcription_model_display = {
        mid: info.display_name for mid, info in get_all_transcription_models().items()
    }

    # Intersect the org list with the system allow-list (mirroring the image path
    # below and the save endpoint) so the dropdowns never offer a model that
    # org_transcription_model_update would reject with a 400.
    effective_allowed = (
        [m for m in org_allowed_transcription if m in system_transcription_models]
        if isinstance(org_allowed_transcription, list)
        else system_transcription_models
    )
    live_capable_transcription_models, upload_capable_transcription_models = (
        partition_transcription_models(effective_allowed)
    )
    system_transcription_default_live = canonical_transcription_model_id(
        getattr(django_settings, "TRANSCRIPTION_DEFAULT_MODEL_LIVE", ""), path="live",
    ) or ""
    system_transcription_default_upload = canonical_transcription_model_id(
        getattr(django_settings, "TRANSCRIPTION_DEFAULT_MODEL_UPLOAD", ""), path="file",
    ) or ""

    from core.languages import TRANSCRIPTION_LANGUAGE_CHOICES
    org_transcription_language = org_prefs.get("transcription_language", "")

    from llm.image_generation_registry import (
        canonical_image_model_id,
        get_image_generation_models,
        get_system_image_allowed_models,
        normalize_image_model_ids,
    )
    # Canonicalized (retired -> replacement) so stored prefs naming a retired
    # model still tick/select its replacement — mirrors core.preferences.
    system_image_models = get_system_image_allowed_models()
    org_allowed_image = org_prefs.get("allowed_image_models")
    if isinstance(org_allowed_image, list):
        org_allowed_image = normalize_image_model_ids(org_allowed_image)
    org_image_models = org_prefs.get("image_models", {})
    effective_image_allowed = (
        [m for m in org_allowed_image if m in system_image_models]
        if isinstance(org_allowed_image, list)
        else list(system_image_models)
    )
    image_model_display = {
        mid: info.display_name for mid, info in get_image_generation_models().items()
    }
    image_model_choices = [(m, image_model_display.get(m, m)) for m in system_image_models]
    effective_image_choices = [(m, image_model_display.get(m, m)) for m in effective_image_allowed]

    effective_org_allowed = [m for m in org_allowed if m in system_models] if org_allowed else list(system_models)

    org_feature_models = org_prefs.get("feature_models", {})
    _ORG_FEATURE_META = {
        "chat": ("Chat", "The default model for new chats. Members can still choose a different model for an individual conversation."),
        "thread_title": ("Chat title", "Names each new chat from its first message."),
        "thread_emoji": ("Chat emoji", "Picks an emoji for a chat when asked to tag it."),
        "canvas_title": ("Canvas title", "Names a canvas created by importing a file."),
        "image_description": ("Chat image description", "Describes pictures in chat and meeting attachments so the model can read them. Requires a vision-capable model."),
        "message_summary": ("Message summary", "When conversations get long, this model summarizes the chat history to stay within the context window."),
        "guardrails_classifier": ("Guardrails classifier", "Screens every user message and profile description for adversarial or policy-violating content. A cheap, fast model is ideal here since it only flags content for further review."),
        "guardrails_reviewer": ("Guardrails reviewer", "Reviews content flagged by the classifier and decides whether action is needed (warn, block message, ban user, etc.). A stronger model is recommended since it actually makes the final decision."),
        "document_description": ("Document description", f"Generates a short description of uploaded documents to help {django_settings.ASSISTANT_NAME} judge relevance."),
        "document_image_description": ("Image description", "Describes images uploaded to data rooms so they become searchable. Requires a vision-capable model; if none is allowed, image uploads are disabled."),
        "spreadsheet_description": ("Spreadsheet description", "Describes each sheet of an uploaded spreadsheet and verifies its header row from a rendered preview. Requires a vision-capable model; without one, spreadsheets still upload with heuristic headers and no descriptions."),
        "skill_emoji": ("Skill emoji", "Picks an emoji for newly created skills."),
        "guardrail_chunk_scan": ("Chunk scan", "Scans document chunks for hidden adversarial content during file processing. Runs on every chunk, so a cheap, fast model keeps costs low."),
        "pii_scan": ("PII classification", "Classifies documents by GDPR personal data categories during processing. Uses a medium-tier model for accuracy."),
        "subagent_low": ("Low-quality sub-agents", "For simple, well-defined delegated work, such as lookups, narrow searches and summaries."),
        "subagent_medium": ("Medium-quality sub-agents", "Handle most delegated work, such as web research, summaries and lookups."),
        "subagent_high": ("High-quality sub-agents", f"Used rarely, only for tasks that need exceptional intelligence. {django_settings.ASSISTANT_NAME} picks the model quality for each sub-agent."),
        "decisions_quick": ("Quick decisions model", "Answers structured yes/no, multiple-choice and scoring questions through OpenAI's Decisions endpoint — fast and cheap. Only models that endpoint accepts are offered."),
        "decisions_structured": ("Structured decisions model", "Answers the same questions with a normal structured-output call. Used for every decision when quick decisions are off, and as the fallback when they fail or are unavailable."),
        **{c.feature_key: (c.label, "") for c in AUTO_CATEGORIES},
    }
    org_features = build_feature_rows(
        "org", org_feature_models, effective_org_allowed, _ORG_FEATURE_META
    )
    # The sub-agent per-tier model overrides render in the Sub-agents section, not
    # the generic feature-override list, so split them out. They stay in
    # model_options["features"] below, so the client's live re-populate still works.
    _SUBAGENT_MODEL_KEYS = set(SUBAGENT_TIER_FEATURES.values())
    subagent_model_rows = [r for r in org_features if r["key"] in _SUBAGENT_MODEL_KEYS]
    for row in subagent_model_rows:
        tier = next(t for t, f in SUBAGENT_TIER_FEATURES.items() if f == row["key"])
        row["reasoning"] = _subagent_reasoning_row(org, tier)
    org_features = [r for r in org_features if r["key"] not in _SUBAGENT_MODEL_KEYS]
    # Likewise the Decisions rows render in their own section (toggle + the two
    # pathways). The quick row is absent when no allowed model has the capability.
    _DECISIONS_KEYS = {"decisions_quick", "decisions_structured"}
    decisions_rows = {r["key"]: r for r in org_features if r["key"] in _DECISIONS_KEYS}
    org_features = [r for r in org_features if r["key"] not in _DECISIONS_KEYS]
    decisions_structured_row = decisions_rows.get("decisions_structured")
    if decisions_structured_row is not None:
        decisions_structured_row["reasoning"] = _feature_reasoning_row(org, "decisions_structured")
    # Automatic model choice: one model + reasoning row per routing category,
    # in its own section (chat.auto_model.AUTO_CATEGORIES order).
    _auto_rows = {r["key"]: r for r in org_features if r["key"] in _AUTO_FEATURE_KEYS}
    org_features = [r for r in org_features if r["key"] not in _AUTO_FEATURE_KEYS]
    auto_model_rows = [_auto_rows[k] for k in _AUTO_FEATURE_KEYS if k in _auto_rows]
    for row in auto_model_rows:
        row["reasoning"] = _feature_reasoning_row(org, row["key"])
    from core.preferences import FEATURE_DEFAULTS

    for row in org_features:
        if FEATURE_DEFAULTS[row["key"]].reasoning_control:
            row["reasoning"] = _feature_reasoning_row(org, row["key"])

    # Full (allowed-independent) eligible model lists per tier and per feature.
    # The Model-defaults and Feature-override dropdowns are server-rendered only
    # with the currently-allowed models; the client uses this to re-populate them
    # live when the admin toggles the allowed-models checklist (no page reload).
    model_options = {
        "tiers": {key: list(system_models) for key in ("primary", "medium", "cheap")},
        "features": {
            row["key"]: row["eligible_models"]
            for row in build_feature_rows(
                "org", org_feature_models, system_models, _ORG_FEATURE_META
            )
        },
    }
    decisions = {
        "quick_enabled": bool(org_prefs.get(DECISIONS_QUICK_PREF, True)),
        "quick_row": decisions_rows.get("decisions_quick"),
        # Whether ANY system model could serve the quick pathway — tells the
        # template whether allowing a model would help when quick_row is None.
        "quick_available_system": bool(model_options["features"].get("decisions_quick")),
        "structured_row": decisions_structured_row,
    }

    from core.fonts import org_font_families

    org_fonts = org_font_families(org)

    from chat.slides.theme import (
        SLIDE_COLOR_FIELD_META,
        SLIDE_FONT_FAMILIES,
        SLIDE_FONT_FIELD_META,
        SLIDE_SIZE_FIELD_META,
        SLIDE_TABLE_FIELD_META,
        get_org_slide_style,
        preset_style_fields,
        preset_swatches,
    )

    org_slide_style = get_org_slide_style(org)

    return render(request, "accounts/org_settings.html", {
        "org": org,
        "ds": _doc_styles_context("org", org),
        "slide_theme_presets": preset_swatches(),
        "slide_style": org_slide_style,
        "slide_style_json": json.dumps(org_slide_style),
        "slide_preset_fields_json": json.dumps(preset_style_fields()),
        "slide_font_families": SLIDE_FONT_FAMILIES,
        "slide_color_fields": SLIDE_COLOR_FIELD_META,
        "slide_font_fields": SLIDE_FONT_FIELD_META,
        "slide_size_fields": SLIDE_SIZE_FIELD_META,
        "slide_table_fields": SLIDE_TABLE_FIELD_META,
        "org_fonts": org_fonts,
        "org_fonts_json": json.dumps(org_fonts),
        "slide_editor_fonts_json": json.dumps(org_fonts),
        "monthly_budget_per_user": org_prefs.get("monthly_budget_per_user", 0),
        "monthly_budget_org": org_prefs.get("monthly_budget_org", 0),
        "system_models": system_models,
        "system_models_data": system_models_data,
        "org_allowed": org_allowed,
        "org_models": org_models,
        "org_models_json": json.dumps(org_models),
        "org_tools_json": json.dumps(org_tools),
        "tool_sections": tool_sections,
        "skills_data": skills_data,
        "subagent_skills_data": subagent_skills_data,
        "toolkit_skills_data": toolkit_skills_data,
        "skills_data_json": json.dumps(
            skills_data + subagent_skills_data + toolkit_skills_data
        ),
        "parallel_subagents": parallel_subagents,
        "pii_scan_enabled": pii_scan_enabled,
        "pii_quarantine_enabled": pii_quarantine_enabled,
        "org_max_context_tokens": org_max_context_tokens,
        "subagent_budget_rows": subagent_budget_rows,
        "system_transcription_models": system_transcription_models,
        "org_allowed_transcription": org_allowed_transcription,
        "org_transcription_default": canonical_transcription_model_id(
            org_transcription_models.get("default"), path="file") or "",
        "org_transcription_default_live": canonical_transcription_model_id(
            org_transcription_models.get("live"), path="live") or "",
        "org_transcription_default_upload": canonical_transcription_model_id(
            org_transcription_models.get("upload"), path="file") or "",
        "live_capable_transcription_models": live_capable_transcription_models,
        "upload_capable_transcription_models": upload_capable_transcription_models,
        "system_transcription_default_live": system_transcription_default_live,
        "system_transcription_default_upload": system_transcription_default_upload,
        "org_transcription_language": org_transcription_language or "",
        "transcription_language_choices": TRANSCRIPTION_LANGUAGE_CHOICES,
        "transcription_model_display": transcription_model_display,
        "system_image_models": system_image_models,
        "org_allowed_image": org_allowed_image,
        "org_image_default": canonical_image_model_id(org_image_models.get("default")) or "",
        "image_model_display": image_model_display,
        "image_model_choices": image_model_choices,
        "effective_image_allowed": effective_image_allowed,
        "effective_image_choices": effective_image_choices,
        "org_features": org_features,
        "subagent_model_rows": subagent_model_rows,
        "decisions": decisions,
        "auto_model_rows": auto_model_rows,
        "chat_auto_default": bool(org_prefs.get(CHAT_AUTO_DEFAULT_PREF, False)),
        "tiers": build_tier_rows(system_defaults, effective_org_allowed),
        "model_options_json": json.dumps(model_options),
    })


@login_required
@require_POST
@org_admin_required
def org_allowed_models_update(request):
    """Set org's allowed_models list."""
    from llm.service.policies import get_allowed_models

    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    models = data.get("allowed_models", [])
    if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
        return JsonResponse({"error": "allowed_models must be a list of strings"}, status=400)

    # Chat can't run on zero models and the resolver treats an empty list as
    # "no models" (not a friendly fallback), so unchecking everything must be
    # rejected rather than silently allowing all. Leaving all boxes checked
    # posts the full list, which the resolver already treats as "allow all".
    if not models:
        return JsonResponse(
            {"error": "Select at least one model, or leave all selected to allow every model."},
            status=400,
        )

    # Validate all are in system allowlist
    system_models = get_allowed_models()
    invalid = [m for m in models if m not in system_models]
    if invalid:
        return JsonResponse({"error": f"These models aren't available: {', '.join(invalid)}."}, status=400)

    def mutate(prefs):
        prefs["allowed_models"] = models

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, "allowed_models": models})


@login_required
@require_POST
@org_admin_required
def org_styles_update(request):
    """Set the org's document export styles (fonts/colours)."""
    from core.styles import validate_styles

    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    clean, error = validate_styles(data)
    if error:
        return JsonResponse({"error": error}, status=400)

    def mutate(prefs):
        prefs["styles"] = clean

    update_org_preferences(membership.org_id, mutate)

    # Resolve the chosen fonts now (pre-warming Google fetches) so the UI can warn
    # immediately when a font will be substituted or fall back in PDF export.
    from core.fonts import resolve_fonts

    font_notes = [
        {"requested": res.requested, "fidelity": res.fidelity, "note": res.note}
        for res in resolve_fonts(clean, membership.org).values()
        if res.fidelity in ("visual", "fallback") and res.note
    ]
    return JsonResponse({"ok": True, "styles": clean, "font_notes": font_notes})


@login_required
@require_POST
@org_admin_required
def org_slide_style_update(request):
    """Set the org's default slide theme (seeds new decks authored in the org)."""
    from chat.slides.theme import validate_org_slide_style

    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    clean, error = validate_org_slide_style(data, org=membership.org)
    if error:
        return JsonResponse({"error": error}, status=400)

    def mutate(prefs):
        prefs["slide_theme"] = clean

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, "slide_theme": clean})


@login_required
@require_POST
@org_admin_required
@ratelimit(key="user", rate="30/h", method="POST", block=True)
def org_fonts_upload(request):
    """Upload one org brand-font face (.ttf/.otf/.woff/.woff2) for PDF export."""
    from core.fonts import ingest_uploaded_font, org_font_families

    membership = request.org_membership

    max_bytes = getattr(django_settings, "FONT_UPLOAD_MAX_SIZE_BYTES", 5_000_000)
    # Reject oversized requests from Content-Length BEFORE request.FILES spools the
    # whole multipart body to disk (parity with the logo/avatar upload endpoints).
    too_large = _reject_oversized_request(
        request, max_bytes + 1_000_000, message="Font is too large."
    )
    if too_large:
        return too_large

    upload = request.FILES.get("file")
    if not upload:
        return JsonResponse({"error": "No file uploaded."}, status=400)
    if upload.size > max_bytes:
        return JsonResponse(
            {"error": f"Font is too large (max {max_bytes // 1_000_000} MB)."}, status=400
        )
    try:
        ingest_uploaded_font(
            membership.org,
            filename=upload.name,
            data=upload.read(),
            created_by=request.user,
            max_bytes=max_bytes,
        )
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    return JsonResponse({"ok": True, "fonts": org_font_families(membership.org)})


@login_required
@require_POST
@org_admin_required
def org_fonts_delete(request):
    """Delete all faces of an uploaded font family for the org."""
    from accounts.models import FontAsset
    from core.fonts import org_font_families

    membership = request.org_membership
    data, err = _parse_json_body(request)
    if err:
        return err
    family_norm = (data.get("family_norm") or "").strip()
    if not family_norm:
        return JsonResponse({"error": "Missing font family."}, status=400)

    FontAsset.objects.filter(
        organization=membership.org,
        source=FontAsset.SOURCE_UPLOAD,
        family_norm=family_norm,
    ).delete()
    return JsonResponse({"ok": True, "fonts": org_font_families(membership.org)})


# ~18 MB image + multipart framing headroom, rejected from Content-Length before
# Django spools the body to disk (same budget as the profile picture).
LOGO_REQUEST_MAX_BYTES = 18_000_000


@login_required
@require_POST
@org_admin_required
@ratelimit(key="user", rate="30/h", method="POST", block=True)
def org_logo_upload(request):
    """Upload the org's brand logo (PNG/JPEG/WebP) for document headers."""
    from accounts.avatars import InvalidLogo, process_org_logo

    membership = request.org_membership

    too_large = _reject_oversized_request(
        request,
        getattr(django_settings, "LOGO_REQUEST_MAX_BYTES", LOGO_REQUEST_MAX_BYTES),
        message="Image is too large.",
    )
    if too_large:
        return too_large

    upload = request.FILES.get("logo")
    if not upload:
        return JsonResponse({"error": "No image was provided."}, status=400)

    try:
        ext, processed = process_org_logo(upload)
    except InvalidLogo as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    org = membership.org
    # Save the new file first, then delete the old one only after the DB commit,
    # so a storage failure leaves the old (working) logo referenced rather than a
    # dangling pointer.
    old_name = org.logo.name if org.logo else None
    org.logo.save(f"org_{org.pk}.{ext}", processed, save=False)
    org.save(update_fields=["logo"])
    if old_name and old_name != org.logo.name:
        _delete_stored_file_on_commit(org.logo.storage, old_name)

    return JsonResponse({"ok": True, "url": org.logo.url})


@login_required
@require_POST
@org_admin_required
def org_logo_delete(request):
    """Remove the org's brand logo."""
    membership = request.org_membership
    org = membership.org
    if org.logo:
        org.logo.delete(save=False)
        org.save(update_fields=["logo"])
    return JsonResponse({"ok": True})


# ---------------------------------------------------------------------------
# Personal document styles (Settings → Document styles). A member overrides any
# org style field for their own exports; only the fields that differ from the
# org's are stored (UserSettings.preferences["styles"]), so the rest keep
# following the org. A personal logo and personal fonts work like the org's.
# ---------------------------------------------------------------------------
# Field → label for the personal "Customized: …" status line.
_STYLE_FIELD_LABELS = {
    "body_font": "Body font", "body_size": "Body font",
    "heading_font": "Heading font", "heading_color": "Heading colour",
    "body_color": "Body text colour",
    "accent_color": "Tables", "table_border_style": "Tables",
    "table_border_color": "Tables", "table_banded": "Tables",
    "header_text": "Header", "header_font": "Header", "header_size": "Header",
    "header_color": "Header", "header_bold": "Header", "header_italic": "Header",
    "header_logo_position": "Logo",
    "footer_text": "Footer", "footer_font": "Footer", "footer_size": "Footer",
    "footer_color": "Footer", "footer_bold": "Footer", "footer_italic": "Footer",
    "footer_page_numbers": "Footer",
}


def _doc_styles_context(scope, org, user=None) -> dict:
    """Context (``ds``) for the shared document styles editor
    (templates/accounts/_doc_styles_section.html + static/js/doc-styles-editor.js).

    ``scope`` "org" edits the org's styles; "user" edits ``user``'s overrides
    on top of them (``styles`` is then the effective set).
    """
    from django.urls import reverse

    from core.fonts import org_font_families, user_font_families
    from core.styles import FONT_CHOICES, get_org_styles, get_user_style_overrides

    org_styles = get_org_styles(org)
    org_fonts = org_font_families(org) if org is not None else []
    org_logo_url = org.logo.url if org is not None and org.logo else ""
    default_label = "your organization's styles" if org is not None else "the default styles"
    if scope == "user":
        overrides = get_user_style_overrides(user)
        styles = {**org_styles, **overrides}
        user_fonts = user_font_families(user)
        settings_row = UserSettings.objects.filter(user=user).only("export_logo").first()
        own_logo_url = settings_row.export_logo.url if settings_row and settings_row.export_logo else ""
        urls = {
            "save": reverse("accounts:preferences_styles_update"),
            "reset": reverse("accounts:preferences_styles_reset"),
            "font_upload": reverse("accounts:preferences_fonts_upload"),
            "font_delete": reverse("accounts:preferences_fonts_delete"),
            "logo_upload": reverse("accounts:preferences_logo_upload"),
            "logo_delete": reverse("accounts:preferences_logo_delete"),
        }
        managed_fonts = user_fonts
        section_id = "document-styles"
    else:
        overrides = {}
        styles = org_styles
        user_fonts = []
        own_logo_url = org_logo_url
        urls = {
            "save": reverse("accounts:org_styles_update"),
            "font_upload": reverse("accounts:org_fonts_upload"),
            "font_delete": reverse("accounts:org_fonts_delete"),
            "logo_upload": reverse("accounts:org_logo_upload"),
            "logo_delete": reverse("accounts:org_logo_delete"),
        }
        managed_fonts = org_fonts
        section_id = "styles"

    logo_url = own_logo_url or (org_logo_url if scope == "user" else "")
    return {
        "scope": scope,
        "section_id": section_id,
        "styles": styles,
        "font_choices": FONT_CHOICES,
        "org_fonts": org_fonts,
        "user_fonts": user_fonts,
        "managed_fonts": managed_fonts,
        "logo_url": logo_url,
        "logo_is_own": bool(own_logo_url),
        "is_customized": bool(overrides) or (scope == "user" and bool(own_logo_url)),
        "default_label": default_label,
        "config": {
            "scope": scope,
            "urls": urls,
            "styles": styles,
            "org_styles": org_styles,
            "org_fonts": org_fonts,
            "user_fonts": user_fonts,
            "own_logo_url": own_logo_url,
            "org_logo_url": org_logo_url,
            "default_label": default_label,
            "field_labels": _STYLE_FIELD_LABELS if scope == "user" else {},
        },
    }


def _user_styles_payload(user, org):
    """Effective + org styles and the stored overrides, for the settings UI."""
    from core.styles import get_org_styles, get_user_style_overrides

    invalidate_user_preferences_cache(user)
    org_styles = get_org_styles(org)
    overrides = get_user_style_overrides(user)
    return {"styles": {**org_styles, **overrides}, "org_styles": org_styles, "overrides": overrides}


@login_required
@require_POST
def preferences_styles_update(request):
    """Save the user's document styles (full payload); stores only the fields
    that differ from the org's."""
    from accounts.models import get_user_org
    from core.fonts import resolve_fonts
    from core.styles import compute_user_overrides, get_org_styles, validate_styles

    data, err = _parse_json_body(request)
    if err:
        return err
    clean, error = validate_styles(data)
    if error:
        return JsonResponse({"error": error}, status=400)

    org = get_user_org(request.user)
    overrides = compute_user_overrides(clean, get_org_styles(org))

    def mutate(prefs):
        if overrides:
            prefs["styles"] = overrides
        else:
            prefs.pop("styles", None)

    update_user_preferences(request.user, mutate)

    font_notes = [
        {"requested": res.requested, "fidelity": res.fidelity, "note": res.note}
        for res in resolve_fonts(clean, org, user=request.user).values()
        if res.fidelity in ("visual", "fallback") and res.note
    ]
    return JsonResponse({"ok": True, **_user_styles_payload(request.user, org), "font_notes": font_notes})


@login_required
@require_POST
def preferences_styles_reset(request):
    """Back to the organization's styles: drop every override and the personal
    logo. Personal fonts stay uploaded (a library, just no longer selected)."""
    from accounts.models import get_user_org

    update_user_preferences(request.user, lambda prefs: prefs.pop("styles", None))
    with transaction.atomic():
        settings_row, _ = UserSettings.objects.select_for_update().get_or_create(user=request.user)
        if settings_row.export_logo:
            old_name = settings_row.export_logo.name
            storage = settings_row.export_logo.storage
            settings_row.export_logo = ""
            settings_row.save(update_fields=["export_logo"])
            _delete_stored_file_on_commit(storage, old_name)
    return JsonResponse({"ok": True, **_user_styles_payload(request.user, get_user_org(request.user))})


@login_required
@require_POST
@ratelimit(key="user", rate="30/h", method="POST", block=True)
def preferences_fonts_upload(request):
    """Upload one personal font face, usable only in the user's own exports."""
    from core.fonts import ingest_uploaded_font, user_font_families

    max_bytes = getattr(django_settings, "FONT_UPLOAD_MAX_SIZE_BYTES", 5_000_000)
    too_large = _reject_oversized_request(
        request, max_bytes + 1_000_000, message="Font is too large."
    )
    if too_large:
        return too_large

    upload = request.FILES.get("file")
    if not upload:
        return JsonResponse({"error": "No file uploaded."}, status=400)
    if upload.size > max_bytes:
        return JsonResponse(
            {"error": f"Font is too large (max {max_bytes // 1_000_000} MB)."}, status=400
        )
    try:
        ingest_uploaded_font(
            user=request.user,
            filename=upload.name,
            data=upload.read(),
            created_by=request.user,
            max_bytes=max_bytes,
        )
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    return JsonResponse({"ok": True, "fonts": user_font_families(request.user)})


@login_required
@require_POST
def preferences_fonts_delete(request):
    """Delete all faces of one of the user's personal font families."""
    from accounts.models import FontAsset
    from core.fonts import user_font_families

    data, err = _parse_json_body(request)
    if err:
        return err
    family_norm = _str_field(data, "family_norm")
    if not family_norm:
        return JsonResponse({"error": "Missing font family."}, status=400)

    FontAsset.objects.filter(
        user=request.user,
        organization__isnull=True,
        source=FontAsset.SOURCE_UPLOAD,
        family_norm=family_norm,
    ).delete()
    return JsonResponse({"ok": True, "fonts": user_font_families(request.user)})


@login_required
@require_POST
@ratelimit(key="user", rate="30/h", method="POST", block=True)
def preferences_logo_upload(request):
    """Upload the user's personal header logo (replaces the org's in their exports)."""
    from accounts.avatars import InvalidLogo, process_org_logo

    too_large = _reject_oversized_request(
        request,
        getattr(django_settings, "LOGO_REQUEST_MAX_BYTES", LOGO_REQUEST_MAX_BYTES),
        message="Image is too large.",
    )
    if too_large:
        return too_large

    upload = request.FILES.get("logo")
    if not upload:
        return JsonResponse({"error": "No image was provided."}, status=400)
    try:
        ext, processed = process_org_logo(upload)
    except InvalidLogo as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    with transaction.atomic():
        settings_row, _ = UserSettings.objects.select_for_update().get_or_create(user=request.user)
        old_name = settings_row.export_logo.name if settings_row.export_logo else None
        settings_row.export_logo.save(f"user_{request.user.pk}.{ext}", processed, save=False)
        settings_row.save(update_fields=["export_logo"])
        if old_name and old_name != settings_row.export_logo.name:
            _delete_stored_file_on_commit(settings_row.export_logo.storage, old_name)
    return JsonResponse({"ok": True, "url": settings_row.export_logo.url})


@login_required
@require_POST
def preferences_logo_delete(request):
    """Remove the user's personal logo; their exports use the org's again."""
    from accounts.models import get_user_org

    with transaction.atomic():
        settings_row, _ = UserSettings.objects.select_for_update().get_or_create(user=request.user)
        if settings_row.export_logo:
            settings_row.export_logo.delete(save=False)
            settings_row.save(update_fields=["export_logo"])
    org = get_user_org(request.user)
    org_logo_url = org.logo.url if org is not None and org.logo else ""
    return JsonResponse({"ok": True, "org_logo_url": org_logo_url})


# ---------------------------------------------------------------------------
# Slide themes v2 — named theme CRUD + per-theme logo (org + user scope). Org
# scope requires an org admin; user scope is the acting user's own themes. The
# org-settings page and the in-deck picker share these endpoints + the modal.
# ---------------------------------------------------------------------------
def _resolve_theme_scope(request, scope):
    """('org', org, None) / ('user', None, None) / (None, None, error_response)."""
    from accounts.views._helpers import get_admin_membership

    if scope == "org":
        m = get_admin_membership(request.user)
        if not m:
            return None, None, JsonResponse({"error": "Admin access required."}, status=403)
        return "org", m.org, None
    return "user", None, None


def _scope_themes(scope, org, user):
    from chat.slides import theme as theme_mod

    return theme_mod.org_slide_themes(org) if scope == "org" else theme_mod.user_full_slide_themes(user)


def _write_scope_prefs(scope, org, user, mutate):
    if scope == "org":
        update_org_preferences(org.id, mutate)
    else:
        update_user_preferences(user, mutate)


@login_required
@require_POST
def slide_theme_save(request):
    """Create or update a named slide theme (body: {scope, theme})."""
    from chat.slides import theme as theme_mod

    data, err = _parse_json_body(request)
    if err:
        return err
    scope, org, resp = _resolve_theme_scope(request, _str_field(data, "scope", "user"))
    if resp:
        return resp
    payload = data.get("theme") or {}
    clean, error = theme_mod.validate_slide_theme(payload, org=org)
    if error:
        return JsonResponse({"error": error}, status=400)

    tid = _str_field(payload, "id") or _str_field(data, "id")
    current = _scope_themes(scope, org, request.user)
    prior = next((t for t in current if t.get("id") == tid), None) if tid else None
    # The logo is uploaded via a separate endpoint; preserve it across a save.
    if prior and not clean.get("logo_ext"):
        clean["logo_ext"] = prior.get("logo_ext", "")
    if prior is not None:
        clean["id"] = tid
        themes = [clean if t.get("id") == tid else t for t in current]
    else:
        clean["id"] = theme_mod.new_slide_theme_id()
        themes = current + [clean]
        if scope == "user":
            themes = themes[-theme_mod.MAX_USER_SLIDE_THEMES:]

    _write_scope_prefs(scope, org, request.user, lambda prefs: prefs.__setitem__("slide_themes", themes))
    return JsonResponse({"ok": True, "theme": clean})


@login_required
@require_POST
def slide_theme_delete(request):
    """Delete a named theme + its logo (body: {scope, id})."""
    from chat.slides.logos import delete_slide_theme_logo

    data, err = _parse_json_body(request)
    if err:
        return err
    scope, org, resp = _resolve_theme_scope(request, _str_field(data, "scope", "user"))
    if resp:
        return resp
    tid = _str_field(data, "id")
    if not tid:
        return JsonResponse({"error": "Missing theme id."}, status=400)
    themes = [t for t in _scope_themes(scope, org, request.user) if t.get("id") != tid]

    def mutate(prefs):
        prefs["slide_themes"] = themes
        if prefs.get("slide_theme_default") == tid:
            prefs["slide_theme_default"] = ""

    _write_scope_prefs(scope, org, request.user, mutate)
    delete_slide_theme_logo(tid)
    return JsonResponse({"ok": True})


@login_required
@require_POST
def slide_theme_set_default(request):
    """Set the scope's default theme (body: {scope, id}) — a built-in id or one of
    the scope's own themes; id '' clears back to Forest."""
    from chat.slides import theme as theme_mod

    data, err = _parse_json_body(request)
    if err:
        return err
    scope, org, resp = _resolve_theme_scope(request, _str_field(data, "scope", "user"))
    if resp:
        return resp
    tid = _str_field(data, "id")
    valid = ({""} | {t["id"] for t in theme_mod.builtin_slide_themes()}
             | {t.get("id") for t in _scope_themes(scope, org, request.user)})
    if tid not in valid:
        return JsonResponse({"error": "Unknown theme."}, status=400)
    _write_scope_prefs(scope, org, request.user, lambda prefs: prefs.__setitem__("slide_theme_default", tid))
    return JsonResponse({"ok": True, "default": tid})


@login_required
@require_POST
@ratelimit(key="user", rate="60/h", method="POST", block=True)
def slide_theme_logo_upload(request):
    """Upload a per-theme logo (multipart: scope, theme_id, logo)."""
    from accounts.avatars import InvalidLogo, process_org_logo
    from chat.slides.logos import save_slide_theme_logo

    too_large = _reject_oversized_request(
        request, getattr(django_settings, "LOGO_REQUEST_MAX_BYTES", LOGO_REQUEST_MAX_BYTES),
        message="Image is too large.")
    if too_large:
        return too_large
    scope, org, resp = _resolve_theme_scope(request, (request.POST.get("scope") or "user"))
    if resp:
        return resp
    tid = (request.POST.get("theme_id") or "").strip()
    current = _scope_themes(scope, org, request.user)
    if not tid or not any(t.get("id") == tid for t in current):
        return JsonResponse({"error": "Save the theme before adding a logo."}, status=400)
    upload = request.FILES.get("logo")
    if not upload:
        return JsonResponse({"error": "No image was provided."}, status=400)
    try:
        ext, processed = process_org_logo(upload)
    except InvalidLogo as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    save_slide_theme_logo(tid, processed, ext)
    themes = [dict(t, logo_ext=ext) if t.get("id") == tid else t for t in current]
    _write_scope_prefs(scope, org, request.user, lambda prefs: prefs.__setitem__("slide_themes", themes))
    return JsonResponse({"ok": True, "logo_ext": ext})


@login_required
@require_POST
def slide_theme_logo_delete(request):
    """Remove a per-theme logo (body: {scope, id})."""
    from chat.slides.logos import delete_slide_theme_logo

    data, err = _parse_json_body(request)
    if err:
        return err
    scope, org, resp = _resolve_theme_scope(request, _str_field(data, "scope", "user"))
    if resp:
        return resp
    tid = _str_field(data, "id")
    current = _scope_themes(scope, org, request.user)
    if not tid or not any(t.get("id") == tid for t in current):
        return JsonResponse({"error": "Unknown theme."}, status=400)
    delete_slide_theme_logo(tid)
    themes = [dict(t, logo_ext="") if t.get("id") == tid else t for t in current]
    _write_scope_prefs(scope, org, request.user, lambda prefs: prefs.__setitem__("slide_themes", themes))
    return JsonResponse({"ok": True})


@login_required
@require_GET
def slide_theme_logo_serve(request):
    """Serve a theme's logo bytes (GET: scope, id) for the editor preview."""
    from django.http import Http404, HttpResponse

    from chat.slides.logos import slide_theme_logo_bytes

    scope, org, resp = _resolve_theme_scope(request, (request.GET.get("scope") or "user"))
    if resp:
        return resp
    tid = (request.GET.get("id") or "").strip()
    theme = next((t for t in _scope_themes(scope, org, request.user) if t.get("id") == tid), None)
    if not theme or not theme.get("logo_ext"):
        raise Http404
    data = slide_theme_logo_bytes(tid, theme["logo_ext"])
    if not data:
        raise Http404
    ext = theme["logo_ext"]
    ct = {"png": "image/png", "webp": "image/webp"}.get(ext, "image/jpeg")
    return HttpResponse(data, content_type=ct)


# The four faces each bundled slide family ships (weight, style) -> filename face.
_SLIDE_BUNDLED_FACES = {
    (400, "normal"): "Regular",
    (700, "normal"): "Bold",
    (400, "italic"): "Italic",
    (700, "italic"): "BoldItalic",
}
_FONT_CT = {"truetype": "font/ttf", "opentype": "font/otf", "woff": "font/woff", "woff2": "font/woff2"}


@login_required
@require_GET
def slide_fonts_css(request):
    """``@font-face`` rules for every family selectable in the slide theme editor —
    the bundled slide fonts plus the org's uploaded fonts — so the theme previews
    (editor modal, deck picker, org theme list) render text in the real faces.
    Declarations are lazy: the browser only downloads a face when rendered text
    uses its family."""
    from urllib.parse import urlencode

    from django.http import HttpResponse
    from django.urls import reverse

    from accounts.models import FontAsset, get_user_org
    from chat.slides.theme import SLIDE_FONT_FAMILIES

    file_url = reverse("accounts:slide_font_file")

    def face_rule(family, weight, style, fmt, params):
        return (
            "@font-face{font-family:'%s';font-weight:%d;font-style:%s;"
            "src:url(%s?%s) format('%s');font-display:swap}"
            % (family.replace("'", ""), weight, style, file_url, urlencode(params), fmt)
        )

    rules = []
    for key, _label in SLIDE_FONT_FAMILIES:
        for (weight, style), _face in _SLIDE_BUNDLED_FACES.items():
            rules.append(face_rule(key, weight, style, "truetype",
                                   {"family": key, "weight": weight, "style": style}))
    org = get_user_org(request.user)
    if org is not None:
        rows = FontAsset.objects.filter(
            organization=org, source=FontAsset.SOURCE_UPLOAD
        ).order_by("family", "weight", "style")
        for row in rows:
            rules.append(face_rule(
                row.family, row.weight, row.style, row.font_format or "truetype",
                {"family": row.family_norm, "weight": row.weight, "style": row.style},
            ))
    resp = HttpResponse("\n".join(rules), content_type="text/css")
    resp["Cache-Control"] = "private, max-age=300"
    return resp


@login_required
@require_GET
def slide_font_file(request):
    """Serve one font face (GET: family, weight, style) for :func:`slide_fonts_css`.
    The requesting user's org-uploaded faces win over the bundled families."""
    from pathlib import Path

    from django.http import Http404, HttpResponse

    from accounts.models import FontAsset, get_user_org
    from chat.slides.theme import SLIDE_FONT_FAMILIES
    from core.fonts import normalize_font_name

    family = normalize_font_name(request.GET.get("family") or "")
    style = "italic" if (request.GET.get("style") or "") == "italic" else "normal"
    try:
        weight = int(request.GET.get("weight") or 400)
    except ValueError:
        weight = 400
    if not family:
        raise Http404

    org = get_user_org(request.user)
    if org is not None:
        row = FontAsset.objects.filter(
            organization=org, source=FontAsset.SOURCE_UPLOAD,
            family_norm=family, weight=weight, style=style,
        ).first()
        if row is not None:
            try:
                data = row.blob.read()
            except Exception:  # noqa: BLE001 — orphaned blob (e.g. bucket swap)
                data = None
            if data:
                resp = HttpResponse(data, content_type=_FONT_CT.get(row.font_format, "font/ttf"))
                resp["Cache-Control"] = "private, max-age=86400"
                return resp

    key = next((k for k, _ in SLIDE_FONT_FAMILIES if normalize_font_name(k) == family), None)
    if key is None:
        raise Http404
    face = _SLIDE_BUNDLED_FACES.get((weight, style), "Regular")
    path = Path(__file__).resolve().parents[2] / "core" / "assets" / "fonts" / key / f"{key}-{face}.ttf"
    if not path.exists():
        raise Http404
    resp = HttpResponse(path.read_bytes(), content_type="font/ttf")
    resp["Cache-Control"] = "private, max-age=86400"
    return resp


@login_required
@require_GET
def slide_themes_list(request):
    """Available themes (builtin + org + user) for the picker/settings to render."""
    from accounts.models import get_membership
    from accounts.views._helpers import get_admin_membership
    from chat.slides import theme as theme_mod

    mem = get_membership(request.user)
    org = mem.org if mem else None
    out = []
    for t in theme_mod.list_available_themes(request.user, org):
        out.append({**t, "scope": t.get("scope", ""),
                    "has_logo": bool(t.get("logo_ext")), "swatch": theme_mod.theme_swatch(t)})
    return JsonResponse({
        "ok": True, "themes": out,
        "user_default": theme_mod._user_default_theme_id(request.user),
        "org_default": theme_mod._org_default_theme_id(org),
        "is_org_admin": bool(get_admin_membership(request.user)),
    })


@login_required
@require_POST
@org_admin_required
def org_allowed_transcription_models_update(request):
    """Set org's allowed transcription models list."""
    from django.conf import settings as django_settings

    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    from llm.transcription_registry import normalize_transcription_model_ids

    models = data.get("allowed_transcription_models")
    if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
        return JsonResponse({"error": "allowed_transcription_models must be a list of strings"}, status=400)

    system_models = normalize_transcription_model_ids(
        getattr(django_settings, "TRANSCRIPTION_ALLOWED_MODELS", [])
    )
    invalid = [
        m for m in models
        if not (normalized := normalize_transcription_model_ids([m]))
        or any(n not in system_models for n in normalized)
    ]
    if invalid:
        return JsonResponse({"error": f"These models aren't available: {', '.join(invalid)}."}, status=400)
    # Stored canonical, so retired IDs heal on the next save.
    models = normalize_transcription_model_ids(models)

    def mutate(prefs):
        prefs["allowed_transcription_models"] = models

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, "allowed_transcription_models": models})


@login_required
@require_POST
@org_admin_required
def org_transcription_model_update(request):
    """Set an organization-level default transcription model.

    Accepts ``kind`` in the POST body: ``default`` (generic), ``live``
    (must be a streaming-capable model), or ``upload`` (a file-transcription
    model). Unknown / missing ``kind`` is treated as ``default``. Retired IDs
    are stored as their successor for the kind's path.
    """
    from llm.transcription_registry import (
        canonical_transcription_model_id,
        get_all_transcription_models,
        get_transcription_model_info,
        normalize_transcription_model_ids,
    )

    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    model = (data.get("model") or "").strip() or None
    kind = (data.get("kind") or "default").strip().lower()
    if kind not in ("default", "live", "upload"):
        return JsonResponse({"error": "Invalid kind"}, status=400)

    if model:
        org_allowed = (membership.org.preferences or {}).get("allowed_transcription_models")
        system_models = normalize_transcription_model_ids(
            getattr(django_settings, "TRANSCRIPTION_ALLOWED_MODELS", [])
        )
        effective = (
            [m for m in normalize_transcription_model_ids(org_allowed) if m in system_models]
            if isinstance(org_allowed, list) else system_models
        )
        path = "live" if kind == "live" else "file"
        # A current model picked for the wrong path is a mistake worth saying
        # so; a retired ID quietly becomes its successor for this path.
        if model in get_all_transcription_models():
            info = get_transcription_model_info(model)
            if kind == "live" and not info.supports_live_streaming:
                return JsonResponse(
                    {"error": "This model cannot be used for live transcription."}, status=400,
                )
            if kind != "live" and not info.supports_file_transcription:
                return JsonResponse(
                    {"error": "This model cannot be used for file transcription."}, status=400,
                )
        canonical = canonical_transcription_model_id(model, path=path)
        if not canonical or canonical not in effective:
            return JsonResponse({"error": "Model not in allowed list"}, status=400)
        model = canonical

    def mutate(prefs):
        transcription_models = prefs.get("transcription_models", {})
        transcription_models[kind] = model
        prefs["transcription_models"] = transcription_models

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, "model": model, "kind": kind})


@login_required
@require_POST
@org_admin_required
def org_transcription_language_update(request):
    """Set the organization-level default transcription language.

    Values: ``""`` clears the org default (falls back to the system default,
    auto-detect), ``"auto"`` for explicit auto-detect, or a whitelisted code.
    Individual users may override this on their own settings page.
    """
    from core.languages import VALID_TRANSCRIPTION_LANGUAGE_VALUES

    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    language = (data.get("language") or "").strip().lower()
    if language not in VALID_TRANSCRIPTION_LANGUAGE_VALUES:
        return JsonResponse({"error": f"Unsupported language '{language}'."}, status=400)

    def mutate(prefs):
        if language:
            prefs["transcription_language"] = language
        else:
            prefs.pop("transcription_language", None)

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, "language": language})


@login_required
@require_POST
@org_admin_required
def org_allowed_image_models_update(request):
    """Set org's allowed image generation models list."""
    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    models = data.get("allowed_image_models")
    if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
        return JsonResponse({"error": "allowed_image_models must be a list of strings"}, status=400)

    from llm.image_generation_registry import (
        canonical_image_model_id,
        get_system_image_allowed_models,
        normalize_image_model_ids,
    )

    system_models = get_system_image_allowed_models()
    invalid = [m for m in models if canonical_image_model_id(m) not in system_models]
    if invalid:
        return JsonResponse({"error": f"These models aren't available: {', '.join(invalid)}."}, status=400)
    models = normalize_image_model_ids(models)

    def mutate(prefs):
        prefs["allowed_image_models"] = models

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, "allowed_image_models": models})


@login_required
@require_POST
@org_admin_required
def org_image_model_update(request):
    """Set the organization-level default image generation model."""
    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    model = (data.get("model") or "").strip() or None
    if model:
        from llm.image_generation_registry import (
            canonical_image_model_id,
            get_system_image_allowed_models,
            normalize_image_model_ids,
        )

        model = canonical_image_model_id(model) or model
        org_allowed = (membership.org.preferences or {}).get("allowed_image_models")
        system_models = get_system_image_allowed_models()
        effective = (
            [m for m in normalize_image_model_ids(org_allowed) if m in system_models]
            if isinstance(org_allowed, list)
            else system_models
        )
        if model not in effective:
            return JsonResponse({"error": "Model not in allowed list"}, status=400)

    def mutate(prefs):
        image_models = prefs.get("image_models", {})
        image_models["default"] = model
        prefs["image_models"] = image_models

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, "model": model})


@login_required
@require_POST
@org_admin_required
def org_models_update(request):
    """Set org's default model for a tier."""
    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    tier = _str_field(data, "tier")
    model = _str_field(data, "model") or None

    if tier not in ("primary", "medium", "cheap"):
        return JsonResponse({"error": "Invalid tier"}, status=400)

    if model:
        # Validate against the effective allow-list (org subset ∩ system list),
        # mirroring org_feature_model_update. The previous check skipped
        # validation entirely when the org had no allowed_models, letting a model
        # outside the system allow-list be stored and then silently dropped by the
        # resolver at runtime.
        from llm.service.policies import get_allowed_models

        org_allowed = (membership.org.preferences or {}).get("allowed_models") or []
        system_models = get_allowed_models()
        effective = [m for m in org_allowed if m in system_models] if org_allowed else list(system_models)
        if model not in effective:
            return JsonResponse({"error": "Model not in allowed list"}, status=400)

    def mutate(prefs):
        models = prefs.get("models", {})
        models[tier] = model
        prefs["models"] = models

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, "tier": tier, "model": model})


@login_required
@require_POST
@org_admin_required
def org_tools_update(request):
    """Toggle a tool on/off for the org."""
    from llm.tools.registry import get_tool_registry

    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    tool_name = _str_field(data, "name")
    enabled = data.get("enabled", True)

    if not tool_name:
        return JsonResponse({"error": "Tool name required"}, status=400)

    # Reject unknown names so typos and stale clients can't pile junk keys
    # into org.preferences["tools"].
    if tool_name not in get_tool_registry().list_tools():
        return JsonResponse({"error": "Unknown tool"}, status=400)

    def mutate(prefs):
        tools = prefs.get("tools", {})
        tools[tool_name] = bool(enabled)
        prefs["tools"] = tools

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, "name": tool_name, "enabled": bool(enabled)})


@login_required
@require_POST
@org_admin_required
def org_subagents_update(request):
    """Update org's sub-agent settings (e.g. parallel toggle)."""
    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    parallel = data.get("parallel", True)

    def mutate(prefs):
        subagents = prefs.get("subagents", {})
        subagents["parallel"] = bool(parallel)
        prefs["subagents"] = subagents

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, "parallel": bool(parallel)})


@login_required
@require_POST
@org_admin_required
def org_pii_scan_toggle_update(request):
    """Toggle PII classification for document processing."""
    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    enabled = data.get("enabled", True)

    def mutate(prefs):
        prefs["pii_scan_enabled"] = bool(enabled)

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, "enabled": bool(enabled)})


@login_required
@require_POST
@org_admin_required
def org_pii_quarantine_toggle_update(request):
    """Toggle automatic quarantine of documents containing GDPR Art. 9/10 data."""
    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    enabled = data.get("enabled", True)

    def mutate(prefs):
        prefs["pii_quarantine_enabled"] = bool(enabled)

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, "enabled": bool(enabled)})


@login_required
@require_POST
@org_admin_required
def org_max_context_update(request):
    """Set org's max context tokens limit."""
    from core.preferences import MAX_CONTEXT_TOKENS, MIN_CONTEXT_TOKENS

    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    value = data.get("max_context_tokens")
    if value is None:
        # Clear (reset to default)
        update_org_preferences(
            membership.org_id, lambda prefs: prefs.pop("max_context_tokens", None)
        )
        return JsonResponse({"ok": True, "max_context_tokens": None})

    if not isinstance(value, int) or isinstance(value, bool):
        return JsonResponse({"error": "max_context_tokens must be an integer"}, status=400)

    if value < MIN_CONTEXT_TOKENS:
        return JsonResponse({"error": f"max_context_tokens must be at least {MIN_CONTEXT_TOKENS:,}"}, status=400)

    if value > MAX_CONTEXT_TOKENS:
        return JsonResponse({"error": f"max_context_tokens must be at most {MAX_CONTEXT_TOKENS:,}"}, status=400)

    def mutate(prefs):
        prefs["max_context_tokens"] = value

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, "max_context_tokens": value})


_SUBAGENT_TIER_LABELS = {"low": "Low", "medium": "Medium", "high": "High"}


def _reasoning_row_state(model: str, entry) -> dict:
    """Reasoning-level control state for *model* and its stored
    ``{"model", "level"}`` entry.

    ``current`` is the stored level only while it was chosen for that same model
    — mirroring the run-time resolvers (chat.subagent_service.subagent_thinking_level,
    core.preferences.resolve_org_feature_reasoning), so the page never shows a
    level that the run would ignore.
    """
    from llm.display import reasoning_level_label
    from llm.model_registry import get_model_info

    info = get_model_info(model) if model else None
    levels = list(info.reasoning_levels) if info else []
    current = ""
    if isinstance(entry, dict) and entry.get("model") == model and entry.get("level") in levels:
        current = entry["level"]
    default_level = (info.default_reasoning_level or "") if info else ""
    return {
        "model": model,
        "model_display": info.display_name if info else model,
        "levels": levels,
        "level_options": [{"value": lv, "label": reasoning_level_label(lv)} for lv in levels],
        "default_level": default_level,
        "default_label": reasoning_level_label(default_level) if default_level else "",
        "current": current,
    }


def _subagent_reasoning_row(org, tier: str) -> dict:
    """Reasoning-level control state for one sub-agent tier.

    ``model`` is the tier's effective model (org override, else the org's tier
    default); the level is stored under ``subagents.reasoning[tier]``.
    """
    from core.preferences import resolve_feature_model_from_prefs

    # Resolve from the org row already in hand (no second Organization fetch).
    prefs = org.preferences or {}
    model = resolve_feature_model_from_prefs(prefs, SUBAGENT_TIER_FEATURES[tier])
    entry = ((prefs.get("subagents") or {}).get("reasoning") or {}).get(tier) or {}
    return {"tier": tier, **_reasoning_row_state(model, entry)}


def _feature_reasoning_row(org, feature_key: str) -> dict:
    """Reasoning-level control state for a ``reasoning_control`` feature.

    ``model`` is the feature's effective model; the level is stored under
    ``feature_reasoning[feature_key]`` (core.preferences.resolve_org_feature_reasoning).
    A ``reasoning_default="lowest"`` feature runs at its model's lowest level
    when nothing is pinned, so that level is the row's default, labelled
    "Recommended" (core.preferences.feature_reasoning_level).
    """
    from core.preferences import FEATURE_DEFAULTS, resolve_feature_model_from_prefs
    from llm.display import reasoning_level_label

    prefs = org.preferences or {}
    model = resolve_feature_model_from_prefs(prefs, feature_key)
    entry = (prefs.get("feature_reasoning") or {}).get(feature_key) or {}
    row = {"feature": feature_key, **_reasoning_row_state(model, entry)}
    fdef = FEATURE_DEFAULTS.get(feature_key)
    if fdef is not None and fdef.reasoning_default == "lowest" and row["levels"]:
        row["default_level"] = row["levels"][0]
        row["default_label"] = reasoning_level_label(row["levels"][0])
        row["default_prefix"] = "Recommended"
    return row


@login_required
@require_POST
@org_admin_required
def org_subagent_reasoning_update(request):
    """Set the reasoning level for one sub-agent tier ("" = model default).

    The level is validated against — and stored with — the tier's current
    effective model, resolved server-side. A later model change makes the
    stored level inert (see chat.subagent_service.subagent_thinking_level).
    """
    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    tier = _str_field(data, "tier")
    if tier not in SUBAGENT_TIER_FEATURES:
        return JsonResponse({"error": "Unknown sub-agent tier"}, status=400)
    level = _str_field(data, "level")

    row = _subagent_reasoning_row(membership.org, tier)
    if level and not row["levels"]:
        return JsonResponse(
            {"error": f"{row['model_display']} does not support configurable reasoning"}, status=400
        )
    if level and level not in row["levels"]:
        return JsonResponse(
            {"error": f"Reasoning level '{level}' is not available for {row['model_display']}. "
                      f"Choose one of: {', '.join(row['levels'])}."},
            status=400,
        )
    # Choosing the model's default is the same as "use default": store nothing.
    store = bool(level) and level != row["default_level"]

    def mutate(prefs):
        subagents = prefs.get("subagents", {})
        reasoning = subagents.get("reasoning", {})
        if store:
            reasoning[tier] = {"model": row["model"], "level": level}
        else:
            reasoning.pop(tier, None)
        subagents["reasoning"] = reasoning
        prefs["subagents"] = subagents

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, **row, "current": level if store else ""})


@login_required
@require_POST
@org_admin_required
def org_feature_reasoning_update(request):
    """Set the reasoning level for a ``reasoning_control`` feature ("" = model default).

    The level is validated against — and stored with — the feature's current
    effective model, resolved server-side. A later model change makes the stored
    level inert (core.preferences.resolve_org_feature_reasoning).
    """
    from core.preferences import FEATURE_DEFAULTS

    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    feature = _str_field(data, "feature")
    fdef = FEATURE_DEFAULTS.get(feature)
    if fdef is None or fdef.scope != "org" or not fdef.reasoning_control:
        return JsonResponse({"error": "This feature has no reasoning control"}, status=400)
    level = _str_field(data, "level")

    row = _feature_reasoning_row(membership.org, feature)
    if level and not row["levels"]:
        return JsonResponse(
            {"error": f"{row['model_display']} does not support configurable reasoning"}, status=400
        )
    if level and level not in row["levels"]:
        return JsonResponse(
            {"error": f"Reasoning level '{level}' is not available for {row['model_display']}. "
                      f"Choose one of: {', '.join(row['levels'])}."},
            status=400,
        )
    # Choosing the model's default is the same as "use default": store nothing.
    store = bool(level) and level != row["default_level"]

    def mutate(prefs):
        reasoning = prefs.get("feature_reasoning", {})
        if store:
            reasoning[feature] = {"model": row["model"], "level": level}
        else:
            reasoning.pop(feature, None)
        prefs["feature_reasoning"] = reasoning

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, **row, "current": level if store else ""})


@login_required
@require_POST
@org_admin_required
def org_decisions_quick_toggle_update(request):
    """Toggle the quick pathway (OpenAI's Decisions endpoint) for decisions."""
    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    enabled = data.get("enabled", True)
    if not isinstance(enabled, bool):
        # bool("false") is True — a non-boolean must not silently turn the pathway on.
        return JsonResponse({"error": "enabled must be true or false."}, status=400)

    def mutate(prefs):
        prefs[DECISIONS_QUICK_PREF] = enabled

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, "enabled": enabled})


@login_required
@require_POST
@org_admin_required
def org_subagent_budgets_update(request):
    """Set org's per-tier sub-agent context-token budgets (0 = unlimited).

    Accepts a POST body with optional integer fields keyed by tier ("low",
    "medium", "high" — the SubAgentRun.model_tier values). A value of 0 clears
    that tier's budget (unlimited). Only the tiers present in the request are
    touched, so each field can save independently.
    """
    from core.preferences import MAX_CONTEXT_TOKENS

    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    cleaned: dict[str, int] = {}
    for tier in SUBAGENT_TIERS:
        if tier not in data:
            continue
        value = data.get(tier)
        if value is None:
            value = 0
        if not isinstance(value, int) or isinstance(value, bool):
            return JsonResponse({"error": f"{tier} budget must be an integer"}, status=400)
        if value < 0 or value > MAX_CONTEXT_TOKENS:
            return JsonResponse(
                {"error": f"{tier} budget must be between 0 and {MAX_CONTEXT_TOKENS:,}"},
                status=400,
            )
        cleaned[tier] = value

    def mutate(prefs):
        subagents = prefs.get("subagents", {})
        budgets = subagents.get("context_budget", {})
        for tier, value in cleaned.items():
            if value:
                budgets[tier] = value
            else:
                budgets.pop(tier, None)
        subagents["context_budget"] = budgets
        prefs["subagents"] = subagents

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, "context_budget": cleaned})


@login_required
@require_POST
@org_admin_required
def org_budget_update(request):
    """Update org's monthly budget settings."""
    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    updates = {}
    for key in ("monthly_budget_per_user", "monthly_budget_org"):
        if key in data:
            try:
                val = float(data[key])
            except (TypeError, ValueError):
                return JsonResponse({"error": f"Invalid value for {key}"}, status=400)
            # json.loads accepts the NaN/Infinity literals and NaN < 0 is False,
            # so non-finite values would slip past the negative check (and then
            # fail the Postgres jsonb write or poison budget comparisons).
            if not math.isfinite(val):
                return JsonResponse({"error": f"Invalid value for {key}"}, status=400)
            if val < 0:
                return JsonResponse({"error": "Budget cannot be negative"}, status=400)
            updates[key] = val

    update_org_preferences(membership.org_id, lambda prefs: prefs.update(updates))

    return JsonResponse({"ok": True})


@login_required
@require_POST
@org_admin_required
def org_skills_update(request):
    """Toggle a skill or a per-skill tool on/off for the org."""
    from django.db.models import Q

    from agent_skills.models import AgentSkill

    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    slug = _str_field(data, "slug")
    if not slug:
        return JsonResponse({"error": "Skill slug required"}, status=400)

    # Same visibility set org_settings_page renders (system + this org,
    # active) — deliberately broader than get_available_skills so admins can
    # re-enable skills they previously disabled. Rejecting everything else
    # keeps typos and stale clients from piling junk keys into
    # org.preferences["skills"].
    slug_visible = AgentSkill.objects.filter(
        Q(level="system") | Q(level="org", organization=membership.org),
        slug=slug,
        is_active=True,
    ).exists()
    if not slug_visible:
        return JsonResponse({"error": "Unknown skill"}, status=400)

    tool_name = _str_field(data, "tool") if "tool" in data else None
    enabled = data.get("enabled", True)

    def mutate(prefs):
        skills = prefs.get("skills", {})
        if slug not in skills:
            skills[slug] = {}
        if tool_name:
            # Per-tool toggle within a skill
            tool_toggles = skills[slug].get("tools", {})
            tool_toggles[tool_name] = bool(enabled)
            skills[slug]["tools"] = tool_toggles
        else:
            # Skill-level toggle
            skills[slug]["enabled"] = bool(enabled)
        prefs["skills"] = skills

    update_org_preferences(membership.org_id, mutate)

    return JsonResponse({"ok": True, "slug": slug, "enabled": bool(enabled)})


@login_required
@require_POST
@org_admin_required
def org_feature_model_update(request):
    """Set org's preferred model for a specific feature."""
    from core.preferences import FEATURE_DEFAULTS, feature_model_pool
    from llm.service.policies import get_allowed_models

    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    feature = _str_field(data, "feature")
    model = _str_field(data, "model") or None

    if feature not in FEATURE_DEFAULTS:
        return JsonResponse({"error": "Unknown feature"}, status=400)

    fdef = FEATURE_DEFAULTS[feature]
    if fdef.scope != "org":
        return JsonResponse({"error": "This feature is not org-configurable"}, status=400)

    # The chat default may be "Automatic": a flat flag beside the concrete chat
    # model (which keeps resolving for loops, titles, etc.).
    if model == AUTO_MODEL_ID:
        if feature != "chat":
            return JsonResponse({"error": "Automatic is only available for chat"}, status=400)

        def mutate_auto(prefs):
            prefs[CHAT_AUTO_DEFAULT_PREF] = True

        update_org_preferences(membership.org_id, mutate_auto)
        return JsonResponse({"ok": True, "feature": feature, "model": model})

    if model:
        org_allowed = (membership.org.preferences or {}).get("allowed_models") or []
        system_models = get_allowed_models()
        effective = [m for m in org_allowed if m in system_models] if org_allowed else list(system_models)
        if model not in effective:
            return JsonResponse({"error": "Model not in allowed list"}, status=400)
        if model not in feature_model_pool(fdef, effective):
            return JsonResponse({"error": "Model does not support this feature"}, status=400)

    tier = next((t for t, f in SUBAGENT_TIER_FEATURES.items() if f == feature), None)

    def mutate(prefs):
        if feature == "chat":
            prefs.pop(CHAT_AUTO_DEFAULT_PREF, None)
        feature_models = prefs.get("feature_models", {})
        feature_models[feature] = model
        prefs["feature_models"] = feature_models
        # A pinned reasoning level belongs to its model: a model change resets
        # the feature (or sub-agent tier) to the new model's default.
        if tier:
            subagents = prefs.get("subagents", {})
            reasoning = subagents.get("reasoning", {})
            if reasoning.pop(tier, None) is not None:
                subagents["reasoning"] = reasoning
                prefs["subagents"] = subagents
        if fdef.reasoning_control:
            reasoning = prefs.get("feature_reasoning", {})
            if reasoning.pop(feature, None) is not None:
                prefs["feature_reasoning"] = reasoning

    update_org_preferences(membership.org_id, mutate)

    response = {"ok": True, "feature": feature, "model": model}
    if tier or fdef.reasoning_control:
        membership.org.refresh_from_db(fields=["preferences"])
        if tier:
            response["reasoning"] = _subagent_reasoning_row(membership.org, tier)
        else:
            response["reasoning"] = _feature_reasoning_row(membership.org, feature)
    return JsonResponse(response)


# ---- User Profile ----

MAX_DESCRIPTION_LENGTH = 5000
MAX_NAME_LENGTH = 150
MAX_ORG_NAME_LENGTH = 255


@login_required
@require_GET
def profile_page(request):
    # Superseded by the "My Agent" page; keep the old URL working.
    return redirect("accounts:agent")


# The endpoints below each fire a synchronous LLM classifier call per request, so
# they carry a per-user throttle (cost-amplification guard). login_required stays
# first so anonymous requests never reach the user-pk rate key.
@login_required
@require_POST
@ratelimit(key="user", rate="10/m", method="POST", block=True)
def profile_update(request):
    import logging

    from accounts.models import get_user_org
    from guardrails.classifier import classify_description_sync
    from guardrails.service import record_identity_field_block
    from guardrails.shadow_classifier import shadow_identity_field

    logger = logging.getLogger(__name__)

    data, err = _parse_json_body(request)
    if err:
        return err

    update_fields = []
    user = request.user
    # These fields are user-scoped (no @org_admin_required), so resolve the org
    # to key the guardrails classifier on the org's configured model / allow-list.
    org = get_user_org(user)
    org_id = org.pk if org else None

    identity_texts = []
    for field in ("first_name", "last_name", "title"):
        if field in data:
            val = _str_field(data, field)
            if len(val) > MAX_NAME_LENGTH:
                return JsonResponse(
                    {"error": f"{field.replace('_', ' ').capitalize()} must be {MAX_NAME_LENGTH} characters or fewer."},
                    status=400,
                )
            setattr(user, field, val)
            update_fields.append(field)
            if val:
                identity_texts.append(val)

    # Name/title flow into the assistant's system-prompt identity line, so scan
    # them with the same adversarial-content classifier the description/soul/org
    # fields use (org name is classified for exactly this reason).
    if identity_texts:
        try:
            identity_text = " ".join(identity_texts)
            result = classify_description_sync(identity_text, user.pk, org_id)
            shadow_identity_field("profile_name", identity_text, user=user, org_id=org_id, result=result)
            if result.is_suspicious:
                logger.warning("Profile name/title blocked for user %s: %s", user.pk, result.reasoning)
                record_identity_field_block(
                    user=user, org_id=org_id, field="profile_name",
                    text=identity_text, result=result,
                )
                return JsonResponse(
                    {"error": "The text wasn't saved because it may contain unsafe instructions. Please edit and try again."},
                    status=400,
                )
        except Exception:
            logger.exception("Name classifier failed for user %s", user.pk)
            return JsonResponse(
                {"error": "Unable to verify your details right now. Please try again later."},
                status=503,
            )

    if "description" in data:
        desc = _str_field(data, "description")
        if len(desc) > MAX_DESCRIPTION_LENGTH:
            return JsonResponse(
                {"error": f"Description must be {MAX_DESCRIPTION_LENGTH} characters or fewer."},
                status=400,
            )
        if desc:
            try:
                result = classify_description_sync(desc, user.pk, org_id)
                shadow_identity_field("profile_description", desc, user=user, org_id=org_id, result=result)
                if result.is_suspicious:
                    logger.warning("Profile description blocked for user %s: %s", user.pk, result.reasoning)
                    record_identity_field_block(
                        user=user, org_id=org_id, field="profile_description",
                        text=desc, result=result,
                    )
                    return JsonResponse(
                        {"error": "The text wasn't saved because it may contain unsafe instructions. Please edit and try again."},
                        status=400,
                    )
            except Exception:
                logger.exception("Description classifier failed for user %s", user.pk)
                return JsonResponse(
                    {"error": "Unable to verify description right now. Please try again later."},
                    status=503,
                )
        user.description = desc
        update_fields.append("description")

    if update_fields:
        user.save(update_fields=update_fields)

    return JsonResponse({"ok": True})


# ---- Profile picture ----

# ~15 MB image + multipart framing headroom. Rejected from Content-Length before
# Django spools the body to disk.
PROFILE_PICTURE_REQUEST_MAX_BYTES = 18_000_000


def _delete_profile_picture_files(user):
    """Delete both stored avatar files from storage, clearing the fields in memory.

    ``FieldFile.delete(save=False)`` removes the file and empties the field on
    the instance; missing files are ignored. The caller persists the change.
    """
    for field in (user.profile_picture, user.profile_picture_original):
        if field:
            field.delete(save=False)


@login_required
@require_POST
@ratelimit(key="user", rate="30/h", method="POST", block=True)
def profile_picture_update(request):
    from accounts.avatars import (
        InvalidProfilePicture,
        max_upload_bytes,
        process_profile_picture,
    )

    max_request_bytes = getattr(
        django_settings, "PROFILE_PICTURE_REQUEST_MAX_BYTES", PROFILE_PICTURE_REQUEST_MAX_BYTES
    )
    too_large = _reject_oversized_request(
        request, max_request_bytes, message="Image is too large."
    )
    if too_large:
        return too_large

    upload = request.FILES.get("picture")
    if not upload:
        return JsonResponse({"error": "No image was provided."}, status=400)
    limit_mb = max_upload_bytes() // (1024 * 1024)
    if upload.size > max_upload_bytes():
        return JsonResponse({"error": f"That image is too large. Please use one under {limit_mb} MB."}, status=400)

    try:
        ext, original, resized = process_profile_picture(upload)
    except InvalidProfilePicture as exc:
        # The exception carries a user-facing reason (format/size/dimensions/unreadable).
        return JsonResponse({"error": str(exc)}, status=400)

    user = request.user
    # Save the new files first, then delete the previous blobs after the DB commit
    # so a storage/DB failure leaves the old (working) avatar referenced rather
    # than a dangling pointer.
    old_original = user.profile_picture_original.name if user.profile_picture_original else None
    old_picture = user.profile_picture.name if user.profile_picture else None
    original_storage = user.profile_picture_original.storage
    picture_storage = user.profile_picture.storage
    user.profile_picture_original.save(f"user_{user.pk}.{ext}", original, save=False)
    user.profile_picture.save(f"user_{user.pk}.{ext}", resized, save=False)
    user.save(update_fields=["profile_picture", "profile_picture_original"])
    if old_original and old_original != user.profile_picture_original.name:
        _delete_stored_file_on_commit(original_storage, old_original)
    if old_picture and old_picture != user.profile_picture.name:
        _delete_stored_file_on_commit(picture_storage, old_picture)

    return JsonResponse({"ok": True, "url": user.profile_picture.url})


@login_required
@require_POST
@ratelimit(key="user", rate="30/h", method="POST", block=True)
def profile_picture_delete(request):
    user = request.user
    if user.profile_picture or user.profile_picture_original:
        _delete_profile_picture_files(user)
        user.save(update_fields=["profile_picture", "profile_picture_original"])
    return JsonResponse({"ok": True})


# ---- Organization Description ----


@login_required
@require_POST
@org_admin_required
@ratelimit(key="user", rate="10/m", method="POST", block=True)
def org_description_update(request):
    import logging

    from guardrails.classifier import classify_org_description_sync
    from guardrails.service import record_identity_field_block
    from guardrails.shadow_classifier import shadow_identity_field

    logger = logging.getLogger(__name__)

    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    desc = _str_field(data, "description")
    if len(desc) > MAX_DESCRIPTION_LENGTH:
        return JsonResponse(
            {"error": f"Description must be {MAX_DESCRIPTION_LENGTH} characters or fewer."},
            status=400,
        )

    if desc:
        try:
            result = classify_org_description_sync(desc, request.user.pk, membership.org_id)
            shadow_identity_field(
                "org_description", desc, user=request.user, org_id=membership.org_id, result=result,
            )
            if result.is_suspicious:
                logger.warning(
                    "Org description blocked for org %s by user %s: %s",
                    membership.org_id, request.user.pk, result.reasoning,
                )
                record_identity_field_block(
                    user=request.user, org_id=membership.org_id, field="org_description",
                    text=desc, result=result,
                )
                return JsonResponse(
                    {"error": "The text wasn't saved because it may contain unsafe instructions. Please edit and try again."},
                    status=400,
                )
        except Exception:
            logger.exception("Description classifier failed for org %s", membership.org_id)
            return JsonResponse(
                {"error": "Unable to verify description right now. Please try again later."},
                status=503,
            )

    org = membership.org
    org.description = desc
    org.save(update_fields=["description"])
    return JsonResponse({"ok": True})


# ---- My Agent (SOUL / USER / ORG identity) ----


@login_required
@require_GET
def agent_page(request):
    from accounts.agent_customization import resolve_agent_customization
    from accounts.models import get_user_org

    cust = resolve_agent_customization(request.user)
    org = get_user_org(request.user)
    # Raw (stored) org description so the editor doesn't auto-save the injected
    # boilerplate back as a real value when the admin merely opens the page.
    org_description_raw = org.description if org else ""
    return render(
        request,
        "accounts/agent.html",
        {"cust": cust, "org_description_raw": org_description_raw},
    )


@login_required
@require_POST
@ratelimit(key="user", rate="10/m", method="POST", block=True)
def soul_update(request):
    """Save the user's personal SOUL override (gated by the org's allow_user_soul)."""
    import logging

    from accounts.agent_customization import MAX_SOUL_LENGTH, org_allows_user_soul
    from accounts.models import get_user_org
    from guardrails.classifier import classify_soul_sync
    from guardrails.service import record_identity_field_block
    from guardrails.shadow_classifier import shadow_identity_field

    logger = logging.getLogger(__name__)

    org = get_user_org(request.user)
    if not org_allows_user_soul(org):
        return HttpResponseForbidden("Personal SOUL editing is disabled by your organization.")

    data, err = _parse_json_body(request)
    if err:
        return err

    soul = _str_field(data, "soul")
    if len(soul) > MAX_SOUL_LENGTH:
        return JsonResponse(
            {"error": f"SOUL must be {MAX_SOUL_LENGTH} characters or fewer."},
            status=400,
        )

    if soul:
        try:
            result = classify_soul_sync(soul, request.user.pk, org.pk if org else None)
            shadow_identity_field(
                "soul", soul, user=request.user, org_id=org.pk if org else None, result=result,
            )
            if result.is_suspicious:
                logger.warning("Personal SOUL blocked for user %s: %s", request.user.pk, result.reasoning)
                record_identity_field_block(
                    user=request.user, org_id=org.pk if org else None, field="soul",
                    text=soul, result=result,
                )
                return JsonResponse(
                    {"error": "The text wasn't saved because it may contain unsafe instructions. Please edit and try again."},
                    status=400,
                )
        except Exception:
            logger.exception("SOUL classifier failed for user %s", request.user.pk)
            return JsonResponse(
                {"error": "Unable to verify SOUL right now. Please try again later."},
                status=503,
            )

    request.user.soul = soul
    request.user.save(update_fields=["soul"])
    return JsonResponse({"ok": True})


@login_required
@require_POST
def soul_reset(request):
    """Clear the user's personal SOUL; effective value falls back to org, then system."""
    from accounts.agent_customization import org_allows_user_soul, resolve_agent_customization
    from accounts.models import get_user_org

    if not org_allows_user_soul(get_user_org(request.user)):
        return HttpResponseForbidden("Personal SOUL editing is disabled by your organization.")

    request.user.soul = ""
    request.user.save(update_fields=["soul"])
    cust = resolve_agent_customization(request.user)
    return JsonResponse({"ok": True, "soul": cust.soul})


@login_required
@require_POST
@org_admin_required
@ratelimit(key="user", rate="10/m", method="POST", block=True)
def org_soul_update(request):
    """Admin: set the org-wide SOUL baseline."""
    import logging

    from accounts.agent_customization import MAX_SOUL_LENGTH
    from guardrails.classifier import classify_soul_sync
    from guardrails.service import record_identity_field_block
    from guardrails.shadow_classifier import shadow_identity_field

    logger = logging.getLogger(__name__)

    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    soul = _str_field(data, "soul")
    if len(soul) > MAX_SOUL_LENGTH:
        return JsonResponse(
            {"error": f"SOUL must be {MAX_SOUL_LENGTH} characters or fewer."},
            status=400,
        )

    if soul:
        try:
            result = classify_soul_sync(soul, request.user.pk, membership.org_id)
            shadow_identity_field("org_soul", soul, user=request.user, org_id=membership.org_id, result=result)
            if result.is_suspicious:
                logger.warning(
                    "Org SOUL blocked for org %s by user %s: %s",
                    membership.org_id, request.user.pk, result.reasoning,
                )
                record_identity_field_block(
                    user=request.user, org_id=membership.org_id, field="org_soul",
                    text=soul, result=result,
                )
                return JsonResponse(
                    {"error": "The text wasn't saved because it may contain unsafe instructions. Please edit and try again."},
                    status=400,
                )
        except Exception:
            logger.exception("SOUL classifier failed for org %s", membership.org_id)
            return JsonResponse(
                {"error": "Unable to verify SOUL right now. Please try again later."},
                status=503,
            )

    org = membership.org
    org.soul = soul
    org.save(update_fields=["soul"])
    return JsonResponse({"ok": True})


@login_required
@require_POST
@org_admin_required
def org_soul_reset(request):
    """Admin: clear the org-wide SOUL; effective value falls back to the system default."""
    from accounts.agent_customization import DEFAULT_SOUL

    membership = request.org_membership

    org = membership.org
    org.soul = ""
    org.save(update_fields=["soul"])
    return JsonResponse({"ok": True, "soul": DEFAULT_SOUL})


@login_required
@require_POST
@org_admin_required
@ratelimit(key="user", rate="10/m", method="POST", block=True)
def org_name_update(request):
    """Admin: rename the organization (leaves the slug untouched)."""
    import logging

    from guardrails.classifier import classify_description_sync
    from guardrails.service import record_identity_field_block
    from guardrails.shadow_classifier import shadow_identity_field

    logger = logging.getLogger(__name__)

    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    # Collapse whitespace/newlines — the name reaches the assistant's identity line.
    name = " ".join(_str_field(data, "name").split())
    if not name:
        return JsonResponse({"error": "Organization name is required."}, status=400)
    if len(name) > MAX_ORG_NAME_LENGTH:
        return JsonResponse(
            {"error": f"Organization name must be {MAX_ORG_NAME_LENGTH} characters or fewer."},
            status=400,
        )

    try:
        result = classify_description_sync(name, request.user.pk, membership.org_id)
        shadow_identity_field("org_name", name, user=request.user, org_id=membership.org_id, result=result)
        if result.is_suspicious:
            logger.warning(
                "Org name blocked for org %s by user %s: %s",
                membership.org_id, request.user.pk, result.reasoning,
            )
            record_identity_field_block(
                user=request.user, org_id=membership.org_id, field="org_name",
                text=name, result=result,
            )
            return JsonResponse(
                {"error": "The text wasn't saved because it may contain unsafe instructions. Please edit and try again."},
                status=400,
            )
    except Exception:
        logger.exception("Name classifier failed for org %s", membership.org_id)
        return JsonResponse(
            {"error": "Unable to verify name right now. Please try again later."},
            status=503,
        )

    org = membership.org
    org.name = name
    org.save(update_fields=["name"])
    return JsonResponse({"ok": True})


@login_required
@require_POST
@org_admin_required
def org_allow_user_soul_update(request):
    """Admin: toggle whether members may set a personal SOUL override."""
    membership = request.org_membership

    data, err = _parse_json_body(request)
    if err:
        return err

    allow = bool(data.get("allow_user_soul", False))

    def mutate(prefs):
        prefs["allow_user_soul"] = allow

    update_org_preferences(membership.org_id, mutate)
    return JsonResponse({"ok": True, "allow_user_soul": allow})
