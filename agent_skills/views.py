"""Views for the Skills management UI."""

from __future__ import annotations

import io
import json
import logging
import uuid

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import FileResponse, HttpResponseForbidden, JsonResponse
from django.shortcuts import redirect, render
from django.utils import timezone
from django.views.decorators.clickjacking import xframe_options_sameorigin
from django.views.decorators.http import require_http_methods, require_POST
from csp.constants import SELF
from csp.decorators import csp_replace

from accounts.models import Membership
from agent_skills.models import (
    MAX_INSTRUCTIONS_CHARS,
    MAX_TEMPLATE_CHARS,
    AgentSkill,
    SkillTemplate,
)
from agent_skills.services import (
    get_accessible_skills,
    get_available_skills,
    get_user_skill_prefs,
    shadowing_default,
    skill_requires,
    skill_subagents,
    unmet_requirements,
    approve_skill_share,
    attach_skills_closed,
    can_delete_skill,
    can_edit_skill,
    decline_skill_share,
    get_pending_share_for_admin,
    pending_skill_shares_for_admin,
    request_skill_share,
    revoke_skill_maintainer,
    withdraw_skill_share,
    create_org_skill,
    create_user_skill,
    dump_skills_json,
    filter_to_skill_tools,
    fork_skill,
    get_skill_for_user,
    import_skill,
    move_skill_to_org,
    move_skill_to_personal,
    parse_skill_export,
    promote_skill_to_org,
    set_user_skill_selection,
    soft_delete_skill,
    SkillImportError,
)

logger = logging.getLogger(__name__)


# ----- Helpers -----------------------------------------------------------


def _user_org(user):
    """Return the user's organization or None.

    A user has at most one membership — the ``unique_membership_per_user``
    constraint (accounts.models.Membership) enforces this at the DB level — so
    ``.first()`` is deterministic, not an arbitrary pick among many.
    """
    membership = Membership.objects.filter(user=user).select_related("org").first()
    return membership.org if membership else None


def _is_org_admin(user, organization) -> bool:
    if organization is None:
        return False
    return Membership.objects.filter(
        user=user, org=organization, role=Membership.Role.ADMIN
    ).exists()


def _audience_from_request(request) -> str:
    """The Skills-page tab a create/copy/import action came from.

    Determines the new skill's audience. ``shared`` is seed-only, so only
    ``main``/``subagent`` are accepted; anything else falls back to ``main``.
    """
    aud = (request.POST.get("audience") or "").strip().lower()
    return aud if aud in ("main", "subagent") else "main"


def _relative_date(value) -> str:
    """Render a datetime as 'today', 'yesterday', 'N days ago', etc."""
    if value is None:
        return ""
    now = timezone.now()
    if timezone.is_naive(value):
        value = timezone.make_aware(value)
    delta_days = (timezone.localdate(now) - timezone.localdate(value)).days
    if delta_days <= 0:
        return "Today"
    if delta_days == 1:
        return "Yesterday"
    if delta_days <= 30:
        return f"{delta_days} days ago"
    months = delta_days // 30
    if months <= 11:
        return "1 month ago" if months == 1 else f"{months} months ago"
    years = delta_days // 365
    return "1 year ago" if years == 1 else f"{years} years ago"


_LEVEL_DISPLAY = {"system": "system", "org": "organization", "user": "your"}


def _scan_pill(is_selected: bool, info: dict) -> str:
    """Which status pill a skill shows: ``""`` (usable, or plainly switched
    off), ``"pending"`` (scan running), ``"blocked"`` (the scan refused it) or
    ``"needed"`` (selected but never passed a scan — enabling runs it).

    Keyed on ``approved`` first, then on ``scan_state``: a PENDING skill in an
    org with no scanning configured is usable and shows nothing.
    """
    if info["approved"]:
        return ""
    state = info["scan_state"]
    if state == AgentSkill.ScanState.BLOCKED:
        return "blocked"
    if state == AgentSkill.ScanState.PENDING:
        return "pending"
    return "needed" if is_selected else ""


def _annotate_skills(
    user,
    skills: list[AgentSkill],
    accessible: list[AgentSkill],
    user_skill_prefs: dict,
    is_org_admin: bool,
    approval_by_id: dict | None = None,
    unmet_by_id: dict | None = None,
) -> list[dict]:
    """Compute per-row metadata for the list template.

    Returns dicts with: skill, is_selected (the user's choice), is_approved
    (the safety-scan verdict), is_enabled (both — what the toggle shows),
    scan_state, scan_detail, scan_pill, can_edit, has_conflict, conflict_label,
    is_toolkit, requires_label, relative_date.

    ``accessible``, ``user_skill_prefs``, ``is_org_admin``, ``approval_by_id``
    (``resources.bulk_skill_approval`` over the accessible set) and
    ``unmet_by_id`` (``services.unmet_requirements`` over it: why a skill's
    requirement can't be attached) are resolved once by the caller and passed
    in so this helper issues no per-call or per-row queries (it is invoked once
    per tier). ``approval_by_id`` is computed here when omitted; ``unmet_by_id``
    defaults to "all met".
    """
    from agent_skills.resources import approval_info, bulk_skill_approval

    if approval_by_id is None:
        approval_by_id = bulk_skill_approval(user, skills)
    unmet_by_id = unmet_by_id or {}
    # Group all accessible skills by slug for conflict detection.
    by_slug: dict[str, list[AgentSkill]] = {}
    for s in accessible:
        by_slug.setdefault(s.slug, []).append(s)

    # For each slug, decide which skill is currently active for the user.
    active_by_slug: dict[str, AgentSkill | None] = {}
    for slug, candidates in by_slug.items():
        pref = user_skill_prefs.get(slug)
        if isinstance(pref, dict):
            sel_id = pref.get("selected_skill_id")
            if sel_id is None:
                active_by_slug[slug] = None
                continue
            chosen = next((c for c in candidates if str(c.id) == str(sel_id)), None)
            active_by_slug[slug] = chosen or shadowing_default(candidates)
        else:
            active_by_slug[slug] = shadowing_default(candidates)

    rows: list[dict] = []
    for skill in skills:
        candidates = by_slug.get(skill.slug, [skill])
        active = active_by_slug.get(skill.slug)
        is_selected = active is not None and active.pk == skill.pk
        info = approval_by_id.get(str(skill.id)) or approval_info(skill, user=user)
        is_approved = bool(info["approved"])
        # The toggle reflects EFFECTIVE availability: a selected skill the
        # safety scan hasn't passed reads as off, with a pill saying why.
        is_enabled = is_selected and is_approved
        has_conflict = len(candidates) > 1

        conflict_label = ""
        if has_conflict:
            if is_selected:
                others = [c for c in candidates if c.pk != skill.pk]
                other_levels = ", ".join(
                    _LEVEL_DISPLAY.get(o.level, o.level) for o in others
                )
                conflict_label = f"Replaces the {other_levels} version of this skill"
            elif active is not None:
                conflict_label = (
                    f"Replaced by the {_LEVEL_DISPLAY.get(active.level, active.level)}"
                    f" version: {active.name}"
                )
            else:
                conflict_label = "You have disabled this skill name"

        # Inline the can_edit_skill / can_delete_skill rules using the
        # precomputed is_org_admin flag, avoiding a Membership query per
        # org-skill row (the N+1 the service helpers would otherwise cause).
        # System skills are never editable; org skills need org admin or the
        # maintainer (a member, since the org tier lists only the viewer's org)
        # — but only admins delete; user skills need ownership.
        is_maintainer = skill.level == "org" and skill.maintainer_id == user.pk
        if skill.level == "system":
            can_edit = can_delete = False
        elif skill.level == "org":
            can_edit = is_org_admin or is_maintainer
            can_delete = is_org_admin
        else:
            can_edit = can_delete = skill.created_by_id == user.pk
        is_pending_share = skill.level == "user" and bool(skill.share_requested_org_id)

        # A toolkit this skill needs that the user can't attach (org/user-
        # disabled, missing, or not past the safety scan): the skill is listed
        # but can't be used, so the row says why.
        requires_label = ""
        unmet = unmet_by_id.get(str(skill.id)) or []
        if unmet:
            first = unmet[0]
            why = (
                "hasn't passed the safety scan"
                if first.get("reason") == "unapproved" else "is disabled"
            )
            requires_label = f"Requires {first.get('name') or first.get('slug')}, which {why}"

        rows.append({
            "skill": skill,
            "is_selected": is_selected,
            "is_approved": is_approved,
            "is_enabled": is_enabled,
            "scan_state": info["scan_state"],
            "scan_detail": info["detail"],
            "scan_pill": _scan_pill(is_selected, info),
            "can_edit": can_edit,
            "can_delete": can_delete,
            "is_maintainer": is_maintainer,
            "is_pending_share": is_pending_share,
            # Others' pending shares (admin review rows) aren't the viewer's to
            # toggle, copy or export — only to view, approve or decline.
            "is_review": is_pending_share and skill.created_by_id != user.pk,
            # Toolkits are built in: the row offers on/off, view and export only.
            "is_toolkit": skill.kind == AgentSkill.Kind.TOOLKIT,
            "has_conflict": has_conflict,
            "conflict_label": conflict_label,
            "requires_label": requires_label,
            "relative_date": _relative_date(skill.updated_at),
        })
    return rows


def _available_skill_tools(
    skill_audience: str | None = None, *, toolkits: list[dict] | None = None,
) -> list[dict]:
    """Return [{name, description, toolkits}] for tools registered with
    section='skills'.

    When ``skill_audience`` is given, only tools a skill of that audience may
    carry are offered (so the picker on a sub-agent skill won't list main-only
    management tools). ``toolkits`` (the picker's toolkit dicts, given for a
    main playbook) fills each tool's ``toolkits`` with the names of the
    toolkits that already grant it, so the picker can point at Requires.
    """
    from agent_skills.services import skill_tool_audience_ok
    from llm.tools.registry import get_tool_registry

    covering: dict[str, list[str]] = {}
    for tk in toolkits or []:
        for name in tk.get("tool_names") or []:
            covering.setdefault(name, []).append(tk["name"])

    registry = get_tool_registry()
    return sorted(
        [
            {
                "name": tool.name,
                "description": tool.description or "",
                "toolkits": covering.get(tool.name, []),
            }
            for tool in registry.list_tools_by_section("skills").values()
            if skill_audience is None
            or skill_tool_audience_ok(getattr(tool, "audience", "shared"), skill_audience)
        ],
        key=lambda t: t["name"],
    )


# ----- List + create -----------------------------------------------------


@login_required
@require_http_methods(["GET"])
def skills_list(request):
    org = _user_org(request.user)
    is_org_admin = _is_org_admin(request.user, org)

    from agent_skills.resources import bulk_skill_approval

    accessible = get_accessible_skills(request.user)
    user_skill_prefs = get_user_skill_prefs(request.user)
    # One resource prefetch + one scan-config resolve for the whole page, shared
    # by every tier (seven _tier calls) instead of per row.
    approval_by_id = bulk_skill_approval(request.user, accessible)
    # Why a skill's requirement can't be attached (a toolkit the user or org
    # disabled, or one that hasn't passed the scan), resolved once against the
    # user's effective (shadow-resolved) skill list.
    unmet_by_id = unmet_requirements(
        accessible, get_available_skills(request.user),
        approved={sid: bool(info.get("approved")) for sid, info in approval_by_id.items()},
    )
    # Others' share requests an admin reviews. They aren't accessible to the
    # admin (still the submitter's personal skills), so they're annotated on
    # their own: no shadowing against the admin's skills, scan state shown.
    review_skills = [
        s for s in pending_skill_shares_for_admin(request.user)
        if s.created_by_id != request.user.pk
    ]
    review_approval = bulk_skill_approval(request.user, review_skills)

    def _is_own_pending(s):
        return s.level == "user" and bool(s.share_requested_org_id)

    def _tier(level, audiences, kinds=("playbook",)):
        def in_tier(s):
            # The submitter sees their pending share in the org tier, flagged
            # "Needs approval" — it is no longer just a personal skill to them.
            if _is_own_pending(s):
                return level == "org"
            return s.level == level

        skills = sorted(
            [
                s for s in accessible
                if in_tier(s)
                and getattr(s, "audience", "main") in audiences
                and s.kind in kinds
            ],
            key=lambda s: s.name,
        )
        rows = _annotate_skills(
            request.user, skills, accessible, user_skill_prefs, is_org_admin,
            approval_by_id, unmet_by_id,
        )
        if level == "org":
            reviews = sorted(
                [s for s in review_skills if getattr(s, "audience", "main") in audiences],
                key=lambda s: s.name,
            )
            rows += _annotate_skills(
                request.user, reviews, reviews, {}, is_org_admin, review_approval,
            )
            # Pending requests first, so they're hard to miss.
            rows.sort(key=lambda r: not r["is_pending_share"])
        return rows

    # Three surfaces: the main assistant's playbooks (main/shared audience),
    # sub-agent specializations (subagent/shared) and the toolkits (seed-only,
    # main audience, kind="toolkit"). Shared seeds appear in the first two.
    main_aud = {"main", "shared"}
    sub_aud = {"subagent", "shared"}

    return render(
        request,
        "agent_skills/skills_list.html",
        {
            "main_user_rows": _tier("user", main_aud),
            "main_org_rows": _tier("org", main_aud),
            "main_system_rows": _tier("system", main_aud),
            "sub_user_rows": _tier("user", sub_aud),
            "sub_org_rows": _tier("org", sub_aud),
            "sub_system_rows": _tier("system", sub_aud),
            "toolkit_rows": _tier("system", main_aud, kinds=("toolkit",)),
            "user_org": org,
            "is_org_admin": is_org_admin,
        },
    )


@login_required
@require_POST
def skills_create(request):
    name = (request.POST.get("name") or "").strip() or "Untitled skill"
    skill = create_user_skill(
        request.user, name[:255], audience=_audience_from_request(request)
    )
    messages.success(request, f"Created skill '{skill.name}'.")
    return redirect("agent_skills_detail", skill_id=skill.id)


@login_required
@require_POST
def skills_create_org(request):
    org = _user_org(request.user)
    if not _is_org_admin(request.user, org):
        return HttpResponseForbidden("Org admin required.")
    name = (request.POST.get("name") or "").strip() or "Untitled skill"
    try:
        skill = create_org_skill(
            request.user, name[:255], org, audience=_audience_from_request(request)
        )
    except PermissionError:
        return HttpResponseForbidden("Org admin required.")
    messages.success(request, f"Created organization skill '{skill.name}'.")
    return redirect("agent_skills_detail", skill_id=skill.id)


# ----- Detail + save -----------------------------------------------------


@login_required
@require_http_methods(["GET"])
def skills_detail(request, skill_id):
    skill = get_skill_for_user(request.user, str(skill_id))
    # An admin reviewing someone's share request gets a read-only view.
    is_review = False
    if skill is None:
        skill = get_pending_share_for_admin(request.user, str(skill_id))
        is_review = skill is not None
    if skill is None:
        return redirect("agent_skills_list")

    editable = not is_review and can_edit_skill(request.user, skill)
    org = _user_org(request.user)
    is_org_admin = _is_org_admin(request.user, org)

    templates = list(skill.templates.order_by("name"))

    from agent_skills.resources import RESOURCE_COUNT_CAP, approval_info

    approval = approval_info(skill, user=request.user, resources=templates)
    is_approved = approval["approved"]

    # Colleague count for the org-skill save warning.
    colleague_count = 0
    if skill.level == "org" and skill.organization_id:
        colleague_count = Membership.objects.filter(
            org_id=skill.organization_id
        ).exclude(user=request.user).count()

    # Build slug → name map for system/org skills so JS can show override
    # warnings dynamically as the user edits the slug field.
    override_slug_map = {}
    if skill.level == "user":
        from django.db.models import Q

        q = Q(level="system")
        if org:
            q |= Q(level="org", organization=org)
        for s in AgentSkill.objects.filter(q, is_active=True).values("slug", "name"):
            override_slug_map[s["slug"]] = s["name"]

    # Requires picker: toolkits attached automatically with this skill. Only
    # playbooks of the main audience carry requirements.
    show_requires = (
        skill.kind != AgentSkill.Kind.TOOLKIT
        and skill.audience != AgentSkill.Audience.SUBAGENT
    )
    toolkits = _available_toolkits(request.user)
    # Sub-agents picker (playbooks of the main audience) and the Availability
    # toggle (sub-agent specializations).
    from agent_skills.services import can_carry_subagents, unmet_subagents

    show_subagents = can_carry_subagents(skill) and skill.audience == AgentSkill.Audience.MAIN
    show_availability = skill.audience == AgentSkill.Audience.SUBAGENT
    # Automatic model choice: playbooks and specializations (not toolkits).
    show_model = skill.kind != AgentSkill.Kind.TOOLKIT
    return render(
        request,
        "agent_skills/skills_detail.html",
        {
            "skill": skill,
            "templates": templates,
            "resources_data": [_resource_json(t) for t in templates],
            "is_approved": is_approved,
            "scan_state": approval["scan_state"],
            "scan_detail": approval["detail"],
            "scan_pill": _scan_pill(True, approval),
            "resource_count_cap": RESOURCE_COUNT_CAP,
            "tool_names_json": json.dumps(list(skill.tool_names or [])),
            "requires_json": json.dumps(skill_requires(skill)),
            "available_toolkits": toolkits,
            "show_requires": show_requires,
            "show_subagents": show_subagents,
            "subagents_json": json.dumps(skill_subagents(skill)),
            "subagents_unmet": (
                unmet_subagents(skill, request.user) if show_subagents else []
            ),
            "available_subagents": (
                _available_subagents(skill, request.user) if show_subagents else []
            ),
            "show_availability": show_availability,
            "show_model": show_model,
            "model_categories": _model_category_options(request.user) if show_model else [],
            "named_by": (
                _skills_naming(skill, request.user) if show_availability else []
            ),
            # A main playbook gets its tools from toolkits (Requires): the Tools
            # box shows only once it carries individual tools. Sub-agent skills
            # (which can't require) and toolkits always show it.
            "show_tools": not show_requires or bool(skill.tool_names),
            "editable": editable,
            "can_delete": not is_review and can_delete_skill(request.user, skill),
            "is_review": is_review,
            "is_pending_share": skill.level == "user" and bool(skill.share_requested_org_id),
            "is_maintainer": skill.level == "org" and skill.maintainer_id == request.user.pk,
            "available_tools": _available_skill_tools(
                skill.audience, toolkits=toolkits if show_requires else None,
            ),
            "is_org_admin": is_org_admin,
            "user_org": org,
            "colleague_count": colleague_count,
            "level_label": skill.get_level_display(),
            "override_slug_map_json": json.dumps(override_slug_map),
            "max_instructions_chars": MAX_INSTRUCTIONS_CHARS,
        },
    )


def _parse_templates_json(raw: str) -> list[dict]:
    """Parse the submitted templates list, tolerating malformed entries.

    Field-level coercion matters: the values come from client-side JSON, so a
    non-string name, a non-UUID id, or a non-string content must degrade
    gracefully instead of raising (an invalid UUID in a pk filter is an
    unhandled ValidationError — a 500). A bad id is treated as "new template".
    """
    try:
        data = json.loads(raw or "[]")
    except (json.JSONDecodeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    cleaned = []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        tmpl_id = entry.get("id")
        if tmpl_id is not None:
            try:
                tmpl_id = str(uuid.UUID(str(tmpl_id)))
            except (TypeError, ValueError):
                tmpl_id = None
        content = entry.get("content")
        if not isinstance(content, str):
            content = "" if content is None else str(content)
        cleaned.append({
            "id": tmpl_id,
            "name": name[:255],
            "content": content[:MAX_TEMPLATE_CHARS],
        })
    return cleaned


def _available_toolkits(user) -> list[dict]:
    """The toolkits a skill may require, for the detail page's Requires picker:
    every toolkit visible to the user's org (a toolkit the user switched off
    for themselves is still a valid requirement — the row then says it's
    disabled)."""
    return [
        {
            "slug": s.slug, "name": s.name, "emoji": s.emoji,
            "description": s.description, "tool_names": list(s.tool_names or []),
        }
        for s in sorted(get_accessible_skills(user), key=lambda s: s.name)
        if s.kind == AgentSkill.Kind.TOOLKIT
    ]


def _available_subagents(skill, user) -> list[dict]:
    """The specializations the Sub-agents picker offers ``skill``: the ones
    set to "Available through skills" at a tier the skill may name
    (``allowed_subagent_slugs``) — always-available ones are offered in every
    chat already."""
    from agent_skills.services import (
        allowed_subagent_slugs,
        specialization_always_available,
    )

    return [
        {"slug": s.slug, "name": s.name, "emoji": s.emoji, "description": s.description}
        for s in sorted(allowed_subagent_slugs(skill, user).values(), key=lambda s: s.name)
        if not specialization_always_available(s)
    ]


def _skills_naming(specialization, user) -> list[AgentSkill]:
    """The playbooks visible to ``user`` that list ``specialization`` under
    Sub-agents (for the Availability section)."""
    from agent_skills.services import skill_subagents

    return [
        s for s in sorted(get_accessible_skills(user), key=lambda s: s.name)
        if specialization.slug in skill_subagents(s)
    ]


def _parse_tool_names_json(raw: str) -> list[str]:
    try:
        data = json.loads(raw or "[]")
    except (json.JSONDecodeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [str(item) for item in data if isinstance(item, (str, int))]


def _filter_skill_tools(tool_names: list[str], skill_audience: str | None = None) -> list[str]:
    """Allow-list submitted tool names down to skills-section tools.

    Thin wrapper over the shared chokepoint so the save form, import, edit
    tool, and runtime resolution all enforce the same rule (including the
    skill↔tool audience compatibility check when ``skill_audience`` is given).
    """
    return filter_to_skill_tools(tool_names, skill_audience=skill_audience)


def _clean_requires(skill: AgentSkill, request) -> list[str]:
    """The ``requires_json`` POST field as a clean requires list for ``skill``:
    unknown slugs are dropped and sub-agent skills / toolkits never carry any."""
    from agent_skills.services import normalize_requires

    if (
        skill.audience == AgentSkill.Audience.SUBAGENT
        or skill.kind == AgentSkill.Kind.TOOLKIT
    ):
        return []
    known = {s.slug for s in get_accessible_skills(request.user)}
    return [
        r for r in normalize_requires(
            _parse_tool_names_json(request.POST.get("requires_json", "")),
            own_slug=skill.slug,
        )
        if r in known
    ]


def _clean_subagents_post(skill: AgentSkill, request) -> list[str]:
    """The ``subagents_json`` POST field as a clean list for ``skill``
    (``services.clean_subagents``: normalized, tier-checked)."""
    from agent_skills.services import clean_subagents

    kept, _dropped = clean_subagents(
        skill, _parse_tool_names_json(request.POST.get("subagents_json", "")),
        request.user,
    )
    return kept


class SkillFormValidationError(Exception):
    """Raised by ``_apply_skill_form`` when the submitted form is invalid.

    The view catches this and surfaces ``args[0]`` to the user via the
    Django messages framework.
    """


def _model_category_options(user) -> list[dict]:
    """The Model section's choices: each Automatic category with the model and
    reasoning levels the viewer's org runs it on (levels re-checked at use)."""
    from chat.auto_model import AUTO_CATEGORIES, resolve_category
    from core.preferences import get_preferences
    from llm.display import get_display_name, get_thinking_levels, reasoning_level_label

    prefs = get_preferences(user)
    options = []
    for cat in AUTO_CATEGORIES:
        model, level = resolve_category(prefs, cat.key)
        options.append({
            "key": cat.key,
            "label": cat.label,
            "model_display": get_display_name(model) if model else "",
            "default_label": reasoning_level_label(level) if level else "model default",
            "levels": [
                {"value": lv, "label": reasoning_level_label(lv)} for lv in get_thinking_levels(model)
            ] if model else [],
        })
    return options


def _apply_skill_form(skill: AgentSkill, request) -> None:
    """Update fields, tools, and templates from POST data on ``skill``.

    Raises ``SkillFormValidationError`` if the submission is structurally
    invalid (e.g. two templates share the same name). Any other database
    error propagates — silently swallowing them previously hid a bug where
    every template on a freshly-copied skill was deleted.
    """
    from django.utils.text import slugify

    from agent_skills.services import (
        _live_slug_taken,
        _save_with_free_slug,
        migrate_skill_slug_prefs,
    )

    name = (request.POST.get("name") or skill.name).strip() or skill.name
    emoji = (request.POST.get("emoji") or "").strip()[:16]
    description = request.POST.get("description") or ""
    instructions = (request.POST.get("instructions") or "")[:MAX_INSTRUCTIONS_CHARS]
    tool_names = _filter_skill_tools(
        _parse_tool_names_json(request.POST.get("tool_names_json", "")),
        skill_audience=skill.audience,
    )

    skill.name = name[:255]
    skill.emoji = emoji
    skill.description = description[:1024]
    skill.instructions = instructions
    skill.tool_names = tool_names

    # Requires (toolkits attached automatically with the skill). Only when the
    # form carried the field, so a POST without it leaves the list alone;
    # unknown slugs are dropped and sub-agent skills / toolkits never carry any.
    if "requires_json" in request.POST:
        skill.requires = _clean_requires(skill, request)
    # Sub-agents (specializations listed while the skill is attached): the
    # same only-when-present rule; slugs the skill may not name are dropped.
    if "subagents_json" in request.POST:
        skill.subagents = _clean_subagents_post(skill, request)
    # Automatic model choice: the same only-when-present rule.
    if "preferred_model_category" in request.POST:
        from agent_skills.services import clean_model_prefs

        skill.preferred_model_category, skill.preferred_reasoning_level = clean_model_prefs(
            request.POST.get("preferred_model_category"),
            request.POST.get("preferred_reasoning_level"),
        )

    # Slug management (user tier only). The slug auto-follows the name on every
    # save unless the user froze it via the advanced editor — signalled by the
    # ``slug_customize`` hidden field. ``base`` is the desired slug before dedup;
    # collisions resolve with a running-number suffix instead of an error.
    old_slug = skill.slug
    if skill.level == "user":
        if request.POST.get("slug_customize") == "1":
            raw_slug = (request.POST.get("slug") or "").strip()
            base = slugify(raw_slug)[:64] or slugify(skill.name)[:64] or "skill"
            skill.slug_customized = True
        elif not skill.slug_customized:
            base = slugify(skill.name)[:64] or "skill"
        else:
            base = skill.slug
    else:
        base = skill.slug

    def _persist(slug: str) -> AgentSkill:
        skill.slug = slug
        skill.save(update_fields=[
            "slug", "slug_customized", "name", "emoji", "description",
            "instructions", "tool_names", "requires", "subagents",
            "preferred_model_category", "preferred_reasoning_level", "updated_at",
        ])
        return skill

    # Route through the race-safe dedup helper; ``_live_slug_taken`` excludes
    # this skill, so an unchanged slug is returned as-is.
    _save_with_free_slug(base, _live_slug_taken(skill), _persist)

    # Keep the user's slug-keyed enable/disable selection pointing at this
    # skill across a rename (prefs live under preferences["skills"][slug]).
    if skill.slug != old_slug:
        migrate_skill_slug_prefs(skill, old_slug, skill.slug)

    # Resources (formerly "templates") are managed via their own endpoints
    # (upload/create/edit/delete), so the main Save never touches them. Editing
    # instructions changes the standing prompt cost, so recompute it here.
    from agent_skills.resources import recompute_standing_tokens

    recompute_standing_tokens(skill)


@login_required
@require_POST
def skills_save(request, skill_id):
    skill = get_skill_for_user(request.user, str(skill_id))
    if skill is None:
        return redirect("agent_skills_list")

    action = request.POST.get("action", "save")

    # Every successful action ends with ONE request_skill_rescan on the row
    # that received the form's text: a changed instructions/description (or a
    # brand-new copy) re-queues the safety scan on the worker; an unchanged one
    # is a no-op. The copy/move services are told not to queue their own.
    from agent_skills.resources import request_skill_rescan

    if action == "save":
        if not can_edit_skill(request.user, skill):
            return HttpResponseForbidden("Cannot edit this skill.")
        try:
            _apply_skill_form(skill, request)
        except SkillFormValidationError as exc:
            messages.error(request, str(exc))
            return redirect("agent_skills_detail", skill_id=skill.id)
        request_skill_rescan(skill, request.user)
        messages.success(request, f"Saved '{skill.name}'.")
        return redirect("agent_skills_list")

    if action == "save_as_user":
        # Make a user copy (carrying its resources), then write the form's text
        # fields into it. Resources are copied by fork_skill now that the form
        # no longer recreates them.
        try:
            copy = fork_skill(request.user, skill, copy_templates=True, rescan=False)
        except ValueError as exc:  # toolkit
            messages.error(request, str(exc))
            return redirect("agent_skills_detail", skill_id=skill.id)
        try:
            _apply_skill_form(copy, request)
        except SkillFormValidationError as exc:
            copy.delete()
            messages.error(request, str(exc))
            return redirect("agent_skills_detail", skill_id=skill.id)
        request_skill_rescan(copy, request.user)
        messages.success(request, f"Saved as new copy '{copy.name}'.")
        return redirect("agent_skills_list")

    if action == "save_as_org":
        org = _user_org(request.user)
        if not _is_org_admin(request.user, org):
            return HttpResponseForbidden("Org admin required.")
        try:
            promoted = promote_skill_to_org(
                request.user, skill, org, copy_templates=True, rescan=False
            )
        except PermissionError:
            return HttpResponseForbidden("Org admin required.")
        except ValueError as exc:  # toolkit
            messages.error(request, str(exc))
            return redirect("agent_skills_detail", skill_id=skill.id)
        # promote_skill_to_org no-ops (returns the source row) when the skill
        # is already an org skill in this org — in that case there is no copy
        # to clean up on failure, and deleting would destroy the original.
        is_copy = promoted.pk != skill.pk
        try:
            _apply_skill_form(promoted, request)
        except SkillFormValidationError as exc:
            if is_copy:
                promoted.delete()
            messages.error(request, str(exc))
            return redirect("agent_skills_detail", skill_id=skill.id)
        request_skill_rescan(promoted, request.user)
        if is_copy:
            messages.success(request, f"Saved as organization skill '{promoted.name}'.")
        else:
            messages.success(request, f"Saved '{promoted.name}'.")
        return redirect("agent_skills_list")

    if action == "promote":
        # Save any edits in the form, then change the skill's type (move it up).
        org = _user_org(request.user)
        if not _is_org_admin(request.user, org):
            return HttpResponseForbidden("Org admin required.")
        if not can_edit_skill(request.user, skill):
            return HttpResponseForbidden("Cannot edit this skill.")
        try:
            _apply_skill_form(skill, request)
        except SkillFormValidationError as exc:
            messages.error(request, str(exc))
            return redirect("agent_skills_detail", skill_id=skill.id)
        try:
            move_skill_to_org(request.user, skill, org, rescan=False)
        except (PermissionError, ValueError) as exc:
            messages.error(request, str(exc))
            return redirect("agent_skills_detail", skill_id=skill.id)
        request_skill_rescan(skill, request.user)
        messages.success(request, f"Promoted '{skill.name}' to an organization skill.")
        return redirect("agent_skills_detail", skill_id=skill.id)

    if action == "demote":
        # Save any edits in the form, then change the skill's type (move it down).
        if skill.level != "org":
            messages.error(request, "Only organization skills can be demoted.")
            return redirect("agent_skills_detail", skill_id=skill.id)
        if not _is_org_admin(request.user, skill.organization):
            return HttpResponseForbidden("Org admin required.")
        try:
            _apply_skill_form(skill, request)
        except SkillFormValidationError as exc:
            messages.error(request, str(exc))
            return redirect("agent_skills_detail", skill_id=skill.id)
        try:
            move_skill_to_personal(request.user, skill, rescan=False)
        except (PermissionError, ValueError) as exc:
            messages.error(request, str(exc))
            return redirect("agent_skills_detail", skill_id=skill.id)
        request_skill_rescan(skill, request.user)
        messages.success(request, f"Demoted '{skill.name}' to a personal skill.")
        return redirect("agent_skills_detail", skill_id=skill.id)

    return redirect("agent_skills_detail", skill_id=skill.id)


# ----- Copy / promote / delete / toggle ---------------------------------


@login_required
@require_POST
def skills_copy(request, skill_id):
    skill = get_skill_for_user(request.user, str(skill_id))
    if skill is None:
        return redirect("agent_skills_list")
    try:
        new_skill = fork_skill(
            request.user, skill, audience=_audience_from_request(request)
        )
    except ValueError as exc:  # toolkit
        messages.error(request, str(exc))
        return redirect("agent_skills_detail", skill_id=skill.id)
    messages.success(request, f"Copied as '{new_skill.name}'.")
    return redirect("agent_skills_detail", skill_id=new_skill.id)


@login_required
@require_POST
def skills_promote(request, skill_id):
    """Promote a personal skill to an org skill by moving it (changing its type).

    The skill itself changes level — no copy is left at the personal tier.
    """
    skill = get_skill_for_user(request.user, str(skill_id))
    if skill is None:
        return redirect("agent_skills_list")
    org = _user_org(request.user)
    if not _is_org_admin(request.user, org):
        return HttpResponseForbidden("Org admin required.")
    try:
        move_skill_to_org(request.user, skill, org)
    except PermissionError:
        return HttpResponseForbidden("Org admin required.")
    except ValueError as exc:
        messages.error(request, str(exc))
        return redirect("agent_skills_detail", skill_id=skill.id)
    messages.success(request, f"Promoted '{skill.name}' to an organization skill.")
    return redirect("agent_skills_detail", skill_id=skill.id)


@login_required
@require_POST
def skills_demote(request, skill_id):
    """Demote an org skill to the acting admin's personal skills (changes type).

    The skill changes level in place and is removed from the organization.
    """
    skill = get_skill_for_user(request.user, str(skill_id))
    if skill is None:
        return redirect("agent_skills_list")
    if skill.level != "org":
        messages.error(request, "Only organization skills can be demoted.")
        return redirect("agent_skills_detail", skill_id=skill.id)
    if not _is_org_admin(request.user, skill.organization):
        return HttpResponseForbidden("Org admin required.")
    try:
        move_skill_to_personal(request.user, skill)
    except PermissionError:
        return HttpResponseForbidden("Org admin required.")
    except ValueError as exc:
        messages.error(request, str(exc))
        return redirect("agent_skills_detail", skill_id=skill.id)
    messages.success(request, f"Demoted '{skill.name}' to a personal skill.")
    return redirect("agent_skills_detail", skill_id=skill.id)


def _share_redirect(request, skill):
    """Back to where the action was taken: the detail page or the list."""
    if request.POST.get("next") == "detail":
        return redirect("agent_skills_detail", skill_id=skill.id)
    return redirect("agent_skills_list")


@login_required
@require_POST
def skills_share(request, skill_id):
    """Ask the org admins to adopt one of the user's own skills."""
    skill = get_skill_for_user(request.user, str(skill_id))
    if skill is None:
        return redirect("agent_skills_list")
    try:
        request_skill_share(request.user, skill)
    except PermissionError as exc:
        messages.error(request, str(exc))
        return _share_redirect(request, skill)
    messages.success(
        request,
        f"Shared '{skill.name}' with your organization. An admin will review it.",
    )
    return _share_redirect(request, skill)


@login_required
@require_POST
def skills_share_withdraw(request, skill_id):
    skill = get_skill_for_user(request.user, str(skill_id))
    if skill is None:
        return redirect("agent_skills_list")
    try:
        withdraw_skill_share(request.user, skill)
    except PermissionError:
        return HttpResponseForbidden("Not your skill.")
    messages.success(request, f"Withdrew the request to share '{skill.name}'.")
    return _share_redirect(request, skill)


@login_required
@require_POST
def skills_share_approve(request, skill_id):
    skill = get_pending_share_for_admin(request.user, str(skill_id))
    if skill is None:
        return redirect("agent_skills_list")
    try:
        approve_skill_share(request.user, skill)
    except PermissionError:
        return HttpResponseForbidden("Org admin required.")
    except ValueError as exc:
        messages.error(request, str(exc))
        return _share_redirect(request, skill)
    messages.success(request, f"'{skill.name}' is now an organization skill.")
    return redirect("agent_skills_detail", skill_id=skill.id)


@login_required
@require_POST
def skills_share_decline(request, skill_id):
    skill = get_pending_share_for_admin(request.user, str(skill_id))
    if skill is None:
        return redirect("agent_skills_list")
    try:
        decline_skill_share(request.user, skill)
    except PermissionError:
        return HttpResponseForbidden("Org admin required.")
    except ValueError as exc:
        messages.error(request, str(exc))
    else:
        messages.success(request, f"Declined the request to share '{skill.name}'.")
    return redirect("agent_skills_list")


@login_required
@require_POST
def skills_revoke_maintainer(request, skill_id):
    skill = get_skill_for_user(request.user, str(skill_id))
    if skill is None:
        return redirect("agent_skills_list")
    try:
        revoke_skill_maintainer(request.user, skill)
    except PermissionError:
        return HttpResponseForbidden("Org admin required.")
    except ValueError as exc:
        messages.error(request, str(exc))
    else:
        messages.success(
            request, f"Only admins can edit '{skill.name}' from now on."
        )
    return _share_redirect(request, skill)


@login_required
@require_POST
def skills_copy_to_org(request, skill_id):
    """Copy a skill (e.g. a system skill) into the org as a new org skill."""
    skill = get_skill_for_user(request.user, str(skill_id))
    if skill is None:
        return redirect("agent_skills_list")
    org = _user_org(request.user)
    if not _is_org_admin(request.user, org):
        return HttpResponseForbidden("Org admin required.")
    try:
        copied = promote_skill_to_org(
            request.user, skill, org, audience=_audience_from_request(request)
        )
    except PermissionError:
        return HttpResponseForbidden("Org admin required.")
    except ValueError as exc:  # toolkit
        messages.error(request, str(exc))
        return redirect("agent_skills_detail", skill_id=skill.id)
    messages.success(request, f"Copied '{copied.name}' as an organization skill.")
    return redirect("agent_skills_detail", skill_id=copied.id)


# ----- Export / import ---------------------------------------------------


@login_required
@require_http_methods(["GET"])
def skills_download(request, skill_id):
    """Download any accessible skill (user/org/system) as a JSON file.

    Access is governed by ``get_skill_for_user`` — system skills are always
    downloadable, org skills only by members, user skills only by the owner.
    """
    skill = get_skill_for_user(request.user, str(skill_id))
    if skill is None:
        return redirect("agent_skills_list")

    buf = io.BytesIO(dump_skills_json([skill]).encode("utf-8"))
    filename = f"{skill.slug or 'skill'}.json"
    return FileResponse(
        buf,
        as_attachment=True,
        filename=filename,
        content_type="application/json",
    )


@login_required
@require_POST
def skills_import(request):
    """Import skills from an uploaded JSON file as personal (user-level) skills.

    A single imported skill lands on its detail page (the review surface, where
    the user can inspect and edit it). Multiple skills redirect to the list with
    a count. Imported skills are personal and inert until the user enables them.
    """
    upload = request.FILES.get("file")
    if upload is None:
        messages.error(request, "No file was selected.")
        return redirect("agent_skills_list")

    # A v3 export can embed base64 PDF/image resources, so the cap is generous
    # (still held whole in memory here — see SKILL_EXPORT_MAX_EMBEDDED_BYTES).
    from django.conf import settings

    import_max = getattr(settings, "SKILL_IMPORT_MAX_SIZE_BYTES", 55_000_000)
    if upload.size and upload.size > import_max:
        messages.error(
            request, f"That file is too large (max {import_max // 1_000_000} MB)."
        )
        return redirect("agent_skills_list")

    try:
        payloads = parse_skill_export(upload.read())
    except SkillImportError as exc:
        messages.error(request, f"Could not import skill: {exc}")
        return redirect("agent_skills_list")

    # The tab the import was started from decides the audience (and re-filters
    # tool_names against it), overriding whatever the file declared.
    target_audience = _audience_from_request(request)

    created = []
    failed = 0
    for payload in payloads:
        payload["audience"] = target_audience
        payload["tool_names"] = filter_to_skill_tools(
            payload.get("tool_names") or [], skill_audience=target_audience
        )
        if target_audience == AgentSkill.Audience.SUBAGENT:
            payload["requires"] = []  # main-audience only
        try:
            created.append(import_skill(request.user, payload))
        except Exception:
            logger.exception("Failed to import a skill for user %s", request.user.pk)
            failed += 1

    if not created:
        messages.error(request, "No skills could be imported from that file.")
        return redirect("agent_skills_list")

    if len(created) == 1 and failed == 0:
        messages.success(request, f"Imported '{created[0].name}'.")
        return redirect("agent_skills_detail", skill_id=created[0].id)

    msg = f"Imported {len(created)} skill{'s' if len(created) != 1 else ''}."
    if failed:
        msg += f" Skipped {failed} that could not be read."
    messages.success(request, msg)
    return redirect("agent_skills_list")


@login_required
@require_POST
def skills_delete(request, skill_id):
    skill = get_skill_for_user(request.user, str(skill_id))
    if skill is None:
        return redirect("agent_skills_list")
    if not can_delete_skill(request.user, skill):
        return HttpResponseForbidden("Cannot delete this skill.")
    name = skill.name
    # Soft-delete: the row is retained (restorable from the Django admin) but
    # hidden from every list/resolve path. See services.soft_delete_skill.
    soft_delete_skill(skill)
    messages.success(request, f"Deleted '{name}'.")
    return redirect("agent_skills_list")


@login_required
@require_POST
def skills_edit_in_chat(request, skill_id):
    """Open the target skill in a fresh chat thread with Skill Creator attached.

    Creates a thread, pre-loads description + instructions into canvases,
    persists a hidden seed message that primes Wilfred to greet the user
    and reference the skill's current state, and redirects to the chat
    page where the consumer auto-fires the first assistant turn.
    """
    from urllib.parse import urlencode

    from django.urls import reverse

    from agent_skills.tools import load_skill_field_into_canvas
    from chat.models import ChatMessage, ChatThread

    target = get_skill_for_user(request.user, str(skill_id))
    if target is None:
        messages.error(request, "Skill not found.")
        return redirect("agent_skills_list")
    if target.kind == AgentSkill.Kind.TOOLKIT:
        messages.error(request, "Toolkits are built in and can't be edited.")
        return redirect("agent_skills_detail", skill_id=target.id)

    skill_creator = AgentSkill.objects.filter(
        slug="skill-creator", level="system", is_active=True,
    ).first()
    if skill_creator is None:
        logger.error("Skill Creator system skill not found — cannot start edit-in-chat session")
        messages.error(
            request,
            "Editing in chat is unavailable right now (Skill Creator skill is missing).",
        )
        return redirect("agent_skills_list")

    thread = ChatThread.objects.create(
        created_by=request.user,
        title=f"Editing {target.name}",
        metadata={
            "source_skill_id": str(target.id),
            "pending_initial_turn": True,
        },
    )
    # Closed under ``requires``: Skill Creator drafts in canvases, so its canvas
    # toolkit comes along (when it is available to this user).
    attach_skills_closed(thread, [skill_creator], request.user, attached_by="user")

    load_skill_field_into_canvas(thread.id, target, "description")
    # Load instructions LAST so its tab is the one the browser opens (focus_canvas
    # is called inside the helper and the latest call wins).
    load_skill_field_into_canvas(thread.id, target, "instructions")

    tier_label = _LEVEL_DISPLAY.get(target.level, target.level)
    tools_label = ", ".join(target.tool_names) if target.tool_names else "none"
    requires_label = ", ".join(skill_requires(target)) or "none"
    seed_content = (
        f"The user opened this thread to edit the **{target.name}** skill "
        f"({tier_label} tier, slug `{target.slug}`). I've pre-loaded its "
        f"description and instructions into canvases titled "
        f"\"{target.name} \u2014 description\" and \"{target.name} \u2014 instructions\" "
        f"— both are ready for editing. "
        f"Current name: \"{target.name}\". Required toolkits: {requires_label}. "
        f"Current tools: {tools_label}. "
        f"The user can edit any of these via chat or the canvases. "
        f"Greet the user warmly and ask what they'd like to change about "
        f"the {target.name} skill. Don't list everything — just open the "
        f"conversation."
    )
    ChatMessage.objects.create(
        thread=thread,
        role="user",
        content=seed_content,
        is_hidden_from_user=True,
    )

    target_url = f"{reverse('chat_home')}?{urlencode({'thread': str(thread.id)})}"
    return redirect(target_url)


@login_required
@require_POST
def skills_toggle(request, skill_id):
    skill = get_skill_for_user(request.user, str(skill_id))
    if skill is None:
        return JsonResponse({"ok": False, "error": "not_found"}, status=404)

    enabled_raw = request.POST.get("enabled", "")
    enabled = enabled_raw in ("1", "true", "True", "on")

    from agent_skills.resources import approval_info, request_skill_rescan

    # The selection is the user's intent and is written right away. Enabling a
    # skill the safety scan hasn't passed queues the scan on the worker and
    # answers immediately with scan_state="pending" — the client shows the row
    # as "Scanning…" and polls skills_scan_status. (The scan used to run inside
    # this request and blew Heroku's 30 s router limit on larger skills.)
    # Enabling while already pending re-queues, which is the recovery path for
    # a scan that never landed.
    result = set_user_skill_selection(request.user, skill, enabled)
    if enabled:
        info = request_skill_rescan(skill, request.user)
        approved, scan_state = info["approved"], info["scan_state"]
    else:
        info = approval_info(skill, user=request.user)
        approved, scan_state = info["approved"], info["scan_state"]
    return JsonResponse({
        "ok": True,
        **result,
        "approved": approved,
        "scan_state": scan_state,
        "detail": skill.scan_detail or "",
    })


@login_required
@require_http_methods(["GET"])
def skills_scan_status(request):
    """Poll endpoint for the Skills list: the safety-scan verdict of the given
    skills (``?ids=a,b,…``), restricted to what the user can access."""
    from agent_skills.resources import bulk_skill_approval

    raw = request.GET.get("ids") or ""
    wanted = [i.strip() for i in raw.split(",") if i.strip()][:200]
    accessible = {str(s.id): s for s in get_accessible_skills(request.user)}
    # Admins also watch the scan of share requests they're reviewing.
    accessible.update(
        {str(s.id): s for s in pending_skill_shares_for_admin(request.user)}
    )
    skills = [accessible[i] for i in wanted if i in accessible]
    return JsonResponse({"ok": True, "skills": bulk_skill_approval(request.user, skills)})


# ----- Skill resources (files + text) -----------------------------------

def _resource_pii_summary(resource) -> dict:
    cats = resource.pii_categories or {}
    return {
        "special": bool(cats.get("pii_special_category")),
        "criminal": bool(cats.get("pii_criminal_offence")),
        "ordinary": any(
            v for k, v in cats.items() if k.startswith("pii_ordinary_")
        ),
    }


def _resource_json(resource) -> dict:
    from django.urls import reverse

    from agent_skills.resources import resource_text_editable

    # Typed text, or a READY plain-text upload (.md/.txt): its text is shown
    # and editable; saving a change turns the upload into typed text.
    editable = resource_text_editable(resource)
    # Native (pdf/image) resources are streamed through skills_resource_file so the
    # modal can preview them; text resources have no file. original_filename is set
    # for any uploaded file (incl. text-extractable), which is downloadable too.
    is_native = resource.file_type in ("pdf", "image")
    has_file = bool(resource.original_filename)
    file_url = download_url = ""
    if has_file:
        base = reverse(
            "agent_skills_resource_file",
            kwargs={"skill_id": resource.skill_id, "resource_id": resource.id},
        )
        file_url = base if is_native else ""
        download_url = f"{base}?download=1"
    return {
        "id": str(resource.id),
        "name": resource.name,
        "kind": resource.kind,
        "file_type": resource.file_type,
        "status": resource.status,
        "is_quarantined": resource.is_quarantined,
        "quarantine_reason": resource.quarantine_reason,
        "editable_content": editable,
        "content": resource.content if editable else "",
        "original_filename": resource.original_filename,
        "file_url": file_url,
        "download_url": download_url,
        "pii": _resource_pii_summary(resource),
        "error": resource.error,
        "updated_display": _relative_date(resource.updated_at),
    }


def _editable_skill_or_error(request, skill_id):
    """Resolve an editable skill for the user, or an error JsonResponse."""
    skill = get_skill_for_user(request.user, str(skill_id))
    if skill is None:
        return None, JsonResponse({"ok": False, "error": "not_found"}, status=404)
    if not can_edit_skill(request.user, skill):
        return None, JsonResponse({"ok": False, "error": "forbidden"}, status=403)
    return skill, None


@login_required
@require_POST
def skills_requires_save(request, skill_id):
    """Save just the Requires list, straight from the detail page's picker
    (Apply, a click outside the modal, or a chip's ×) — no full-form Save.
    Requirements aren't scanned text, so no rescan."""
    skill, err = _editable_skill_or_error(request, skill_id)
    if err:
        return err
    skill.requires = _clean_requires(skill, request)
    skill.save(update_fields=["requires", "updated_at"])
    return JsonResponse({"ok": True, "requires": skill.requires})


@login_required
@require_POST
def skills_subagents_save(request, skill_id):
    """Save just the Sub-agents list from the detail page's picker, like
    :func:`skills_requires_save`. Returns the stored list and, per entry, why
    it won't be offered (``unmet``). Not scanned text, so no rescan."""
    from agent_skills.services import unmet_subagents

    skill, err = _editable_skill_or_error(request, skill_id)
    if err:
        return err
    skill.subagents = _clean_subagents_post(skill, request)
    skill.save(update_fields=["subagents", "updated_at"])
    return JsonResponse({
        "ok": True,
        "subagents": skill.subagents,
        "unmet": unmet_subagents(skill, request.user),
    })


@login_required
@require_POST
def skills_availability_save(request, skill_id):
    """Save a specialization's Availability toggle ("1" = always available,
    "0" = through skills). Not scanned text, so no rescan."""
    skill, err = _editable_skill_or_error(request, skill_id)
    if err:
        return err
    if skill.audience != AgentSkill.Audience.SUBAGENT:
        return JsonResponse({"ok": False, "error": "not_a_specialization"}, status=400)
    skill.always_available = request.POST.get("always_available") != "0"
    skill.save(update_fields=["always_available", "updated_at"])
    return JsonResponse({
        "ok": True,
        "always_available": skill.always_available,
        "named_by_count": len(_skills_naming(skill, request.user)),
    })


def _kind_from_post(request):
    """Resolve a resource ``kind`` from the request.

    Accepts an explicit ``kind`` (reference/template) or the modal's
    ``is_template`` checkbox. Returns ``None`` when neither is present (so an
    update leaves the existing kind untouched).
    """
    from agent_skills.models import SkillResource

    raw = request.POST.get("kind")
    if raw:
        raw = raw.strip().lower()
        return raw if raw in SkillResource.Kind.values else SkillResource.Kind.REFERENCE
    if "is_template" in request.POST:
        return (
            SkillResource.Kind.TEMPLATE
            if request.POST.get("is_template") in ("1", "true", "on", "True")
            else SkillResource.Kind.REFERENCE
        )
    return None


@login_required
@require_POST
def skills_resource_upload(request, skill_id):
    skill, err = _editable_skill_or_error(request, skill_id)
    if err:
        return err

    from django.conf import settings

    from agent_skills.models import SkillResource
    from agent_skills.resources import (
        RESOURCE_COUNT_CAP,
        UnsupportedResourceType,
        create_pending_upload,
        detect_file_type,
    )
    from agent_skills.tasks import process_skill_resource_upload_task

    files = request.FILES.getlist("file")
    if not files:
        return JsonResponse({"ok": False, "error": "no_file"}, status=400)

    # Per-type upload caps (raw bytes). Type is derived from the filename
    # extension; unknown/audio (which create_pending_upload rejects anyway) falls
    # back to the general cap.
    general_max = getattr(settings, "SKILL_RESOURCE_MAX_SIZE_BYTES", 15_000_000)
    image_max = getattr(settings, "SKILL_RESOURCE_IMAGE_MAX_SIZE_BYTES", 10_000_000)
    pdf_max = getattr(settings, "SKILL_RESOURCE_PDF_MAX_SIZE_BYTES", 15_000_000)

    def _cap_for(filename):
        try:
            file_type = detect_file_type(filename)
        except UnsupportedResourceType:
            return general_max
        if file_type == SkillResource.FileType.IMAGE:
            return image_max
        if file_type == SkillResource.FileType.PDF:
            return pdf_max
        return general_max

    count = skill.templates.count()
    created, pending, errors = [], [], []
    for f in files:
        if count >= RESOURCE_COUNT_CAP:
            errors.append(f"{f.name}: resource limit ({RESOURCE_COUNT_CAP}) reached")
            continue
        max_size = _cap_for(f.name)
        if f.size and f.size > max_size:
            errors.append(f"{f.name}: file is too large (max {max_size // 1_000_000} MB)")
            continue
        try:
            # Store fast + return PROCESSING; extraction + scan run on the worker
            # (heavy PDF/Office work must not block or OOM the web dyno). The
            # client polls skills_resource_status for the outcome.
            resource = create_pending_upload(
                skill, data=f.read(), filename=f.name, user=request.user
            )
            pending.append(resource)
            created.append(_resource_json(resource))
            count += 1
        except UnsupportedResourceType:
            errors.append(f"{f.name}: unsupported file type")
        except Exception:
            logger.exception("skills_resource_upload: failed for %s", f.name)
            errors.append(f"{f.name}: could not be processed")
    # Mark the skill PENDING *before* the worker can finish: with uploads in
    # flight nothing is queued here — process_upload runs the approval gate once
    # the last file lands.
    scan_state = skill.scan_state
    if pending:
        from agent_skills.resources import request_skill_rescan

        scan_state = request_skill_rescan(skill, request.user)["scan_state"]
        for resource in pending:
            process_skill_resource_upload_task.delay(str(resource.id), request.user.id)
    return JsonResponse({
        "ok": True, "resources": created, "errors": errors, "scan_state": scan_state,
    })


@login_required
@require_http_methods(["GET"])
def skills_resource_status(request, skill_id):
    """Poll endpoint: current status of every resource on a skill, plus the
    skill's own safety-scan verdict (the detail header pill refreshes from it)."""
    from agent_skills.resources import approval_info

    skill = get_skill_for_user(request.user, str(skill_id))
    if skill is None:
        return JsonResponse({"ok": False, "error": "not_found"}, status=404)
    templates = list(skill.templates.order_by("name"))
    resources = [_resource_json(r) for r in templates]
    approval = approval_info(skill, user=request.user, resources=templates)
    return JsonResponse({
        "ok": True,
        "resources": resources,
        "skill": {**approval, "scan_pill": _scan_pill(True, approval)},
    })


@login_required
@require_POST
def skills_resource_create(request, skill_id):
    skill, err = _editable_skill_or_error(request, skill_id)
    if err:
        return err

    from agent_skills.models import SkillResource
    from agent_skills.resources import (
        RESOURCE_COUNT_CAP,
        create_text_resource,
        request_skill_rescan,
    )

    name = (request.POST.get("name") or "").strip()
    content = request.POST.get("content") or ""
    kind = _kind_from_post(request) or SkillResource.Kind.REFERENCE
    if not name:
        return JsonResponse({"ok": False, "error": "name_required"}, status=400)
    if skill.templates.count() >= RESOURCE_COUNT_CAP:
        return JsonResponse({"ok": False, "error": "limit"}, status=400)
    if skill.templates.filter(name=name[:255]).exists():
        return JsonResponse({"ok": False, "error": "duplicate_name"}, status=400)

    resource = create_text_resource(
        skill, name=name, content=content, kind=kind, user=request.user
    )
    scan = request_skill_rescan(skill, request.user)
    return JsonResponse({
        "ok": True, "resource": _resource_json(resource), "scan_state": scan["scan_state"],
    })


@login_required
@require_POST
def skills_resource_update(request, skill_id, resource_id):
    skill, err = _editable_skill_or_error(request, skill_id)
    if err:
        return err

    from django.db import IntegrityError

    from agent_skills.models import SkillResource
    from agent_skills.resources import request_skill_rescan, update_resource

    resource = SkillResource.objects.filter(pk=resource_id, skill=skill).first()
    if resource is None:
        return JsonResponse({"ok": False, "error": "not_found"}, status=404)

    name = request.POST.get("name")
    content = request.POST.get("content")
    kind = _kind_from_post(request)
    try:
        update_resource(resource, name=name, content=content, kind=kind)
    except IntegrityError:
        return JsonResponse({"ok": False, "error": "duplicate_name"}, status=400)
    resource.refresh_from_db()
    scan = request_skill_rescan(skill, request.user)
    return JsonResponse({
        "ok": True, "resource": _resource_json(resource), "scan_state": scan["scan_state"],
    })


@login_required
@require_POST
def skills_resource_delete(request, skill_id, resource_id):
    skill, err = _editable_skill_or_error(request, skill_id)
    if err:
        return err

    from agent_skills.models import SkillResource
    from agent_skills.resources import recompute_standing_tokens, request_skill_rescan

    resource = SkillResource.objects.filter(pk=resource_id, skill=skill).first()
    if resource is None:
        return JsonResponse({"ok": False, "error": "not_found"}, status=404)
    resource.delete()
    recompute_standing_tokens(skill)
    scan = request_skill_rescan(skill, request.user)
    return JsonResponse({"ok": True, "scan_state": scan["scan_state"]})


@login_required
@require_http_methods(["GET"])
# The PDF preview is a same-origin <iframe> of this URL (the CSP's object-src
# 'none' rules out <embed>). The framed response must therefore allow same-origin
# framing: site-wide it's X-Frame-Options DENY + frame-ancestors 'none'.
@xframe_options_sameorigin
@csp_replace({"frame-ancestors": [SELF]})
def skills_resource_file(request, skill_id, resource_id):
    """Stream a resource's file bytes so the modal can preview/download it.

    Gated by the READ primitive ``get_skill_for_user`` (not the edit gate) so a
    resource on a skill the user can only view (system/org) is still viewable.
    PDFs and known-safe images are served inline (for <img>/<iframe>); everything
    else — and ``?download=1`` — is forced to download. Bytes stream through this
    view because storage is private S3 (a ``.url`` is a short-lived signed link).
    """
    from django.http import Http404

    from core.file_types import (
        KIND_IMAGE,
        canonical_mime_for_extension,
        extension_for_mime,
        kind_for_mime,
    )

    skill = get_skill_for_user(request.user, str(skill_id)) or (
        get_pending_share_for_admin(request.user, str(skill_id))
    )
    if skill is None:
        raise Http404
    from agent_skills.models import SkillResource

    resource = SkillResource.objects.filter(pk=resource_id, skill=skill).first()
    if resource is None or not resource.original_file:
        raise Http404

    # Serve the pristine upload (the true file the user sees / downloads).
    source = resource.original_file
    ext = (resource.original_filename or "").rsplit(".", 1)[-1].lower()
    ct = resource.media_type or canonical_mime_for_extension(ext) or "application/octet-stream"
    is_pdf = resource.file_type == SkillResource.FileType.PDF
    displayable = is_pdf or kind_for_mime(ct) == KIND_IMAGE
    want_download = request.GET.get("download") == "1"
    inline = displayable and not want_download

    fname = resource.original_filename or (
        f"{resource.name}.{extension_for_mime(ct)}" if extension_for_mime(ct) else resource.name
    )
    try:
        # as_attachment/filename → Django builds the Content-Disposition header
        # (RFC 6266): quotes/backslashes escaped, non-ASCII names (æøå) emitted
        # as filename*=utf-8''… instead of a MIME-encoded header the browser
        # would render as garbage.
        resp = FileResponse(
            source.open("rb"),
            content_type=ct if inline else "application/octet-stream",
            as_attachment=not inline,
            filename=fname,
        )
    except Exception as exc:  # noqa: BLE001 — a row can outlive its blob
        logger.warning(
            "skill resource %s blob unreadable (%s)", resource.id, type(exc).__name__
        )
        raise Http404
    resp["X-Content-Type-Options"] = "nosniff"
    return resp


@login_required
@require_POST
def skills_resource_replace(request, skill_id, resource_id):
    """Replace an uploaded resource's file in place (keeps name + kind), then
    re-extract + re-scan on the worker."""
    skill, err = _editable_skill_or_error(request, skill_id)
    if err:
        return err

    from django.conf import settings

    from agent_skills.models import SkillResource
    from agent_skills.resources import (
        UnsupportedResourceType,
        detect_file_type,
        replace_resource_file,
    )
    from agent_skills.tasks import process_skill_resource_upload_task

    resource = SkillResource.objects.filter(pk=resource_id, skill=skill).first()
    if resource is None:
        return JsonResponse({"ok": False, "error": "not_found"}, status=404)
    f = request.FILES.get("file")
    if not f:
        return JsonResponse({"ok": False, "error": "no_file"}, status=400)

    general_max = getattr(settings, "SKILL_RESOURCE_MAX_SIZE_BYTES", 15_000_000)
    image_max = getattr(settings, "SKILL_RESOURCE_IMAGE_MAX_SIZE_BYTES", 10_000_000)
    pdf_max = getattr(settings, "SKILL_RESOURCE_PDF_MAX_SIZE_BYTES", 15_000_000)
    try:
        file_type = detect_file_type(f.name)
    except UnsupportedResourceType:
        return JsonResponse({"ok": False, "error": "unsupported_type"}, status=400)
    max_size = {
        SkillResource.FileType.IMAGE: image_max,
        SkillResource.FileType.PDF: pdf_max,
    }.get(file_type, general_max)
    if f.size and f.size > max_size:
        return JsonResponse({"ok": False, "error": "too_large"}, status=400)

    from agent_skills.resources import request_skill_rescan

    try:
        replace_resource_file(resource, data=f.read(), filename=f.name)
    except UnsupportedResourceType:
        return JsonResponse({"ok": False, "error": "unsupported_type"}, status=400)
    # PENDING before the worker can finish (in flight → nothing queued here;
    # process_upload runs the gate when the new file lands).
    scan = request_skill_rescan(skill, request.user)
    process_skill_resource_upload_task.delay(str(resource.id), request.user.id)
    resource.refresh_from_db()
    return JsonResponse({
        "ok": True, "resource": _resource_json(resource), "scan_state": scan["scan_state"],
    })
