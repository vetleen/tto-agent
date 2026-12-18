"""Skill resolution and access control."""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING, Callable

from django.db import IntegrityError, transaction
from django.utils.text import slugify

from agent_skills.models import (
    MAX_INSTRUCTIONS_CHARS,
    MAX_REQUIRES,
    MAX_RESOURCE_CHARS,
    MAX_SUBAGENTS,
    AgentSkill,
    SkillResource,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from django.contrib.auth import get_user_model

    User = get_user_model()


# Priority order for shadowing — higher level wins.
_LEVEL_ORDER = {"system": 0, "org": 1, "user": 2}

# What a ``requires`` entry may look like (a slug as the SlugField stores it).
_REQUIRES_SLUG_RE = re.compile(r"^[a-z0-9_-]{1,64}$")


def normalize_requires(raw, *, own_slug: str = "", cap: int = MAX_REQUIRES) -> list[str]:
    """Normalize a ``requires`` value from any write path (form, import, tool).

    Total — never raises: anything that is not a list yields ``[]``; entries
    are stripped, lower-cased, validated against the slug shape, de-duplicated
    keep-first, kept from naming the skill itself, and capped at ``cap``
    (``MAX_REQUIRES``). :func:`normalize_subagents` reuses it.
    """
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        slug = item.strip().lower()
        if not slug or slug == own_slug or slug in out:
            continue
        if not _REQUIRES_SLUG_RE.match(slug):
            continue
        out.append(slug)
        if len(out) >= cap:
            break
    return out


def skill_requires(skill) -> list[str]:
    """The normalized ``requires`` list of a skill (read side)."""
    return normalize_requires(
        getattr(skill, "requires", None), own_slug=getattr(skill, "slug", "") or ""
    )


def normalize_subagents(raw, *, own_slug: str = "") -> list[str]:
    """Normalize a ``subagents`` value (specialization slugs) — the same rules
    as :func:`normalize_requires`, capped at ``MAX_SUBAGENTS``."""
    return normalize_requires(raw, own_slug=own_slug, cap=MAX_SUBAGENTS)


def can_carry_subagents(skill) -> bool:
    """Only main/shared-audience playbooks name specializations: a toolkit
    unlocks tools, and a sub-agent can't spawn sub-agents."""
    return (
        getattr(skill, "audience", "main") != AgentSkill.Audience.SUBAGENT
        and getattr(skill, "kind", "playbook") != AgentSkill.Kind.TOOLKIT
    )


def skill_subagents(skill) -> list[str]:
    """The normalized ``subagents`` list of a skill (read side); always empty
    for a skill that can't carry one."""
    if not can_carry_subagents(skill):
        return []
    return normalize_subagents(
        getattr(skill, "subagents", None), own_slug=getattr(skill, "slug", "") or ""
    )


def clean_model_prefs(category, level) -> tuple[str, str]:
    """A skill's Automatic model preference, validated: a known category key
    (chat.auto_model.AUTO_CATEGORIES) or "", and a reasoning level some model
    offers or "" (re-checked against the category's actual model at use)."""
    from chat.auto_model import CATEGORIES_BY_KEY
    from llm.model_registry import all_reasoning_levels

    category = str(category or "").strip()
    if category not in CATEGORIES_BY_KEY:
        return "", ""
    level = str(level or "").strip()
    return category, (level if level in all_reasoning_levels() else "")


def skill_model_prefs(skill) -> dict:
    """The model-preference fields to carry when copying/exporting *skill*."""
    category, level = clean_model_prefs(
        getattr(skill, "preferred_model_category", ""),
        getattr(skill, "preferred_reasoning_level", ""),
    )
    return {"preferred_model_category": category, "preferred_reasoning_level": level}


def specialization_always_available(skill) -> bool:
    """Whether a specialization is listed to the orchestrator without a skill
    naming it. ``shared`` seeds always are."""
    if getattr(skill, "audience", "") == AgentSkill.Audience.SHARED:
        return True
    return bool(getattr(skill, "always_available", True))


def visible_specializations(entries, attached_skills) -> list[dict]:
    """The specialization entries (``ResolvedPreferences.allowed_specializations``)
    the orchestrator is told about on a thread: the always-available ones plus
    those an attached skill names in ``subagents``. Order kept.

    Listing only — ``chat_subagent_create`` still accepts any entry.
    """
    unlocked = {slug for s in (attached_skills or []) for slug in skill_subagents(s)}
    return [
        e for e in (entries or [])
        if e.get("always_available", True) or e.get("slug") in unlocked
    ]


def allowed_subagent_slugs(skill, user) -> dict[str, AgentSkill]:
    """``{slug: specialization}`` a skill may name in ``subagents``: the
    sub-agent-audience skills ``user`` can access, at a tier no wider than the
    skill's own — a system playbook names system specializations, an org
    playbook system or org ones, a user playbook any the user can see (so
    colleagues are never pointed at someone's personal specialization)."""
    if not can_carry_subagents(skill):
        return {}
    max_rank = _LEVEL_ORDER.get(getattr(skill, "level", "user"), 2)
    out: dict[str, AgentSkill] = {}
    for s in get_accessible_skills(user):
        if s.audience not in (AgentSkill.Audience.SUBAGENT, AgentSkill.Audience.SHARED):
            continue
        if _LEVEL_ORDER.get(s.level, 0) > max_rank:
            continue
        # Same slug at several tiers: keep the most specific allowed one.
        prev = out.get(s.slug)
        if prev is None or _LEVEL_ORDER.get(s.level, 0) > _LEVEL_ORDER.get(prev.level, 0):
            out[s.slug] = s
    return out


def clean_subagents(skill, raw, user) -> tuple[list[str], list[str]]:
    """Normalize ``raw`` for ``skill`` and keep only slugs it may name
    (:func:`allowed_subagent_slugs`). Returns ``(kept, dropped)``."""
    if not can_carry_subagents(skill):
        requested = normalize_subagents(raw, own_slug=getattr(skill, "slug", "") or "")
        return [], requested
    requested = normalize_subagents(raw, own_slug=skill.slug)
    allowed = allowed_subagent_slugs(skill, user)
    kept = [r for r in requested if r in allowed]
    return kept, [r for r in requested if r not in allowed]


def unmet_subagents(skill, user) -> list[dict]:
    """Why each of ``skill``'s ``subagents`` won't be offered to the user's
    orchestrator: ``[{"slug", "name", "reason"}]`` with reason
    ``"unavailable"`` (disabled by the org/user, or gone) or ``"unapproved"``
    (hasn't passed the safety scan). Empty when every one is usable."""
    slugs = skill_subagents(skill)
    if not slugs:
        return []
    from agent_skills.resources import bulk_skill_approval

    pool = {s.slug: s for s in get_subagent_skills(user)}
    present = [pool[s] for s in slugs if s in pool]
    approval = bulk_skill_approval(user, present) if present else {}
    out: list[dict] = []
    for slug in slugs:
        target = pool.get(slug)
        if target is None:
            out.append({"slug": slug, "name": slug, "reason": "unavailable"})
        elif (approval.get(str(target.id)) or {}).get("approved", True) is False:
            out.append({"slug": slug, "name": target.name, "reason": "unapproved"})
    nameless = [u["slug"] for u in out if u["reason"] == "unavailable"]
    if nameless:
        names = dict(
            AgentSkill.objects.filter(slug__in=nameless, deleted_at__isnull=True)
            .order_by("-level").values_list("slug", "name")
        )
        for u in out:
            if u["reason"] == "unavailable" and u["slug"] in names:
                u["name"] = names[u["slug"]]
    return out


def toolkit_tool_index(skills) -> dict[str, list]:
    """``{tool_name: [toolkit, …]}`` over the toolkits among ``skills``, in the
    given order: which toolkit(s) already grant a tool. Lets the skill picker
    and the authoring tools steer a main skill to ``requires`` the toolkit
    instead of copying its tools into ``tool_names``."""
    index: dict[str, list] = {}
    for skill in skills:
        if getattr(skill, "kind", "") != AgentSkill.Kind.TOOLKIT:
            continue
        for name in skill.tool_names or []:
            index.setdefault(name, []).append(skill)
    return index


def _requires_pool(available) -> dict:
    """``{slug: skill}`` from a list of skills or an existing map."""
    if isinstance(available, dict):
        return available
    return {s.slug: s for s in available}


def expand_required_skills(skills, available):
    """Close ``skills`` under ``requires`` against ``available`` — the user's
    shadow-resolved list (:func:`get_available_skills`) or a ``{slug: skill}``
    map of it.

    Returns ``(closed, added, missing)``:

    - ``closed``: every input skill plus the skills they (transitively)
      require, de-duplicated, each requirement placed BEFORE the skills that
      need it and the caller's order otherwise kept.
    - ``added``: dependent slug -> required slugs that were not in the input
      (what the caller attached on the dependent's behalf).
    - ``missing``: slug -> required slugs that can't be satisfied — absent from
      ``available``, or themselves unsatisfiable. A skill listed here still
      appears in ``closed`` (so its name is resolvable); the caller refuses or
      drops it. A cycle counts as satisfied.
    """
    pool = _requires_pool(available)
    input_slugs = {s.slug for s in skills}
    closed: list = []
    status: dict[str, bool] = {}
    added: dict[str, list[str]] = {}
    missing: dict[str, list[str]] = {}

    def visit(skill, path: frozenset) -> bool:
        if skill.slug in status:
            return status[skill.slug]
        path = path | {skill.slug}
        ok = True
        for req in skill_requires(skill):
            if req in path:
                continue  # cycle: counts as satisfied
            target = pool.get(req)
            if target is None:
                missing.setdefault(skill.slug, []).append(req)
                ok = False
                continue
            if req not in input_slugs and req not in added.get(skill.slug, []):
                added.setdefault(skill.slug, []).append(req)
            if not visit(target, path):
                missing.setdefault(skill.slug, []).append(req)
                ok = False
        status[skill.slug] = ok
        closed.append(skill)
        return ok

    for s in skills:
        visit(s, frozenset())
    return closed, added, missing


def unmet_requirements(skills, available, *, approved=None) -> dict[str, list[dict]]:
    """Why each of ``skills`` can't be attached because of what it requires.

    Returns ``{str(skill.id): [{"slug", "name", "reason"}, ...]}`` — empty when
    every requirement is satisfiable. ``reason`` is ``"unavailable"`` (no
    match in ``available``) or ``"unapproved"`` (``approved[str(id)] is
    False``: the requirement hasn't passed the safety scan); a requirement
    that is itself unmet propagates its first reason. A cycle counts as
    satisfied. ``name`` falls back to the slug when no skill is visible.
    """
    pool = _requires_pool(available)
    approved = approved or {}
    memo: dict[str, list[dict]] = {}

    def visit(skill, path: frozenset) -> list[dict]:
        if skill.slug in memo:
            return memo[skill.slug]
        path = path | {skill.slug}
        out: list[dict] = []
        for req in skill_requires(skill):
            if req in path:
                continue
            target = pool.get(req)
            if target is None:
                out.append({"slug": req, "name": req, "reason": "unavailable"})
                continue
            if approved.get(str(target.id), True) is False:
                out.append({"slug": req, "name": target.name, "reason": "unapproved"})
                continue
            inner = visit(target, path)
            if inner:
                out.append({"slug": req, "name": target.name, "reason": inner[0]["reason"]})
        memo[skill.slug] = out
        return out

    result = {str(s.id): visit(s, frozenset()) for s in skills}

    # A requirement nobody can see still deserves its real name when a row
    # exists under that slug (e.g. a toolkit the org disabled): one lookup.
    nameless = {
        u["slug"] for lst in result.values() for u in lst if u["reason"] == "unavailable"
    }
    if nameless:
        names = dict(
            AgentSkill.objects.filter(slug__in=nameless, deleted_at__isnull=True)
            .order_by("-level").values_list("slug", "name")
        )
        for lst in result.values():
            for u in lst:
                if u["reason"] == "unavailable" and u["slug"] in names:
                    u["name"] = names[u["slug"]]
    return result


def enforce_requires_closure(skills):
    """Post-trim pass: keep only skills whose requirements are all present in
    the kept list (to a fixpoint, so a chain collapses). Returns ``(kept,
    pruned)``; order is preserved."""
    kept = list(skills)
    while True:
        present = {s.slug for s in kept}
        still = [s for s in kept if all(r in present for r in skill_requires(s))]
        if len(still) == len(kept):
            break
        kept = still
    kept_ids = {str(s.id) for s in kept}
    pruned = [s for s in skills if str(s.id) not in kept_ids]
    return kept, pruned


def required_by(target_slugs, attached) -> dict[str, list[str]]:
    """``{target slug: [slugs of attached skills that require it]}`` — which of
    ``target_slugs`` can't be detached while ``attached`` stay."""
    targets = set(target_slugs)
    out: dict[str, list[str]] = {}
    for s in attached:
        for req in skill_requires(s):
            if req in targets:
                out.setdefault(req, []).append(s.slug)
    return out


def attach_skills_closed(thread, skills, user, *, attached_by: str = "user") -> list[str]:
    """Attach ``skills`` to ``thread`` together with the skills they require
    (resolved through the user's available set), requirements first.

    For code that attaches a known skill directly (edit-in-chat, meeting
    minutes) rather than through the agent tool or the picker. A requirement
    that isn't available is simply left out — the listed skills themselves are
    always attached. Returns the ids actually added.
    """
    from chat.thread_skills import add_thread_skills

    skills = list(skills)
    wanted = {s.slug for s in skills}
    closed, _added, missing = expand_required_skills(skills, get_available_skills(user))
    ids = [s.id for s in closed if s.slug in wanted or s.slug not in missing]
    return add_thread_skills(thread, ids, attached_by=attached_by)


def skill_enabled_by_default(skill) -> bool:
    """Whether an org that has no explicit ``enabled`` entry for this skill's
    slug sees it as enabled.

    System *playbooks* (and specializations) are opt-in per org (an admin
    enables them on the org settings page) unless their seed sets
    ``enabled_by_default``; system *toolkits* and every org/user skill are on
    unless an admin explicitly disabled them. The three places that read the
    org ``skills`` prefs (``_org_disabled_info``, ``core.preferences``, the org
    settings page) all defer to this one rule.
    """
    return (
        getattr(skill, "level", None) != "system"
        or getattr(skill, "kind", None) == AgentSkill.Kind.TOOLKIT
        or bool(getattr(skill, "enabled_by_default", False))
    )


_SYSTEM_SLUGS_CACHE_ATTR = "_cached_active_system_skill_slugs"


def _active_system_skill_index(user) -> dict[str, bool]:
    """Return ``{slug: on_by_default}`` for every active system-level skill
    (:func:`skill_enabled_by_default`), memoized on ``user``.

    This index is *global* — it depends only on the ``AgentSkill`` table, never
    on the user or their org — but system skills are seed-only (there is no
    runtime UI to create or edit them), so it is invariant for the life of any
    request or conversation. Memoizing it on the user instance collapses the
    repeated lookup a sub-agent run makes — ``get_preferences`` resolves both
    the main and sub-agent skill lists, then ``get_run_specialization_skill``
    resolves the sub-agent list again — from three identical queries into one.
    That repetition is the N+1 Sentry flagged as WILFRED-8M in
    ``run_subagent_task``.

    ``request.user`` is a fresh instance per request, so the cache is naturally
    request-scoped; a long-lived holder (a WebSocket consumer) would only see a
    stale index after a mid-connection reseed of system skills, which self-heals
    on reconnect or via :func:`invalidate_system_skill_slugs_cache`.
    """
    cached = getattr(user, _SYSTEM_SLUGS_CACHE_ATTR, None)
    if cached is not None:
        return cached
    index = {
        skill.slug: skill_enabled_by_default(skill)
        for skill in AgentSkill.objects.filter(
            level="system", is_active=True, deleted_at__isnull=True
        ).only("slug", "level", "kind", "enabled_by_default")
    }
    try:
        setattr(user, _SYSTEM_SLUGS_CACHE_ATTR, index)
    except (AttributeError, TypeError):
        # A user object that refuses attributes (not a real Django User) — just
        # degrade to the uncached result rather than blow up skill resolution.
        pass
    return index


def _active_system_skill_slugs(user) -> set[str]:
    """The slugs of every active system-level skill (see the index above)."""
    return set(_active_system_skill_index(user))


def invalidate_system_skill_slugs_cache(user) -> None:
    """Drop the memoized system-skill-slug set so the next read re-queries.

    Only needed by code that changes the set of active system skills on a
    long-lived user instance (seed/admin operations, tests).
    """
    if hasattr(user, _SYSTEM_SLUGS_CACHE_ATTR):
        delattr(user, _SYSTEM_SLUGS_CACHE_ATTR)


def _next_free_slug(base_slug: str, taken: Callable[[str], bool]) -> str:
    """Return ``base_slug`` or the first ``base-N`` variant not ``taken``.

    Suffixes eat into the 64-char SlugField limit so the result always fits.
    """
    slug = base_slug
    counter = 1
    while taken(slug):
        suffix = f"-{counter}"
        slug = base_slug[: 64 - len(suffix)] + suffix
        counter += 1
    return slug


def _save_with_free_slug(base_slug: str, taken: Callable[[str], bool], persist, *, attempts: int = 3):
    """Run ``persist(slug)`` with a free slug, retrying on IntegrityError.

    The check-then-write slug dedup is racy: a concurrent request can claim
    the slug between the existence check and the INSERT/UPDATE, tripping the
    partial unique constraints. Each attempt recomputes the next free slug
    and runs inside ``transaction.atomic()`` so a failed write is rolled back
    before the retry. The last attempt re-raises.
    """
    for attempt in range(attempts):
        slug = _next_free_slug(base_slug, taken)
        try:
            with transaction.atomic():
                return persist(slug)
        except IntegrityError:
            if attempt == attempts - 1:
                raise


def skill_tool_audience_ok(tool_audience: str, skill_audience: str) -> bool:
    """Whether a tool of ``tool_audience`` may be listed by a skill of ``skill_audience``.

    ``shared`` tools work in any context. Otherwise a tool may only be carried
    by a skill of the same audience — a ``main`` skill can't grant a
    sub-agent-only tool and vice versa. A ``shared`` skill (seed-only) must run
    in both contexts, so it may only carry ``shared`` tools.
    """
    if tool_audience == "shared":
        return True
    if skill_audience == "shared":
        return False
    return tool_audience == skill_audience


def filter_to_skill_tools(tool_names, skill_audience: str | None = None) -> list[str]:
    """Allow-list: keep only registered ``section == "skills"`` tools, in order.

    Drops names unknown to the registry and tools from any other section
    (always-available chat tools, data-room doc tools). This is the single
    chokepoint enforced at save, import, edit, and runtime resolution so a
    hand-crafted import or a stale stored row can't smuggle a non-skill tool
    into the LLM's tool list.

    When ``skill_audience`` is given, also drop tools whose audience is
    incompatible with the carrying skill (see :func:`skill_tool_audience_ok`),
    so a sub-agent specialization can never grant a main-only tool and a main
    skill can never grant a sub-agent-only tool.
    """
    from llm.tools.registry import get_tool_registry

    registry = get_tool_registry()
    out: list[str] = []
    for name in tool_names or []:
        name = name if isinstance(name, str) else str(name)
        tool = registry.get_tool(name)
        if tool is None or getattr(tool, "section", "chat") != "skills":
            continue
        if skill_audience is not None and not skill_tool_audience_ok(
            getattr(tool, "audience", "shared"), skill_audience
        ):
            continue
        out.append(name)
    return out


def _org_disabled_info(user) -> tuple[set[str], set[str]]:
    """Return ``(all_tier_disabled, system_tier_disabled)`` slug sets.

    *all_tier_disabled*: slugs an admin explicitly set ``enabled: False`` —
    hides every tier (system, org, user) of that slug.

    *system_tier_disabled*: system *playbook* slugs not explicitly enabled —
    hides only the system tier (org / user skills sharing the slug stay
    visible). System toolkits and seeds with ``enabled_by_default`` are on
    unless explicitly disabled, so they only ever land in the first set (see
    :func:`skill_enabled_by_default`).

    The org settings page queries ``AgentSkill`` directly and intentionally
    bypasses this so admins can still toggle disabled skills back on.
    """
    from accounts.models import get_membership

    membership = get_membership(user)
    if not membership or not membership.org:
        return set(), set()
    org_skills = (membership.org.preferences or {}).get("skills") or {}

    all_tier_disabled = {
        slug for slug, pref in org_skills.items()
        if isinstance(pref, dict) and pref.get("enabled") is False
    }

    system_tier_disabled = set()
    for slug, on_by_default in _active_system_skill_index(user).items():
        if on_by_default:
            continue  # an explicit False is in all_tier_disabled
        pref = org_skills.get(slug)
        if not isinstance(pref, dict) or pref.get("enabled") is not True:
            system_tier_disabled.add(slug)

    return all_tier_disabled, system_tier_disabled


def _is_org_hidden(skill, all_disabled: set[str], system_disabled: set[str]) -> bool:
    if skill.slug in all_disabled:
        return True
    if skill.level == "system" and skill.slug in system_disabled:
        return True
    return False


def get_accessible_skills(user) -> list[AgentSkill]:
    """Return every active skill the user has access to (no shadowing)."""
    from django.db.models import Q

    from accounts.models import get_membership

    membership = get_membership(user)

    q = Q(level="system")
    if membership:
        q |= Q(level="org", organization=membership.org)
    q |= Q(level="user", created_by=user)

    all_disabled, system_disabled = _org_disabled_info(user)
    return [
        s for s in AgentSkill.objects.filter(
            q, is_active=True, deleted_at__isnull=True
        ).select_related("maintainer")
        if not _is_org_hidden(s, all_disabled, system_disabled)
    ]


def shadowing_default(candidates: list[AgentSkill]) -> AgentSkill:
    """Return the highest-priority candidate (system < org < user)."""
    return max(candidates, key=lambda s: _LEVEL_ORDER.get(s.level, 0))


def get_user_skill_prefs(user) -> dict:
    """Return the per-user skill preferences sub-dict from UserSettings.

    Memoized on the user instance — see accounts.models.get_user_preferences_dict.
    """
    from accounts.models import get_user_preferences_dict

    prefs = get_user_preferences_dict(user)
    skills_prefs = prefs.get("skills", {})
    return skills_prefs if isinstance(skills_prefs, dict) else {}


# Audience groupings for resolving the effective skill list per surface.
_MAIN_AUDIENCES = frozenset({"main", "shared"})
_SUBAGENT_AUDIENCES = frozenset({"subagent", "shared"})


def _resolve_available_skills(user, audiences: frozenset[str]) -> list[AgentSkill]:
    """Shadow-resolve the accessible skills, scoped to an audience group.

    Filters by audience *before* grouping by slug so a main skill and a
    sub-agent skill that happen to share a slug across tiers never shadow each
    other — each surface resolves only within its own audience group.
    """
    accessible = [
        s for s in get_accessible_skills(user)
        if getattr(s, "audience", "main") in audiences
    ]
    by_slug: dict[str, list[AgentSkill]] = {}
    for skill in accessible:
        by_slug.setdefault(skill.slug, []).append(skill)

    user_skill_prefs = get_user_skill_prefs(user)

    result: list[AgentSkill] = []
    for slug, candidates in by_slug.items():
        pref = user_skill_prefs.get(slug)
        if pref is not None:
            sel_id = pref.get("selected_skill_id") if isinstance(pref, dict) else None
            if sel_id is None:
                continue  # explicitly disabled
            chosen = next((c for c in candidates if str(c.id) == str(sel_id)), None)
            if chosen is None:
                # Stale selection (skill was deleted or access was revoked).
                chosen = shadowing_default(candidates)
            result.append(chosen)
        else:
            result.append(shadowing_default(candidates))

    return sorted(result, key=lambda s: s.name)


def get_available_skills(user) -> list[AgentSkill]:
    """Return the effective *main-agent* skill list for a user.

    For each slug, the user's explicit selection in
    ``UserSettings.preferences["skills"][slug]`` wins. Absent rows fall back
    to shadowing defaults (system < org < user). A row whose
    ``selected_skill_id`` is ``None`` means the user has explicitly disabled
    that slug. Only ``main``/``shared`` audience skills are surfaced — sub-agent
    specializations never attach to a main thread.
    """
    return _resolve_available_skills(user, _MAIN_AUDIENCES)


def get_subagent_skills(user) -> list[AgentSkill]:
    """Return the effective *sub-agent specialization* list for a user.

    The sub-agent-audience analogue of :func:`get_available_skills`: same
    access gate, org-disable, and per-user shadowing, scoped to
    ``subagent``/``shared`` audience skills.
    """
    return _resolve_available_skills(user, _SUBAGENT_AUDIENCES)


def get_skill_for_user(user, skill_id: str) -> AgentSkill | None:
    """Return the skill if the user has access, else None.

    Access rules:
    - system: always accessible
    - org: user must be a member of that org
    - user: must be the creator
    """
    from django.core.exceptions import ValidationError

    from accounts.models import Membership

    try:
        skill = AgentSkill.objects.get(
            pk=skill_id, is_active=True, deleted_at__isnull=True
        )
    except (AgentSkill.DoesNotExist, ValidationError, ValueError):
        # pk is a UUIDField: a non-UUID skill_id (e.g. a tampered POST value)
        # raises ValidationError, not DoesNotExist — treat it as "no such skill".
        return None

    all_disabled, system_disabled = _org_disabled_info(user)
    if _is_org_hidden(skill, all_disabled, system_disabled):
        return None

    if skill.level == "system":
        return skill

    if skill.level == "org":
        if skill.organization_id and Membership.objects.filter(
            user=user, org_id=skill.organization_id
        ).exists():
            return skill
        return None

    if skill.level == "user":
        if skill.created_by_id == user.pk:
            return skill
        return None

    return None


def can_edit_skill(user, skill: AgentSkill) -> bool:
    """Check if a user can edit a skill.

    - System skills: never editable
    - Org skills: editable by org admins and by the skill's maintainer (the
      member who shared it) while they remain a member
    - User skills: editable by the creator
    """
    if skill.level == "system":
        return False

    if skill.level == "org":
        return _is_org_admin_of(user, skill.organization_id) or is_skill_maintainer(
            user, skill
        )

    if skill.level == "user":
        return skill.created_by_id == user.pk

    return False


def can_delete_skill(user, skill: AgentSkill) -> bool:
    """Like :func:`can_edit_skill`, but org skills are admin-only.

    A maintainer may edit a shared skill, but removing it affects the whole
    organization, so deleting (and demoting) stays an admin decision.
    """
    if skill.level == "org":
        return _is_org_admin_of(user, skill.organization_id)
    return can_edit_skill(user, skill)


def _is_org_admin_of(user, org_id) -> bool:
    from accounts.models import Membership

    if not org_id or not getattr(user, "pk", None):
        return False
    return Membership.objects.filter(
        user=user, org_id=org_id, role=Membership.Role.ADMIN
    ).exists()


def is_skill_maintainer(user, skill: AgentSkill) -> bool:
    """Whether ``user`` maintains org skill ``skill`` and is still a member."""
    from accounts.models import Membership

    if skill.level != "org" or not skill.maintainer_id:
        return False
    if skill.maintainer_id != getattr(user, "pk", None):
        return False
    return Membership.objects.filter(user=user, org_id=skill.organization_id).exists()


def get_editable_skill_for_user(user, slug: str) -> AgentSkill | None:
    """Look up a skill by slug (with shadowing) and return it only if editable.

    When the visible tier isn't editable (e.g. the user selected the org or
    system version) — or the slug is hidden entirely (explicitly disabled, or
    org-disabled) — fall back to the user's own skill with that slug: the
    owner can always edit their own skill, and "edit/delete my skill X" should
    not fail just because X is currently shadowed or toggled off.
    """
    skills = get_available_skills(user)
    for skill in skills:
        if skill.slug == slug:
            if can_edit_skill(user, skill):
                return skill
            break  # visible tier not editable -> fall back to owned
    owned = AgentSkill.objects.filter(
        slug=slug, level="user", created_by=user, is_active=True,
        deleted_at__isnull=True,
    ).first()
    if owned is not None:
        return owned
    # A shared skill the user maintains is theirs to edit too.
    maintained = AgentSkill.objects.filter(
        slug=slug, level="org", maintainer=user, is_active=True,
        deleted_at__isnull=True,
    ).first()
    if maintained is not None and is_skill_maintainer(user, maintained):
        return maintained
    return None


def soft_delete_skill(skill: AgentSkill) -> AgentSkill:
    """Soft-delete a skill: hide it everywhere but keep the row for restore.

    Sets ``deleted_at`` (the source of truth, filtered at every read gate) and
    ``is_active = False`` so the pre-existing ``is_active=True`` filters exclude
    it too. The row — and its resources and thread attachments — survive, so an
    admin can restore it (see :func:`restore_skill`). Mirrors
    ``chat.services.soft_delete_canvas``.
    """
    from django.utils import timezone

    skill.deleted_at = timezone.now()
    skill.is_active = False
    skill.save(update_fields=["deleted_at", "is_active", "updated_at"])
    return skill


# Placeholder slugs a user-tier skill gets when created but never renamed (see
# create_user_skill's fallback and the "New" button's default names). These must
# stay auto so they self-correct on the first real rename.
_PLACEHOLDER_SLUG_STEMS = {"untitled-skill", "untitled-sub-agent-skill", "skill"}


def slug_is_auto(name: str, slug: str) -> bool:
    """Whether ``slug`` looks auto-derived from ``name`` (vs. hand-picked).

    Used to decide ``AgentSkill.slug_customized``: an auto slug keeps following
    the name on rename, a custom one is frozen. Erring toward "auto" only means
    the slug re-syncs on the next rename — the safe direction — so this is a
    heuristic, not a proof.
    """
    base = slugify(name)[:64] or "skill"
    if slug == base:
        # Exact match — also covers names that slugify to a "-<digits>" tail
        # (e.g. "Report 2" -> "report-2").
        return True
    stem = re.sub(r"-\d+$", "", slug)
    if stem == base:
        # Deduped auto slug: "foo" -> "foo-1".
        return True
    if slug != stem and base.startswith(stem):
        # Long-name deduped slug: _next_free_slug truncates the base before
        # appending "-N", so the stem is a prefix of base, not base itself.
        return True
    return stem in _PLACEHOLDER_SLUG_STEMS


def _live_slug_taken(skill: AgentSkill) -> Callable[[str], bool]:
    """Predicate: is ``slug`` already used by another *live* skill of this tier?

    Scoped exactly like the create-time dedup checks (system → level; org →
    organization; user → creator), restricted to non-deleted rows and excluding
    the skill itself.
    """
    scope = AgentSkill.objects.filter(deleted_at__isnull=True).exclude(pk=skill.pk)
    if skill.level == "system":
        scope = scope.filter(level="system")
    elif skill.level == "org":
        scope = scope.filter(level="org", organization_id=skill.organization_id)
    else:
        scope = scope.filter(level="user", created_by_id=skill.created_by_id)
    return lambda s: scope.filter(slug=s).exists()


def restore_skill(skill: AgentSkill) -> AgentSkill:
    """Restore a soft-deleted skill, re-deduping its slug against live skills.

    A live skill may have taken the slug while this one was deleted, so the slug
    is de-duplicated *before* clearing ``deleted_at`` to satisfy the partial
    unique constraint. Also re-activates the skill. Mirrors
    ``chat.services.restore_canvas``.
    """
    skill.slug = _next_free_slug(skill.slug, _live_slug_taken(skill))
    skill.deleted_at = None
    skill.is_active = True
    skill.save(update_fields=["slug", "deleted_at", "is_active", "updated_at"])
    return skill


def create_user_skill(
    user, name: str, slug: str | None = None, *, audience: str = AgentSkill.Audience.MAIN
) -> AgentSkill:
    """Create a user-level skill with auto-generated slug."""
    if audience not in AgentSkill.Audience.values or audience == AgentSkill.Audience.SHARED:
        audience = AgentSkill.Audience.MAIN
    if not slug:
        slug = slugify(name)[:64]
    if not slug:
        slug = "skill"

    skill = _save_with_free_slug(
        slug,
        lambda s: AgentSkill.objects.filter(
            slug=s, level="user", created_by=user
        ).exists(),
        lambda s: AgentSkill.objects.create(
            slug=s,
            name=name,
            instructions="",
            description="",
            audience=audience,
            level="user",
            created_by=user,
        ),
    )
    # An empty skill has nothing to scan: approved at birth, no LLM calls.
    from agent_skills.resources import request_skill_rescan

    request_skill_rescan(skill, user)
    return skill


# Matches "Base name" or "Base name (3)"
_NAME_SUFFIX_RE = re.compile(r"^(?P<base>.*?)(?: \((?P<num>\d+)\))?$")


def _next_user_skill_name(user, source_name: str) -> str:
    """Find the next free copy name like 'Foo (1)', 'Foo (2)' for this user.

    Strips an existing trailing ``(N)`` from ``source_name`` so that copying
    "Foo (2)" produces "Foo (3)" rather than "Foo (2) (1)".
    """
    match = _NAME_SUFFIX_RE.match(source_name.strip())
    base = match.group("base") if match else source_name.strip()
    base = base.strip() or source_name.strip() or "Skill"

    pattern = re.compile(rf"^{re.escape(base)}(?: \((\d+)\))?$")
    used: set[int] = set()
    base_taken = False
    existing_names = AgentSkill.objects.filter(
        level="user", created_by=user
    ).values_list("name", flat=True)
    for existing in existing_names:
        m = pattern.match(existing)
        if not m:
            continue
        num = m.group(1)
        if num is None:
            base_taken = True
        else:
            used.add(int(num))

    if not base_taken:
        return base
    n = 1
    while n in used:
        n += 1
    return f"{base} ({n})"


def fork_skill(
    user, source_skill: AgentSkill, *, copy_templates: bool = True,
    audience: str | None = None, rescan: bool = True,
) -> AgentSkill:
    """Fork a skill to a user-level copy, including templates.

    The copy is a new, unscanned row, so its approval scan is queued here
    (``rescan``). A caller that writes to the copy right away (the detail-page
    "save as copy" action, the edit-in-chat tools) passes ``rescan=False`` and
    queues one scan after its own write instead of two.

    Parent semantics:
    - Copying a system or org skill: ``parent = source_skill``.
    - Copying a user skill: ``parent = source_skill.parent`` so iterate-and-
      delete chains stay flat (the user can throw away the intermediate
      version without losing the link to the original system/org source).

    The new skill's name receives a ``(1)``/``(2)`` suffix so the user can
    distinguish many copies. The slug uses the existing ``-1``/``-2``
    deduplication.

    ``copy_templates`` defaults to True for callers that want a complete
    standalone copy. The detail-page form action passes ``False`` because
    it then re-creates the templates from the submitted form data; copying
    them here would clash with the ``unique_template_per_skill`` constraint.

    Toolkits are built in and never copied (``ValueError``): a copy would be an
    ordinary playbook that shadows the real toolkit under the same slug.
    """
    if source_skill.kind == AgentSkill.Kind.TOOLKIT:
        raise ValueError("Toolkits are built in and can't be copied.")

    new_name = _next_user_skill_name(user, source_skill.name)

    parent = source_skill.parent if source_skill.level == "user" else source_skill

    # A personal copy is never "shared" (shared is seed-only). When the caller
    # forces an audience (the Skills page tab the copy was made from), drop a
    # shared source down to that audience; otherwise inherit the source's.
    # tool_names are copied verbatim — runtime resolution re-filters them by
    # audience, so a faithful copy stays a faithful copy.
    new_audience = audience or source_skill.audience
    if new_audience == AgentSkill.Audience.SHARED:
        new_audience = AgentSkill.Audience.MAIN

    new_skill = _save_with_free_slug(
        source_skill.slug,
        lambda s: AgentSkill.objects.filter(
            slug=s, level="user", created_by=user
        ).exists(),
        lambda s: AgentSkill.objects.create(
            slug=s,
            name=new_name,
            emoji=source_skill.emoji,
            description=source_skill.description,
            instructions=source_skill.instructions,
            tool_names=list(source_skill.tool_names or []),
            requires=skill_requires(source_skill),
            subagents=(
                skill_subagents(source_skill)
                if new_audience != AgentSkill.Audience.SUBAGENT else []
            ),
            always_available=specialization_always_available(source_skill),
            **skill_model_prefs(source_skill),
            audience=new_audience,
            level="user",
            created_by=user,
            parent=parent,
        ),
    )

    if copy_templates:
        from agent_skills.resources import copy_resource, recompute_standing_tokens

        for res in source_skill.templates.all():
            copy_resource(res, new_skill)
        recompute_standing_tokens(new_skill)

    if rescan:
        from agent_skills.resources import request_skill_rescan

        request_skill_rescan(new_skill, user)

    return new_skill


def set_user_skill_selection(user, skill: AgentSkill, enabled: bool) -> dict:
    """Toggle the user's enablement for the slug owned by ``skill``.

    Writes ``UserSettings.preferences["skills"][skill.slug]`` to either
    ``{"selected_skill_id": <skill.id>}`` (enabled) or
    ``{"selected_skill_id": None}`` (disabled). The mutual-exclusivity
    invariant is enforced naturally: only one ``selected_skill_id`` exists
    per slug.

    Returns a dict describing what was replaced (if anything), so the caller
    can craft a "Disabled the org version" toast.
    """
    from accounts.models import UserSettings
    from accounts.services import update_user_preferences

    us = UserSettings.objects.filter(user=user).first()
    skills_prefs = dict(((us.preferences if us else None) or {}).get("skills") or {})

    # Detect what was previously active for this slug — either an explicit
    # selection or, if none, the shadowing default among accessible skills.
    accessible = get_accessible_skills(user)
    candidates = [s for s in accessible if s.slug == skill.slug]
    previous: AgentSkill | None = None
    existing_pref = skills_prefs.get(skill.slug)
    if isinstance(existing_pref, dict):
        prev_id = existing_pref.get("selected_skill_id")
        if prev_id is not None:
            previous = next((c for c in candidates if str(c.id) == str(prev_id)), None)
    elif candidates:
        previous = shadowing_default(candidates)

    def mutate(prefs):
        sp = prefs.get("skills") or {}
        sp[skill.slug] = {"selected_skill_id": str(skill.id) if enabled else None}
        prefs["skills"] = sp

    update_user_preferences(user, mutate)

    replaced = None
    if enabled and previous and previous.pk != skill.pk:
        replaced = {
            "id": str(previous.id),
            "name": previous.name,
            "level": previous.level,
        }

    return {
        "now_active": bool(enabled),
        "replaced": replaced,
    }


def migrate_skill_slug_prefs(skill, old_slug: str, new_slug: str) -> None:
    """Re-key user skill prefs after ``skill``'s slug changed.

    ``UserSettings.preferences["skills"]`` is keyed by slug, so a rename would
    silently orphan any explicit enable selection pointing at this skill (the
    old key no longer matches a skill; the new slug has no entry, so it falls
    back to shadowing defaults).

    Moves only entries whose ``selected_skill_id`` is this skill's id. Slug-wide
    disables (``selected_skill_id: None``) and entries selecting a *different*
    skill that shares the old slug are left alone, and an existing entry under
    ``new_slug`` is never clobbered (the user's explicit choice there wins).
    """
    from accounts.models import UserSettings

    if old_slug == new_slug:
        return

    skill_id = str(skill.id)
    settings_qs = UserSettings.objects.filter(
        preferences__skills__has_key=old_slug
    )
    for us in settings_qs:
        prefs = dict(us.preferences or {})
        skills_prefs = dict(prefs.get("skills") or {})
        entry = skills_prefs.get(old_slug)
        if not isinstance(entry, dict):
            continue
        if str(entry.get("selected_skill_id")) != skill_id:
            continue
        del skills_prefs[old_slug]
        if new_slug not in skills_prefs:
            skills_prefs[new_slug] = entry
        prefs["skills"] = skills_prefs
        us.preferences = prefs
        us.save(update_fields=["preferences"])


def create_org_skill(
    user, name: str, organization, slug: str | None = None,
    *, audience: str = AgentSkill.Audience.MAIN,
) -> AgentSkill:
    """Create an org-level skill. Caller must be an admin of ``organization``.

    Raises ``PermissionError`` if the user is not an admin of the org.
    """
    from accounts.models import Membership

    is_admin = Membership.objects.filter(
        user=user, org=organization, role=Membership.Role.ADMIN
    ).exists()
    if not is_admin:
        raise PermissionError("Only org admins can create org skills.")

    if audience not in AgentSkill.Audience.values or audience == AgentSkill.Audience.SHARED:
        audience = AgentSkill.Audience.MAIN
    if not slug:
        slug = slugify(name)[:64]
    if not slug:
        slug = "skill"

    skill = _save_with_free_slug(
        slug,
        lambda s: AgentSkill.objects.filter(
            slug=s, level="org", organization=organization
        ).exists(),
        lambda s: AgentSkill.objects.create(
            slug=s,
            name=name,
            instructions="",
            description="",
            audience=audience,
            level="org",
            organization=organization,
        ),
    )
    # An empty skill has nothing to scan: approved at birth, no LLM calls.
    from agent_skills.resources import request_skill_rescan

    request_skill_rescan(skill, user)
    return skill


def promote_skill_to_org(
    user, source_skill: AgentSkill, organization, *, copy_templates: bool = True,
    audience: str | None = None, rescan: bool = True,
) -> AgentSkill:
    """Create an org-level copy of ``source_skill`` (or a no-op if already org).

    The caller must be an admin of ``organization``. Templates are copied
    by default. The new skill's ``parent`` points back to the source so the
    link is preserved. The copy's approval scan is queued here unless the
    caller writes to it right away and passes ``rescan=False`` (see
    :func:`fork_skill`).

    ``copy_templates`` defaults to True for callers that want a complete
    standalone copy. The detail-page form action passes ``False`` because
    it then re-creates the templates from the submitted form data; copying
    them here would clash with the ``unique_template_per_skill`` constraint.
    """
    from accounts.models import Membership

    is_admin = Membership.objects.filter(
        user=user, org=organization, role=Membership.Role.ADMIN
    ).exists()
    if not is_admin:
        raise PermissionError("Only org admins can promote skills.")

    if source_skill.kind == AgentSkill.Kind.TOOLKIT:
        raise ValueError("Toolkits are built in and can't be copied.")

    if source_skill.level == "org" and source_skill.organization_id == organization.id:
        return source_skill

    # Org skills aren't authored as "shared" (seed-only); inherit the source's
    # audience, dropping shared to the tab's audience or main. tool_names are
    # copied verbatim (runtime resolution re-filters them by audience).
    new_audience = audience or source_skill.audience
    if new_audience == AgentSkill.Audience.SHARED:
        new_audience = AgentSkill.Audience.MAIN

    new_skill = _save_with_free_slug(
        source_skill.slug,
        lambda s: AgentSkill.objects.filter(
            slug=s, level="org", organization=organization
        ).exists(),
        lambda s: AgentSkill.objects.create(
            slug=s,
            name=source_skill.name,
            emoji=source_skill.emoji,
            description=source_skill.description,
            instructions=source_skill.instructions,
            tool_names=list(source_skill.tool_names or []),
            requires=skill_requires(source_skill),
            subagents=(
                skill_subagents(source_skill)
                if new_audience != AgentSkill.Audience.SUBAGENT else []
            ),
            always_available=specialization_always_available(source_skill),
            **skill_model_prefs(source_skill),
            audience=new_audience,
            level="org",
            organization=organization,
            parent=source_skill,
        ),
    )

    if copy_templates:
        from agent_skills.resources import copy_resource, recompute_standing_tokens

        for res in source_skill.templates.all():
            copy_resource(res, new_skill)
        recompute_standing_tokens(new_skill)

    if rescan:
        from agent_skills.resources import request_skill_rescan

        request_skill_rescan(new_skill, user)

    return new_skill


def move_skill_to_org(
    user, skill: AgentSkill, organization, *, rescan: bool = True,
    maintainer=None, avoid_org_disabled_slugs: bool = False,
) -> AgentSkill:
    """Promote a personal skill to org level **in place** (no copy).

    Unlike :func:`promote_skill_to_org` (which duplicates), this changes the
    level of the same row: the personal skill *becomes* the org skill, so
    templates, ``parent``, and the id are all preserved and nothing is left
    behind at the user tier. Caller must be an admin of ``organization``.

    ``maintainer`` (the sharing member) keeps editing rights on the org skill.
    ``avoid_org_disabled_slugs`` treats slugs the org has switched off as
    taken, so the moved skill can't land hidden under an old disable.

    Raises ``PermissionError`` if the user is not an admin, or ``ValueError``
    if the skill is not a personal (user-level) skill.
    """
    from accounts.models import Membership

    is_admin = Membership.objects.filter(
        user=user, org=organization, role=Membership.Role.ADMIN
    ).exists()
    if not is_admin:
        raise PermissionError("Only org admins can promote skills.")
    if skill.level != "user":
        raise ValueError("Only personal skills can be promoted to the organization.")

    old_slug = skill.slug
    disabled_slugs: set[str] = set()
    if avoid_org_disabled_slugs:
        org_skill_prefs = (organization.preferences or {}).get("skills") or {}
        disabled_slugs = {
            s for s, pref in org_skill_prefs.items()
            if isinstance(pref, dict) and pref.get("enabled") is False
        }

    def persist(slug: str) -> AgentSkill:
        skill.slug = slug
        skill.level = "org"
        skill.organization = organization
        skill.created_by = None
        skill.maintainer = maintainer
        skill.share_requested_org = None
        skill.share_requested_at = None
        skill.save(
            update_fields=[
                "slug", "level", "organization", "created_by", "maintainer",
                "share_requested_org", "share_requested_at", "updated_at",
            ]
        )
        return skill

    _save_with_free_slug(
        old_slug,
        lambda s: s in disabled_slugs or AgentSkill.objects.filter(
            slug=s, level="org", organization=organization
        ).exclude(pk=skill.pk).exists(),
        persist,
    )
    if skill.slug != old_slug:
        migrate_skill_slug_prefs(skill, old_slug, skill.slug)
    if rescan:
        # The content is unchanged, but the governing org (and so its scan
        # configuration) is not — a no-op while the approval still holds.
        from agent_skills.resources import request_skill_rescan

        request_skill_rescan(skill, user)
    return skill


def move_skill_to_personal(
    user, skill: AgentSkill, *, rescan: bool = True
) -> AgentSkill:
    """Demote an org skill to the acting admin's personal skills **in place**.

    Changes the level of the same row from org to user, assigning ownership to
    ``user``. This **removes the skill from the organization** — other members
    lose access. Caller must be an admin of the skill's organization.

    Raises ``PermissionError`` if the user is not an admin, or ``ValueError``
    if the skill is not an org-level skill.
    """
    from accounts.models import Membership

    if skill.level != "org":
        raise ValueError("Only organization skills can be demoted.")
    is_admin = Membership.objects.filter(
        user=user, org_id=skill.organization_id, role=Membership.Role.ADMIN
    ).exists()
    if not is_admin:
        raise PermissionError("Only org admins can demote skills.")

    old_slug = skill.slug

    def persist(slug: str) -> AgentSkill:
        skill.slug = slug
        skill.level = "user"
        skill.created_by = user
        skill.organization = None
        skill.maintainer = None
        skill.save(
            update_fields=[
                "slug", "level", "created_by", "organization", "maintainer",
                "updated_at",
            ]
        )
        return skill

    _save_with_free_slug(
        old_slug,
        lambda s: AgentSkill.objects.filter(
            slug=s, level="user", created_by=user
        ).exclude(pk=skill.pk).exists(),
        persist,
    )
    if skill.slug != old_slug:
        migrate_skill_slug_prefs(skill, old_slug, skill.slug)
    if rescan:
        from agent_skills.resources import request_skill_rescan

        request_skill_rescan(skill, user)
    return skill


# ----- Sharing a personal skill with the organization -------------------
#
# A member asks to share one of their own skills ("Share with organization");
# it stays a user-tier row with ``share_requested_org`` set, which admins of
# that org (and the submitter) see as "Needs approval". Approving moves the
# same row to the org tier in place and makes the submitter its maintainer:
# they keep editing rights, gated only by the scan, while they remain a member.


def request_skill_share(user, skill: AgentSkill) -> AgentSkill:
    """Ask the user's org admins to adopt ``skill`` as an org skill.

    Raises ``PermissionError`` unless ``skill`` is the user's own live personal
    skill and the user is a non-admin org member (admins promote directly).
    Idempotent: re-sharing a pending skill keeps the original request time.
    """
    from django.utils import timezone

    from accounts.models import Membership, get_membership

    if (
        skill.level != "user"
        or skill.created_by_id != user.pk
        or skill.deleted_at is not None
        or not skill.is_active
    ):
        raise PermissionError("You can only share your own personal skills.")
    membership = get_membership(user)
    if not membership or not membership.org_id:
        raise PermissionError("You are not a member of an organization.")
    if membership.role == Membership.Role.ADMIN:
        raise PermissionError("Admins can move the skill to the organization directly.")
    if skill.share_requested_org_id == membership.org_id:
        return skill
    skill.share_requested_org_id = membership.org_id
    skill.share_requested_at = timezone.now()
    skill.save(update_fields=["share_requested_org", "share_requested_at", "updated_at"])
    logger.info("Skill share requested: skill=%s org=%s", skill.pk, membership.org_id)
    return skill


def _clear_share_request(skill: AgentSkill) -> AgentSkill:
    skill.share_requested_org = None
    skill.share_requested_at = None
    skill.save(update_fields=["share_requested_org", "share_requested_at", "updated_at"])
    return skill


def withdraw_skill_share(user, skill: AgentSkill) -> AgentSkill:
    """The owner withdraws a pending share request."""
    if skill.level != "user" or skill.created_by_id != user.pk:
        raise PermissionError("You can only withdraw your own share requests.")
    if skill.share_requested_org_id:
        _clear_share_request(skill)
        logger.info("Skill share withdrawn: skill=%s", skill.pk)
    return skill


def pending_skill_shares(org):
    """Live share requests to ``org`` whose submitter is still a member."""
    return AgentSkill.objects.filter(
        level="user",
        share_requested_org=org,
        is_active=True,
        deleted_at__isnull=True,
        created_by__organization_memberships__org=org,
    ).select_related("created_by")


def get_pending_share_for_admin(user, skill_id) -> AgentSkill | None:
    """A pending share request ``user`` may review as an admin of its org.

    Read-only access for the approval decision — deliberately separate from
    :func:`get_skill_for_user`, so an admin can't attach someone else's
    pending skill to a chat.
    """
    from django.core.exceptions import ValidationError

    try:
        return pending_skill_shares_for_admin(user).get(pk=skill_id)
    except (AgentSkill.DoesNotExist, ValidationError, ValueError):
        return None


def pending_skill_shares_for_admin(user):
    """Pending share requests to the org ``user`` administers (else none)."""
    from accounts.models import Membership, get_membership

    membership = get_membership(user)
    if not membership or membership.role != Membership.Role.ADMIN:
        return AgentSkill.objects.none()
    return pending_skill_shares(membership.org)


def _pending_share_or_error(admin, skill: AgentSkill):
    from accounts.models import Membership

    org = skill.share_requested_org
    if skill.level != "user" or org is None:
        raise ValueError("This skill has no pending share request.")
    if not Membership.objects.filter(
        user=admin, org=org, role=Membership.Role.ADMIN
    ).exists():
        raise PermissionError("Only org admins can review share requests.")
    return org


def approve_skill_share(admin, skill: AgentSkill) -> AgentSkill:
    """Adopt a shared skill as an org skill; the submitter becomes maintainer.

    Raises ``PermissionError`` if ``admin`` isn't an admin of the requested
    org, and ``ValueError`` if there is no pending request, the submitter has
    left the org, or the skill hasn't passed its safety scan.
    """
    from accounts.models import Membership
    from agent_skills.resources import skill_is_approved

    org = _pending_share_or_error(admin, skill)
    submitter = skill.created_by
    if not Membership.objects.filter(user=submitter, org=org).exists():
        raise ValueError("The person who shared this skill is no longer a member.")
    if not skill_is_approved(skill):
        raise ValueError(
            "This skill hasn't passed the safety scan yet. Wait for the scan to "
            "finish before approving it."
        )
    move_skill_to_org(
        admin, skill, org, maintainer=submitter, avoid_org_disabled_slugs=True
    )
    logger.info(
        "Skill share approved: skill=%s org=%s maintainer=%s",
        skill.pk, org.pk, submitter.pk,
    )
    return skill


def decline_skill_share(admin, skill: AgentSkill) -> AgentSkill:
    """Decline a share request; the skill stays the submitter's personal skill."""
    _pending_share_or_error(admin, skill)
    _clear_share_request(skill)
    logger.info("Skill share declined: skill=%s", skill.pk)
    return skill


def revoke_skill_maintainer(admin, skill: AgentSkill) -> AgentSkill:
    """Remove the maintainer's editing rights; admins manage it from now on."""
    if skill.level != "org":
        raise ValueError("Only organization skills have a maintainer.")
    if not _is_org_admin_of(admin, skill.organization_id):
        raise PermissionError("Only org admins can revoke editing rights.")
    if skill.maintainer_id:
        skill.maintainer = None
        skill.save(update_fields=["maintainer", "updated_at"])
        logger.info("Skill maintainer revoked: skill=%s", skill.pk)
    return skill


# ----- Export / import --------------------------------------------------

# Bump when the export format changes incompatibly. Importers reject files
# carrying a higher version than they understand. v2 renamed ``templates`` ->
# ``resources`` (with a ``kind``); importers still accept a v1 ``templates`` key.
# v3 adds base64-embedded PDF/image resources (``file_b64``); v2 was text-only
# resources; v1 used a ``templates`` key. Import stays backward-compatible with
# all three, but the bump makes an older instance cleanly reject a v3 file
# (its "newer version" guard) rather than silently dropping the file resources.
EXPORT_VERSION = 3

# Upper bound on skills per import file. The per-user slug dedup does one
# EXISTS query per collision, so an unbounded list of same-slug entries would
# be quadratic in queries — a 2 MB file of tiny entries could hang a dyno.
MAX_SKILLS_PER_IMPORT = 50


class SkillImportError(Exception):
    """Raised when an uploaded skill export file is malformed or unsupported.

    The view catches this and surfaces ``args[0]`` to the user via the Django
    messages framework, so the message must be human-readable.
    """


def _lines(text: str) -> list[str]:
    """Split a text field into a list of lines for human-readable JSON.

    Multi-line fields (instructions, template content) would otherwise become
    one giant ``\\n``-escaped string under ``json.dumps``. Splitting puts each
    line on its own row when pretty-printed. Round-trips exactly via
    ``"\\n".join`` — ``""`` -> ``[""]`` -> ``""``.
    """
    return (text or "").split("\n")


def _join_lines(value) -> str:
    """Inverse of :func:`_lines`, lenient about the input shape.

    Accepts a list of lines (the export form) or a plain string (so a
    hand-author can collapse a field back to a single string and still import).
    Anything else normalizes to an empty string.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(str(x) for x in value)
    return ""


def export_skill(skill: AgentSkill) -> dict:
    """Serialize a skill's portable fields.

    Environment-specific columns (id, level, organization, created_by, parent,
    is_active, timestamps) are intentionally omitted — an export describes the
    skill, not where it lived.

    Text resources ride along as line-arrays. PDF/image resources embed their
    pristine ``original_file`` bytes as base64 (``file_b64``) up to a total
    budget (``SKILL_EXPORT_MAX_EMBEDDED_BYTES``). A file over budget or whose
    bytes can't be read falls back to its extracted text, and is skipped only
    when it has none (e.g. an image). The vision-optimized derivative and scan
    state are never exported — both are re-derived on import.
    """
    import base64

    from django.conf import settings

    budget = int(getattr(settings, "SKILL_EXPORT_MAX_EMBEDDED_BYTES", 40_000_000))
    resources: list[dict] = []
    for r in skill.templates.order_by("name"):
        if r.file_type == SkillResource.FileType.TEXT:
            resources.append({"name": r.name, "kind": r.kind, "content": _lines(r.content)})
            continue

        data = None
        if r.original_file:
            try:
                with r.original_file.open("rb") as fh:
                    data = fh.read()
            except Exception:
                logger.info("export_skill: could not read bytes for resource %s", r.pk)

        if data is not None and len(data) <= budget:
            budget -= len(data)
            resources.append({
                "name": r.name,
                "kind": r.kind,
                "file_type": r.file_type,
                "original_filename": r.original_filename or r.name,
                "media_type": r.media_type,
                "file_b64": base64.b64encode(data).decode("ascii"),
            })
        elif (r.content or "").strip():
            # Over budget or unreadable — preserve the extracted text so nothing
            # readable is silently lost.
            resources.append({"name": r.name, "kind": r.kind, "content": _lines(r.content)})
        else:
            logger.info("export_skill: skipping unembeddable resource %s", r.pk)

    return {
        "slug": skill.slug,
        "name": skill.name,
        "emoji": skill.emoji,
        "audience": skill.audience,
        # Informational: an import always creates a playbook (toolkits are
        # seed-only), but the file says what it was exported from.
        "kind": skill.kind,
        "description": _lines(skill.description),
        "instructions": _lines(skill.instructions),
        "tool_names": list(skill.tool_names or []),
        "requires": skill_requires(skill),
        "subagents": skill_subagents(skill),
        "always_available": specialization_always_available(skill),
        **skill_model_prefs(skill),
        "resources": resources,
    }


def serialize_skills(skills) -> dict:
    """Wrap one or more exported skills in the versioned envelope."""
    return {
        "wilfred_skill_export": EXPORT_VERSION,
        "skills": [export_skill(s) for s in skills],
    }


def dump_skills_json(skills) -> str:
    """Render skills as pretty-printed JSON suitable for download.

    ``ensure_ascii=False`` keeps emoji and Norwegian characters literal instead
    of ``\\uXXXX`` escapes, which matters for readability.
    """
    return json.dumps(serialize_skills(skills), indent=2, ensure_ascii=False)


def _normalize_skill_payload(entry: dict) -> dict:
    """Normalize one exported skill dict into create-ready fields.

    Total (never raises): missing fields get sensible defaults, text fields
    accept string-or-list, lengths are capped to match the edit form, and
    duplicate template names are de-duplicated keep-first to avoid tripping the
    ``unique_template_per_skill`` constraint. ``tool_names`` are kept verbatim
    (resolution is graceful at use time).
    """
    name = (str(entry.get("name") or "").strip() or "Imported skill")[:255]
    emoji = str(entry.get("emoji") or "")[:16]
    description = _join_lines(entry.get("description"))[:1024]
    instructions = _join_lines(entry.get("instructions"))[:MAX_INSTRUCTIONS_CHARS]

    audience = str(entry.get("audience") or "").strip().lower()
    if audience not in AgentSkill.Audience.values:
        audience = AgentSkill.Audience.MAIN

    raw_slug = str(entry.get("slug") or "").strip()
    slug = slugify(raw_slug)[:64] if raw_slug else ""

    raw_tools = entry.get("tool_names")
    tool_names = (
        filter_to_skill_tools(raw_tools, skill_audience=audience)
        if isinstance(raw_tools, list) else []
    )

    # ``requires`` is main-audience only (sub-agent specializations can't
    # attach toolkits). ``kind`` is never read: imports are always playbooks.
    requires = (
        normalize_requires(entry.get("requires"), own_slug=slug)
        if audience != AgentSkill.Audience.SUBAGENT else []
    )
    # Specializations a playbook makes available; kept verbatim (resolution
    # is graceful at use time — an unknown slug just lists nothing).
    subagents = (
        normalize_subagents(entry.get("subagents"), own_slug=slug)
        if audience != AgentSkill.Audience.SUBAGENT else []
    )
    always_available = entry.get("always_available", True) is not False

    # v2 uses ``resources`` (with a ``kind``); fall back to a v1 ``templates``
    # list, mapping each entry to kind=template.
    raw_resources = entry.get("resources")
    if not isinstance(raw_resources, list):
        raw_resources = [
            {"name": t.get("name"), "content": t.get("content"), "kind": "template"}
            for t in (entry.get("templates") or [])
            if isinstance(t, dict)
        ]

    resources: list[dict] = []
    seen_names: set[str] = set()
    native_types = {SkillResource.FileType.PDF, SkillResource.FileType.IMAGE}
    for r in raw_resources:
        if not isinstance(r, dict):
            continue
        rname = str(r.get("name") or "").strip()[:255]
        if not rname or rname in seen_names:
            continue
        kind = str(r.get("kind") or "").strip().lower()
        if kind not in SkillResource.Kind.values:
            kind = SkillResource.Kind.REFERENCE

        # A v3 file-backed resource carries base64 bytes instead of text content.
        # Keep it encoded here (decode + ingest happens in import_skill); it needs
        # a native file_type and a filename whose extension drives detect_file_type.
        file_b64 = r.get("file_b64")
        if isinstance(file_b64, str) and file_b64:
            file_type = str(r.get("file_type") or "").strip().lower()
            original_filename = str(r.get("original_filename") or "").strip()[:255]
            if file_type not in native_types or not original_filename:
                continue
            seen_names.add(rname)
            resources.append({
                "name": rname,
                "kind": kind,
                "file_type": file_type,
                "original_filename": original_filename,
                "media_type": str(r.get("media_type") or "")[:100],
                "file_b64": file_b64,
            })
            continue

        seen_names.add(rname)
        resources.append({
            "name": rname,
            "kind": kind,
            "content": _join_lines(r.get("content"))[:MAX_RESOURCE_CHARS],
        })

    return {
        "slug": slug,
        "name": name,
        "emoji": emoji,
        "audience": audience,
        "description": description,
        "instructions": instructions,
        "tool_names": tool_names,
        "requires": requires,
        "subagents": subagents,
        "always_available": always_available,
        **dict(zip(
            ("preferred_model_category", "preferred_reasoning_level"),
            clean_model_prefs(entry.get("preferred_model_category"), entry.get("preferred_reasoning_level")),
        )),
        "resources": resources,
    }


def parse_skill_export(raw) -> list[dict]:
    """Parse + validate an uploaded export into normalized skill payloads.

    Accepts either the ``{"wilfred_skill_export": N, "skills": [...]}`` envelope
    or a single bare skill dict (hand-authored). Raises :class:`SkillImportError`
    with a user-facing message on any file-level problem. Per-skill creation is
    left to :func:`import_skill` so the caller can isolate individual failures.
    """
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SkillImportError("File is not valid UTF-8 text.") from exc
    else:
        text = raw or ""

    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError) as exc:
        raise SkillImportError("File is not valid JSON.") from exc

    if not isinstance(data, dict):
        raise SkillImportError("Unexpected file structure — expected a skill object.")

    version = data.get("wilfred_skill_export")
    if version is not None:
        try:
            version_num = int(version)
        except (TypeError, ValueError) as exc:
            raise SkillImportError("Unrecognized export version.") from exc
        if version_num > EXPORT_VERSION:
            raise SkillImportError(
                "This skill was exported from a newer version of Wilfred."
            )

    if "skills" in data:
        entries = data.get("skills")
        if not isinstance(entries, list):
            raise SkillImportError("The 'skills' field must be a list.")
    else:
        # Tolerate a single bare skill dict.
        entries = [data]

    if len(entries) > MAX_SKILLS_PER_IMPORT:
        raise SkillImportError(
            f"That file contains {len(entries)} skills — the limit is "
            f"{MAX_SKILLS_PER_IMPORT} per import."
        )

    payloads = [
        _normalize_skill_payload(e) for e in entries if isinstance(e, dict)
    ]
    if not payloads:
        raise SkillImportError("The file contains no skills.")
    return payloads


def import_skill(user, payload: dict) -> AgentSkill:
    """Create a personal (user-level) skill from a normalized payload.

    Mirrors :func:`fork_skill` but sourced from a dict: ``parent=None`` and no
    lineage, so an imported skill is indistinguishable from one created from
    scratch. Reuses the per-user slug de-duplication convention.
    """
    base_slug = (
        payload.get("slug")
        or slugify(payload.get("name") or "")[:64]
        or "skill"
    )

    # Allow-list tool_names and cap instructions/template content at the
    # persistence boundary so the rules hold even for a caller that bypassed
    # _normalize_skill_payload.
    audience = payload.get("audience") or AgentSkill.Audience.MAIN
    if audience not in AgentSkill.Audience.values:
        audience = AgentSkill.Audience.MAIN
    requires = (
        normalize_requires(payload.get("requires"))
        if audience != AgentSkill.Audience.SUBAGENT else []
    )
    subagents = (
        normalize_subagents(payload.get("subagents"))
        if audience != AgentSkill.Audience.SUBAGENT else []
    )

    # ``kind`` is deliberately not taken from the payload: toolkits are
    # seed-only, so an import is always a playbook.
    skill = _save_with_free_slug(
        base_slug,
        lambda s: AgentSkill.objects.filter(
            slug=s, level="user", created_by=user
        ).exists(),
        lambda s: AgentSkill.objects.create(
            slug=s,
            name=payload["name"],
            emoji=payload.get("emoji", ""),
            description=payload.get("description", ""),
            instructions=(payload.get("instructions", "") or "")[:MAX_INSTRUCTIONS_CHARS],
            tool_names=filter_to_skill_tools(
                payload.get("tool_names") or [], skill_audience=audience
            ),
            # A shared seed exported and re-imported becomes a main skill (shared
            # is seed-only), like fork_skill.
            audience=(
                AgentSkill.Audience.MAIN
                if audience == AgentSkill.Audience.SHARED else audience
            ),
            requires=[r for r in requires if r != s],
            subagents=[r for r in subagents if r != s],
            always_available=payload.get("always_available", True) is not False,
            preferred_model_category=payload.get("preferred_model_category", ""),
            preferred_reasoning_level=payload.get("preferred_reasoning_level", ""),
            level="user",
            created_by=user,
            parent=None,
        ),
    )

    from agent_skills.resources import recompute_standing_tokens, resource_content_hash
    from core.tokens import count_tokens

    for res in payload.get("resources", []):
        kind = res.get("kind") or SkillResource.Kind.REFERENCE
        if kind not in SkillResource.Kind.values:
            kind = SkillResource.Kind.REFERENCE

        # File-backed resource: decode + ingest via the normal upload path so the
        # worker re-extracts and re-scans it (see _import_file_resource).
        file_b64 = res.get("file_b64")
        if isinstance(file_b64, str) and file_b64:
            _import_file_resource(skill, res, kind, user)
            continue

        content = (res.get("content", "") or "")[:MAX_RESOURCE_CHARS]
        SkillResource.objects.create(
            skill=skill,
            name=res["name"],
            kind=kind,
            file_type=SkillResource.FileType.TEXT,
            content=content,
            content_sha256=resource_content_hash(content),
            token_count=count_tokens(content),
            status=SkillResource.Status.READY,
        )
    recompute_standing_tokens(skill)

    # Imported content crossed a trust boundary: queue the approval scan. With
    # file resources still processing on the worker this only marks the skill
    # PENDING — process_upload runs the gate once the last file lands.
    from agent_skills.resources import request_skill_rescan

    request_skill_rescan(skill, user)

    return skill


def _import_file_resource(skill: AgentSkill, res: dict, kind: str, user) -> None:
    """Decode an embedded (base64) file resource and ingest it as a fresh upload.

    The bytes crossed a trust boundary, so they are NOT trusted: the resource
    lands ``PROCESSING`` and ``process_skill_resource_upload_task`` re-extracts
    and re-scans it on the worker, exactly like a real upload — an exported
    status is never honored. Oversized or undecodable payloads are skipped
    (logged), never persisted.
    """
    import base64
    import binascii

    from django.conf import settings

    from agent_skills.resources import create_pending_upload
    from agent_skills.tasks import process_skill_resource_upload_task

    try:
        data = base64.b64decode(res["file_b64"], validate=True)
    except (binascii.Error, ValueError):
        logger.info("import_skill: undecodable file resource %r; skipping", res.get("name"))
        return

    file_type = res.get("file_type")
    if file_type == SkillResource.FileType.IMAGE:
        cap = int(getattr(settings, "SKILL_RESOURCE_IMAGE_MAX_SIZE_BYTES", 26_214_400))
    elif file_type == SkillResource.FileType.PDF:
        cap = int(getattr(settings, "SKILL_RESOURCE_PDF_MAX_SIZE_BYTES", 15_000_000))
    else:
        cap = int(getattr(settings, "SKILL_RESOURCE_MAX_SIZE_BYTES", 15_000_000))
    if len(data) > cap:
        logger.info(
            "import_skill: file resource %r over cap (%d > %d); skipping",
            res.get("name"), len(data), cap,
        )
        return

    filename = res.get("original_filename") or res.get("name") or "resource"
    try:
        resource = create_pending_upload(
            skill, data=data, filename=filename, user=user, kind=kind
        )
    except Exception:
        logger.exception("import_skill: failed to store imported file resource")
        return

    # create_pending_upload names the row from the filename; restore the exported
    # resource name when it differs and is still free (a renamed upload).
    desired = (res.get("name") or "").strip()[:255]
    if desired and desired != resource.name and not (
        skill.templates.filter(name=desired).exclude(pk=resource.pk).exists()
    ):
        resource.name = desired
        resource.save(update_fields=["name"])

    process_skill_resource_upload_task.delay(str(resource.id), getattr(user, "id", None))
