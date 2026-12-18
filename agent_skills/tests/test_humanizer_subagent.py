"""The Humanizer sub-agent specialization and the enabled_by_default seed flag."""

from __future__ import annotations

import re
from types import SimpleNamespace

from django.contrib.auth import get_user_model
from django.test import TestCase

from agent_skills.models import AgentSkill
from agent_skills.seed_skills.humanizer import HUMANIZER
from agent_skills.seed_skills.humanizer_subagent import (
    HUMANIZER_SUBAGENT,
    _replace_once,
    _replace_section,
)
from agent_skills.services import (
    get_available_skills,
    get_subagent_skills,
    skill_enabled_by_default,
    visible_specializations,
)
from core.preferences import get_preferences

User = get_user_model()

SLUG = "humanizer-subagent"


class HumanizerSubagentDefinitionTests(TestCase):
    def test_seeded_as_always_listed_subagent_on_by_default(self):
        skill = AgentSkill.objects.get(slug=SLUG, level="system")
        self.assertEqual(skill.audience, "subagent")
        self.assertTrue(skill.always_available)
        self.assertTrue(skill.enabled_by_default)
        self.assertEqual(skill.preferred_model_category, "writing")
        self.assertEqual(skill.tool_names, [])

    def test_description_restricts_use_to_explicit_requests(self):
        desc = HUMANIZER_SUBAGENT["description"]
        self.assertIn("ONLY when the user has explicitly asked", desc)
        self.assertIn("Never use it to proofread", desc)
        self.assertIn("canvas_from_subagent_report", desc)
        self.assertLessEqual(len(desc), 1024)  # AgentSkill.description max_length

    def test_keeps_every_pattern_of_the_humanizer(self):
        headings = re.findall(r"^### \d+\. .+$", HUMANIZER["instructions"], re.M)
        self.assertGreater(len(headings), 20)
        for heading in headings:
            self.assertIn(heading, HUMANIZER_SUBAGENT["instructions"])
        self.assertIn("## When not to act", HUMANIZER_SUBAGENT["instructions"])

    def test_written_for_a_sub_agent(self):
        text = HUMANIZER_SUBAGENT["instructions"]
        self.assertTrue(text.startswith("# Humanizer (sub-agent)"))
        self.assertIn("working canvas", text)
        self.assertIn("subagent_canvas_edit(append=...)", text)
        for gone in ("tell the user in chat", "reply in chat", "ask for it or",
                     "details the user gave you", "If the user gives a writing sample"):
            self.assertNotIn(gone, text)
        # The main playbook is untouched.
        self.assertIn("tell the user in chat", HUMANIZER["instructions"])

    def test_replace_helpers_raise_when_text_moved(self):
        with self.assertRaises(ValueError):
            _replace_once("abc", "x", "y")
        with self.assertRaises(ValueError):
            _replace_once("xx", "x", "y")
        with self.assertRaises(ValueError):
            _replace_section("a START b", "START", "END", "n")
        self.assertEqual(_replace_section("a S mid E z", "S", "E", "new "), "a new E z")


class EnabledByDefaultRuleTests(TestCase):
    def test_rule(self):
        def skill(**kw):
            return SimpleNamespace(**{"level": "system", "kind": "playbook", "enabled_by_default": False, **kw})

        self.assertFalse(skill_enabled_by_default(skill()))
        self.assertTrue(skill_enabled_by_default(skill(enabled_by_default=True)))
        self.assertTrue(skill_enabled_by_default(skill(kind=AgentSkill.Kind.TOOLKIT)))
        self.assertTrue(skill_enabled_by_default(skill(level="org")))


class HumanizerSubagentAvailabilityTests(TestCase):
    def setUp(self):
        from accounts.models import Membership, Organization

        self.user = User.objects.create_user(email="human@example.com", password="pw")
        self.org = Organization.objects.create(name="Org", slug="org-human", preferences={})
        Membership.objects.create(user=self.user, org=self.org, role=Membership.Role.MEMBER)

    def _spec_slugs(self):
        return {e["slug"] for e in get_preferences(self.user).allowed_specializations}

    def test_available_without_any_org_skill_prefs(self):
        self.assertIn(SLUG, {s.slug for s in get_subagent_skills(self.user)})
        entries = get_preferences(self.user).allowed_specializations
        self.assertIn(SLUG, {e["slug"] for e in entries})
        # Listed with no playbook attached.
        self.assertIn(SLUG, {e["slug"] for e in visible_specializations(entries, [])})

    def test_admin_can_switch_it_off(self):
        self.org.preferences = {"skills": {SLUG: {"enabled": False}}}
        self.org.save(update_fields=["preferences"])
        self.assertNotIn(SLUG, {s.slug for s in get_subagent_skills(self.user)})
        self.assertNotIn(SLUG, self._spec_slugs())

    def test_other_system_playbooks_stay_opt_in(self):
        self.assertNotIn("patent-searcher", self._spec_slugs())
        self.assertNotIn("humanizer", {s.slug for s in get_available_skills(self.user)})
