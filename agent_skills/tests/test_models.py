"""Tests for AgentSkill and SkillTemplate models."""

import io
import os
import shutil
import tempfile

from django.contrib.auth import get_user_model
from django.db import IntegrityError
from django.test import TestCase, override_settings
from PIL import Image

from accounts.models import Organization
from agent_skills.models import AgentSkill, SkillResource, SkillTemplate

User = get_user_model()


class AgentSkillModelTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="test@example.com", password="pass")
        self.org = Organization.objects.create(name="Test Org", slug="test-org")

    def test_create_system_skill(self):
        skill = AgentSkill.objects.create(
            slug="test-sys",
            name="Test System Skill",
            instructions="Do the thing.",
            level="system",
        )
        self.assertEqual(skill.level, "system")
        self.assertIsNone(skill.organization)
        self.assertIsNone(skill.created_by)

    def test_create_org_skill(self):
        skill = AgentSkill.objects.create(
            slug="test-org",
            name="Test Org Skill",
            instructions="Do the org thing.",
            level="org",
            organization=self.org,
        )
        self.assertEqual(skill.level, "org")
        self.assertEqual(skill.organization, self.org)

    def test_create_user_skill(self):
        skill = AgentSkill.objects.create(
            slug="test-user",
            name="Test User Skill",
            instructions="Do the user thing.",
            level="user",
            created_by=self.user,
        )
        self.assertEqual(skill.level, "user")
        self.assertEqual(skill.created_by, self.user)

    def test_str_output(self):
        skill = AgentSkill.objects.create(
            slug="demo",
            name="Demo Skill",
            instructions="Instructions.",
            level="system",
        )
        self.assertEqual(str(skill), "Demo Skill (System)")

    def test_tool_names_json_round_trip(self):
        skill = AgentSkill.objects.create(
            slug="tools-test",
            name="Tools Test",
            instructions="Instructions.",
            level="system",
            tool_names=["document_search", "document_read"],
        )
        skill.refresh_from_db()
        self.assertEqual(skill.tool_names, ["document_search", "document_read"])

    def test_tool_names_default_empty_list(self):
        skill = AgentSkill.objects.create(
            slug="no-tools",
            name="No Tools",
            instructions="Instructions.",
            level="system",
        )
        skill.refresh_from_db()
        self.assertEqual(skill.tool_names, [])

    def test_unique_system_slug(self):
        AgentSkill.objects.create(
            slug="unique-test",
            name="First",
            instructions="Instructions.",
            level="system",
        )
        # Duplicate system slug should fail
        with self.assertRaises(IntegrityError):
            AgentSkill.objects.create(
                slug="unique-test",
                name="Second",
                instructions="Instructions.",
                level="system",
            )

    def test_soft_deleted_slug_can_be_reused(self):
        """A soft-deleted (deleted_at set) slug no longer blocks a new live skill,
        but two live skills with the same slug still collide."""
        from django.utils import timezone

        first = AgentSkill.objects.create(
            slug="reuse-me", name="First", instructions="i", level="system",
        )
        first.deleted_at = timezone.now()
        first.save(update_fields=["deleted_at"])
        # A new live skill with the same slug is now allowed.
        second = AgentSkill.objects.create(
            slug="reuse-me", name="Second", instructions="i", level="system",
        )
        self.assertNotEqual(first.pk, second.pk)
        # ...but a second *live* skill with that slug still fails (last stmt).
        with self.assertRaises(IntegrityError):
            AgentSkill.objects.create(
                slug="reuse-me", name="Third", instructions="i", level="system",
            )

    def test_same_slug_different_levels(self):
        """Same slug can exist at different levels."""
        AgentSkill.objects.create(
            slug="multi-level",
            name="System",
            instructions="Sys.",
            level="system",
        )
        AgentSkill.objects.create(
            slug="multi-level",
            name="Org",
            instructions="Org.",
            level="org",
            organization=self.org,
        )
        AgentSkill.objects.create(
            slug="multi-level",
            name="User",
            instructions="User.",
            level="user",
            created_by=self.user,
        )
        self.assertEqual(AgentSkill.objects.filter(slug="multi-level").count(), 3)

    def test_is_active_default_true(self):
        skill = AgentSkill.objects.create(
            slug="active-test",
            name="Active",
            instructions="Instructions.",
            level="system",
        )
        self.assertTrue(skill.is_active)

    def test_description_blank(self):
        skill = AgentSkill.objects.create(
            slug="no-desc",
            name="No Desc",
            instructions="Instructions.",
            level="system",
            description="",
        )
        self.assertEqual(skill.description, "")


class SkillTemplateModelTests(TestCase):
    def setUp(self):
        self.skill = AgentSkill.objects.create(
            slug="tmpl-skill",
            name="Template Skill",
            instructions="Inst.",
            level="system",
        )

    def test_create_template(self):
        tmpl = SkillTemplate.objects.create(
            skill=self.skill,
            name="Patent Claim",
            content="1. A method comprising...",
        )
        tmpl.refresh_from_db()
        self.assertEqual(tmpl.name, "Patent Claim")
        self.assertEqual(tmpl.content, "1. A method comprising...")
        self.assertEqual(tmpl.skill, self.skill)

    def test_str_output(self):
        tmpl = SkillTemplate.objects.create(
            skill=self.skill, name="Report", content="",
        )
        self.assertIn("Report", str(tmpl))
        self.assertIn(self.skill.name, str(tmpl))

    def test_unique_constraint_per_skill(self):
        SkillTemplate.objects.create(
            skill=self.skill, name="Unique Name", content="A",
        )
        with self.assertRaises(IntegrityError):
            SkillTemplate.objects.create(
                skill=self.skill, name="Unique Name", content="B",
            )

    def test_same_name_different_skills(self):
        other_skill = AgentSkill.objects.create(
            slug="other-skill",
            name="Other Skill",
            instructions="Inst.",
            level="system",
        )
        SkillTemplate.objects.create(skill=self.skill, name="Shared", content="A")
        SkillTemplate.objects.create(skill=other_skill, name="Shared", content="B")
        self.assertEqual(SkillTemplate.objects.filter(name="Shared").count(), 2)

    def test_cascade_delete(self):
        SkillTemplate.objects.create(skill=self.skill, name="Doomed", content="X")
        self.assertEqual(self.skill.templates.count(), 1)
        count_before = SkillTemplate.objects.count()
        self.skill.delete()
        self.assertEqual(SkillTemplate.objects.count(), count_before - 1)

    def test_blank_content(self):
        tmpl = SkillTemplate.objects.create(
            skill=self.skill, name="Empty", content="",
        )
        self.assertEqual(tmpl.content, "")


class SeedSystemSkillsTests(TestCase):
    def test_seed_creates_all_system_skills(self):
        from agent_skills.seed_skills import seed_system_skills

        seed_system_skills()

        self.assertTrue(
            AgentSkill.objects.filter(slug="skill-creator", level="system").exists()
        )

    def test_seed_is_idempotent(self):
        from agent_skills.seed_skills import SYSTEM_SKILLS, seed_system_skills

        seed_system_skills()
        seed_system_skills()

        self.assertEqual(
            AgentSkill.objects.filter(level="system").count(),
            len(SYSTEM_SKILLS),
        )

    def test_seed_creates_and_updates_templates(self):
        from agent_skills.seed_skills import seed_system_skills

        seed_system_skills()

        skill = AgentSkill.objects.get(
            slug="patent-searcher", level="system"
        )
        self.assertEqual(skill.templates.count(), 1)

        # Running seed again is idempotent — same count, no duplicates
        seed_system_skills()
        skill.refresh_from_db()
        self.assertEqual(skill.templates.count(), 1)

        # Skills without templates key should not have templates deleted
        skill_creator = AgentSkill.objects.get(
            slug="skill-creator", level="system"
        )
        # Manually add a template to skill-creator (simulating user addition)
        SkillTemplate.objects.create(
            skill=skill_creator, name="User Added", content="custom"
        )
        seed_system_skills()
        # The user-added template should survive since skill-creator
        # has no "templates" key in seed data
        self.assertTrue(
            skill_creator.templates.filter(name="User Added").exists()
        )

    def test_seed_does_not_update_timestamp_when_unchanged(self):
        from agent_skills.seed_skills import SYSTEM_SKILLS, seed_system_skills

        seed_system_skills()
        skill = AgentSkill.objects.get(slug=SYSTEM_SKILLS[0]["slug"], level="system")
        ts_before = skill.updated_at
        seed_system_skills()
        skill.refresh_from_db()
        self.assertEqual(skill.updated_at, ts_before)

    def test_seed_syncs_kind_and_requires(self):
        """``kind`` and ``requires`` are seed-owned: a drifted row is repaired."""
        from agent_skills.seed_skills import SYSTEM_SKILLS, seed_system_skills

        toolkit = next(s for s in SYSTEM_SKILLS if s.get("kind") == "toolkit")
        AgentSkill.objects.filter(slug=toolkit["slug"], level="system").update(
            kind=AgentSkill.Kind.PLAYBOOK, requires=["something"],
        )

        seed_system_skills()

        row = AgentSkill.objects.get(slug=toolkit["slug"], level="system")
        self.assertEqual(row.kind, AgentSkill.Kind.TOOLKIT)
        self.assertEqual(row.requires, list(toolkit.get("requires", [])))

    def test_new_skill_defaults_to_playbook_without_requires(self):
        skill = AgentSkill.objects.create(
            slug="plain", name="Plain", instructions="i", level="system",
        )
        self.assertEqual(skill.kind, AgentSkill.Kind.PLAYBOOK)
        self.assertEqual(skill.requires, [])


_SEED_MEDIA = tempfile.mkdtemp(prefix="seed-resource-test-")


def tearDownModule():  # noqa: N802 — unittest module hook name
    shutil.rmtree(_SEED_MEDIA, ignore_errors=True)


def _solid_image_bytes(fmt="PNG", size=(16, 16), color=(10, 80, 40)):
    """A tiny solid image — small enough that optimizing wouldn't shrink it."""
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


def _noise_image_bytes(size=(1600, 1600)):
    """A large random-noise image (> the vision caps, and incompressible) so a
    downscaled/transcoded derivative is reliably smaller."""
    w, h = size
    buf = io.BytesIO()
    Image.frombytes("RGB", size, os.urandom(w * h * 3)).save(buf, format="PNG")
    return buf.getvalue()


@override_settings(MEDIA_ROOT=_SEED_MEDIA)
class SeedFileResourceTests(TestCase):
    """The convention-based folder scan seeds files under
    ``seed_skills/resources/<slug>/`` as ``SkillResource`` rows. Seeding is
    invoked explicitly under a temp ``MEDIA_ROOT`` so any written file is
    isolated and cleaned up by ``tearDownModule``."""

    def _slide_skill(self):
        return AgentSkill.objects.get(slug="slide_deck_tools", level="system")

    def test_slide_layouts_image_seeded(self):
        from agent_skills.seed_skills import seed_system_skills

        seed_system_skills()
        res = self._slide_skill().templates.get(name="builtin-slide-layouts.jpg")
        self.assertEqual(res.file_type, SkillResource.FileType.IMAGE)
        self.assertEqual(res.status, SkillResource.Status.READY)
        self.assertFalse(res.is_quarantined)
        self.assertTrue(res.original_file)
        self.assertTrue(res.content_sha256)
        self.assertEqual(res.content, "")

    def test_seed_file_resource_idempotent(self):
        from agent_skills.seed_skills import seed_system_skills

        seed_system_skills()
        skill = self._slide_skill()
        res = skill.templates.get(name="builtin-slide-layouts.jpg")
        stored_name, sha = res.original_file.name, res.content_sha256

        seed_system_skills()
        # The slide-deck skill seeds two images (builtin-slide-layouts.jpg and
        # builtin-elements.jpg); re-seeding must not duplicate either.
        self.assertEqual(
            skill.templates.filter(file_type=SkillResource.FileType.IMAGE).count(), 2
        )
        res.refresh_from_db()
        # Unchanged bytes => no re-write (same stored path, same hash).
        self.assertEqual(res.original_file.name, stored_name)
        self.assertEqual(res.content_sha256, sha)

    def test_seed_file_resource_optimizes_large_image(self):
        from agent_skills.resources import seed_file_resource

        skill = AgentSkill.objects.create(
            slug="tmp-seed-opt", name="Tmp", instructions="x", level="system",
        )
        res = seed_file_resource(skill, data=_noise_image_bytes(), filename="big.png")
        self.assertEqual(res.file_type, SkillResource.FileType.IMAGE)
        self.assertEqual(res.status, SkillResource.Status.READY)
        self.assertTrue(res.original_file)
        self.assertTrue(res.optimized_file)  # a smaller derivative was produced
        self.assertTrue(res.media_type)

    def test_seed_file_resource_small_image_falls_back(self):
        from agent_skills.resources import seed_file_resource

        skill = AgentSkill.objects.create(
            slug="tmp-seed-small", name="Tmp2", instructions="x", level="system",
        )
        res = seed_file_resource(skill, data=_solid_image_bytes(), filename="tiny.png")
        self.assertFalse(res.optimized_file)  # nothing smaller to store
        self.assertEqual(res.media_type, "image/png")  # fallback from extension

    def test_seed_file_resource_changed_image_drops_old_blobs(self):
        """A re-seeded image that needs no derivative must not keep serving the
        previous image's derivative, and the replaced blobs are deleted."""
        from agent_skills.resources import seed_file_resource

        skill = AgentSkill.objects.create(
            slug="tmp-seed-change", name="Tmp3", instructions="x", level="system",
        )
        res = seed_file_resource(skill, data=_noise_image_bytes(), filename="pic.png")
        self.assertTrue(res.optimized_file)
        storage = res.original_file.storage
        old_original, old_optimized = res.original_file.name, res.optimized_file.name

        new_bytes = _solid_image_bytes()
        res = seed_file_resource(skill, data=new_bytes, filename="pic.png")
        res.refresh_from_db()
        self.assertFalse(res.optimized_file)  # the stale derivative is gone
        self.assertEqual(res.media_type, "image/png")
        with res.original_file.open("rb") as fh:
            self.assertEqual(fh.read(), new_bytes)  # what the read path serves
        self.assertFalse(storage.exists(old_original))
        self.assertFalse(storage.exists(old_optimized))

    def test_stale_file_resource_pruned(self):
        from agent_skills.seed_skills import seed_system_skills

        seed_system_skills()
        skill = self._slide_skill()
        # A file-backed row whose source file is not in the folder.
        stray = SkillResource.objects.create(
            skill=skill, name="gone.png", file_type=SkillResource.FileType.IMAGE,
            original_filename="gone.png", status=SkillResource.Status.READY,
        )
        seed_system_skills()
        self.assertFalse(skill.templates.filter(pk=stray.pk).exists())
        self.assertTrue(
            skill.templates.filter(name="builtin-slide-layouts.jpg").exists()
        )
