"""Tests for skill-resource ingest, scanning, and the approval gate."""

from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.db import transaction
from django.test import TestCase

from accounts.models import Organization
from agent_skills import resources as svc
from agent_skills.models import AgentSkill, SkillResource

User = get_user_model()

CLEAN_GUARDRAIL = ("allow", "", [])
CLEAN_PII = ({}, False, "", "")


class DetectFileTypeTests(TestCase):
    def test_maps_extensions_to_buckets(self):
        self.assertEqual(svc.detect_file_type("a.png"), SkillResource.FileType.IMAGE)
        self.assertEqual(svc.detect_file_type("a.jpg"), SkillResource.FileType.IMAGE)
        self.assertEqual(svc.detect_file_type("a.pdf"), SkillResource.FileType.PDF)
        self.assertEqual(svc.detect_file_type("a.docx"), SkillResource.FileType.TEXT)
        self.assertEqual(svc.detect_file_type("a.xlsx"), SkillResource.FileType.TEXT)
        self.assertEqual(svc.detect_file_type("a.txt"), SkillResource.FileType.TEXT)
        self.assertEqual(svc.detect_file_type("a.md"), SkillResource.FileType.TEXT)

    def test_rejects_audio_and_unknown(self):
        with self.assertRaises(svc.UnsupportedResourceType):
            svc.detect_file_type("a.mp3")
        with self.assertRaises(svc.UnsupportedResourceType):
            svc.detect_file_type("a.exe")


class HashAndApprovalTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="h@example.com", password="pw")
        self.skill = AgentSkill.objects.create(
            slug="s", name="S", instructions="do the thing", description="d",
            level="user", created_by=self.user,
        )

    def test_content_hash_deterministic_and_changes(self):
        h1 = svc.compute_skill_content_hash(self.skill)
        self.assertEqual(h1, svc.compute_skill_content_hash(self.skill))
        self.skill.instructions = "do a different thing"
        self.assertNotEqual(h1, svc.compute_skill_content_hash(self.skill))

    def test_hash_reflects_resources(self):
        h1 = svc.compute_skill_content_hash(self.skill)
        svc.create_text_resource(
            self.skill, name="R", content="body", user=self.user,
        )
        self.assertNotEqual(h1, svc.compute_skill_content_hash(self.skill))

    def test_system_skill_always_approved(self):
        sys_skill = AgentSkill.objects.create(
            slug="sys", name="Sys", instructions="i", level="system",
        )
        self.assertTrue(svc.skill_is_approved(sys_skill))

    def test_user_skill_needs_matching_hash(self):
        # Strict path: pretend the org has scanning configured.
        with patch.object(svc, "_scanning_configured", return_value=True):
            self.assertFalse(svc.skill_is_approved(self.skill))
            with patch.object(svc, "_scan_text_guardrail", return_value=CLEAN_GUARDRAIL), \
                    patch.object(svc, "_scan_text_pii", return_value=CLEAN_PII):
                self.assertTrue(svc.scan_and_approve_skill(self.skill, self.user))
            self.skill.refresh_from_db()
            self.assertEqual(self.skill.scan_state, AgentSkill.ScanState.APPROVED)
            self.assertTrue(svc.skill_is_approved(self.skill))
            # Editing the content invalidates approval without any write.
            self.skill.instructions = "changed"
            self.assertFalse(svc.skill_is_approved(self.skill))

    def test_unscanned_approved_when_no_scanning_configured(self):
        # Nothing to scan (no models / no membership) -> trivially usable.
        with patch.object(svc, "_scanning_configured", return_value=False):
            self.assertTrue(svc.skill_is_approved(self.skill))

    def test_blocked_never_approved(self):
        self.skill.scan_state = AgentSkill.ScanState.BLOCKED
        with patch.object(svc, "_scanning_configured", return_value=False):
            self.assertFalse(svc.skill_is_approved(self.skill))

    def test_standing_tokens_recomputed(self):
        self.assertEqual(self.skill.standing_token_count, 0)
        total = svc.recompute_standing_tokens(self.skill)
        self.assertGreater(total, 0)
        self.skill.refresh_from_db()
        self.assertEqual(self.skill.standing_token_count, total)


class CreateAndExtractTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="c@example.com", password="pw")
        self.skill = AgentSkill.objects.create(
            slug="s", name="S", instructions="i", level="user", created_by=self.user,
        )

    def test_create_text_resource_not_scanned_on_save(self):
        res = svc.create_text_resource(
            self.skill, name="Notes", content="Hello there", user=self.user,
        )
        self.assertEqual(res.file_type, SkillResource.FileType.TEXT)
        self.assertEqual(res.status, SkillResource.Status.READY)
        self.assertEqual(res.original_filename, "")
        self.assertGreater(res.token_count, 0)
        self.assertEqual(
            res.content_sha256, svc.resource_content_hash("Hello there"),
        )

    def test_extract_text_from_txt(self):
        text = svc.extract_text(b"hello world", "txt")
        self.assertIn("hello world", text)

    def test_ingest_text_file_scans_clean(self):
        with patch.object(svc, "_scan_text_guardrail", return_value=CLEAN_GUARDRAIL), \
                patch.object(svc, "_scan_text_pii", return_value=CLEAN_PII):
            res = svc.ingest_file(
                self.skill, data=b"some reference notes", filename="notes.txt",
                user=self.user,
            )
        self.assertEqual(res.file_type, SkillResource.FileType.TEXT)
        self.assertEqual(res.original_filename, "notes.txt")
        self.assertEqual(res.status, SkillResource.Status.READY)
        self.assertIn("some reference notes", res.content)
        self.assertFalse(res.is_quarantined)

    def test_unique_name_deduplicates(self):
        svc.create_text_resource(self.skill, name="dup.txt", content="a", user=self.user)
        second = svc._unique_name(self.skill, "dup.txt")
        self.assertNotEqual(second, "dup.txt")


class ScanResourceTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="s@example.com", password="pw")
        self.skill = AgentSkill.objects.create(
            slug="s", name="S", instructions="i", level="user", created_by=self.user,
        )
        self.res = svc.create_text_resource(
            self.skill, name="R", content="body text", user=self.user,
        )

    def test_clean_marks_ready(self):
        with patch.object(svc, "_scan_text_guardrail", return_value=CLEAN_GUARDRAIL), \
                patch.object(svc, "_scan_text_pii", return_value=CLEAN_PII):
            svc.scan_resource(self.res, self.user)
        self.res.refresh_from_db()
        self.assertEqual(self.res.status, SkillResource.Status.READY)
        self.assertFalse(self.res.is_quarantined)

    def test_pii_gated_quarantines(self):
        pii = ({"pii_special_category": True}, True,
               "Contains GDPR Article 9 (special category) personal data.", "found")
        with patch.object(svc, "_scan_text_guardrail", return_value=CLEAN_GUARDRAIL), \
                patch.object(svc, "_scan_text_pii", return_value=pii):
            svc.scan_resource(self.res, self.user)
        self.res.refresh_from_db()
        self.assertEqual(self.res.status, SkillResource.Status.QUARANTINED)
        self.assertTrue(self.res.is_quarantined)
        self.assertIn("Article 9", self.res.quarantine_reason)
        self.assertEqual(self.res.pii_categories, {"pii_special_category": True})

    def test_guardrail_quarantines(self):
        guard = ("quarantine", "adversarial", ["delimiter_injection"])
        with patch.object(svc, "_scan_text_guardrail", return_value=guard), \
                patch.object(svc, "_scan_text_pii", return_value=CLEAN_PII):
            svc.scan_resource(self.res, self.user)
        self.res.refresh_from_db()
        self.assertEqual(self.res.status, SkillResource.Status.QUARANTINED)
        self.assertTrue(self.res.is_quarantined)

    def test_scan_failure_fails_closed(self):
        with patch.object(svc, "_scan_text_guardrail", side_effect=RuntimeError("llm down")):
            svc.scan_resource(self.res, self.user)
        self.res.refresh_from_db()
        self.assertEqual(self.res.status, SkillResource.Status.SCAN_FAILED)
        self.assertFalse(self.res.is_quarantined)


class UploadTaskDeletedMidScanTests(TestCase):
    """WILFRED-A7: the user deletes an upload while the worker is scanning it."""

    def setUp(self):
        self.user = User.objects.create_user(email="d@example.com", password="pw")
        self.skill = AgentSkill.objects.create(
            slug="s", name="S", instructions="i", level="user", created_by=self.user,
        )
        self.res = svc.create_pending_upload(
            self.skill, data=b"some reference notes", filename="notes.txt",
            user=self.user,
        )

    def test_delete_during_scan_ends_task_quietly(self):
        from agent_skills.tasks import process_skill_resource_upload_task

        def delete_then_allow(*args, **kwargs):
            SkillResource.objects.filter(pk=self.res.pk).delete()
            return CLEAN_GUARDRAIL

        with patch.object(svc, "_scan_text_guardrail", side_effect=delete_then_allow), \
                patch.object(svc, "_scan_text_pii", return_value=CLEAN_PII), \
                self.assertLogs("agent_skills.tasks", level="INFO") as logs:
            # The failed save marks the enclosing transaction for rollback; a
            # savepoint keeps TestCase's own transaction usable (prod runs in
            # autocommit, so the worker has no enclosing atomic block).
            with transaction.atomic():
                process_skill_resource_upload_task(self.res.pk, self.user.pk)
        self.assertIn("deleted mid-processing", "\n".join(logs.output))


class ApprovalGateTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="a@example.com", password="pw")
        self.skill = AgentSkill.objects.create(
            slug="s", name="S", instructions="do the thing", description="d",
            level="user", created_by=self.user,
        )

    def test_clean_skill_approved(self):
        with patch.object(svc, "_scan_text_guardrail", return_value=CLEAN_GUARDRAIL), \
                patch.object(svc, "_scan_text_pii", return_value=CLEAN_PII):
            ok = svc.scan_and_approve_skill(self.skill, self.user)
        self.assertTrue(ok)
        self.skill.refresh_from_db()
        self.assertEqual(self.skill.scan_state, AgentSkill.ScanState.APPROVED)
        self.assertTrue(self.skill.approved_content_hash)

    def test_system_skill_auto_approved(self):
        sys_skill = AgentSkill.objects.create(
            slug="sys", name="Sys", instructions="i", level="system",
        )
        with patch.object(svc, "_scan_text_guardrail") as g:
            self.assertTrue(svc.scan_and_approve_skill(sys_skill, self.user))
            g.assert_not_called()

    def test_quarantined_resource_blocks(self):
        SkillResource.objects.create(
            skill=self.skill, name="bad.pdf", kind="reference",
            file_type="pdf", original_filename="bad.pdf",
            is_quarantined=True, status="quarantined",
        )
        with patch.object(svc, "_scan_text_guardrail", return_value=CLEAN_GUARDRAIL), \
                patch.object(svc, "_scan_text_pii", return_value=CLEAN_PII):
            ok = svc.scan_and_approve_skill(self.skill, self.user)
        self.assertFalse(ok)
        self.skill.refresh_from_db()
        self.assertEqual(self.skill.scan_state, AgentSkill.ScanState.BLOCKED)
        self.assertIn("bad.pdf", self.skill.scan_detail)

    def test_adversarial_text_blocks(self):
        with patch.object(svc, "_scan_text_guardrail",
                          return_value=("quarantine", "adversarial", [])), \
                patch.object(svc, "_scan_text_pii", return_value=CLEAN_PII):
            ok = svc.scan_and_approve_skill(self.skill, self.user)
        self.assertFalse(ok)
        self.skill.refresh_from_db()
        self.assertEqual(self.skill.scan_state, AgentSkill.ScanState.BLOCKED)


class AttachTokenBudgetTests(TestCase):
    def test_none_returns_fixed_max(self):
        self.assertEqual(svc.attach_token_budget(None), 60_000)

    def test_scales_with_aim(self):
        small = svc.attach_token_budget(50_000)
        big = svc.attach_token_budget(200_000)
        self.assertLess(small, big)
        self.assertEqual(small, int(0.55 * (50_000 - 16_384 - 8_000)))
        self.assertEqual(big, 60_000)  # large aim clamps to the fixed ceiling

    def test_never_below_one(self):
        self.assertGreaterEqual(svc.attach_token_budget(1000), 1)


class SkillsWithinBudgetTests(TestCase):
    def _skill(self, slug, tokens):
        return AgentSkill.objects.create(
            slug=slug, name=slug.upper(), instructions="x", level="system",
            standing_token_count=tokens,
        )

    def test_dropped_surfaced_and_aim_relative(self):
        a = self._skill("a", 10_000)
        b = self._skill("b", 10_000)
        c = self._skill("c", 10_000)
        # aim=50k -> budget ~14k -> only the first fits; rest dropped.
        kept_ids, dropped = svc.trim_ids_to_budget_verbose([a.id, b.id, c.id], None, 50_000)
        self.assertEqual(kept_ids, [str(a.id)])
        self.assertEqual({s.slug for s in dropped}, {"b", "c"})

    def test_large_aim_keeps_all(self):
        skills = [self._skill("s%d" % i, 5_000) for i in range(5)]
        kept_ids, dropped = svc.trim_ids_to_budget_verbose([s.id for s in skills], None, 200_000)
        self.assertEqual(len(kept_ids), 5)
        self.assertEqual(dropped, [])

    def test_at_least_one_kept_even_if_oversize(self):
        big = self._skill("big", 100_000)
        kept_ids, dropped = svc.trim_ids_to_budget_verbose([big.id], None, 50_000)
        self.assertEqual(kept_ids, [str(big.id)])
        self.assertEqual(dropped, [])


class PlainTextUploadEditTests(TestCase):
    """A READY .md/.txt upload shows its text and is editable; a changed save
    converts it to typed text. Other uploaded files stay rename-only."""

    def setUp(self):
        self.user = User.objects.create_user(email="p@example.com", password="pw")
        self.skill = AgentSkill.objects.create(
            slug="s", name="S", instructions="i", level="user", created_by=self.user,
        )

    def _ingest(self, filename, data=b"# Notes\n\nOriginal text"):
        with patch.object(svc, "_scan_text_guardrail", return_value=CLEAN_GUARDRAIL), \
                patch.object(svc, "_scan_text_pii", return_value=CLEAN_PII):
            return svc.ingest_file(self.skill, data=data, filename=filename, user=self.user)

    def test_editability(self):
        typed = svc.create_text_resource(self.skill, name="T", content="x", user=self.user)
        self.assertTrue(svc.resource_text_editable(typed))
        md = self._ingest("notes.md")
        txt = self._ingest("plain.txt")
        self.assertTrue(svc.is_plain_text_upload(md))
        self.assertTrue(svc.resource_text_editable(md))
        self.assertTrue(svc.resource_text_editable(txt))
        docx = SkillResource(
            skill=self.skill, name="d.docx", file_type=SkillResource.FileType.TEXT,
            original_filename="d.docx", status=SkillResource.Status.READY,
        )
        self.assertFalse(svc.resource_text_editable(docx))
        for ft_, fname in (("pdf", "a.pdf"), ("image", "a.png")):
            self.assertFalse(svc.resource_text_editable(SkillResource(
                skill=self.skill, name=fname, file_type=ft_, original_filename=fname,
                status=SkillResource.Status.READY,
            )))

    def test_not_editable_unless_ready_and_clean(self):
        md = self._ingest("notes.md")
        for status in (SkillResource.Status.PROCESSING, SkillResource.Status.SCAN_FAILED):
            md.status = status
            self.assertFalse(svc.resource_text_editable(md))
        md.status = SkillResource.Status.READY
        md.is_quarantined = True
        self.assertFalse(svc.resource_text_editable(md))

    def test_changed_save_converts_upload_to_typed_text(self):
        md = self._ingest("notes.md")
        md.pii_categories = {"pii_ordinary_name": True}
        md.save(update_fields=["pii_categories"])
        storage = md.original_file.storage
        blob = md.original_file.name
        self.assertTrue(storage.exists(blob))
        hash_before = svc.compute_skill_content_hash(self.skill)

        svc.update_resource(md, content="# Notes\n\nEdited text")
        md.refresh_from_db()

        self.assertEqual(md.content, "# Notes\n\nEdited text")
        self.assertEqual(md.content_sha256, svc.resource_content_hash(md.content))
        self.assertGreater(md.token_count, 0)
        self.assertEqual(md.original_filename, "")
        self.assertFalse(md.original_file)
        self.assertFalse(storage.exists(blob))
        self.assertEqual(md.media_type, "")
        self.assertEqual(md.pii_categories, {})
        self.assertEqual(md.name, "notes.md")
        self.assertEqual(md.status, SkillResource.Status.READY)
        self.assertTrue(svc.resource_text_editable(md))
        # The approval hash moves, and the gate now treats it as typed text.
        self.assertNotEqual(hash_before, svc.compute_skill_content_hash(self.skill))
        with patch.object(svc, "_scanning_configured", return_value=True):
            self.assertFalse(svc.skill_is_approved(self.skill))

    def test_unchanged_save_keeps_the_file(self):
        md = self._ingest("notes.md")
        svc.update_resource(md, content=md.content, name="renamed.md")
        md.refresh_from_db()
        self.assertEqual(md.original_filename, "notes.md")
        self.assertTrue(md.original_file)
        self.assertEqual(md.name, "renamed.md")

    def test_other_upload_content_is_ignored(self):
        docx = SkillResource.objects.create(
            skill=self.skill, name="d.docx", file_type=SkillResource.FileType.TEXT,
            original_filename="d.docx", status=SkillResource.Status.READY,
            content="extracted",
        )
        svc.update_resource(docx, content="replaced")
        docx.refresh_from_db()
        self.assertEqual(docx.content, "extracted")
        self.assertEqual(docx.original_filename, "d.docx")
