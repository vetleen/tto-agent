"""canvas_from_subagent_report: a finished sub-agent's report goes into a canvas
server-side, word for word, through the same write path as canvas_write."""

import json

from django.contrib.auth import get_user_model
from django.test import TestCase

from chat.models import CanvasCheckpoint, ChatCanvas, ChatThread, SubAgentRun
from llm.types.context import RunContext

User = get_user_model()

REPORT = "# Rewritten\n\nThe heavy beat makes the song sound more aggressive."


class CanvasFromSubagentReportTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="copy@test.com", password="pass")
        self.thread = ChatThread.objects.create(created_by=self.user)

    def _run(self, **kw):
        fields = {
            "thread": self.thread, "user": self.user, "prompt": "humanize",
            "status": SubAgentRun.Status.COMPLETED, "canvas": REPORT,
            "canvas_title": "Working", "result": "- removed §1 contrasts",
        }
        fields.update(kw)
        return SubAgentRun.objects.create(**fields)

    def _copy(self, args, thread=None):
        from chat.subagent_tool import CanvasFromSubagentReportTool

        ctx = RunContext.create(user_id=self.user.pk, conversation_id=str((thread or self.thread).id))
        return json.loads(CanvasFromSubagentReportTool().set_context(ctx).invoke(args))

    def _canvas_shared_with(self, title, content):
        """A canvas with an accepted baseline, shared with a run as it is now."""
        from chat.services import create_canvas_checkpoint

        canvas = ChatCanvas.objects.create(thread=self.thread, title=title, content=content)
        cp = create_canvas_checkpoint(canvas, source="original", description="Original")
        canvas.accepted_checkpoint = cp
        canvas.save(update_fields=["accepted_checkpoint"])
        run = self._run(shared_canvases=[{"title": title, "content": content}])
        return canvas, run

    # -- metadata -----------------------------------------------------------

    def test_main_audience_skills_section_and_broadcast(self):
        from chat.consumers import CANVAS_UPDATED_TOOLS
        from chat.subagent_tool import CanvasFromSubagentReportTool
        from llm.tools import get_tool_registry

        tool = CanvasFromSubagentReportTool()
        self.assertEqual(tool.audience, "main")
        self.assertEqual(tool.section, "skills")
        self.assertIn("canvas_from_subagent_report", CANVAS_UPDATED_TOOLS)
        self.assertIsNotNone(get_tool_registry().get_tool("canvas_from_subagent_report"))

    def test_in_canvas_toolkit(self):
        from agent_skills.seed_skills.canvas_tools import CANVAS_TOOLS

        self.assertIn("canvas_from_subagent_report", CANVAS_TOOLS["tool_names"])

    # -- happy paths ----------------------------------------------------------

    def test_creates_a_new_canvas_word_for_word(self):
        run = self._run()
        out = self._copy({"run_id": str(run.id)[:8], "title": "Humanized"})
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["run_id"], str(run.id)[:8])
        canvas = ChatCanvas.objects.get(pk=out["canvas_id"])
        self.assertEqual(canvas.title, "Humanized")
        self.assertEqual(canvas.content, REPORT)
        self.assertEqual(canvas.accepted_checkpoint.source, "original")

    def test_result_never_carries_the_text(self):
        run = self._run()
        out = self._copy({"run_id": str(run.id)[:8], "title": "Humanized"})
        self.assertNotIn("heavy beat", json.dumps(out))
        self.assertIn("total_lines", out)

    def test_replaces_the_shared_canvas_as_a_reviewable_diff(self):
        canvas, run = self._canvas_shared_with("Draft", "It's not just a song, it's a statement.")
        baseline = canvas.accepted_checkpoint_id
        out = self._copy({"run_id": str(run.id), "title": "Draft", "canvas_name": "Draft"})
        self.assertEqual(out["status"], "ok")
        canvas.refresh_from_db()
        self.assertEqual(canvas.content, REPORT)
        self.assertEqual(canvas.accepted_checkpoint_id, baseline)  # diff against the original
        latest = canvas.checkpoints.order_by("-order").first()
        self.assertEqual(latest.source, "ai_edit")
        self.assertEqual(latest.description, f"From sub-agent {str(run.id)[:8]}")

    def test_existing_canvas_without_baseline_gets_one(self):
        canvas = ChatCanvas.objects.create(thread=self.thread, title="Notes", content="old")
        CanvasCheckpoint.objects.create(canvas=canvas, title="Notes", content="old", source="user_save", order=1)
        run = self._run()
        self._copy({"run_id": str(run.id)[:8], "title": "Notes"})
        canvas.refresh_from_db()
        self.assertIsNotNone(canvas.accepted_checkpoint_id)
        self.assertEqual(canvas.accepted_checkpoint.content, "old")

    # -- conflict -----------------------------------------------------------

    def test_refuses_when_the_shared_canvas_changed_since(self):
        canvas, run = self._canvas_shared_with("Draft", "v1")
        ChatCanvas.objects.filter(pk=canvas.pk).update(content="v1 plus the user's later edit")
        out = self._copy({"run_id": str(run.id)[:8], "title": "Draft"})
        self.assertEqual(out["status"], "error")
        self.assertTrue(out["conflict"])
        canvas.refresh_from_db()
        self.assertEqual(canvas.content, "v1 plus the user's later edit")

    def test_overwrite_replaces_and_keeps_the_edit_in_history(self):
        canvas, run = self._canvas_shared_with("Draft", "v1")
        ChatCanvas.objects.filter(pk=canvas.pk).update(content="v1 edited")
        out = self._copy({"run_id": str(run.id)[:8], "title": "Draft", "overwrite": True})
        self.assertEqual(out["status"], "ok")
        canvas.refresh_from_db()
        self.assertEqual(canvas.content, REPORT)
        # snapshot_user_edits kept the user's uncommitted edit recoverable.
        self.assertTrue(canvas.checkpoints.filter(content="v1 edited").exists())

    def test_unshared_canvas_is_no_conflict(self):
        ChatCanvas.objects.create(thread=self.thread, title="Other", content="anything")
        run = self._run(shared_canvases=[{"title": "Draft", "content": "v1"}])
        out = self._copy({"run_id": str(run.id)[:8], "title": "Other"})
        self.assertEqual(out["status"], "ok")

    def test_new_title_is_no_conflict(self):
        canvas, run = self._canvas_shared_with("Draft", "v1")
        ChatCanvas.objects.filter(pk=canvas.pk).update(content="v1 edited")
        out = self._copy({"run_id": str(run.id)[:8], "title": "Draft (humanized)"})
        self.assertEqual(out["status"], "ok")
        canvas.refresh_from_db()
        self.assertEqual(canvas.content, "v1 edited")

    # -- refusals -----------------------------------------------------------

    def test_refuses_running_and_failed_runs(self):
        for status in (SubAgentRun.Status.RUNNING, SubAgentRun.Status.FAILED):
            run = self._run(status=status)
            out = self._copy({"run_id": str(run.id), "title": "X"})
            self.assertEqual(out["status"], "error", status)
        self.assertFalse(ChatCanvas.objects.filter(thread=self.thread).exists())

    def test_refuses_final_message_only_run(self):
        run = self._run(canvas="", canvas_title="")
        out = self._copy({"run_id": str(run.id), "title": "X"})
        self.assertEqual(out["status"], "error")
        self.assertIn("chat_subagent_report_read", out["message"])

    def test_refuses_unknown_and_other_thread_ids(self):
        other = ChatThread.objects.create(created_by=self.user)
        run = SubAgentRun.objects.create(
            thread=other, user=self.user, prompt="t", status=SubAgentRun.Status.COMPLETED,
            canvas=REPORT,
        )
        self.assertIn("No sub-agent run", self._copy({"run_id": str(run.id)[:8], "title": "X"})["message"])
        self.assertIn("No sub-agent run", self._copy({"run_id": "deadbeef", "title": "X"})["message"])

    def test_refuses_at_the_canvas_cap(self):
        from chat.services import MAX_CANVASES_PER_THREAD

        ChatCanvas.objects.bulk_create([
            ChatCanvas(thread=self.thread, title=f"c{i}") for i in range(MAX_CANVASES_PER_THREAD)
        ])
        run = self._run()
        out = self._copy({"run_id": str(run.id)[:8], "title": "One more"})
        self.assertEqual(out["status"], "error")
        self.assertIn("Maximum", out["message"])

    def test_refuses_an_oversized_report(self):
        from chat.services import CANVAS_MAX_CHARS

        run = self._run(canvas="x" * (CANVAS_MAX_CHARS + 10))
        out = self._copy({"run_id": str(run.id)[:8], "title": "Huge"})
        self.assertEqual(out["status"], "error")
        self.assertFalse(ChatCanvas.objects.filter(title="Huge").exists())
