"""What a branched chat takes with it besides messages and files: the
scratchpad as of the branch point, the source's finished sub-agent runs, and
the canvases and decks."""

import datetime
import json
from unittest.mock import MagicMock, patch

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from chat.models import ChatMessage, ChatThread
from chat.scratchpad_tools import ScratchpadAppendTool
from llm.types.context import RunContext

User = get_user_model()

_STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.InMemoryStorage"},
    "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
}


@override_settings(
    ALLOWED_HOSTS=["testserver"],
    LLM_ALLOWED_MODELS=["anthropic/claude-sonnet-4-5-20250929"],
    LLM_DEFAULT_MODEL="anthropic/claude-sonnet-4-5-20250929",
    STORAGES=_STORAGES,
)
class BranchCarryoverBase(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="carry@example.com", password="pw")
        self.user.email_verified = True
        self.user.save(update_fields=["email_verified"])
        self.client.force_login(self.user)
        self.thread = ChatThread.objects.create(created_by=self.user, title="Source")
        self._base = timezone.now() - datetime.timedelta(hours=1)
        self._minute = 0

    def msg(self, role, content="", **kw):
        """A message one minute after the previous one."""
        m = ChatMessage.objects.create(thread=self.thread, role=role, content=content, **kw)
        ts = self._base + datetime.timedelta(minutes=self._minute)
        self._minute += 1
        ChatMessage.objects.filter(id=m.id).update(created_at=ts)
        m.refresh_from_db()
        return m

    def branch(self, message, thread=None):
        resp = self.client.post(
            reverse("thread_branch", args=[(thread or self.thread).id]),
            data=json.dumps({"message_id": str(message.id)}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        return ChatThread.objects.get(id=resp.json()["thread_id"])


class BranchScratchpadTests(BranchCarryoverBase):
    def note(self, text, *, result=None, persist=True):
        """Run the real tool, then store the call and its result as the consumer does."""
        ctx = RunContext.create(user_id=self.user.id, conversation_id=str(self.thread.id))
        out = ScratchpadAppendTool().set_context(ctx).invoke({"note": text})
        if not persist:
            return None
        call_id = f"call_{self._minute}"
        self.msg(
            "assistant", is_hidden_from_user=True,
            metadata={"tool_calls": [
                {"id": call_id, "name": "scratchpad_append", "arguments": {"note": text}},
            ]},
        )
        return self.msg(
            "tool", result if result is not None else out,
            is_hidden_from_user=True, tool_call_id=call_id,
        )

    def test_scratchpad_is_cut_at_the_branch_point(self):
        self.msg("user", "Q1")
        self.note("first finding")
        a1 = self.msg("assistant", "A1")
        self.msg("user", "Q2")
        self.note("second finding")
        self.msg("assistant", "A2")

        new = self.branch(a1)
        self.assertEqual(new.scratchpad, "first finding")
        self.thread.refresh_from_db()
        self.assertEqual(self.thread.scratchpad, "first finding\n\nsecond finding")

    def test_note_from_an_unsaved_round_is_kept(self):
        """A round whose rows were never stored still wrote its note; the
        length recorded by the next saved append covers it."""
        self.msg("user", "Q1")
        self.note("lost round", persist=False)
        self.note("saved round")
        a1 = self.msg("assistant", "A1")
        self.note("later")

        self.assertEqual(self.branch(a1).scratchpad, "lost round\n\nsaved round")

    def test_no_notes_before_the_branch_point(self):
        self.msg("user", "Q1")
        a1 = self.msg("assistant", "A1")
        self.note("later")
        self.assertEqual(self.branch(a1).scratchpad, "")

    def test_failed_and_cut_off_calls_are_ignored(self):
        self.msg("user", "Q1")
        self.note("kept")
        # Recorded as not run: the note must not be replayed or used as the cut.
        self.msg(
            "assistant", is_hidden_from_user=True,
            metadata={"tool_calls": [
                {"id": "cut", "name": "scratchpad_append", "arguments": {"note": "never ran"}},
            ]},
        )
        self.msg(
            "tool", json.dumps({"status": "error", "error": "output_truncated"}),
            is_hidden_from_user=True, tool_call_id="cut",
        )
        a1 = self.msg("assistant", "A1")
        self.assertEqual(self.branch(a1).scratchpad, "kept")

    @override_settings(SCRATCHPAD_MAX_CHARS=30)
    def test_replays_notes_when_the_cap_dropped_the_front_later(self):
        self.msg("user", "Q1")
        self.note("aaaaaaaaaa")
        self.note("bbbbbbbbbb")
        a1 = self.msg("assistant", "A1")
        self.note("cccccccccccccccccccc")  # pushes the first note out of the source

        self.thread.refresh_from_db()
        self.assertNotIn("aaaaaaaaaa", self.thread.scratchpad)
        self.assertEqual(self.branch(a1).scratchpad, "aaaaaaaaaa\n\nbbbbbbbbbb")

    def test_replays_notes_when_the_cut_does_not_match(self):
        self.msg("user", "Q1")
        self.note("one")
        self.note("two")
        a1 = self.msg("assistant", "A1")
        ChatThread.objects.filter(pk=self.thread.pk).update(scratchpad="something else entirely")
        self.assertEqual(self.branch(a1).scratchpad, "one\n\ntwo")


class BranchSubagentRunTests(BranchCarryoverBase):
    """The source's finished runs stay where they are; the branch reads them."""

    def setUp(self):
        super().setUp()
        from chat.models import SubAgentRun

        self.msg("user", "Q1")
        self.run = SubAgentRun.objects.create(
            thread=self.thread, user=self.user, prompt="Find prior art",
            status=SubAgentRun.Status.COMPLETED, result="Done.",
            canvas="# Report\nFindings", canvas_title="Report",
            delivered_at=timezone.now(),
        )
        self.notice(self.run)
        self.a1 = self.msg("assistant", "A1")

    def notice(self, run):
        return self.msg(
            "user", f"[Sub-agent result: {str(run.id)[:8]}]", is_hidden_from_user=True,
            metadata={"source": "subagent", "subagent_run_id": str(run.id)},
        )

    def tool(self, tool_cls, thread, args, user=None):
        ctx = RunContext.create(
            user_id=(user or self.user).pk, conversation_id=str(thread.id),
        )
        return json.loads(tool_cls().set_context(ctx).invoke(args))

    def read(self, thread, run, **kw):
        from chat.subagent_tool import ReadSubagentReportTool

        return self.tool(ReadSubagentReportTool, thread, {"run_id": str(run.id)[:8]}, **kw)

    def test_branch_reads_the_source_runs_report(self):
        new = self.branch(self.a1)
        result = self.read(new, self.run)
        self.assertEqual(result["source"], "canvas")
        self.assertIn("Findings", json.dumps(result))
        # The run was not copied or moved.
        self.assertEqual(new.subagent_runs.count(), 0)
        self.run.refresh_from_db()
        self.assertEqual(self.run.thread_id, self.thread.id)

    def test_branch_of_a_branch_still_reads_it(self):
        first = self.branch(self.a1)
        second = self.branch(first.messages.get(content="A1"), thread=first)
        self.assertEqual(self.read(second, self.run)["source"], "canvas")

    def test_run_without_a_copied_notice_is_not_readable(self):
        from chat.models import SubAgentRun

        later = SubAgentRun.objects.create(
            thread=self.thread, user=self.user, prompt="Later task",
            status=SubAgentRun.Status.COMPLETED, result="Later.",
        )
        self.notice(later)  # after the branch point
        new = self.branch(self.a1)
        self.assertIn("No sub-agent run", self.read(new, later)["message"])
        self.assertEqual(self.read(self.thread, later)["source"], "final_message")

    def test_unrelated_thread_cannot_read_the_run(self):
        other = ChatThread.objects.create(created_by=self.user)
        self.assertIn("No sub-agent run", self.read(other, self.run)["message"])

    def test_another_users_thread_naming_the_run_cannot_read_it(self):
        stranger = User.objects.create_user(email="stranger@example.com", password="pw")
        theirs = ChatThread.objects.create(created_by=stranger)
        ChatMessage.objects.create(
            thread=theirs, role="user", content="x", is_hidden_from_user=True,
            metadata={"source": "subagent", "subagent_run_id": str(self.run.id)},
        )
        result = self.read(theirs, self.run, user=stranger)
        self.assertIn("No sub-agent run", result["message"])

    def test_status_block_lists_inherited_runs_only_when_finished(self):
        from chat.branching import readable_runs
        from chat.models import SubAgentRun

        new = self.branch(self.a1)
        self.assertEqual(list(readable_runs(new.id)), [self.run])
        SubAgentRun.objects.filter(pk=self.run.pk).update(status=SubAgentRun.Status.RUNNING)
        self.assertEqual(list(readable_runs(new.id)), [])

    def test_run_panel_on_the_branch_ignores_a_live_source_run(self):
        from chat.models import SubAgentRun
        from chat.subagent_service import active_subagent_runs_payload

        new = self.branch(self.a1)
        SubAgentRun.objects.filter(pk=self.run.pk).update(
            status=SubAgentRun.Status.RUNNING, delivered_at=None,
        )
        self.assertEqual(active_subagent_runs_payload(new.id)["runs"], [])
        self.assertFalse(SubAgentRun.objects.filter(thread=new).exists())

    @patch("chat.tasks.notify_subagent_status")
    @patch("chat.tasks.run_subagent_task")
    def test_continue_starts_a_run_on_the_branch_with_its_own_files(self, mock_task, _notify):
        from chat.models import ChatAttachment, SubAgentRun
        from chat.subagent_tool import ContinueSubagentTool

        mock_task.delay.return_value = MagicMock(id="t1")
        att = ChatAttachment.objects.create(
            thread=self.thread, message=self.a1, uploaded_by=self.user,
            file=SimpleUploadedFile("terms.txt", b"TERMS"), original_filename="terms.txt",
            content_type="text/plain", size_bytes=5,
        )
        SubAgentRun.objects.filter(pk=self.run.pk).update(
            shared_attachments=[{"id": str(att.pk), "number": 1}],
        )

        new = self.branch(self.a1)
        result = self.tool(
            ContinueSubagentTool, new,
            {"run_id": str(self.run.id)[:8], "round_budget": "quick"},
        )
        self.assertEqual(result["status"], "started")
        run = new.subagent_runs.get()
        self.assertEqual(run.continued_from_id, self.run.id)
        self.assertEqual(run.canvas, self.run.canvas)
        copy = new.attachments.get()
        self.assertNotEqual(copy.pk, att.pk)
        self.assertEqual(run.shared_attachments, [{"id": str(copy.pk), "number": 1}])

        # A branch of the branch still finds the file through the carried map.
        second = self.branch(new.messages.get(content="A1"), thread=new)
        from chat.branching import shared_attachments_on

        copy2 = second.attachments.get()
        self.assertEqual(
            shared_attachments_on(second.id, [{"id": str(att.pk), "number": 1}]),
            [{"id": str(copy2.pk), "number": 1}],
        )
