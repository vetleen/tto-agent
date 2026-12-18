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

    def test_branch_copies_the_source_runs_report_to_a_canvas(self):
        from chat.models import ChatCanvas
        from chat.subagent_tool import CanvasFromSubagentReportTool

        new = self.branch(self.a1)
        out = self.tool(CanvasFromSubagentReportTool, new, {"run_id": str(self.run.id)[:8], "title": "R"})
        self.assertEqual(out["status"], "ok")
        canvas = ChatCanvas.objects.get(pk=out["canvas_id"])
        self.assertEqual(canvas.thread_id, new.id)
        self.assertEqual(canvas.content, "# Report\nFindings")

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


def _png(color=(200, 30, 30)):
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return buf.getvalue()


class BranchWorkspaceTests(BranchCarryoverBase):
    """Canvases and decks are copied as they are now."""

    def setUp(self):
        super().setUp()
        self.msg("user", "Q1")
        self.a1 = self.msg("assistant", "A1")

    def image(self, thread=None, **kw):
        from chat.assets import store_thread_image

        return store_thread_image(
            thread or self.thread, img_bytes=_png(), content_type="image/png",
            description="A chart", created_by=self.user, dedupe=False, **kw,
        )

    def deck(self, token="", **kw):
        from chat.models import SlideSet

        return SlideSet.objects.create(
            thread=self.thread, title=kw.pop("title", "Pitch"),
            content={"slides": [{
                "id": "s1", "bg_image": token,
                "elements": [{"id": "e1", "type": "image", "token": token}],
            }]},
            **kw,
        )

    # -- canvases ------------------------------------------------------------

    def test_canvases_copied_as_they_are_now(self):
        from chat.models import ChatCanvas
        from chat.services import canvas_diff_baseline

        first = ChatCanvas.objects.create(thread=self.thread, title="Notes", content="v1")
        second = ChatCanvas.objects.create(
            thread=self.thread, title="Memo", content="memo", truncated_from_chars=999,
            agent_seen_sha="abc",
        )
        ChatCanvas.objects.create(
            thread=self.thread, title="Gone", content="x", deleted_at=timezone.now(),
        )
        self.thread.active_canvas = second
        self.thread.save(update_fields=["active_canvas"])
        # Edited after the branch point: the copy is the current text.
        first.content = "v2 (after the branch point)"
        first.save(update_fields=["content"])

        new = self.branch(self.a1)
        copies = list(new.canvases.all())
        self.assertEqual([c.title for c in copies], ["Notes", "Memo"])
        self.assertEqual(copies[0].content, "v2 (after the branch point)")
        self.assertEqual(copies[0].created_at, first.created_at)
        self.assertEqual(copies[1].truncated_from_chars, 999)
        self.assertEqual(copies[1].agent_seen_sha, "")
        self.assertEqual(new.active_canvas_id, copies[1].id)
        for c in copies:
            self.assertEqual(c.checkpoints.count(), 1)
            self.assertEqual(c.accepted_checkpoint_id, c.checkpoints.get().id)
            self.assertEqual(canvas_diff_baseline(c)[1], False)
        # The source keeps its own rows.
        self.assertEqual(self.thread.canvases.count(), 3)
        first.refresh_from_db()
        self.assertEqual(first.thread_id, self.thread.id)

    def test_canvas_images_get_their_own_copy(self):
        from chat.assets import image_token, user_can_access_asset
        from chat.models import Asset, ChatCanvas

        asset = self.image(source_url="https://example.com/a.png")
        ChatCanvas.objects.create(
            thread=self.thread, title="Doc",
            content=f"Intro {image_token(asset.id, 'A chart')} and again [[image:{asset.id}|x|50%]]",
        )
        new = self.branch(self.a1)

        clone = Asset.objects.get(thread=new)
        content = new.canvases.get().content
        self.assertEqual(content.count(str(clone.id)), 2)
        self.assertNotIn(str(asset.id), content)
        self.assertIn("|x|50%]]", content)
        self.assertNotEqual(clone.blob.name, asset.blob.name)
        self.assertEqual(clone.description, "A chart")
        self.assertEqual(clone.source_url, "https://example.com/a.png")
        self.assertEqual(clone.sha256, asset.sha256)

        # The branch survives the source thread.
        self.thread.delete()
        clone.refresh_from_db()
        with clone.blob.open("rb") as fh:
            self.assertEqual(fh.read(), _png())
        self.assertTrue(user_can_access_asset(self.user, clone))

    def test_image_the_user_cannot_open_is_not_copied(self):
        from chat.models import Asset, ChatCanvas

        stranger = User.objects.create_user(email="img-stranger@example.com", password="pw")
        theirs = self.image(thread=ChatThread.objects.create(created_by=stranger))
        ChatCanvas.objects.create(
            thread=self.thread, title="Doc", content=f"[[image:{theirs.id}|x]] [[image:not-a-uuid|y]]",
        )
        new = self.branch(self.a1)
        self.assertFalse(Asset.objects.filter(thread=new).exists())
        self.assertIn(str(theirs.id), new.canvases.get().content)

    def test_deleted_canvas_marker_has_no_undo_on_the_branch(self):
        self.msg("system", "", metadata={
            "type": "canvas_deleted", "ui_only": True,
            "canvas_id": "1", "canvas_title": "Old", "actor": "user",
        })
        a2 = self.msg("assistant", "A2")
        new = self.branch(a2)
        self.assertTrue(new.messages.get(role="system").metadata["branch_copy"])
        page = self.client.get(reverse("chat_home"), {"thread": str(new.id)}).content.decode()
        self.assertIn('deleted the canvas "Old"', page)
        self.assertNotIn("canvas-undo-btn", page.split('deleted the canvas "Old"')[1][:400])

    # -- decks ---------------------------------------------------------------

    def test_decks_copied_with_images_comments_and_a_render(self):
        from chat.assets import image_token
        from chat.models import Asset, SlideComment, SlideRenderRun
        from chat.slides.pptx_build import make_image_resolver

        asset = self.image()
        token = image_token(asset.id, "Chart")
        deck = self.deck(token, is_active=True, last_activated_at=timezone.now())
        self.deck(title="Deleted", deleted_at=timezone.now())
        SlideComment.objects.create(slide_set=deck, slide_id="s1", author=self.user, text="Shorter")
        SlideComment.objects.create(
            slide_set=deck, slide_id="s1", author=self.user, text="Done",
            status=SlideComment.Status.SENT,
        )

        with patch("chat.tasks.render_deck_task") as task:
            task.delay.return_value = MagicMock(id="render-1")
            with self.captureOnCommitCallbacks(execute=True):
                new = self.branch(self.a1)

        copy = new.slide_sets.get()
        clone = Asset.objects.get(thread=new)
        slide = copy.content["slides"][0]
        self.assertEqual(copy.title, "Pitch")
        self.assertTrue(copy.is_active)
        self.assertEqual(copy.slide_count, 1)
        self.assertEqual(copy.agent_seen, {})
        self.assertEqual(copy.created_at, deck.created_at)
        self.assertEqual(slide["id"], "s1")
        self.assertIn(str(clone.id), slide["bg_image"])
        self.assertIn(str(clone.id), slide["elements"][0]["token"])
        self.assertEqual(copy.checkpoints.count(), 1)
        self.assertEqual([c.text for c in copy.comments.all()], ["Shorter"])
        # The deck renderer only takes images of the deck's own thread.
        self.assertEqual(make_image_resolver(copy)(slide["bg_image"])[0], _png())
        run = SlideRenderRun.objects.get(slide_set=copy)
        self.assertEqual(run.purpose, SlideRenderRun.Purpose.USER_PREVIEW)
        self.assertEqual(run.celery_task_id, "render-1")
        task.delay.assert_called_once_with(str(run.id))
        # The source deck is untouched.
        deck.refresh_from_db()
        self.assertIn(str(asset.id), deck.content["slides"][0]["bg_image"])

    def test_a_thread_at_the_caps_still_branches(self):
        from chat.models import ChatCanvas

        with patch("chat.services.MAX_CANVASES_PER_THREAD", 1), \
                patch("chat.slides.schema.MAX_SLIDE_SETS_PER_THREAD", 1), \
                patch("chat.tasks.render_deck_task"):
            for n in range(3):
                ChatCanvas.objects.create(thread=self.thread, title=f"C{n}")
                self.deck(title=f"D{n}")
            new = self.branch(self.a1)
        self.assertEqual(new.canvases.count(), 3)
        self.assertEqual(new.slide_sets.count(), 3)
