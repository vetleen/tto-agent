"""What a branched chat takes with it besides messages and files: the
scratchpad as of the branch point, the source's finished sub-agent runs, and
the canvases and decks."""

import datetime
import json

from django.contrib.auth import get_user_model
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
