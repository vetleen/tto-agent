"""Tests for context pruning: tool-result stubbing between turns + the rolling
summary excluding tool noise (Phase 5 of the context overhaul)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

from channels.db import database_sync_to_async
from django.contrib.auth import get_user_model
from django.test import TestCase, TransactionTestCase, override_settings

from chat.consumers import ChatConsumer, _tool_call_meta_map, _tool_stub_boundary
from chat.models import ChatMessage, ChatThread
from chat.tool_stub import build_tool_result_stub
from core.tokens import count_tokens

User = get_user_model()


class BuildToolResultStubTests(TestCase):
    def test_includes_tool_name_and_args(self):
        stub = build_tool_result_stub("document_view_native", {"doc_indices": [3], "pages": "3-5"})
        self.assertIn("document_view_native", stub)
        self.assertIn("doc_indices=[3]", stub)
        self.assertIn("pages=3-5", stub)
        self.assertIn("cleared", stub.lower())

    def test_drops_reason_field(self):
        stub = build_tool_result_stub("web_search", {"reason": "because", "query": "cats"})
        self.assertNotIn("because", stub)
        self.assertIn("query=cats", stub)

    def test_handles_missing_args(self):
        stub = build_tool_result_stub("some_tool", None)
        self.assertIn("some_tool", stub)

    def test_truncates_huge_values(self):
        stub = build_tool_result_stub("t", {"blob": "x" * 5000})
        self.assertLess(len(stub), 400)

    def test_result_is_ignored_for_an_ordinary_tool(self):
        plain = build_tool_result_stub("web_search", {"query": "cats"})
        self.assertEqual(build_tool_result_stub("web_search", {"query": "cats"}, result="FOUND"), plain)
        self.assertEqual(
            plain,
            "[Earlier result of web_search(query=cats) was cleared to save context. "
            "Call the tool again if you still need it.]",
        )

    def test_one_off_tool_keeps_a_short_result(self):
        with patch("chat.tool_stub._is_reproducible", return_value=False):
            stub = build_tool_result_stub("chat_random_pick", {"kind": "integer"}, result='{"values": [17]}')
            again = build_tool_result_stub("chat_random_pick", {"kind": "integer"}, result=stub)
            long = build_tool_result_stub("chat_random_pick", {"kind": "integer"}, result="9" * 301)
            missing = build_tool_result_stub("chat_random_pick", {"kind": "integer"})
        self.assertTrue(stub.startswith("[Earlier result of chat_random_pick(kind=integer)"))
        self.assertIn('It returned: {"values": [17]} ', stub)
        self.assertIn("do not call the tool again", stub)
        self.assertNotIn("Call the tool again", stub)
        self.assertEqual(again, stub)  # re-stubbing keeps the carried result
        for other in (long, missing):
            self.assertNotIn("It returned", other)
            self.assertIn("do not call the tool again", other)

    def test_reproducible_comes_from_the_registered_tool(self):
        from chat.tool_stub import _is_reproducible

        registry = SimpleNamespace(get_tool={"draw": SimpleNamespace(reproducible=False),
                                             "plain": SimpleNamespace()}.get)
        with patch("llm.tools.registry.get_tool_registry", return_value=registry):
            self.assertFalse(_is_reproducible("draw"))
            self.assertTrue(_is_reproducible("plain"))
            self.assertTrue(_is_reproducible("unknown"))
            self.assertTrue(_is_reproducible(""))


class ToolStubBoundaryTests(TestCase):
    def _msgs(self, roles):
        return [SimpleNamespace(role=r, metadata={}) for r in roles]

    def test_disabled_when_negative(self):
        msgs = self._msgs(["user", "tool", "user", "tool", "user"])
        self.assertEqual(_tool_stub_boundary(msgs, -1), 0)

    def test_zero_keeps_only_after_last_user(self):
        # roles: u t a u t  -> last user at index 3; keep raw idx >= 4
        msgs = self._msgs(["user", "tool", "assistant", "user", "tool"])
        self.assertEqual(_tool_stub_boundary(msgs, 0), 4)

    def test_two_turns_kept_raw(self):
        # 3 user turns at indices 0,3,6; keep last 2 -> boundary at index 3
        msgs = self._msgs(
            ["user", "assistant", "tool", "user", "assistant", "tool", "user", "tool"]
        )
        self.assertEqual(_tool_stub_boundary(msgs, 2), 3)

    def test_no_stub_when_few_turns(self):
        msgs = self._msgs(["user", "tool", "user", "tool"])
        self.assertEqual(_tool_stub_boundary(msgs, 2), 0)


class ToolCallMetaMapTests(TestCase):
    def test_maps_call_id_to_name_and_args(self):
        msgs = [
            SimpleNamespace(
                role="assistant",
                metadata={"tool_calls": [{"id": "c1", "name": "web_search", "arguments": {"query": "x"}}]},
            ),
            SimpleNamespace(role="tool", metadata={}),
        ]
        out = _tool_call_meta_map(msgs)
        self.assertEqual(out["c1"], ("web_search", {"query": "x"}))


class LoadHistoryStubbingTests(TransactionTestCase):
    """Between-turn stubbing/trimming is the OVER-BUDGET safety net only: a
    history that fits is replayed raw (append-only, see
    CheckpointedHistoryTests). Each test starts with an oldest filler message
    whose token count alone exceeds the budget, so the sliding-window fallback
    runs (and drops the filler)."""

    def setUp(self):
        self.user = User.objects.create_user(email="stub@example.com", password="pass")
        self.thread = ChatThread.objects.create(created_by=self.user)
        self.consumer = ChatConsumer()
        ChatMessage.objects.create(
            thread=self.thread, role="user", content="FILLER", token_count=10_000_000,
        )

    @database_sync_to_async
    def _msg(self, content, role="user", tool_call_id=None, tool_calls=None):
        metadata = {"tool_calls": tool_calls} if tool_calls else {}
        return ChatMessage.objects.create(
            thread=self.thread,
            role=role,
            content=content,
            tool_call_id=tool_call_id,
            metadata=metadata,
            token_count=count_tokens(content),
        )

    async def _build_three_turns(self):
        # Turn 1 (oldest): a tool call + result that should age out.
        await self._msg("Question one", role="user")
        await self._msg(
            "", role="assistant",
            tool_calls=[{"id": "call-old", "name": "document_view_native", "arguments": {"doc_indices": [3]}}],
        )
        await self._msg("OLD_TOOL_RESULT_DATA", role="tool", tool_call_id="call-old")
        # Turn 2.
        await self._msg("Question two", role="user")
        await self._msg("Answer two", role="assistant")
        # Turn 3 (newest): a tool call + result that must stay raw.
        await self._msg("Question three", role="user")
        await self._msg(
            "", role="assistant",
            tool_calls=[{"id": "call-new", "name": "web_search", "arguments": {"query": "cats"}}],
        )
        await self._msg("RECENT_TOOL_RESULT_DATA", role="tool", tool_call_id="call-new")

    @override_settings(CONTEXT_RAW_TOOL_TURNS=2)
    async def test_old_tool_result_stubbed_recent_kept(self):
        await self._build_three_turns()
        messages = (await self.consumer._load_history(self.thread))["messages"]
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 2)
        old, new = tool_msgs[0], tool_msgs[1]
        # Old result collapsed to a precise stub; recent result untouched.
        self.assertNotIn("OLD_TOOL_RESULT_DATA", old["content"])
        self.assertIn("document_view_native", old["content"])
        self.assertEqual(old["tool_call_id"], "call-old")  # preserved for pairing
        self.assertIn("RECENT_TOOL_RESULT_DATA", new["content"])

    @override_settings(CONTEXT_RAW_TOOL_TURNS=-1)
    async def test_stubbing_disabled(self):
        await self._build_three_turns()
        messages = (await self.consumer._load_history(self.thread))["messages"]
        tool_contents = " ".join(m["content"] for m in messages if m["role"] == "tool")
        self.assertIn("OLD_TOOL_RESULT_DATA", tool_contents)
        self.assertIn("RECENT_TOOL_RESULT_DATA", tool_contents)

    @override_settings(CONTEXT_RAW_TOOL_TURNS=2)
    async def test_stubbed_tool_result_not_orphan_stripped(self):
        """A stubbed tool result keeps its tool_call_id, so the orphan-strip must
        keep it (its assistant tool_calls entry is still present)."""
        await self._build_three_turns()
        messages = (await self.consumer._load_history(self.thread))["messages"]
        call_ids = {m.get("tool_call_id") for m in messages if m["role"] == "tool"}
        self.assertIn("call-old", call_ids)

    @override_settings(CONTEXT_RAW_TOOL_TURNS=2)
    async def test_old_big_call_args_trimmed_recent_kept(self):
        """Outside the raw window, a tool's trim_args_at_edit_point shrinks big
        call arguments (canvas text dropped, a canvas_read note on the result);
        recent calls keep theirs."""
        big = "canvas body " * 400
        await self._msg("Question one", role="user")
        await self._msg("", role="assistant", tool_calls=[
            {"id": "w-old", "name": "canvas_write", "arguments": {"title": "T", "content": big}},
        ])
        await self._msg('{"status": "ok"}', role="tool", tool_call_id="w-old")
        await self._msg("Question two", role="user")
        await self._msg("Answer two", role="assistant")
        await self._msg("Question three", role="user")
        await self._msg("", role="assistant", tool_calls=[
            {"id": "w-new", "name": "canvas_write", "arguments": {"title": "T", "content": big}},
        ])
        await self._msg('{"status": "ok"}', role="tool", tool_call_id="w-new")

        messages = (await self.consumer._load_history(self.thread))["messages"]
        calls = {tc["id"]: tc for m in messages for tc in m.get("tool_calls") or []}
        self.assertNotIn("content", calls["w-old"]["arguments"])
        self.assertEqual(calls["w-old"]["arguments"]["title"], "T")
        results = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
        self.assertTrue(results["w-old"].startswith("[Earlier result of canvas_write("))  # stubbed
        self.assertIn("canvas_read", results["w-old"])  # ...and carries the note
        self.assertEqual(results["w-new"], '{"status": "ok"}')
        self.assertEqual(calls["w-new"]["arguments"]["content"], big)
        # The stored message is not modified.
        stored = await database_sync_to_async(
            lambda: ChatMessage.objects.filter(thread=self.thread, role="assistant").order_by("created_at").first()
        )()
        self.assertEqual(stored.metadata["tool_calls"][0]["arguments"]["content"], big)

    @override_settings(CONTEXT_RAW_TOOL_TURNS=2)
    async def test_old_slide_write_args_trimmed_between_turns(self):
        """An old slide_canvas_write's deck JSON is dropped and its result points
        at slides_read; a recent edit keeps its args and the stored row is untouched."""
        deck = {"version": 1, "slides": [{"id": "s1", "name": "x" * 3000}]}
        await self._msg("Question one", role="user")
        await self._msg("", role="assistant", tool_calls=[
            {"id": "d-old", "name": "slide_canvas_write", "arguments": {"content": deck}},
        ])
        await self._msg('{"status": "ok"}', role="tool", tool_call_id="d-old")
        await self._msg("Question two", role="user")
        await self._msg("Answer two", role="assistant")
        await self._msg("Question three", role="user")
        edits = [{"slide_id": "s1", "old_text": "a", "new_text": "b"}]
        await self._msg("", role="assistant", tool_calls=[
            {"id": "e-new", "name": "slide_canvas_edit", "arguments": {"edits": edits}},
        ])
        await self._msg('{"status": "ok"}', role="tool", tool_call_id="e-new")

        messages = (await self.consumer._load_history(self.thread))["messages"]
        calls = {tc["id"]: tc for m in messages for tc in m.get("tool_calls") or []}
        self.assertNotIn("content", calls["d-old"]["arguments"])
        d_old = next(m["content"] for m in messages if m.get("tool_call_id") == "d-old")
        self.assertIn("slides_read", d_old)
        self.assertEqual(calls["e-new"]["arguments"]["edits"], edits)
        stored = await database_sync_to_async(
            lambda: ChatMessage.objects.filter(thread=self.thread, role="assistant").order_by("created_at").first()
        )()
        self.assertEqual(stored.metadata["tool_calls"][0]["arguments"]["content"], deck)

    @override_settings(CONTEXT_RAW_TOOL_TURNS=2)
    async def test_old_slide_write_trimmed_even_after_a_deck_switch(self):
        """slides_read reaches any deck, so which deck is active no longer matters."""
        deck = {"version": 1, "slides": [{"id": "s1", "name": "x" * 3000}]}
        await self._msg("Question one", role="user")
        await self._msg("", role="assistant", tool_calls=[
            {"id": "d-old", "name": "slide_canvas_write", "arguments": {"content": deck, "deck_name": "Pitch"}},
        ])
        await self._msg('{"status": "ok"}', role="tool", tool_call_id="d-old")
        await self._msg("Question two", role="user")
        await self._msg("", role="assistant", tool_calls=[
            {"id": "a-1", "name": "slide_canvas_activate", "arguments": {"deck_names": ["Other"]}},
        ])
        await self._msg('{"status": "ok"}', role="tool", tool_call_id="a-1")
        await self._msg("Question three", role="user")
        await self._msg("Answer three", role="assistant")

        messages = (await self.consumer._load_history(self.thread))["messages"]
        calls = {tc["id"]: tc for m in messages for tc in m.get("tool_calls") or []}
        self.assertNotIn("content", calls["d-old"]["arguments"])
        self.assertEqual(calls["d-old"]["arguments"]["deck_name"], "Pitch")

    # -- recency protects slide payloads like any other tool's ----------------

    @override_settings(CONTEXT_RAW_TOOL_TURNS=2)
    async def test_recent_slide_write_args_kept_between_turns(self):
        """Nothing else in the prompt holds slide JSON any more, so a slide write
        inside the raw window stays whole — like a recent canvas write (see
        test_old_big_call_args_trimmed_recent_kept). No between-turn rewrite."""
        deck = {"version": 1, "slides": [{"id": "s1", "name": "x" * 3000}]}
        await self._msg("Question one", role="user")
        await self._msg("Answer one", role="assistant")
        await self._msg("Question two", role="user")
        await self._msg("", role="assistant", tool_calls=[
            {"id": "d-new", "name": "slide_canvas_write", "arguments": {"content": deck}},
        ])
        await self._msg('{"status": "ok"}', role="tool", tool_call_id="d-new")

        messages = (await self.consumer._load_history(self.thread))["messages"]
        calls = {tc["id"]: tc for m in messages for tc in m.get("tool_calls") or []}
        self.assertEqual(calls["d-new"]["arguments"]["content"], deck)
        d_new = json.loads(next(m["content"] for m in messages if m.get("tool_call_id") == "d-new"))
        self.assertEqual(d_new, {"status": "ok"})

    @override_settings(CONTEXT_RAW_TOOL_TURNS=2)
    async def test_recent_legacy_create_result_kept_between_turns(self):
        """A pre-migration slides_create_deck result (with deck_json) inside the raw
        window is replayed as sent."""
        result = {
            "status": "ok", "deck_id": "7", "title": "Pitch", "slide_ids": ["s1"],
            "changed_slide_ids": ["s1"], "slide_count": 1, "deck_json": "{" + "x" * 3000 + "}",
        }
        await self._msg("Question one", role="user")
        await self._msg("", role="assistant", tool_calls=[
            {"id": "k-1", "name": "slides_create_deck", "arguments": {"title": "Pitch", "layouts": ["title"]}},
        ])
        await self._msg(json.dumps(result), role="tool", tool_call_id="k-1")

        messages = (await self.consumer._load_history(self.thread))["messages"]
        body = json.loads(next(m["content"] for m in messages if m.get("tool_call_id") == "k-1"))
        self.assertEqual(body, result)

    @override_settings(CONTEXT_RAW_TOOL_TURNS=2)
    async def test_recent_create_result_kept_when_deck_switched_in_a_later_turn(self):
        result = {"status": "ok", "deck_id": "7", "title": "Pitch", "slide_ids": ["s1"],
                  "deck_json": "{" + "x" * 3000 + "}"}
        await self._msg("Question one", role="user")
        await self._msg("", role="assistant", tool_calls=[
            {"id": "k-1", "name": "slides_create_deck", "arguments": {"title": "Pitch", "layouts": ["title"]}},
        ])
        await self._msg(json.dumps(result), role="tool", tool_call_id="k-1")
        await self._msg("Question two", role="user")
        await self._msg("", role="assistant", tool_calls=[
            {"id": "a-1", "name": "slide_canvas_activate", "arguments": {"deck_names": ["Other"]}},
        ])
        await self._msg('{"status": "ok"}', role="tool", tool_call_id="a-1")

        messages = (await self.consumer._load_history(self.thread))["messages"]
        body = next(m["content"] for m in messages if m.get("tool_call_id") == "k-1")
        self.assertEqual(json.loads(body), result)

    @override_settings(CONTEXT_RAW_TOOL_TURNS=2)
    async def test_recent_unflagged_big_result_untouched(self):
        big = "result " * 600
        await self._msg("Question one", role="user")
        await self._msg("", role="assistant", tool_calls=[
            {"id": "w-1", "name": "web_search", "arguments": {"query": "cats"}},
        ])
        await self._msg(big, role="tool", tool_call_id="w-1")

        messages = (await self.consumer._load_history(self.thread))["messages"]
        self.assertEqual(next(m["content"] for m in messages if m.get("tool_call_id") == "w-1"), big)

    @override_settings(CONTEXT_RAW_TOOL_TURNS=-1)
    async def test_disabled_setting_also_disables_recency_trimming(self):
        deck = {"version": 1, "slides": [{"id": "s1", "name": "x" * 3000}]}
        await self._msg("Question one", role="user")
        await self._msg("", role="assistant", tool_calls=[
            {"id": "d-1", "name": "slide_canvas_write", "arguments": {"content": deck}},
        ])
        await self._msg('{"status": "ok"}', role="tool", tool_call_id="d-1")

        messages = (await self.consumer._load_history(self.thread))["messages"]
        calls = {tc["id"]: tc for m in messages for tc in m.get("tool_calls") or []}
        self.assertEqual(calls["d-1"]["arguments"]["content"], deck)


class SummariseExcludesToolNoiseTests(TransactionTestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="sum@example.com", password="pass")
        self.thread = ChatThread.objects.create(created_by=self.user)

    def _msg(self, content, role="user", tool_call_id=None, tool_calls=None, hidden=False):
        metadata = {"tool_calls": tool_calls} if tool_calls else {}
        return ChatMessage.objects.create(
            thread=self.thread,
            role=role,
            content=content,
            tool_call_id=tool_call_id,
            metadata=metadata,
            is_hidden_from_user=hidden,
            token_count=count_tokens(content),
        )

    def test_tool_messages_excluded_from_summary(self):
        # A checkpoint folds everything before the last 2 user rounds; the tool
        # noise among it is not summarised, but the cutoff still moves past it.
        from chat.history_checkpoint import plan_checkpoint

        self._msg("narrative one", role="user")
        self._msg(
            "", role="assistant", hidden=True,
            tool_calls=[{"id": "c1", "name": "web_search", "arguments": {"query": "x"}}],
        )
        self._msg("TOOL_NOISE_RESULT", role="tool", tool_call_id="c1")
        last_folded = self._msg("narrative two", role="assistant")
        for i in range(2):
            self._msg(f"round {i}", role="user")

        plan = plan_checkpoint(self.thread, keep_rounds=2, force_summary=True)
        self.assertEqual([m.content for m in plan.to_summarise], ["narrative one", "narrative two"])
        self.assertEqual(plan.folded_count, 4)
        self.assertEqual(plan.new_cutoff_id, last_folded.id)
