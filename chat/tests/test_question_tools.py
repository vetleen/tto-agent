"""chat_ask_user_question: validation, image tokens, availability, the
question.asked event, and the pending question restored on reload."""

from __future__ import annotations

import io
import json
from unittest.mock import AsyncMock, MagicMock, patch

from channels.db import database_sync_to_async
from channels.routing import URLRouter
from channels.testing import WebsocketCommunicator
from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase, TransactionTestCase, override_settings

from chat.consumers import ChatConsumer
from chat.models import Asset, ChatMessage, ChatThread
from chat.question_tools import (
    TOOL_NAME,
    AskUserQuestionTool,
    normalize_questions,
    pending_question,
)
from llm.tools.display import tool_end_display
from llm.types.context import RunContext

User = get_user_model()

_IN_MEMORY_STORAGE = override_settings(
    STORAGES={
        "default": {"BACKEND": "django.core.files.storage.InMemoryStorage"},
        "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
    },
)


def _png_bytes(color=(10, 20, 30)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return buf.getvalue()


def _question(**over) -> dict:
    q = {
        "question": "Which one?",
        "header": "Pick",
        "options": [
            {"label": "A", "description": "first"},
            {"label": "B", "description": "second"},
        ],
    }
    q.update(over)
    return q


class NormalizeQuestionsTests(SimpleTestCase):
    def test_shape(self):
        uuid = "0b5c3c6e-1111-4222-8333-444455556666"
        out = normalize_questions({"questions": [_question(
            multi_select=True,
            images=[f"[[image:{uuid}|A comp]]", "junk"],
            options=[
                {"label": " A ", "description": "first", "recommended": True,
                 "image": f"[[image:{uuid.upper()}|]]"},
                {"label": "B"},
            ],
        )]})
        self.assertEqual(out, [{
            "question": "Which one?",
            "header": "Pick",
            "multi_select": True,
            "images": [{"asset_id": uuid, "description": "A comp"}],
            "options": [
                {"label": "A", "description": "first", "recommended": True,
                 "image": {"asset_id": uuid, "description": ""}},
                {"label": "B", "description": "", "recommended": False, "image": None},
            ],
        }])

    def test_garbage_is_skipped_not_raised(self):
        self.assertEqual(normalize_questions(None), [])
        self.assertEqual(normalize_questions({"questions": ["x", None]}), [])
        out = normalize_questions({"questions": [{"options": ["x", {"label": "A"}]}]})
        self.assertEqual(len(out[0]["options"]), 1)


@_IN_MEMORY_STORAGE
class AskUserQuestionToolTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="ask@test.com", password="pass")
        self.thread = ChatThread.objects.create(created_by=self.user)

    def _store(self, thread=None, color=(10, 20, 30)):
        from chat.assets import image_token, store_thread_image

        asset = store_thread_image(
            thread or self.thread, img_bytes=_png_bytes(color), content_type="image/png",
            description="comp", created_by=self.user,
        )
        return asset, image_token(asset.id, "")

    def _ask(self, questions):
        ctx = RunContext.create(user_id=self.user.pk, conversation_id=str(self.thread.id))
        tool = AskUserQuestionTool()
        tool.set_context(ctx)
        return json.loads(tool.invoke({"questions": questions}))

    def test_flags_and_labels(self):
        tool = AskUserQuestionTool()
        self.assertEqual(tool.name, TOOL_NAME)
        self.assertEqual(tool.audience, "main")
        self.assertEqual(tool.section, "chat")
        self.assertIs(tool.ends_turn, True)
        self.assertEqual(tool_end_display(tool, '{"status": "ok"}'), ("Asked you a question", False))
        self.assertEqual(
            tool_end_display(tool, '{"status": "error", "message": "x"}'),
            ("Couldn't ask the question", True),
        )

    def test_description_rules(self):
        desc = AskUserQuestionTool().description
        self.assertIn("only the user can answer", desc)
        self.assertIn("Never use it to ask whether to continue", desc)
        self.assertIn("ends your turn", desc)

    def test_ok(self):
        result = self._ask([_question()])
        self.assertEqual(result["status"], "ok")
        self.assertIn("next message", result["note"])
        self.assertNotIn("questions", result)

    def test_counts(self):
        self.assertEqual(self._ask([])["status"], "error")
        self.assertIn("1-4 questions", self._ask([_question()] * 5)["message"])
        one = self._ask([_question(options=[{"label": "A"}])])
        self.assertIn("2-8 options", one["message"])
        eight = self._ask([_question(options=[{"label": c} for c in "ABCDEFGH"])])
        self.assertEqual(eight["status"], "ok")
        nine = self._ask([_question(options=[{"label": c} for c in "ABCDEFGHI"])])
        self.assertIn("2-8 options (got 9)", nine["message"])

    def test_descriptions_ask_for_four_options_or_fewer(self):
        from chat.question_tools import Question

        self.assertIn("2-8 short options", AskUserQuestionTool().description)
        self.assertIn("no more than four", AskUserQuestionTool().description)
        self.assertIn("no more than 4", Question.model_fields["options"].description)

    def test_long_or_missing_header_is_not_refused(self):
        self.assertEqual(self._ask([_question(header="A much longer header than a tab")])["status"], "ok")
        self.assertEqual(self._ask([_question(header="")])["status"], "ok")
        clipped = normalize_questions({"questions": [_question(header="A much longer header than a tab")]})
        self.assertEqual(clipped[0]["header"], "A much longer heade…")
        self.assertEqual(len(clipped[0]["header"]), 20)

    def test_labels_and_recommended(self):
        r = self._ask([_question(options=[{"label": "A"}, {"label": "a"}])])
        self.assertIn("unique", r["message"])
        r = self._ask([_question(options=[{"label": "A"}, {"label": "Other"}])])
        self.assertIn("'Other'", r["message"])
        r = self._ask([_question(options=[
            {"label": "A", "recommended": True}, {"label": "B", "recommended": True},
        ])])
        self.assertIn("at most one option may be recommended", r["message"])
        self.assertIn("NOT shown", r["message"])

    def test_own_thread_images_are_accepted(self):
        _, t1 = self._store()
        _, t2 = self._store(color=(200, 0, 0))
        result = self._ask([_question(
            images=[t1],
            options=[{"label": "A", "image": t1}, {"label": "B", "image": t2}],
        )])
        self.assertEqual(result["status"], "ok")

    def test_other_thread_mask_and_bad_tokens_are_refused(self):
        other = ChatThread.objects.create(created_by=self.user)
        _, elsewhere = self._store(thread=other)
        r = self._ask([_question(images=[elsewhere])])
        self.assertEqual(r["status"], "error")
        self.assertIn("not an image from this conversation", r["message"])

        mask, mask_token = self._store(color=(1, 2, 3))
        mask.role = Asset.ROLE_MASK
        mask.save(update_fields=["role"])
        r = self._ask([_question(options=[{"label": "A", "image": mask_token}, {"label": "B"}])])
        self.assertEqual(r["status"], "error")
        self.assertIn("no image with this token", r["message"])

        r = self._ask([_question(images=["a picture"])])
        self.assertIn("Not an image token", r["message"])

    def test_image_caps(self):
        _, token = self._store()
        r = self._ask([_question(images=[token] * 5)])
        self.assertIn("at most 4 question images", r["message"])
        many = [_question(images=[token] * 3) for _ in range(3)]
        r = self._ask(many)
        self.assertIn("At most 8 images", r["message"])


class AvailabilityTests(TestCase):
    def test_main_only(self):
        from agent_skills.models import AgentSkill
        from core.preferences import get_preferences

        AgentSkill.objects.all().delete()
        user = User.objects.create_user(email="prefs-ask@test.com", password="pass")
        prefs = get_preferences(user)
        self.assertIn(TOOL_NAME, prefs.allowed_tools)
        self.assertNotIn(TOOL_NAME, prefs.allowed_subagent_tools)


class LoopTurnTests(TransactionTestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="loop-ask@test.com", password="pass")
        self.thread = ChatThread.objects.create(created_by=self.user)

    def _consumer(self):
        c = ChatConsumer()
        c.scope = {"user": self.user}
        c.user = self.user
        c.resolved_prefs = None
        c.data_room_ids = []
        c.active_skill_ids = []
        return c

    async def test_offered_on_a_normal_turn_and_withheld_on_a_loop_turn(self):
        tools, _ = await self._consumer()._resolve_selected_tools(
            is_loop_turn=False, thread_id=str(self.thread.id)
        )
        self.assertIn(TOOL_NAME, tools)
        tools, _ = await self._consumer()._resolve_selected_tools(
            is_loop_turn=True, thread_id=str(self.thread.id)
        )
        self.assertNotIn(TOOL_NAME, tools)


def _ask_round(thread, call_id="q1", result='{"status": "ok"}', questions=None):
    ChatMessage.objects.create(
        thread=thread, role="assistant", content="", is_hidden_from_user=True,
        metadata={"tool_calls": [{
            "id": call_id, "name": TOOL_NAME,
            "arguments": {"questions": questions or [_question()]},
        }]},
    )
    ChatMessage.objects.create(
        thread=thread, role="tool", content=result, tool_call_id=call_id,
        is_hidden_from_user=True,
    )


class PendingQuestionTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="pending@test.com", password="pass")
        self.thread = ChatThread.objects.create(created_by=self.user)
        ChatMessage.objects.create(thread=self.thread, role="user", content="make a deck")

    def test_pending_after_the_ask(self):
        _ask_round(self.thread)
        pending = pending_question(self.thread.id)
        self.assertEqual(pending["tool_call_id"], "q1")
        self.assertEqual(pending["questions"][0]["question"], "Which one?")

    def test_none_without_a_question(self):
        self.assertIsNone(pending_question(self.thread.id))

    def test_failed_call_is_not_pending(self):
        _ask_round(self.thread, result='{"status": "error", "message": "x"}')
        self.assertIsNone(pending_question(self.thread.id))

    def test_cleared_by_a_visible_user_message(self):
        _ask_round(self.thread)
        ChatMessage.objects.create(thread=self.thread, role="user", content="Which one?\n→ A")
        self.assertIsNone(pending_question(self.thread.id))

    def test_cleared_by_a_later_visible_reply(self):
        _ask_round(self.thread)
        ChatMessage.objects.create(thread=self.thread, role="assistant", content="Never mind.")
        self.assertIsNone(pending_question(self.thread.id))

    def test_hidden_notice_does_not_clear_it(self):
        _ask_round(self.thread)
        ChatMessage.objects.create(
            thread=self.thread, role="user", content="[Sub-agent result: …]",
            is_hidden_from_user=True,
        )
        self.assertEqual(pending_question(self.thread.id)["tool_call_id"], "q1")

    def test_latest_question_wins(self):
        _ask_round(self.thread, call_id="q1")
        _ask_round(self.thread, call_id="q2", questions=[_question(question="Second?")])
        pending = pending_question(self.thread.id)
        self.assertEqual(pending["tool_call_id"], "q2")
        self.assertEqual(pending["questions"][0]["question"], "Second?")


def _app():
    from chat.routing import websocket_urlpatterns

    return URLRouter(websocket_urlpatterns)


@override_settings(CHANNEL_LAYERS={"default": {"BACKEND": "channels.layers.InMemoryChannelLayer"}})
class ConsumerQuestionTests(TransactionTestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="ask-consumer@test.com", password="pass")
        from guardrails.service import GuardrailVerdict

        gr = patch(
            "guardrails.service.run_classifier_pipeline",
            new_callable=AsyncMock, return_value=GuardrailVerdict(action="allow"),
        )
        gr.start()
        self.addCleanup(gr.stop)

    async def _connect(self):
        comm = WebsocketCommunicator(_app(), "/ws/chat/")
        comm.scope["user"] = self.user
        connected, _ = await comm.connect()
        assert connected
        return comm

    @patch("llm.get_llm_service")
    async def test_question_asked_event_and_persisted_round(self, mock_get_service):
        from llm.types.streaming import StreamEvent

        args = {"questions": [_question()]}
        events = [
            StreamEvent(event_type="message_start", data={}, sequence=0, run_id="r1"),
            StreamEvent(event_type="tool_start", data={
                "tool_call_id": "q1", "tool_name": TOOL_NAME, "arguments": args,
            }, sequence=1, run_id="r1"),
            StreamEvent(event_type="tool_end", data={
                "tool_call_id": "q1", "tool_name": TOOL_NAME,
                "result": json.dumps({"status": "ok", "note": "n"}),
            }, sequence=2, run_id="r1"),
            StreamEvent(event_type="message_end", data={}, sequence=3, run_id="r1"),
        ]
        service = MagicMock()

        async def astream(*a, **kw):
            for e in events:
                yield e

        service.astream = astream
        mock_get_service.return_value = service

        comm = await self._connect()
        await comm.send_json_to({"type": "chat.message", "content": "Make me a deck"})
        asked = None
        thread_id = None
        for _ in range(30):
            resp = await comm.receive_json_from(timeout=10)
            if resp.get("event_type") == "thread.created":
                thread_id = resp["thread_id"]
            if resp.get("event_type") == "question.asked":
                asked = resp
            if resp.get("event_type") == "message_end":
                break
        self.assertIsNotNone(asked)
        self.assertEqual(asked["tool_call_id"], "q1")
        self.assertEqual(asked["questions"], normalize_questions(args))

        @database_sync_to_async
        def rows():
            return list(ChatMessage.objects.order_by("created_at").values_list(
                "role", "is_hidden_from_user", "content",
            ))

        import asyncio

        for _ in range(20):
            got = await rows()
            if len(got) >= 3:
                break
            await asyncio.sleep(0.1)
        # user, hidden tool-call row, tool result — and no empty assistant reply.
        self.assertEqual([(r, h) for r, h, _ in got], [
            ("user", False), ("assistant", True), ("tool", True),
        ])

        # Reloading the thread brings the question back.
        await comm.send_json_to({"type": "chat.load_thread", "thread_id": thread_id})
        for _ in range(20):
            resp = await comm.receive_json_from(timeout=10)
            if resp.get("event_type") == "thread.loaded":
                break
        self.assertEqual(resp["pending_question"]["tool_call_id"], "q1")
        await comm.disconnect()
