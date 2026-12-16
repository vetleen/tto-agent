"""Lightweight regression tests for the slide-deck consumer + skill wiring."""

from __future__ import annotations

import json
import uuid
from unittest import mock

from asgiref.sync import async_to_sync
from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TransactionTestCase, override_settings


class SlidesUpdatedToolsMembershipTests(SimpleTestCase):
    def test_deck_mutating_tools_are_listed(self):
        """Any deck-mutating tool MUST be in SLIDES_UPDATED_TOOLS or its deck never
        refreshes in the UI (mirror of the CANVAS_UPDATED_TOOLS assertion)."""
        from chat.consumers import SLIDES_UPDATED_TOOLS

        for name in ("slides_create_deck", "slide_canvas_write", "slide_canvas_edit", "slides_add_slide",
                     "slides_set_theme", "skill_resource_load"):
            self.assertIn(name, SLIDES_UPDATED_TOOLS)

    def test_skill_resource_load_still_refreshes_canvases(self):
        # target="canvas" returns canvas_id — it must stay a canvas-mutating tool too.
        from chat.consumers import CANVAS_UPDATED_TOOLS

        self.assertIn("skill_resource_load", CANVAS_UPDATED_TOOLS)


class SkillWiringTests(SimpleTestCase):
    def test_skill_tools_registered_and_audience_compatible(self):
        from agent_skills.seed_skills.slide_deck_tools import SLIDE_DECK_TOOLS
        from llm.tools import get_tool_registry

        reg = get_tool_registry()
        for name in SLIDE_DECK_TOOLS["tool_names"]:
            tool = reg.get_tool(name)
            self.assertIsNotNone(tool, f"{name} not registered")
            self.assertEqual(tool.section, "skills", name)
            self.assertIn(tool.audience, ("main", "shared"), name)

    def test_skill_in_system_seed_list(self):
        from agent_skills.seed_skills import SYSTEM_SKILLS

        slugs = {s["slug"] for s in SYSTEM_SKILLS}
        self.assertIn("slide_deck_tools", slugs)

    def test_skill_advertises_every_shape_box_chart_and_icon(self):
        """What the model is told exists is generated from the code, so nothing
        drawable is hidden and nothing advertised is rejected. Icons (~2,200
        Lucide) aren't listed: the skill points at slides_icon_search."""
        from agent_skills.seed_skills.slide_deck_tools import SLIDE_DECK_TOOLS
        from chat.slides.icons import resolve_icon_name
        from chat.slides.schema import CHART_KINDS, SHAPE_NAMES
        from chat.slides.theme import WILFRED_BASE_THEME

        text = SLIDE_DECK_TOOLS["instructions"]
        self.assertNotIn("__", text.replace("__init__", ""))  # every placeholder filled
        for name in [*SHAPE_NAMES, *CHART_KINDS, *WILFRED_BASE_THEME["boxes"]]:
            self.assertIn(name, text, name)
        self.assertIn("Lucide", text)
        self.assertIn("slides_icon_search", text)
        self.assertIn("slides_icon_search", SLIDE_DECK_TOOLS["tool_names"])
        for example in ("flask-conical", "dna", "users", "trending-up", "handshake"):
            self.assertIsNotNone(resolve_icon_name(example), example)  # advertised names exist
        # pptx-only presets are gone from the shape list.
        shapes_line = next(l for l in text.splitlines() if "`shape` must be one of" in l)
        for gone in ("cloud", "callout", "lightning"):
            self.assertNotIn(gone, shapes_line)

    def test_skill_carries_the_retired_layouts_as_recipes(self):
        from agent_skills.seed_skills.slide_deck_tools import SLIDE_DECK_TOOLS

        text = SLIDE_DECK_TOOLS["instructions"]
        self.assertIn("x=48/254/460/666", text)            # process chevrons
        self.assertIn("x=352 y=179 w=256 h=256", text)      # cycle ring
        self.assertIn("x1=48 y1=256 x2=912 y2=256", text)   # timeline rule
        self.assertIn("(264,140) (552,140) (264,296) (552,296)", text)  # 2×2 tiles
        self.assertIn("x=210 y=150 w=560 h=330", text)      # ecosystem network
        self.assertIn('"col_widths":[312,276,276]', text)   # the table example
        self.assertIn("shape_shadow", text)                 # the deck-wide shadow switch
        for layout_ref in ("`matrix_2x2` layout", "`ecosystem` layout", "`process` (chevrons)",
                           "`table` layout", "`cycle` layout"):
            self.assertNotIn(layout_ref, text)


@override_settings(
    CHANNEL_LAYERS={"default": {"BACKEND": "channels.layers.InMemoryChannelLayer"}}
)
class DeckOutlinePreambleTests(TransactionTestCase):
    """The turn preamble carries the active deck's outline — never its JSON —
    and the tool loop gets no deck block (the agent reads slides on demand)."""

    def setUp(self):
        from chat.models import ChatThread, SlideSet
        from guardrails.service import GuardrailVerdict

        User = get_user_model()
        self.user = User.objects.create_user(
            email=f"wb+{uuid.uuid4().hex[:6]}@ex.com", password="x"
        )
        self.thread = ChatThread.objects.create(created_by=self.user, title="t")
        self.deck = SlideSet.objects.create(
            thread=self.thread, title="Deck", is_active=True,
            content={"version": 1, "size": {"w": 960, "h": 540}, "slides": [
                {"id": "s1", "name": "A", "elements": []},
            ]},
        )
        gr = mock.patch(
            "guardrails.service.run_classifier_pipeline",
            new_callable=mock.AsyncMock,
            return_value=GuardrailVerdict(action="allow"),
        )
        gr.start()
        self.addCleanup(gr.stop)

    async def test_turn_preamble_carries_the_outline_not_the_deck_json(self):
        import asyncio

        from channels.routing import URLRouter
        from channels.testing import WebsocketCommunicator

        from chat.routing import websocket_urlpatterns

        captured = []

        async def fake_astream(pipeline_id, request, **kw):
            captured.append(request)
            return
            yield  # async generator

        service = mock.MagicMock()
        service.astream = fake_astream
        with mock.patch("llm.get_llm_service", return_value=service):
            communicator = WebsocketCommunicator(URLRouter(websocket_urlpatterns), "/ws/chat/")
            communicator.scope["user"] = self.user
            connected, _ = await communicator.connect()
            self.assertTrue(connected)
            await communicator.send_json_to({
                "type": "chat.message", "content": "hi", "thread_id": str(self.thread.id),
            })
            for _ in range(100):
                if captured:
                    break
                await asyncio.sleep(0.1)
            await communicator.disconnect()

        self.assertEqual(len(captured), 1)
        self.assertFalse(hasattr(captured[0].context, "deck_block_provider"))
        last_user = [m for m in captured[0].messages if m.role == "user"][-1]
        text = last_user.content if isinstance(last_user.content, str) else json.dumps(last_user.content)
        self.assertIn('# Active Slide Deck: "Deck" (1 slide,', text)
        self.assertIn('1. s1  custom  "A"', text)
        self.assertIn("slides_read", text)
        self.assertNotIn('"elements"', text)  # no deck JSON in the prompt


class SetThemeHandlerTests(TransactionTestCase):
    """Exercise the ``chat.slides_set_theme`` handler end-to-end (DB writes +
    the outgoing ``slidedeck.updated`` event), with the Celery dispatch mocked."""

    def setUp(self):
        from chat.models import ChatThread, SlideSet

        User = get_user_model()
        self.user = User.objects.create_user(
            email=f"th+{uuid.uuid4().hex[:6]}@ex.com", password="x"
        )
        self.thread = ChatThread.objects.create(created_by=self.user, title="t")
        self.deck = SlideSet.objects.create(
            thread=self.thread, title="Deck",
            content={"version": 1, "size": {"w": 960, "h": 540}, "slides": [
                {"id": "s1", "name": "A", "elements": []},
                {"id": "s2", "name": "B", "elements": []},
            ]},
        )

    def _run_handler(self, theme_name):
        """Instantiate the consumer, call the handler, return the sent events."""
        from chat.consumers import ChatConsumer

        consumer = ChatConsumer()
        consumer.user = self.user
        sent = []

        async def _capture(text_data=None, **_kw):
            sent.append(json.loads(text_data))

        consumer.send = _capture
        with mock.patch("chat.tasks.render_deck_task.delay") as m_delay:
            m_delay.return_value = mock.Mock(id="task-123")
            async_to_sync(consumer._handle_slides_set_theme)({
                "thread_id": str(self.thread.pk),
                "deck_id": str(self.deck.pk),
                "theme": theme_name,
            })
        return sent, m_delay

    def test_applies_preset_and_emits_update(self):
        from chat.slides import theme as theme_mod

        sent, m_delay = self._run_handler("slate")
        self.deck.refresh_from_db()
        # The deck's theme override now carries the preset's full palette + provenance.
        th = self.deck.content["theme"]
        self.assertEqual(th["colors"]["dk1"], "#1E293B")  # slate body colour
        self.assertEqual(th["_theme_id"], "slate")
        # A render run was dispatched (all slides re-render on a theme change).
        m_delay.assert_called_once()
        # The client is told every slide changed so the filmstrip shimmers.
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["event_type"], "slidedeck.updated")
        self.assertEqual(sorted(sent[0]["changed_slide_ids"]), ["s1", "s2"])

    def test_checkpoint_is_recorded(self):
        from chat.models import SlideSetCheckpoint

        before = SlideSetCheckpoint.objects.filter(slide_set=self.deck).count()
        self._run_handler("ocean")
        after = SlideSetCheckpoint.objects.filter(slide_set=self.deck).count()
        self.assertEqual(after, before + 1)

    def test_unknown_theme_is_a_noop(self):
        sent, m_delay = self._run_handler("not-a-real-theme")
        self.deck.refresh_from_db()
        # No override applied, no render dispatched, no event sent.
        self.assertNotIn("theme", self.deck.content)
        m_delay.assert_not_called()
        self.assertEqual(sent, [])

    def test_foreign_deck_is_rejected(self):
        # A deck the requesting user doesn't own must not be mutated.
        other = get_user_model().objects.create_user(
            email=f"o+{uuid.uuid4().hex[:6]}@ex.com", password="x"
        )
        from chat.consumers import ChatConsumer

        consumer = ChatConsumer()
        consumer.user = other
        sent = []

        async def _capture(text_data=None, **_kw):
            sent.append(json.loads(text_data))

        consumer.send = _capture
        with mock.patch("chat.tasks.render_deck_task.delay") as m_delay:
            async_to_sync(consumer._handle_slides_set_theme)({
                "thread_id": str(self.thread.pk),
                "deck_id": str(self.deck.pk),
                "theme": "slate",
            })
        self.deck.refresh_from_db()
        self.assertNotIn("theme", self.deck.content)
        m_delay.assert_not_called()
        self.assertEqual(sent, [])


class RerenderHandlerTests(TransactionTestCase):
    """Exercise ``chat.slides_rerender``: it must blank the per-slide render
    cache (else the run is a cache no-op), dispatch a full USER_PREVIEW run,
    and tell the client every slide changed."""

    def setUp(self):
        from chat.models import ChatThread, SlideSet

        User = get_user_model()
        self.user = User.objects.create_user(
            email=f"rr+{uuid.uuid4().hex[:6]}@ex.com", password="x"
        )
        self.thread = ChatThread.objects.create(created_by=self.user, title="t")
        self.deck = SlideSet.objects.create(
            thread=self.thread, title="Deck",
            content={"version": 1, "size": {"w": 960, "h": 540}, "slides": [
                {"id": "s1", "name": "A", "elements": []},
                {"id": "s2", "name": "B", "elements": []},
            ]},
        )

    def _run_handler(self, user=None):
        from chat.consumers import ChatConsumer

        consumer = ChatConsumer()
        consumer.user = user or self.user
        sent = []

        async def _capture(text_data=None, **_kw):
            sent.append(json.loads(text_data))

        consumer.send = _capture
        with mock.patch("chat.tasks.render_deck_task.delay") as m_delay:
            m_delay.return_value = mock.Mock(id="task-123")
            async_to_sync(consumer._handle_slides_rerender)({
                "thread_id": str(self.thread.pk),
                "deck_id": str(self.deck.pk),
            })
        return sent, m_delay

    def test_blanks_cache_and_dispatches_full_run(self):
        from chat.models import SlideRender, SlideRenderRun

        SlideRender.objects.create(slide_set=self.deck, slide_id="s1", content_hash="aaa")
        SlideRender.objects.create(slide_set=self.deck, slide_id="s2", content_hash="bbb")
        sent, m_delay = self._run_handler()
        # Cached hashes blanked so every slide counts as dirty for this run.
        hashes = set(
            SlideRender.objects.filter(slide_set=self.deck)
            .values_list("content_hash", flat=True)
        )
        self.assertEqual(hashes, {""})
        m_delay.assert_called_once()
        run = SlideRenderRun.objects.get(slide_set=self.deck)
        self.assertEqual(run.purpose, SlideRenderRun.Purpose.USER_PREVIEW)
        self.assertEqual(run.slide_ids, [])
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["event_type"], "slidedeck.updated")
        self.assertEqual(sorted(sent[0]["changed_slide_ids"]), ["s1", "s2"])

    def test_foreign_deck_is_rejected(self):
        from chat.models import SlideRender

        other = get_user_model().objects.create_user(
            email=f"o+{uuid.uuid4().hex[:6]}@ex.com", password="x"
        )
        SlideRender.objects.create(slide_set=self.deck, slide_id="s1", content_hash="aaa")
        sent, m_delay = self._run_handler(user=other)
        m_delay.assert_not_called()
        self.assertEqual(sent, [])
        # The cache must be untouched for a deck the requester doesn't own.
        row = SlideRender.objects.get(slide_set=self.deck, slide_id="s1")
        self.assertEqual(row.content_hash, "aaa")

    def test_enqueue_failure_reports_render_failed(self):
        from chat.consumers import ChatConsumer
        from chat.models import SlideRenderRun

        consumer = ChatConsumer()
        consumer.user = self.user
        sent = []

        async def _capture(text_data=None, **_kw):
            sent.append(json.loads(text_data))

        consumer.send = _capture
        with mock.patch(
            "chat.tasks.render_deck_task.delay", side_effect=RuntimeError("broker down")
        ):
            async_to_sync(consumer._handle_slides_rerender)({
                "thread_id": str(self.thread.pk),
                "deck_id": str(self.deck.pk),
            })
        run = SlideRenderRun.objects.get(slide_set=self.deck)
        self.assertEqual(run.status, SlideRenderRun.Status.FAILED)
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["event_type"], "slidedeck.render_failed")
        self.assertEqual(sent[0]["purpose"], "user_preview")


class MidTurnRenderDispatchTests(TransactionTestCase):
    """Slides render as the agent writes them: each deck tool's result queues a
    USER_PREVIEW run, coalesced while one is still waiting to start."""

    def setUp(self):
        from chat.models import ChatThread, SlideSet

        user = get_user_model().objects.create_user(email=f"mt+{uuid.uuid4().hex[:6]}@ex.com", password="x")
        self.thread = ChatThread.objects.create(created_by=user, title="t")
        self.deck = SlideSet.objects.create(
            thread=self.thread, title="Deck",
            content={"version": 1, "slides": [{"id": "s1", "name": "A", "elements": []}]},
        )

    def _dispatch(self, **kw):
        from chat.consumers import ChatConsumer

        with mock.patch("chat.tasks.render_deck_task.delay", return_value=mock.Mock(id="t")) as m_delay:
            async_to_sync(ChatConsumer()._dispatch_deck_previews)([str(self.deck.pk)], **kw)
        return m_delay.call_count

    def test_coalesces_while_a_run_waits_but_not_once_it_started(self):
        from chat.models import SlideRenderRun

        self.assertEqual(self._dispatch(coalesce=True), 1)
        self.assertEqual(self._dispatch(coalesce=True), 0)  # the pending run will see this write
        SlideRenderRun.objects.filter(slide_set=self.deck).update(status=SlideRenderRun.Status.RUNNING)
        self.assertEqual(self._dispatch(coalesce=True), 1)  # it may have read the deck already
        # The turn-end catch-all never coalesces.
        self.assertEqual(self._dispatch(), 1)

    def test_a_stale_pending_run_does_not_block(self):
        from datetime import timedelta

        from django.utils import timezone

        from chat.models import SlideRenderRun

        self._dispatch(coalesce=True)
        SlideRenderRun.objects.filter(slide_set=self.deck).update(created_at=timezone.now() - timedelta(hours=1))
        self.assertEqual(self._dispatch(coalesce=True), 1)


class SlidesOpenOwnershipTests(TransactionTestCase):
    """`chat.slides_open` must not leak another user's active deck for a guessed
    thread_id (the deck_id-omitted path used to skip the ownership check)."""

    def setUp(self):
        from chat.models import ChatThread, SlideSet

        User = get_user_model()
        self.owner = User.objects.create_user(email=f"own+{uuid.uuid4().hex[:6]}@ex.com", password="x")
        self.thread = ChatThread.objects.create(created_by=self.owner, title="t")
        self.deck = SlideSet.objects.create(
            thread=self.thread, title="Secret Deck", is_active=True,
            content={"version": 1, "size": {"w": 960, "h": 540},
                     "slides": [{"id": "s1", "name": "Confidential", "elements": []}]},
        )

    def _open(self, user):
        from chat.consumers import ChatConsumer

        consumer = ChatConsumer()
        consumer.user = user
        sent = []

        async def _capture(text_data=None, **_kw):
            sent.append(json.loads(text_data))

        consumer.send = _capture
        # deck_id omitted => the active-deck path that used to be unscoped.
        async_to_sync(consumer._handle_slides_open)({"thread_id": str(self.thread.pk)})
        return sent

    def test_owner_sees_active_deck(self):
        sent = self._open(self.owner)
        self.assertEqual(sent[0]["event_type"], "slidedeck.state")
        self.assertEqual(sent[0]["title"], "Secret Deck")

    def test_foreign_user_gets_closed_not_deck(self):
        other = get_user_model().objects.create_user(email=f"att+{uuid.uuid4().hex[:6]}@ex.com", password="x")
        sent = self._open(other)
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["event_type"], "slidedeck.closed")
        # No deck data may leak to a non-owner.
        self.assertNotIn("title", sent[0])
        self.assertNotIn("slides", sent[0])


class RestoredDeckEventTests(TransactionTestCase):
    """A slides_restore_deck result switches the panel with the same
    slidedeck.state the UI's own restore sends (ChatConsumer._restored_deck_event)."""

    def setUp(self):
        from chat.models import ChatThread, SlideSet

        User = get_user_model()
        self.owner = User.objects.create_user(email=f"rs+{uuid.uuid4().hex[:6]}@ex.com", password="x")
        self.thread = ChatThread.objects.create(created_by=self.owner, title="t")
        self.deck = SlideSet.objects.create(
            thread=self.thread, title="Back Again", is_active=True,
            content={"version": 1, "size": {"w": 960, "h": 540},
                     "slides": [{"id": "s1", "name": "One", "elements": []}]},
        )

    def _event(self, user, result):
        from chat.consumers import ChatConsumer

        consumer = ChatConsumer()
        consumer.user = user
        return consumer._restored_deck_event(str(self.thread.pk), result)

    def test_restore_result_becomes_slidedeck_state(self):
        ev = self._event(self.owner, {"status": "ok", "restored": True, "deck_id": str(self.deck.pk)})
        self.assertEqual(ev["event_type"], "slidedeck.state")
        self.assertEqual(ev["deck_id"], str(self.deck.pk))
        self.assertEqual(ev["title"], "Back Again")
        self.assertEqual([s["slide_id"] for s in ev["slides"]], ["s1"])

    def test_listing_or_error_results_send_nothing(self):
        self.assertIsNone(self._event(self.owner, {"status": "ok", "deleted_decks": []}))
        self.assertIsNone(self._event(self.owner, {"status": "error", "message": "x"}))

    def test_foreign_user_gets_nothing(self):
        other = get_user_model().objects.create_user(email=f"rx+{uuid.uuid4().hex[:6]}@ex.com", password="x")
        self.assertIsNone(self._event(other, {"status": "ok", "restored": True, "deck_id": str(self.deck.pk)}))


class ServiceRobustnessTests(TransactionTestCase):
    """Edge cases in chat.slides.service that would otherwise raise IntegrityError."""

    def setUp(self):
        from chat.models import ChatThread
        User = get_user_model()
        self.user = User.objects.create_user(email=f"sv+{uuid.uuid4().hex[:6]}@ex.com", password="x")
        self.thread = ChatThread.objects.create(created_by=self.user, title="t")

    def test_restore_disambiguates_a_taken_title(self):
        # Soft-delete 'Foo', create a new live 'Foo', then restore the old one:
        # the restore must not violate the (thread,title) unique constraint.
        from chat.models import SlideSet
        from chat.slides import service

        c = {"version": 1, "size": {"w": 960, "h": 540}, "slides": []}
        old = SlideSet.objects.create(thread=self.thread, title="Foo", content=c)
        service.soft_delete_deck(str(self.thread.pk), old)
        SlideSet.objects.create(thread=self.thread, title="Foo", content=c)  # new live 'Foo'

        service.restore_deck(str(self.thread.pk), old)  # must not raise
        old.refresh_from_db()
        self.assertIsNone(old.deleted_at)
        self.assertNotEqual(old.title, "Foo")           # disambiguated
        self.assertTrue(old.title.startswith("Foo ("))


class UserCustomThemeHandlerTests(TransactionTestCase):
    """Save / delete / apply a user's custom slide theme via the consumer."""

    def setUp(self):
        from chat.models import ChatThread, SlideSet

        User = get_user_model()
        self.user = User.objects.create_user(
            email=f"uc+{uuid.uuid4().hex[:6]}@ex.com", password="x"
        )
        self.thread = ChatThread.objects.create(created_by=self.user, title="t")
        self.deck = SlideSet.objects.create(
            thread=self.thread, title="Deck",
            content={"version": 1, "size": {"w": 960, "h": 540},
                     "slides": [{"id": "s1", "name": "A", "elements": []}]},
        )

    def _consumer(self):
        from chat.consumers import ChatConsumer

        consumer = ChatConsumer()
        consumer.user = self.user
        sent = []

        async def _capture(text_data=None, **_kw):
            sent.append(json.loads(text_data))

        consumer.send = _capture
        return consumer, sent

    def _valid_theme(self):
        return {"label": "Acme brand", "base": "slate",
                "colors": {"accent1": "#123456", "dk2": "#223344", "lt1": "#FFFFFF"}}

    def test_save_persists_and_returns_swatch(self):
        from chat.slides import theme as theme_mod

        consumer, sent = self._consumer()
        async_to_sync(consumer._handle_slides_save_theme)({"theme": self._valid_theme()})

        saved = theme_mod.user_slide_themes(self.user)
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["label"], "Acme brand")
        self.assertTrue(saved[0]["id"].startswith("c"))
        # The client is handed the refreshed swatch list.
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["event_type"], "slidedeck.user_themes")
        self.assertEqual(sent[0]["themes"][0]["label"], "Acme brand")

    def test_save_invalid_reports_error_and_saves_nothing(self):
        from chat.slides import theme as theme_mod

        consumer, sent = self._consumer()
        async_to_sync(consumer._handle_slides_save_theme)(
            {"theme": {"label": "", "base": "slate", "colors": {}}}
        )
        self.assertEqual(theme_mod.user_slide_themes(self.user), [])
        self.assertEqual(sent[0]["event_type"], "slidedeck.user_themes")
        self.assertTrue(sent[0].get("error"))

    def test_apply_custom_theme_to_deck(self):
        from chat.slides import theme as theme_mod

        consumer, _ = self._consumer()
        async_to_sync(consumer._handle_slides_save_theme)({"theme": self._valid_theme()})
        tid = theme_mod.user_slide_themes(self.user)[0]["id"]

        consumer2, sent = self._consumer()
        with mock.patch("chat.tasks.render_deck_task.delay") as m_delay:
            m_delay.return_value = mock.Mock(id="t")
            async_to_sync(consumer2._handle_slides_set_theme)({
                "thread_id": str(self.thread.pk),
                "deck_id": str(self.deck.pk),
                "theme": tid,
            })
        self.deck.refresh_from_db()
        self.assertEqual(self.deck.content["theme"]["colors"]["accent1"], "#123456")
        m_delay.assert_called_once()
        self.assertEqual(sent[0]["event_type"], "slidedeck.updated")

    def test_delete_removes_theme(self):
        from chat.slides import theme as theme_mod

        consumer, _ = self._consumer()
        async_to_sync(consumer._handle_slides_save_theme)({"theme": self._valid_theme()})
        tid = theme_mod.user_slide_themes(self.user)[0]["id"]

        consumer2, sent = self._consumer()
        async_to_sync(consumer2._handle_slides_delete_theme)({"theme_id": tid})
        self.assertEqual(theme_mod.user_slide_themes(self.user), [])
        self.assertEqual(sent[0]["event_type"], "slidedeck.user_themes")
        self.assertEqual(sent[0]["themes"], [])

    def test_cap_enforced(self):
        from chat.slides import theme as theme_mod

        consumer, _ = self._consumer()
        for i in range(theme_mod.MAX_USER_SLIDE_THEMES + 3):
            t = self._valid_theme()
            t["label"] = f"T{i}"
            async_to_sync(consumer._handle_slides_save_theme)({"theme": t})
        self.assertLessEqual(
            len(theme_mod.user_slide_themes(self.user)), theme_mod.MAX_USER_SLIDE_THEMES
        )
