"""WebSocket consumer for chat with LLM streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from dataclasses import dataclass, field

from autobahn.exception import Disconnected
from channels.db import database_sync_to_async
from channels.generic.websocket import AsyncWebsocketConsumer

from chat import thread_turn_lease, turn_gate
from chat.assistant_replay import build_assistant_replay, replay_metadata_for
from chat.history_checkpoint import HistoryTooLarge, history_too_large_message
from core.observability import sentry_scope
from core.redis_errors import REDIS_BLIP as _REDIS_BLIP
from core.redis_errors import log_broadcast_failure

logger = logging.getLogger(__name__)


@dataclass
class _TurnState:
    """Per-turn state shared between a turn's stream task and its guardrail task.

    Each chat turn gets a fresh instance so a superseded turn's guardrail
    pipeline (which may still be running) can never intercept or redact a
    later turn — it only ever acts on its own state and its own user message.
    """

    cancel_event: threading.Event
    stream_finished: asyncio.Event
    # The gate granted this turn a slot, so the model may be working on it. A
    # disconnect then lets the turn finish detached; a turn still waiting in
    # line is dropped instead (nothing generated, no place held for nobody).
    slot_held: bool = False
    user_message_id: object | None = None  # pk of the user message this turn guards
    guardrail_task: asyncio.Task | None = None
    guardrail_intercepted: bool = False
    guardrail_redacted: bool = False
    warn_verdict: object | None = None
    modified_canvas_ids: set = field(default_factory=set)
    modified_slide_set_ids: set = field(default_factory=set)
    # Undelivered sub-agent outcomes (run ids, str) that existed when this
    # turn's history was loaded and so were replayed into its prompt. Persisting
    # the final assistant message marks them delivered
    # (_mark_subagents_delivered) — per run, so an outcome that lands mid-turn
    # is not swept up by this turn's reply and still seeds its own continuation.
    pending_subagent_run_ids: list = field(default_factory=list)
    # Attachments the user sent with this message (str ids). The streaming task
    # holds the turn until their worker-side processing finishes
    # (_wait_for_attachments); ids still PENDING when the hold times out land in
    # attachments_not_ready so their markers say "still processing".
    attachment_ids: list = field(default_factory=list)
    attachments_not_ready: set = field(default_factory=set)
    # Automatic model choice: the turn's chat.auto_model.RouteDecision, once
    # routed (logged on the turn's LLMCallLog and shown under the reply).
    auto_route: object | None = None
    # The pipeline's single final ``message_end`` was handled: the browser has
    # the whole answer and re-enables the composer on it. Set BEFORE that event
    # is forwarded, so a follow-up message can never see a delivered answer
    # without this flag.
    answer_delivered: bool = False
    # The final reply row (+ its sub-agent delivery marks) is saved, or there is
    # nothing to save. Set in _stream_response right after the save and again
    # in its ``finally``. A follow-up that arrives after answer_delivered waits
    # on this before cancelling the turn (_await_reply_persisted) — NOT on
    # stream_finished, which only fires after the LLMCallLog write.
    reply_persisted: asyncio.Event = field(default_factory=asyncio.Event)
    # This turn's per-thread lease (chat.thread_turn_lease) and the task that
    # keeps it alive; released by _release_thread_turn once the reply is saved.
    thread_lease: object | None = None
    lease_keepalive_task: asyncio.Task | None = None
    # Waiting in the per-user/global gate queue right now (turn.queued with a
    # gate reason). Only such a turn is dropped on disconnect; any other turn
    # answering a saved user message finishes detached, or that message would
    # stay unanswered (a reload during the safety check or the thread wait).
    gate_queued: bool = False


# Seconds between processing-state polls while a turn waits for its attachments
# (patched to ~0 in tests).
_ATTACHMENT_POLL_INTERVAL_S = 1.0


def _attachment_progress_summary(pending) -> dict | None:
    """The hold notice's progress: the first still-pending attachment that has a
    live worker stage, as ``{attachment_id, name, stage, current, total}``, else
    None. ``pending`` is ``[(id, filename, progress_dict_or_None)]``."""
    for pk, name, progress in pending:
        if progress and progress.get("stage"):
            return {
                "attachment_id": str(pk),
                "name": name,
                "stage": str(progress.get("stage")),
                "current": int(progress.get("current") or 0),
                "total": int(progress.get("total") or 0),
            }
    return None


def _valid_uuids(values):
    """Keep only well-formed UUID strings from a client-supplied id list.

    A malformed ``attachment_id`` would otherwise be persisted into a message's
    metadata and then raise ValidationError on every later turn's ``id__in`` load
    — permanently bricking the thread.
    """
    import uuid as _uuid

    out = []
    for v in values or []:
        try:
            _uuid.UUID(str(v))
        except (ValueError, TypeError, AttributeError):
            continue
        out.append(str(v))
    return out


def _tool_call_meta_map(messages):
    """Map ``tool_call_id -> (tool_name, arguments)`` from assistant messages'
    stored ``tool_calls`` metadata, so an evicted tool result can be stubbed with
    the exact call that produced it. ``messages`` is a list of ChatMessage."""
    out: dict[str, tuple[str, dict]] = {}
    for m in messages:
        meta = getattr(m, "metadata", None) or {}
        for tc in meta.get("tool_calls") or []:
            cid = tc.get("id")
            if cid:
                out[cid] = (tc.get("name", ""), tc.get("arguments") or {})
    return out


def _tool_stub_boundary(messages, raw_tool_turns):
    """Index into ``messages`` (chronological ChatMessage list) before which
    ``tool``-role results should be stubbed. Everything from the start of the
    most recent ``raw_tool_turns`` user turns onward stays raw; older tool
    results collapse to a re-read stub. Returns 0 (stub nothing) when stubbing is
    disabled (``raw_tool_turns`` < 0) or the window holds too few user turns."""
    if raw_tool_turns is None or raw_tool_turns < 0:
        return 0
    user_indices = [i for i, m in enumerate(messages) if m.role == "user"]
    if len(user_indices) <= raw_tool_turns:
        return 0
    if raw_tool_turns == 0:
        # Keep raw only what follows the last user message (the newest tool tail).
        return user_indices[-1] + 1
    return user_indices[-raw_tool_turns]


# Tool results whose ``status:ok`` + ``canvas_id`` payload should be broadcast to the
# frontend as a ``canvas.updated`` event (creating/refreshing the canvas tab). Any tool
# that creates or mutates a canvas MUST be listed here, or its canvas never appears in
# the UI (regression source: document_open_to_canvas, dropped here in the tool rename).
CANVAS_UPDATED_TOOLS = (
    "canvas_write", "canvas_edit", "document_open_to_canvas",
    "chat_attachment_open_to_canvas", "canvas_paste_user_text",
    "skill_field_load", "skill_resource_load", "canvas_from_subagent_report",
)

# Slide-deck tools whose status:ok + deck_id payload should refresh the deck
# panel (a lightweight slidedeck.updated; the rendered images arrive later via
# slidedeck.rendered). Any deck-mutating tool MUST be listed here or its deck
# never refreshes in the UI (asserted by chat/tests/test_slides_consumer.py).
# skill_resource_load is in both lists: it returns canvas_id (text) OR deck_id
# (target="deck"), and each branch below only fires on its own id.
SLIDES_UPDATED_TOOLS = (
    "slides_create_deck", "slide_canvas_write", "slide_canvas_edit", "slides_add_slide",
    "slides_write_slide", "slides_move_slides", "slides_delete_slides", "slides_duplicate_slide",
    "slides_set_theme", "skill_resource_load",
)

MAX_HISTORY_TOKENS = 20_000  # legacy default; overridden by dynamic budget when model is known
OVERLAP_TOKENS = 2_000  # legacy default; overridden by dynamic budget when model is known

# Follows the [Attached: #N …] markers on the message that carried the files
# (pointer-only attachments, ChatConsumer._enrich_with_attachments).
ATTACHMENT_POINTER_NOTE = (
    "(The user attached the file(s) above to this message. Their content is not "
    "included here: view each with chat_attachment_view (by number) before you answer.)"
)

# Max characters accepted in a single user chat message. Generous (~18-19k tokens);
# bounds the per-message cost of the guardrail heuristic/classifier and the LLM call.
# Enforced authoritatively here in the consumer and also client-side in chat.html.
MESSAGE_MAX_CHARS = 75_000


def _skill_scan_refusal_reason(scan_state: str | None) -> str:
    """User-facing reason a skill was refused by the safety-scan gate
    (``_validate_skills``), phrased to complete "“<name>” wasn’t attached — …"."""
    if scan_state == "pending":
        return "its safety scan is still running. Try again in a moment."
    if scan_state == "blocked":
        return "it was blocked by the safety scan. Fix it on the Skills page."
    return "it hasn’t passed a safety scan yet. Enable it on the Skills page (that runs the scan)."


def _skill_requires_refusal_reason(required_slug: str) -> str:
    """User-facing reason a skill was refused because a skill it requires (a
    toolkit, usually) isn't available to this user; same phrasing contract as
    :func:`_skill_scan_refusal_reason`."""
    from agent_skills.models import AgentSkill

    name = (
        AgentSkill.objects.filter(slug=required_slug, deleted_at__isnull=True)
        .order_by("level").values_list("name", flat=True).first()
    ) or required_slug
    return (
        f"it requires “{name}”, which isn’t available to you (disabled by you or "
        "your organization). Enable it on the Skills page."
    )


def _is_retired_model_id(model_id: object) -> bool:
    """Whether *model_id* is a retired ID that forwards to a live model."""
    from llm.model_registry import canonical_model_id

    if not isinstance(model_id, str) or not model_id:
        return False
    canonical = canonical_model_id(model_id)
    return canonical is not None and canonical.split("/", 1)[-1] != model_id.split("/", 1)[-1]


def _resolve_reasoning_level(model: str | None, requested: object) -> str | None:
    """Apply a model's default or reject a level that its API cannot accept."""
    if not model:
        return None
    from llm.model_registry import get_model_info

    info = get_model_info(model)
    if info is None or not info.reasoning_levels:
        if requested in (None, "", "off", "none"):
            return None
        raise ValueError(f"{model} does not support configurable reasoning")
    if requested in (None, ""):
        return info.default_reasoning_level
    if not isinstance(requested, str) or requested not in info.reasoning_levels:
        allowed = ", ".join(info.reasoning_levels)
        raise ValueError(
            f"Reasoning level '{requested}' is not available for {info.display_name}. "
            f"Choose one of: {allowed}."
        )
    return requested


def _prepend_preamble_to_last_user_message(messages, preamble: str) -> None:
    """Splice ``preamble`` onto the last user message in ``messages`` in place.

    ``preamble`` carries the per-turn context + delimiter assembled by
    ``chat.prompts.build_last_message_preamble``; this function only owns the
    message-list mechanics (which the prompt layer shouldn't know about): find
    the last user message, and add the preamble as a leading text block for
    multimodal (list) content or a string prefix otherwise. No-op when
    ``preamble`` is empty. The system message (index 0) is never touched.
    """
    if not preamble:
        return
    from llm.core.langchain_utils import TURN_ANCHOR_KEY

    for i in range(len(messages) - 1, 0, -1):
        if messages[i].role == "user":
            original = messages[i].content
            # The anchor flag lets the Anthropic adapter place its history
            # cache breakpoints just before this message (whose form changes
            # next turn, when the preamble is gone).
            metadata = {**(messages[i].metadata or {}), TURN_ANCHOR_KEY: True}
            if isinstance(original, str):
                messages[i] = messages[i].model_copy(
                    update={"content": preamble + "\n" + original, "metadata": metadata}
                )
            elif isinstance(original, list):
                # Multimodal content (images): prepend a text block
                context_block = {"type": "text", "text": preamble}
                messages[i] = messages[i].model_copy(
                    update={"content": [context_block] + list(original), "metadata": metadata}
                )
            break


def _ensure_turn_starts_on_user(messages, *, seed_mode: bool, thread_id=None) -> None:
    """Append a synthetic user message when the turn's history ends on the
    agent's own messages (in place; never persisted).

    A server-seeded wake-up turn adds no user message, so its history can end on
    an assistant reply or a tool result. Gemini requires thought signatures on
    every function call after the last user message, and we only keep those
    within a turn — without a user message at the tail, the first tool round of
    the woken turn 400s. Appended once at turn start (before the preamble is
    spliced onto it), so every round extends the same prefix.
    """
    from chat.prompts import SUBAGENT_WAKE_NOTE, TURN_CONTINUATION_NOTE
    from llm.types import Message

    if len(messages) < 2 or messages[-1].role == "user":
        return
    logger.info(
        "Turn history ends without a user message; appending a %s note. "
        "thread=%s trailing_roles=%s",
        "wake-up" if seed_mode else "continuation",
        thread_id, [m.role for m in messages[-3:]],
    )
    messages.append(Message(
        role="user",
        content=SUBAGENT_WAKE_NOTE if seed_mode else TURN_CONTINUATION_NOTE,
    ))


def _messages_with_turn_context(
    messages,
    *,
    semi_static_system: str,
    dynamic_context_data: dict,
    is_loop_turn: bool,
    tool_schemas: list,
):
    """Return a copy of ``messages`` with final per-turn context injected.

    The per-turn preamble is only ever spliced onto the last user message, and
    ``_prepend_preamble_to_last_user_message`` reassigns that slot with a fresh
    ``model_copy`` rather than mutating in place, so a single shallow copy of the
    list protects the caller — no per-render deep copy of the whole history.

    The runtime footprint is self-referential (the "~N tokens" line counts its
    own size), so it's converged in two passes; but only the cheap preamble
    string changes between passes, so the full request is tokenized once and each
    pass only re-counts the preamble. The number remains explicitly approximate
    because provider envelope tokenization differs.
    """
    from chat.prompts import build_dynamic_context, build_last_message_preamble
    from core.tokens import count_tokens, estimate_chat_request_tokens

    runtime_stats = dict(dynamic_context_data.get("runtime_stats") or {})

    def _preamble(stats):
        rendered_data = dict(dynamic_context_data)
        if rendered_data:
            rendered_data["runtime_stats"] = stats
            rendered_dynamic = build_dynamic_context(**rendered_data)
        else:
            rendered_dynamic = ""
        return build_last_message_preamble(
            semi_static_system=semi_static_system,
            dynamic_context=rendered_dynamic,
            is_loop_turn=is_loop_turn,
        )

    if runtime_stats:
        # Tokenize the full request (history + tool schemas) once; the preamble
        # is not yet spliced in, so add its own token count to get the footprint.
        from llm.context_budget import as_provider_tokens

        base_tokens = estimate_chat_request_tokens(messages, tool_schemas)
        provisional_preamble = _preamble(runtime_stats)
        # Shown next to the configured context (provider tokens), so convert.
        runtime_stats["estimated_input_tokens"] = as_provider_tokens(
            base_tokens + count_tokens(provisional_preamble),
            runtime_stats.get("model_id"),
        )
        preamble = _preamble(runtime_stats)
    else:
        preamble = _preamble(runtime_stats)

    rendered_messages = list(messages)
    _prepend_preamble_to_last_user_message(rendered_messages, preamble)
    return rendered_messages


class ChatConsumer(AsyncWebsocketConsumer):
    """WebSocket consumer for chat with LLM streaming and optional RAG via data rooms."""

    # True once the socket died under a running turn (see _detach_from_socket).
    # Class-level default so hand-built consumers in tests have it too.
    _detached: bool = False

    async def connect(self):
        self.user = self.scope.get("user")
        self.resolved_prefs = None
        self.data_room_ids: list[int] = []
        self.active_skill_ids: list[str] = []
        self._cancel_event: threading.Event | None = None
        self._turn: _TurnState | None = None  # current turn's shared state
        self._guardrail_task: asyncio.Task | None = None
        self._org_id: int | None = None
        self._org_name: str | None = None
        self._soul: str | None = None
        self._current_thread_id: str | None = None
        self._stopped: bool = False
        self._stream_task: asyncio.Task | None = None
        self._subagent_watch_task: asyncio.Task | None = None
        # Follows a turn another socket/process runs on the viewed thread
        # (_thread_turn_watch_loop); cancelled on thread switch and disconnect.
        self._thread_turn_watch_task: asyncio.Task | None = None
        # History checkpoint scheduled after a turn; its own task so a new
        # message (which cancels _stream_task) can't lose it.
        self._checkpoint_task: asyncio.Task | None = None

        # Output sink for turn streaming. Interactive chat delivers events over
        # this WebSocket; headless loop turns swap in a BroadcastSink/NullSink.
        from chat.sinks import WebSocketSink
        self._sink = WebSocketSink(self)
        self._detached = False

        # Reject unauthenticated users
        if not self.user or self.user.is_anonymous:
            await self.close(code=4401)
            return

        # Load membership once: check suspension and cache org info
        is_suspended = await self._load_membership()
        if is_suspended:
            await self.accept()
            await self.send(text_data=json.dumps({
                "event_type": "guardrail.suspended",
                "data": {"message": "Your account has been suspended. Please contact your system administrator."},
            }))
            await self.close(code=4403)
            return

        # Resolve user/org/system preferences
        self.resolved_prefs = await self._resolve_preferences()

        await self.accept()

    async def _safe_group_add(self, group: str) -> None:
        """``group_add`` that degrades on a transient channels-Redis blip instead
        of crashing the turn. The thread broadcast group is best-effort — it only
        routes background sub-agent completion notifications; the user's own turn
        streams via direct ``self.send``. See WILFRED-6P."""
        try:
            await self.channel_layer.group_add(group, self.channel_name)
        except _REDIS_BLIP:
            logger.warning("channel group_add degraded (redis blip) group=%s", group)

    async def _safe_group_discard(self, group: str) -> None:
        """``group_discard`` counterpart to :meth:`_safe_group_add`."""
        try:
            await self.channel_layer.group_discard(group, self.channel_name)
        except _REDIS_BLIP:
            logger.warning("channel group_discard degraded (redis blip) group=%s", group)

    async def _socket_lost(self, exc) -> None:
        """The sink's send failed: the socket died under a running turn."""
        self._detach_from_socket(f"send failed: {type(exc).__name__}")

    def _detach_from_socket(self, reason: str) -> None:
        """Carry on without the browser: finish the running turn and persist it.

        Used when the socket is gone mid-turn — a send failed, or the client
        disconnected. The rest of the turn's events go to the thread's
        broadcast group instead (the path headless loop turns use), so a
        reconnected tab renders them live and the reply is saved either way.
        Idempotent. The session starts no further turns once detached (see
        _should_seed_continuation).
        """
        if self._detached:
            return
        self._detached = True
        from chat.sinks import BroadcastSink, NullSink

        thread_id = self._current_thread_id
        self._sink = BroadcastSink(thread_id) if thread_id else NullSink()
        logger.info(
            "chat socket lost mid-turn; finishing the turn detached thread=%s (%s)",
            thread_id, reason,
        )

    async def disconnect(self, close_code):
        """Tear down the socket-bound pieces when the WebSocket disconnects.

        A turn the model is already working on (it holds a gate slot) is NOT
        cancelled: it finishes detached (``_detach_from_socket``) so its reply
        is persisted and a reconnected tab can pick it up. Cancelling here used
        to lose the partial reply and the current tool round on every network
        drop. The same holds before the gate (safety check, attachment hold,
        waiting for another turn on the thread) for a turn answering a saved user
        message — dropping it left that message unanswered. A turn waiting in line
        for a gate slot (``gate_queued``) is dropped as before — a departed user
        must not hold a place in the queue — and so is a seeded continuation that
        has not started (another consumer claims its results).
        """
        # Leave thread channel group
        if self._current_thread_id:
            await self._safe_group_discard(f"thread_{self._current_thread_id}")

        streaming = self._stream_task and not self._stream_task.done()
        turn = self._turn
        if streaming and turn is not None and (
            turn.slot_held or (turn.user_message_id is not None and not turn.gate_queued)
        ):
            # The guardrail task is left alone too: _finalize_guardrail awaits
            # it in the turn's `finally`, so the verdict still gets applied.
            self._detach_from_socket(f"close {close_code}")
        else:
            # Queued (or idle): signal any stream to stop and cancel the task.
            if self._cancel_event:
                self._cancel_event.set()
            if streaming:
                self._stream_task.cancel()
                try:
                    await self._stream_task
                except asyncio.CancelledError:
                    pass
            # A guardrail scan has no turn left to act on.
            if self._guardrail_task and not self._guardrail_task.done():
                self._guardrail_task.cancel()
                try:
                    await self._guardrail_task
                except asyncio.CancelledError:
                    pass

        # Cancel the sub-agent self-heal watchdog
        await self._cancel_subagent_watch()
        await self._cancel_thread_turn_watch()

    async def loop_event(self, event):
        """Channel-layer handler: forward a headless loop turn's event to this socket.

        A loop turn runs in a Celery task with a ``BroadcastSink`` that publishes
        each event to the thread's group. Membership in ``thread_{id}`` already
        guarantees this consumer is viewing that thread, so we just forward the
        inner event for live rendering (prompt, tokens, canvas updates, etc.).
        """
        if self._stopped:
            return
        inner = event.get("event")
        if inner is not None:
            if isinstance(inner, dict):
                # Lets the page tell a turn running elsewhere from its own (a tab
                # that stopped watching that turn drops these until turn.finished).
                inner = {**inner, "via_broadcast": True}
            await self.send(text_data=json.dumps(inner))

    async def subagent_status(self, event):
        """Channel layer handler: a sub-agent was queued or started.

        Display-only — re-send the run list so the user's sub-agent panel shows
        the row (or flips it from "Queued" to a running timer). Runs while a
        turn streams too: that is exactly when a blocking sub-agent is working.
        """
        if self._stopped:
            return
        thread_id = event.get("thread_id")
        if not thread_id or str(self._current_thread_id) != str(thread_id):
            return
        await self.send(text_data=json.dumps(await self._subagents_updated_event(thread_id)))

    async def subagent_completed(self, event):
        """Channel layer handler: a sub-agent finished. Auto-trigger orchestrator turn."""
        if self._stopped:
            return
        thread_id = event.get("thread_id")
        if not thread_id or str(self._current_thread_id) != str(thread_id):
            return

        # Always notify frontend so the status bar updates
        await self.send(text_data=json.dumps(await self._subagents_updated_event(thread_id)))

        # Self-heal: sibling completion events may get lost (the group_send is
        # at-most-once), so keep a watchdog alive until nothing is pending.
        self._ensure_subagent_watch(thread_id)

        if self._stream_task and not self._stream_task.done():
            return
        # Another socket's turn is running on the thread: leave the result to
        # that turn's post-stream claim (or to the watchdog above once it ends).
        # Claiming here would queue a wake-up turn behind it on a page that
        # shows nothing, and a turn longer than the claim lease would hand the
        # claim back and forth (production, 2026-11-11).
        if await self._foreign_turn_in_flight(thread_id):
            return
        if not await self._claim_unreported_subagents(thread_id):
            return
        await self._handle_chat_message(
            {"thread_id": thread_id, "content": ""},
            seed_mode=True,
        )

    async def turn_started(self, event):
        """Channel layer handler: another socket's turn took this thread's lease.

        A page that already has the thread open (second tab or device) shows the
        locked "still working" bubble and follows the turn to ``turn.finished``,
        exactly as a page that loads the thread mid-turn does.
        """
        thread_id = event.get("thread_id")
        token = event.get("token")
        if not thread_id or not token or str(self._current_thread_id) != str(thread_id):
            return
        watch = self._thread_turn_watch_task
        if watch and not watch.done():
            return  # already following a turn; the loop announces the next one
        in_flight = await self._foreign_turn_in_flight(thread_id)
        if not in_flight or in_flight.get("token") != token:
            return  # our own turn, or the announcement is stale
        await self.send(text_data=json.dumps({
            "event_type": "turn.in_flight", "data": in_flight,
        }))
        self._start_thread_turn_watch(thread_id, in_flight)

    async def _announce_turn_started(self, thread_id, lease) -> None:
        """Tell the thread's other sockets that this turn now holds the lease.

        Best-effort, one small group message per turn. Skipped for a degraded
        lease (nothing in the cache for a watcher to follow).
        """
        if lease is None or lease.degraded:
            return
        try:
            await self.channel_layer.group_send(
                f"thread_{thread_id}",
                {"type": "turn.started", "thread_id": str(thread_id), "token": lease.token},
            )
        except Exception as exc:
            log_broadcast_failure(
                logger, exc, "Could not announce the turn on thread %s", thread_id,
            )

    # -- Slide deck render group handlers (from render_deck_task via group_send) --
    async def slidedeck_render_started(self, event):
        """The worker picked up a preview render — flip queued slides to "Rendering…"."""
        if self._stopped:
            return
        await self.send(text_data=json.dumps({
            "event_type": "slidedeck.render_started",
            "deck_id": str(event.get("deck_id") or ""),
            "run_id": str(event.get("run_id") or ""),
        }))

    async def slidedeck_rendered(self, event):
        if self._stopped:
            return
        payload = await database_sync_to_async(self._render_run_payload)(event.get("run_id"))
        if payload:
            await self.send(text_data=json.dumps({"event_type": "slidedeck.rendered", **payload}))

    async def slidedeck_render_failed(self, event):
        if self._stopped:
            return
        await self.send(text_data=json.dumps({
            "event_type": "slidedeck.render_failed",
            "deck_id": str(event.get("deck_id") or ""),
            "run_id": str(event.get("run_id") or ""),
            "purpose": event.get("purpose") or "",
        }))

    async def slidedeck_pdf_ready(self, event):
        if self._stopped:
            return
        payload = await database_sync_to_async(self._pdf_ready_payload)(event.get("run_id"))
        if payload:
            await self.send(text_data=json.dumps({"event_type": "slidedeck.pdf_ready", **payload}))

    def _render_run_payload(self, run_id):
        """Build the browser payload for a completed user-preview render run."""
        from chat.models import SlideRenderRun

        run = (
            SlideRenderRun.objects.filter(pk=run_id)
            .select_related("slide_set")
            .first()
        )
        if run is None or run.status != SlideRenderRun.Status.COMPLETED:
            return None
        slides = [
            {
                "slide_id": s.get("slide_id"),
                "asset_url": f"/chat/asset/{s.get('asset_id')}/",
                "width": s.get("width"),
                "height": s.get("height"),
                "page": s.get("page"),
            }
            for s in (run.result or {}).get("slides", [])
            if s.get("asset_id")
        ]
        return {"deck_id": str(run.slide_set_id), "slides": slides}

    def _pdf_ready_payload(self, run_id):
        from chat.models import SlideRenderRun

        run = SlideRenderRun.objects.filter(pk=run_id).select_related("slide_set").first()
        if run is None or run.status != SlideRenderRun.Status.COMPLETED:
            return None
        pdf_asset_id = (run.result or {}).get("pdf_asset_id")
        if not pdf_asset_id:
            return None
        thread_id = run.slide_set.thread_id
        return {
            "deck_id": str(run.slide_set_id),
            "run_id": str(run.pk),
            "download_url": f"/chat/threads/{thread_id}/slides/{run.slide_set_id}/pdf/{run.pk}/",
        }

    @database_sync_to_async
    def _dispatch_deck_previews(self, deck_ids, *, coalesce: bool = False):
        """Enqueue a user-preview render for each changed deck (best-effort).

        ``coalesce`` (the mid-turn dispatch after each deck tool, so slides render
        as the agent writes them): skip a deck that already has a user-preview run
        waiting to start — the worker reads the deck when the run starts, so it
        picks up this change too. A run that is already rendering doesn't count
        (it may have read the deck before this write). Waiting runs older than
        SLIDE_RENDER_TIMEOUT are ignored so a lost task can't block renders."""
        from datetime import timedelta

        from django.conf import settings
        from django.utils import timezone

        from chat.models import SlideRenderRun, SlideSet
        from chat.tasks import render_deck_task

        for deck_id in deck_ids:
            deck = SlideSet.objects.filter(pk=deck_id, deleted_at__isnull=True).first()
            if deck is None:
                continue
            if coalesce:
                fresh = timezone.now() - timedelta(seconds=int(getattr(settings, "SLIDE_RENDER_TIMEOUT", 120)))
                if SlideRenderRun.objects.filter(
                    slide_set=deck, purpose=SlideRenderRun.Purpose.USER_PREVIEW,
                    status=SlideRenderRun.Status.PENDING, created_at__gte=fresh,
                ).exists():
                    continue
            run = SlideRenderRun.objects.create(
                slide_set=deck, purpose=SlideRenderRun.Purpose.USER_PREVIEW, slide_ids=[]
            )
            try:
                task = render_deck_task.delay(str(run.id))
                run.celery_task_id = task.id
                run.save(update_fields=["celery_task_id"])
            except Exception:
                logger.exception("Could not enqueue deck render for %s", deck_id)
                SlideRenderRun.objects.filter(pk=run.id).update(
                    status=SlideRenderRun.Status.FAILED, error="Could not enqueue render."
                )

    # -- Slide deck client message handlers --
    def _slides_state_sync(self, thread_id, deck=None):
        """Build the deck panel state (slides + cached renders + open comments).

        ``deck`` MUST already be an ownership-checked SlideSet (callers resolve it
        via ``_owned_deck``/``_active_owned_deck``) — this never does an unscoped
        lookup, so it can't leak another user's deck for a guessed thread_id."""
        from chat.models import SlideComment, SlideRender, SlideSet

        if deck is None:
            return None
        thread_id = deck.thread_id  # trust the owned deck, not the client's param
        content = deck.content or {}
        renders = {r.slide_id: r for r in SlideRender.objects.filter(slide_set=deck)}
        slide_list = []
        for i, s in enumerate(content.get("slides") or []):
            sid = s.get("id")
            r = renders.get(sid)
            slide_list.append({
                "slide_id": sid,
                "name": s.get("name", ""),
                "page": i + 1,
                "asset_url": f"/chat/asset/{r.asset_id}/" if (r and r.asset_id) else None,
                "width": r.width if r else None,
                "height": r.height if r else None,
            })
        comments = [
            {"id": c.id, "slide_id": c.slide_id, "text": c.text}
            for c in SlideComment.objects.filter(
                slide_set=deck, status=SlideComment.Status.OPEN
            ).order_by("created_at")
        ]
        decks = list(
            SlideSet.objects.filter(thread_id=thread_id, deleted_at__isnull=True)
            .order_by("created_at")
            .values("id", "title", "is_active")
        )
        return {
            "deck_id": str(deck.pk),
            "title": deck.title,
            # The deck's current named theme id, so the in-deck theme picker can
            # highlight the active theme on first open (before any in-session pick).
            "theme_id": (content.get("theme") or {}).get("_theme_id") or "forest",
            "slides": slide_list,
            "comments": comments,
            "decks": [
                {"deck_id": str(d["id"]), "title": d["title"], "is_active": d["is_active"]}
                for d in decks
            ],
        }

    def _restored_deck_event(self, thread_id, result: dict):
        """The ``slidedeck.state`` event for a successful ``slides_restore_deck``
        result (the same event the UI's own restore sends), or ``None``."""
        if not isinstance(result, dict) or result.get("status") != "ok":
            return None
        if not (result.get("restored") and result.get("deck_id")):
            return None
        state = self._slides_state_sync(thread_id, self._owned_deck(thread_id, str(result["deck_id"])))
        return {"event_type": "slidedeck.state", **state} if state else None

    def _user_org(self):
        """The acting user's organization (for the org slide theme), or ``None``."""
        try:
            from accounts.models import Membership

            m = Membership.objects.filter(user=self.user).select_related("org").first()
            return m.org if m else None
        except Exception:  # noqa: BLE001 — best-effort
            return None

    def _owned_deck(self, thread_id, deck_id, *, include_deleted=False):
        from chat.models import SlideSet

        qs = SlideSet.objects.filter(pk=deck_id, thread_id=thread_id, thread__created_by=self.user)
        if not include_deleted:
            qs = qs.filter(deleted_at__isnull=True)
        return qs.first()

    def _active_owned_deck(self, thread_id):
        """The thread's active deck, but only if the thread belongs to this user —
        the ownership check `get_active_deck` (thread_id-only) doesn't make."""
        from chat.models import SlideSet

        return (
            SlideSet.objects.filter(
                thread_id=thread_id, thread__created_by=self.user,
                is_active=True, deleted_at__isnull=True,
            )
            .order_by("-last_activated_at")
            .first()
        )

    async def _handle_slides_open(self, data):
        thread_id = data.get("thread_id")
        deck_id = data.get("deck_id")

        def _load():
            deck = self._owned_deck(thread_id, deck_id) if deck_id else self._active_owned_deck(thread_id)
            return self._slides_state_sync(thread_id, deck)

        state = await database_sync_to_async(_load)()
        if state:
            await self.send(text_data=json.dumps({"event_type": "slidedeck.state", **state}))
        else:
            # No active deck (e.g. the last one was just deleted). Tell the client
            # so it can close the panel instead of showing stale content.
            await self.send(text_data=json.dumps({"event_type": "slidedeck.closed"}))

    async def _handle_slides_switch(self, data):
        thread_id = data.get("thread_id")
        deck_id = data.get("deck_id")

        def _switch():
            from chat.slides.service import activate_deck

            deck = self._owned_deck(thread_id, deck_id)
            if deck is None:
                return None
            activate_deck(thread_id, deck)
            return self._slides_state_sync(thread_id, deck)

        state = await database_sync_to_async(_switch)()
        if state:
            await self.send(text_data=json.dumps({"event_type": "slidedeck.state", **state}))

    async def _handle_slides_delete(self, data):
        thread_id = data.get("thread_id")
        deck_id = data.get("deck_id")

        def _delete():
            from chat.slides.service import soft_delete_deck

            deck = self._owned_deck(thread_id, deck_id)
            if deck is None:
                return None
            title = deck.title
            soft_delete_deck(thread_id, deck)
            return {"deck_id": str(deck.pk), "deck_title": title}

        res = await database_sync_to_async(_delete)()
        if res:
            await self.send(text_data=json.dumps({"event_type": "slidedeck.deleted", **res}))

    async def _handle_slides_restore(self, data):
        thread_id = data.get("thread_id")
        deck_id = data.get("deck_id")

        def _restore():
            from chat.slides.service import activate_deck, restore_deck

            deck = self._owned_deck(thread_id, deck_id, include_deleted=True)
            if deck is None:
                return None
            restore_deck(thread_id, deck)
            activate_deck(thread_id, deck)
            return self._slides_state_sync(thread_id, deck)

        state = await database_sync_to_async(_restore)()
        if state:
            await self.send(text_data=json.dumps({"event_type": "slidedeck.state", **state}))

    async def _handle_slides_comment_add(self, data):
        thread_id = data.get("thread_id")
        deck_id = data.get("deck_id")
        slide_id = (data.get("slide_id") or "")[:32]
        text = (data.get("text") or "").strip()[:4000]

        def _add():
            from chat.models import SlideComment

            if not text:
                return {"ok": False, "error": "Empty comment."}
            deck = self._owned_deck(thread_id, deck_id)
            if deck is None:
                return {"ok": False}
            comment = SlideComment.objects.create(
                slide_set=deck, slide_id=slide_id, author=self.user, text=text
            )
            open_count = deck.comments.filter(status=SlideComment.Status.OPEN).count()
            return {
                "ok": True, "deck_id": str(deck.pk), "slide_id": slide_id,
                "comment_id": comment.id, "client_id": data.get("client_id"),
                "open_count": open_count,
            }

        res = await database_sync_to_async(_add)()
        await self.send(text_data=json.dumps({"event_type": "slidedeck.comment_added", **res}))

    async def _handle_slides_comment_delete(self, data):
        """Delete one of the current user's OPEN comments before it's sent."""
        thread_id = data.get("thread_id")
        deck_id = data.get("deck_id")
        comment_id = data.get("comment_id")

        def _delete():
            from chat.models import SlideComment

            deck = self._owned_deck(thread_id, deck_id)
            if deck is None:
                return {"ok": False}
            SlideComment.objects.filter(
                pk=comment_id, slide_set=deck, status=SlideComment.Status.OPEN
            ).delete()
            open_count = deck.comments.filter(status=SlideComment.Status.OPEN).count()
            return {"ok": True, "deck_id": str(deck.pk), "open_count": open_count}

        res = await database_sync_to_async(_delete)()
        await self.send(text_data=json.dumps({"event_type": "slidedeck.comment_added", **res}))

    async def _handle_slides_comment_update(self, data):
        """Edit the text of one of the current user's OPEN comments before sending."""
        thread_id = data.get("thread_id")
        deck_id = data.get("deck_id")
        comment_id = data.get("comment_id")
        text = (data.get("text") or "").strip()[:4000]

        def _update():
            from chat.models import SlideComment

            if not text:
                return {"ok": False}
            deck = self._owned_deck(thread_id, deck_id)
            if deck is None:
                return {"ok": False}
            SlideComment.objects.filter(
                pk=comment_id, slide_set=deck, status=SlideComment.Status.OPEN
            ).update(text=text)
            open_count = deck.comments.filter(status=SlideComment.Status.OPEN).count()
            return {"ok": True, "deck_id": str(deck.pk), "open_count": open_count}

        res = await database_sync_to_async(_update)()
        await self.send(text_data=json.dumps({"event_type": "slidedeck.comment_added", **res}))

    async def _handle_slides_comments_send(self, data):
        thread_id = data.get("thread_id")
        deck_id = data.get("deck_id")

        def _compose():
            from django.utils import timezone

            from chat.models import SlideComment

            deck = self._owned_deck(thread_id, deck_id)
            if deck is None:
                return None
            comments = list(
                deck.comments.filter(status=SlideComment.Status.OPEN).order_by("created_at")
            )
            if not comments:
                return None
            content = deck.content or {}
            pos_name = {
                s.get("id"): (i + 1, s.get("name", ""))
                for i, s in enumerate(content.get("slides") or [])
            }
            lines = [f'Comments on the deck "{deck.title}":']
            for c in comments:
                pos, name = pos_name.get(c.slide_id, (None, ""))
                label = (
                    f"Slide {pos}" + (f" ({name})" if name else "")
                    if pos else f"Slide {c.slide_id}"
                )
                lines.append(f"- {label} [{c.slide_id}]: {c.text}")
            SlideComment.objects.filter(pk__in=[c.pk for c in comments]).update(
                status=SlideComment.Status.SENT, sent_at=timezone.now()
            )
            return "\n".join(lines)

        composed = await database_sync_to_async(_compose)()
        if composed:
            await self._handle_chat_message({"thread_id": thread_id, "content": composed})

    async def _handle_slides_export_pdf(self, data):
        thread_id = data.get("thread_id")
        deck_id = data.get("deck_id")

        def _dispatch():
            from chat.models import SlideRenderRun
            from chat.tasks import render_deck_task

            deck = self._owned_deck(thread_id, deck_id)
            if deck is None:
                return None
            run = SlideRenderRun.objects.create(
                slide_set=deck, purpose=SlideRenderRun.Purpose.PDF_EXPORT, slide_ids=[]
            )
            try:
                task = render_deck_task.delay(str(run.id))
                run.celery_task_id = task.id
                run.save(update_fields=["celery_task_id"])
            except Exception:
                SlideRenderRun.objects.filter(pk=run.id).update(
                    status=SlideRenderRun.Status.FAILED, error="Could not enqueue export."
                )
                return None
            return str(run.id)

        run_id = await database_sync_to_async(_dispatch)()
        if not run_id:
            # Deck not found or the broker was unreachable — never leave the
            # button stuck "PDF…" waiting on a run that will never report.
            await self.send(text_data=json.dumps({
                "event_type": "slidedeck.render_failed",
                "deck_id": str(deck_id or ""),
                "run_id": "",
                "purpose": "pdf_export",
            }))
            return
        await self.send(text_data=json.dumps({
            "event_type": "slidedeck.pdf_pending",
            "deck_id": str(deck_id or ""),
            "run_id": run_id,
        }))

    async def _handle_slides_rerender(self, data):
        """Force a fresh preview render of every slide in the deck.

        The per-slide render cache means a plain USER_PREVIEW run over unchanged
        content is a no-op — blank the cached content hashes first so the worker
        treats every slide as dirty. Deck content itself is untouched (no lock
        needed; a concurrent agent edit at worst costs an extra render).
        """
        thread_id = data.get("thread_id")
        deck_id = data.get("deck_id")

        def _dispatch():
            from chat.models import SlideRender, SlideRenderRun
            from chat.tasks import render_deck_task

            deck = self._owned_deck(thread_id, deck_id)
            if deck is None:
                return None
            slide_ids = [
                s.get("id") for s in (deck.content or {}).get("slides") or [] if s.get("id")
            ]
            if not slide_ids:
                return None
            SlideRender.objects.filter(slide_set=deck).update(content_hash="")
            run = SlideRenderRun.objects.create(
                slide_set=deck, purpose=SlideRenderRun.Purpose.USER_PREVIEW, slide_ids=[]
            )
            try:
                task = render_deck_task.delay(str(run.id))
                run.celery_task_id = task.id
                run.save(update_fields=["celery_task_id"])
            except Exception:  # noqa: BLE001
                SlideRenderRun.objects.filter(pk=run.id).update(
                    status=SlideRenderRun.Status.FAILED, error="Could not enqueue render."
                )
                return {"failed": True, "deck_id": str(deck.pk)}
            return {"deck_id": str(deck.pk), "slide_ids": slide_ids}

        res = await database_sync_to_async(_dispatch)()
        if not res:
            return
        if res.get("failed"):
            # Broker unreachable — tell the panel instead of leaving the click silent.
            await self.send(text_data=json.dumps({
                "event_type": "slidedeck.render_failed",
                "deck_id": res["deck_id"],
                "run_id": "",
                "purpose": "user_preview",
            }))
            return
        await self.send(text_data=json.dumps({
            "event_type": "slidedeck.updated",
            "deck_id": res["deck_id"],
            "slide_ids": res["slide_ids"],
            "changed_slide_ids": res["slide_ids"],
        }))

    async def _handle_slides_set_theme(self, data):
        """Apply a preset colour theme to the active deck and re-render every slide."""
        thread_id = data.get("thread_id")
        deck_id = data.get("deck_id")
        name = data.get("theme")

        def _apply():
            from chat.models import SlideRenderRun
            from chat.slides import service
            from chat.slides import theme as theme_mod
            from chat.tasks import render_deck_task

            deck = self._owned_deck(thread_id, deck_id)
            if deck is None:
                return None
            resolved = theme_mod.resolve_theme_by_id(name, self.user, self._user_org())
            if resolved is None and name == "org":
                # Back-compat for the pre-v2 picker's "org" tile. Preset names
                # need no special case: they're built-in theme ids now.
                resolved = theme_mod.default_theme_for(self.user, self._user_org())
            if resolved is None:
                return None
            override = theme_mod.theme_to_deck_override(resolved)
            # Re-read under the row lock: the assistant may be adding slides to this
            # same deck right now, and a theme apply against a pre-click snapshot
            # would write those slides back out of existence.
            with service.locked_deck(deck.pk) as locked:
                if locked is None:
                    return None
                deck = locked
                content = deck.content or {}
                content["theme"] = theme_mod.keep_deck_effects(content.get("theme"), override)
                service.save_deck_content(deck, content)
                service.create_deck_checkpoint(
                    deck, source="user_save", description=f"Applied '{name}' theme"
                )
            slide_ids = [s.get("id") for s in content.get("slides") or []]
            # The theme is in every slide's content hash, so re-render them all.
            run = SlideRenderRun.objects.create(
                slide_set=deck, purpose=SlideRenderRun.Purpose.USER_PREVIEW, slide_ids=[]
            )
            try:
                task = render_deck_task.delay(str(run.id))
                run.celery_task_id = task.id
                run.save(update_fields=["celery_task_id"])
            except Exception:  # noqa: BLE001 — render is best-effort
                pass
            return {"deck_id": str(deck.pk), "slide_ids": slide_ids}

        res = await database_sync_to_async(_apply)()
        if res:
            await self.send(text_data=json.dumps({
                "event_type": "slidedeck.updated",
                "deck_id": res["deck_id"],
                "slide_ids": res["slide_ids"],
                "changed_slide_ids": res["slide_ids"],
            }))

    async def _send_user_themes(self, *, error: str = ""):
        """Push the user's current custom-theme swatch list to the client."""
        def _load():
            from chat.slides import theme as theme_mod
            return theme_mod.user_slide_theme_swatches(self.user)

        themes = await database_sync_to_async(_load)()
        payload = {"event_type": "slidedeck.user_themes", "themes": themes}
        if error:
            payload["error"] = error
        await self.send(text_data=json.dumps(payload))

    async def _handle_slides_save_theme(self, data):
        """Save a user's custom slide theme (label + base preset + 3 colours)."""
        def _save():
            from accounts.services import update_user_preferences
            from chat.slides import theme as theme_mod

            clean, err = theme_mod.validate_custom_slide_theme(data.get("theme") or {})
            if err:
                return err
            clean["id"] = theme_mod.new_custom_theme_id()

            def mutate(prefs):
                themes = prefs.get("slide_themes")
                if not isinstance(themes, list):
                    themes = []
                themes = [t for t in themes if isinstance(t, dict)]
                # At the cap, drop the oldest so the newest is always kept.
                themes = themes[-(theme_mod.MAX_USER_SLIDE_THEMES - 1):]
                themes.append(clean)
                prefs["slide_themes"] = themes

            update_user_preferences(self.user, mutate)
            return None

        error = await database_sync_to_async(_save)()
        await self._send_user_themes(error=error or "")

    async def _handle_slides_delete_theme(self, data):
        """Delete one of the user's custom slide themes by id."""
        theme_id = data.get("theme_id")

        def _delete():
            from accounts.services import update_user_preferences

            def mutate(prefs):
                themes = prefs.get("slide_themes")
                if isinstance(themes, list):
                    prefs["slide_themes"] = [
                        t for t in themes if not (isinstance(t, dict) and t.get("id") == theme_id)
                    ]

            update_user_preferences(self.user, mutate)

        await database_sync_to_async(_delete)()
        await self._send_user_themes()

    @database_sync_to_async
    def _resolve_preferences(self):
        from accounts.models import (
            invalidate_membership_cache,
            invalidate_user_preferences_cache,
        )
        from agent_skills.resources import invalidate_scan_config_cache
        from core.preferences import get_preferences

        # Preferences are re-resolved per message so org and user toggles take
        # effect without a reconnect; self.user lives as long as the WebSocket,
        # so the per-request memos must be dropped before re-reading.
        invalidate_membership_cache(self.user)
        invalidate_user_preferences_cache(self.user)
        invalidate_scan_config_cache(self.user)
        return get_preferences(self.user)

    @database_sync_to_async
    def _load_membership(self) -> bool:
        """Load membership once, cache effective agent customization, and return
        whether the user is suspended."""
        from accounts.agent_customization import resolve_agent_customization
        from accounts.models import Membership

        membership = (
            Membership.objects
            .filter(user=self.user)
            .select_related("org")
            .first()
        )

        cust = resolve_agent_customization(self.user)
        self._org_id = membership.org_id if membership else None
        self._soul = cust.soul
        self._org_name = cust.org_name
        self._org_description = cust.org_description or None
        self._user_context = {
            "name": cust.user_name,
            "title": cust.user_title,
            "description": cust.user_description,
        }
        # Staff (platform operators) are exempt from suspension, matching
        # core.middleware.SuspensionMiddleware so HTTP and WebSocket agree.
        return bool(membership and membership.is_suspended and not self.user.is_staff)

    @database_sync_to_async
    def _check_suspension(self) -> bool:
        """Lightweight re-check for mid-session suspension."""
        from accounts.models import Membership
        if self.user.is_staff:
            return False
        return Membership.objects.filter(
            user=self.user, is_suspended=True,
        ).exists()

    @database_sync_to_async
    def _check_budget_exceeded(self) -> dict | None:
        """Check if user or org monthly budget is exceeded. Returns info dict or None."""
        from accounts.models import (
            invalidate_membership_cache,
            invalidate_user_preferences_cache,
        )
        from core.spend import get_budget_status

        # Enforcement must see current budgets — drop the long-lived
        # memos (see _resolve_preferences) and read live.
        invalidate_membership_cache(self.user)
        invalidate_user_preferences_cache(self.user)
        status = get_budget_status(self.user)
        if status and status["exceeded"]:
            return status
        return None

    async def _get_org_id(self) -> int | None:
        return self._org_id

    def _has_tool(self, tool_name: str) -> bool:
        """Check if a tool is available given current prefs."""
        if self.resolved_prefs:
            return tool_name in self.resolved_prefs.allowed_tools
        from llm.tools.registry import get_tool_registry
        return tool_name in get_tool_registry().list_tools()

    async def _get_organization_name(self) -> str | None:
        return self._org_name


    async def receive(self, text_data=None, bytes_data=None):
        try:
            await self._receive(text_data)
        except Disconnected:
            # The client closed the socket while a handler was awaiting (DB load,
            # render); its reply has nowhere to go (WILFRED-AC).
            logger.debug("Chat socket closed before a reply could be sent")

    async def _receive(self, text_data):
        if not text_data:
            return

        try:
            data = json.loads(text_data)
        except json.JSONDecodeError:
            await self.send(text_data=json.dumps({"error": "Invalid JSON"}))
            return

        msg_type = data.get("type", "")

        if msg_type == "chat.message":
            await self._handle_chat_message(data)
        elif msg_type == "chat.attach_data_room":
            await self._handle_attach_data_room(data)
        elif msg_type == "chat.detach_data_room":
            await self._handle_detach_data_room(data)
        elif msg_type == "chat.load_thread":
            await self._handle_load_thread(data)
        elif msg_type == "chat.set_skills":
            await self._handle_set_skills(data)
        elif msg_type == "chat.canvas_save":
            await self._handle_canvas_save(data)
        elif msg_type == "chat.canvas_open":
            await self._handle_canvas_open(data)
        elif msg_type == "chat.canvas_accept":
            await self._handle_canvas_accept(data)
        elif msg_type == "chat.canvas_revert":
            await self._handle_canvas_revert(data)
        elif msg_type == "chat.canvas_save_version":
            await self._handle_canvas_save_version(data)
        elif msg_type == "chat.canvas_restore_version":
            await self._handle_canvas_restore_version(data)
        elif msg_type == "chat.canvas_get_checkpoints":
            await self._handle_canvas_get_checkpoints(data)
        elif msg_type == "chat.canvas_switch":
            await self._handle_canvas_switch(data)
        elif msg_type == "chat.canvas_delete":
            await self._handle_canvas_delete(data)
        elif msg_type == "chat.canvas_restore":
            await self._handle_canvas_restore(data)
        elif msg_type == "chat.canvas_create":
            await self._handle_canvas_create(data)
        elif msg_type == "chat.slides_open":
            await self._handle_slides_open(data)
        elif msg_type == "chat.slides_switch":
            await self._handle_slides_switch(data)
        elif msg_type == "chat.slides_delete":
            await self._handle_slides_delete(data)
        elif msg_type == "chat.slides_restore":
            await self._handle_slides_restore(data)
        elif msg_type == "chat.slides_comment_add":
            await self._handle_slides_comment_add(data)
        elif msg_type == "chat.slides_comment_delete":
            await self._handle_slides_comment_delete(data)
        elif msg_type == "chat.slides_comment_update":
            await self._handle_slides_comment_update(data)
        elif msg_type == "chat.slides_comments_send":
            await self._handle_slides_comments_send(data)
        elif msg_type == "chat.slides_export_pdf":
            await self._handle_slides_export_pdf(data)
        elif msg_type == "chat.slides_rerender":
            await self._handle_slides_rerender(data)
        elif msg_type == "chat.slides_set_theme":
            await self._handle_slides_set_theme(data)
        elif msg_type == "chat.slides_save_theme":
            await self._handle_slides_save_theme(data)
        elif msg_type == "chat.slides_delete_theme":
            await self._handle_slides_delete_theme(data)
        elif msg_type == "chat.stop":
            await self._handle_stop(data)
        elif msg_type == "pong":
            pass  # heartbeat acknowledgment

    async def _handle_attach_data_room(self, data):
        """Attach a data room to the current session."""
        data_room_id = data.get("data_room_id")
        thread_id = data.get("thread_id")
        if not data_room_id:
            await self.send(text_data=json.dumps({"error": "data_room_id required"}))
            return

        # Validate ownership
        room = await self._validate_data_room(data_room_id)
        if not room:
            await self.send(text_data=json.dumps({"error": "Data room not found or access denied"}))
            return

        validated_id = room["id"]
        if validated_id not in self.data_room_ids:
            self.data_room_ids.append(validated_id)

        # Persist M2M if thread exists
        if thread_id:
            await self._persist_data_room_link(thread_id, validated_id)

        await self.send(text_data=json.dumps({
            "event_type": "data_room.attached",
            "data_room_id": validated_id,
            "data_room_name": room["name"],
        }))

    async def _handle_detach_data_room(self, data):
        """Detach a data room from the current session."""
        data_room_id = data.get("data_room_id")
        thread_id = data.get("thread_id")
        if not data_room_id:
            return

        # Coerce to int to match validated PKs stored by _handle_attach_data_room
        try:
            data_room_id = int(data_room_id)
        except (TypeError, ValueError):
            return

        if data_room_id in self.data_room_ids:
            self.data_room_ids.remove(data_room_id)

        # Remove M2M if thread exists
        if thread_id:
            await self._remove_data_room_link(thread_id, data_room_id)

        await self.send(text_data=json.dumps({
            "event_type": "data_room.detached",
            "data_room_id": data_room_id,
        }))

    async def _handle_set_skills(self, data):
        """Set the thread's attached skills to a declared set (up to the cap).

        The ``skill_ids`` list IS the full desired set — an empty list detaches
        all. Each id is access-gated, the list is deduped and capped, then the
        session and (if a thread is loaded) the DB are updated to match, and a
        single ``skills.set`` event carries the resolved set back to the UI.
        """
        from asgiref.sync import sync_to_async

        from agent_skills.resources import trim_ids_to_budget_verbose

        thread_id = data.get("thread_id")
        skill_ids = data.get("skill_ids") or []

        skills, refused = await self._validate_skills(skill_ids, thread_id)
        aim = self.resolved_prefs.max_context_tokens if self.resolved_prefs else None
        kept_ids, dropped = await sync_to_async(trim_ids_to_budget_verbose)(
            [s["id"] for s in skills], None, aim
        )
        kept = set(kept_ids)
        skills = [s for s in skills if str(s["id"]) in kept]

        self.active_skill_ids = [s["id"] for s in skills]

        if thread_id:
            await self._persist_thread_skills(thread_id, self.active_skill_ids)

        # Surface budget-trimmed skills so the UI can tell the user gracefully
        # (their context limit is too low for all of them), and skills refused
        # by the safety-scan gate (with what to do about each).
        trimmed = [s.name for s in dropped]
        await self.send(text_data=json.dumps({
            "event_type": "skills.set",
            "skills": skills,
            "trimmed": trimmed,
            "refused": refused,
        }))

    async def _handle_load_thread(self, data):
        """Load a thread's data rooms, skill, and canvas into the session."""
        thread_id = data.get("thread_id")
        if not thread_id:
            return

        # Verify ownership before joining the thread's broadcast group. thread_id
        # comes from the client; without this check a user could subscribe to
        # another user's thread_<id> group and receive its sub-agent events.
        if not await self._get_thread_by_id(thread_id):
            return

        # Leave previous thread group, join the new one
        if self._current_thread_id and self._current_thread_id != thread_id:
            await self._safe_group_discard(f"thread_{self._current_thread_id}")
            await self._cancel_subagent_watch()
        await self._cancel_thread_turn_watch()
        self._current_thread_id = thread_id
        await self._safe_group_add(f"thread_{thread_id}")
        # A turn another tab / device / process is running on this thread right
        # now (taken after the group add, so no broadcast event is missed).
        turn_in_flight = await self._foreign_turn_in_flight(thread_id)

        # If this thread was created with a pending initial assistant turn
        # (e.g. via the "edit skill in chat" flow), fire it now. The flag is
        # cleared synchronously before the LLM call so reconnects don't double-
        # trigger.
        pending_consumed = await self._consume_pending_initial_turn(thread_id)

        thread_data = await self._load_thread_data_rooms(thread_id)
        if thread_data is not None:
            self.data_room_ids = thread_data["data_room_ids"]

            # Fetch skills, cost, canvases, tasks, and active subagents in parallel
            (
                skills_data, thread_cost, canvases_data, task_list, subagent_panel,
            ) = await asyncio.gather(
                self._load_thread_skills(thread_id),
                self._get_thread_cost(thread_id),
                self._load_all_canvases(thread_id),
                self._get_thread_tasks(thread_id),
                self._get_subagent_panel(thread_id),
            )
            subagent_runs = subagent_panel["runs"]
            active_subagent_count = len(subagent_runs)
            waiting_subagent_count = sum(1 for r in subagent_runs if r["state"] == "queued")
            self.active_skill_ids = [s["id"] for s in skills_data]

            # Effective model for the picker (honors the thread's stored model,
            # with tier fallback if it's no longer allowed).
            from core.preferences import resolve_thread_model
            from llm.display import get_display_name

            stored_model, auto_state = await self._get_thread_model_state(thread_id)
            effective_model = (
                resolve_thread_model(stored_model, self.resolved_prefs)
                if self.resolved_prefs else ""
            )
            # Automatic: the thread is on it, or it has never run and the org
            # defaults new chats to it.
            thread_auto = bool((auto_state or {}).get("enabled")) or bool(
                auto_state is None and not stored_model
                and self.resolved_prefs and self.resolved_prefs.chat_auto_default
            )

            # A question the agent asked that the user has not answered yet: the
            # page reopens it (chat_ask_user_question).
            from chat.question_tools import pending_question

            try:
                question = await database_sync_to_async(pending_question)(thread_id)
            except Exception:
                logger.exception("Failed to load the pending question for thread %s", thread_id)
                question = None

            await self.send(text_data=json.dumps({
                "event_type": "thread.loaded",
                "pending_question": question,
                "thread_id": thread_id,
                "data_rooms": thread_data["data_rooms"],
                "skills": skills_data,
                "thread_cost_usd": thread_cost,
                "active_subagent_count": active_subagent_count,
                "waiting_subagent_count": waiting_subagent_count,
                "subagent_runs": subagent_runs,
                "server_now": subagent_panel["server_now"],
                "model": effective_model,
                "model_display": get_display_name(effective_model) if effective_model else "",
                "auto": thread_auto,
                # {token, kind, started_at} of a turn running elsewhere on this
                # thread: the page shows a "still working" bubble and locks the
                # composer until turn.finished (see _thread_turn_watch_loop).
                "turn_in_flight": turn_in_flight,
            }))
            if turn_in_flight:
                self._start_thread_turn_watch(thread_id, turn_in_flight)
            if canvases_data:
                await self.send(text_data=json.dumps({
                    "event_type": "canvases.loaded",
                    "canvases": canvases_data["tabs"],
                    "active_canvas": canvases_data["active"],
                }))
            await self.send(text_data=json.dumps({
                "event_type": "tasks.loaded",
                "tasks": [{
                    "id": str(t["id"]),
                    "title": t["title"],
                    "status": t["status"],
                } for t in task_list],
            }))

            # Self-heal: while sub-agents are in flight, poll for completions
            # the at-most-once group_send may fail to deliver.
            if active_subagent_count > 0:
                self._ensure_subagent_watch(thread_id)

            # Kick off the seed assistant turn if one was pending, or if
            # subagents completed while the user was disconnected.
            needs_seed = pending_consumed
            if turn_in_flight:
                # The running turn (or the watchdog, once it ends) delivers any
                # sub-agent result; see subagent_completed.
                self._ensure_subagent_watch(thread_id)
            elif not needs_seed and self._has_tool("chat_subagent_create"):
                needs_seed = await self._claim_unreported_subagents(thread_id)
            if needs_seed:
                await self._handle_chat_message(
                    {"thread_id": thread_id, "content": ""},
                    seed_mode=True,
                )

    # Re-claimable after this long: covers seeded streams that died before
    # persisting the assistant reply that would have marked the run delivered
    # (retried on the next load/notification or watchdog tick).
    SUBAGENT_REPORT_LEASE_MINUTES = 5

    def _unreported_subagent_outcomes_sync(self, thread_id) -> tuple[list, list]:
        """Terminal runs whose outcome has not reached the model, plus their messages.

        Returns ``(run_ids, hidden_message_ids)``, both oldest-first. A run's
        outcome — final text, working canvas, or terminal failure — is persisted
        as a hidden chat message, and that message's existence is the gate here:
        cancelled runs never get one, so FAILED-by-cancel rows are naturally
        excluded even though FAILED is included in the status filter. Delivery
        is tracked per run (``SubAgentRun.delivered_at``), never inferred from
        a later assistant reply: a reply persisted after an outcome landed may
        have been generated from a prompt that predates it.

        Runs → messages, matching ``metadata.subagent_run_id`` as strings in
        Python: a branched thread carries copied hidden messages whose run ids
        belong to the source thread (and tests use non-UUID ids), so metadata
        values are never fed into a ``pk`` lookup. Two queries. Sync so the
        async read-only wrapper, the claim and the history snapshot share it.
        """
        from chat.models import ChatMessage, SubAgentRun

        candidate_ids = list(
            SubAgentRun.objects.filter(
                thread_id=thread_id,
                status__in=[
                    SubAgentRun.Status.COMPLETED,
                    SubAgentRun.Status.FAILED,
                ],
                delivered_at__isnull=True,
            ).order_by("created_at").values_list("id", flat=True)
        )
        if not candidate_ids:
            return [], []

        wanted = {str(run_id) for run_id in candidate_ids}
        found: set = set()
        message_ids = []
        for msg_id, metadata in (
            ChatMessage.objects.filter(thread_id=thread_id, metadata__source="subagent")
            .order_by("created_at")
            .values_list("id", "metadata")
        ):
            run_id = (metadata or {}).get("subagent_run_id")
            if run_id in wanted:
                found.add(run_id)
                message_ids.append(msg_id)
        run_ids = [run_id for run_id in candidate_ids if str(run_id) in found]
        return run_ids, message_ids

    def _unreported_subagent_run_ids_sync(self, thread_id) -> list:
        """Terminal runs whose outcome has not reached the model (see above)."""
        return self._unreported_subagent_outcomes_sync(thread_id)[0]

    @database_sync_to_async
    def _get_unreported_subagent_run_ids(self, thread_id) -> list:
        """Read-only view of unreported terminal runs (used by the watchdog)."""
        return self._unreported_subagent_run_ids_sync(thread_id)

    @database_sync_to_async
    def _mark_subagents_delivered(self, thread_id, run_ids) -> int:
        """Record that these runs' outcomes reached the model.

        Called right AFTER the final assistant message of a turn whose prompt
        replayed them is persisted — so a crash in between yields a duplicate
        report, never a lost one. Idempotent (only NULL rows are stamped) and
        thread-scoped. Returns the number of rows newly marked.
        """
        from django.utils import timezone

        from chat.models import SubAgentRun

        if not run_ids:
            return 0
        return SubAgentRun.objects.filter(
            thread_id=thread_id,
            pk__in=list(run_ids),
            delivered_at__isnull=True,
        ).update(delivered_at=timezone.now())

    def _should_seed_continuation(self, turn) -> bool:
        """Whether this consumer may start a seeded orchestrator turn after ``turn``.

        Only the current, live turn of a connected session: a stopped or
        superseded turn must not spawn a second concurrent stream, and a
        detached session (socket gone, finishing its turn in the background)
        leaves any continuation to a live consumer instead.
        """
        return (
            self._turn is turn
            and not self._stopped
            and not self._detached
            and not turn.cancel_event.is_set()
            and self._has_tool("chat_subagent_create")
        )

    @database_sync_to_async
    def _claim_unreported_subagents(self, thread_id) -> bool:
        """Atomically claim terminal subagent outcomes that haven't been reported.

        Returns True iff this caller won the claim and should seed an
        orchestrator turn. The claim is an optimistic CAS on ``reported_at``,
        so when the same thread is open in multiple tabs only one consumer
        seeds — preventing duplicate assistant turns (and double LLM cost).
        A stale claim (older than the lease, run still undelivered) is
        re-claimable; a delivered run is never a candidate again.
        """
        from datetime import timedelta

        from django.db.models import Q
        from django.utils import timezone

        from chat.models import SubAgentRun

        unreported_ids = self._unreported_subagent_run_ids_sync(thread_id)
        if not unreported_ids:
            return False

        now = timezone.now()
        lease_cutoff = now - timedelta(minutes=self.SUBAGENT_REPORT_LEASE_MINUTES)
        claimed = SubAgentRun.objects.filter(pk__in=unreported_ids).filter(
            Q(reported_at__isnull=True) | Q(reported_at__lt=lease_cutoff)
        ).update(reported_at=now)
        return claimed > 0

    # The completion group_send is at-most-once — and the thread-group
    # subscription itself is best-effort (WILFRED-6P) — so while sub-agents are
    # in flight a watchdog polls: it resyncs the status bar and claims any
    # outcome whose completion event never arrived. Class attr so tests can
    # shrink the interval.
    SUBAGENT_WATCH_INTERVAL_SECONDS = 20

    def _ensure_subagent_watch(self, thread_id) -> None:
        """Start the sub-agent watchdog for this thread if none is running."""
        if self._subagent_watch_task and not self._subagent_watch_task.done():
            return
        self._subagent_watch_task = asyncio.create_task(
            self._subagent_watch_loop(str(thread_id))
        )

    # -- turn in flight elsewhere on the viewed thread ----------------------

    # Seconds between lease checks while a page shows another socket's turn.
    THREAD_TURN_WATCH_INTERVAL_SECONDS = 1.5
    # Heartbeats keep the browser's stream timeout from firing on a long turn.
    THREAD_TURN_WATCH_HEARTBEAT_SECONDS = 30

    async def _foreign_turn_in_flight(self, thread_id) -> dict | None:
        """The running turn on ``thread_id`` unless it is this socket's own one."""
        value = await thread_turn_lease.aio_current(thread_id)
        if not value:
            return None
        own = getattr(getattr(self, "_turn", None), "thread_lease", None)
        if own is not None and getattr(own, "token", None) == value.get("token"):
            return None
        return {
            "token": value.get("token"),
            "kind": value.get("kind"),
            "started_at": value.get("started_at"),
        }

    def _start_thread_turn_watch(self, thread_id, in_flight: dict) -> None:
        self._thread_turn_watch_task = asyncio.create_task(
            self._thread_turn_watch_loop(str(thread_id), dict(in_flight))
        )

    async def _cancel_thread_turn_watch(self) -> None:
        task = getattr(self, "_thread_turn_watch_task", None)
        self._thread_turn_watch_task = None
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    @database_sync_to_async
    def _reply_since(self, thread_id, started_at) -> dict | None:
        """The newest visible assistant reply saved on ``thread_id`` since ``started_at``."""
        from datetime import datetime

        from chat.models import ChatMessage

        try:
            since = datetime.fromisoformat(started_at) if started_at else None
        except (TypeError, ValueError):
            since = None
        qs = (
            ChatMessage.objects.filter(
                thread_id=thread_id, role="assistant",
                is_hidden_from_user=False, is_redacted=False,
            )
            .exclude(metadata__has_key="tool_calls")
            .exclude(metadata__has_key="ui_only")
        )
        if since is not None:
            qs = qs.filter(created_at__gte=since)
        msg = qs.order_by("-created_at").first()
        return {"id": str(msg.id), "content": msg.content} if msg else None

    async def _thread_turn_watch_loop(self, thread_id: str, in_flight: dict) -> None:
        """Follow a turn running elsewhere on the viewed thread until it ends.

        A detached or loop turn's events reach this page live via ``loop.event``;
        a turn running in another tab does not broadcast. Either way, once its
        lease is released this sends ``turn.finished`` with the saved reply, so
        the page's "still working" bubble is filled and the composer unlocked.
        If another foreign turn already holds the thread, it is announced with
        ``turn.in_flight`` and followed in turn. Polls the lease (cache) — no
        channel-layer traffic.
        """
        import time as _time

        last_beat = _time.monotonic()
        try:
            while True:
                await asyncio.sleep(self.THREAD_TURN_WATCH_INTERVAL_SECONDS)
                if self._current_thread_id != thread_id:
                    return
                current = await thread_turn_lease.aio_current(thread_id)
                if current and current.get("token") == in_flight.get("token"):
                    if _time.monotonic() - last_beat >= self.THREAD_TURN_WATCH_HEARTBEAT_SECONDS:
                        last_beat = _time.monotonic()
                        await self.send(text_data=json.dumps({"event_type": "heartbeat"}))
                    continue
                reply = await self._reply_since(thread_id, in_flight.get("started_at"))
                await self.send(text_data=json.dumps({
                    "event_type": "turn.finished",
                    "data": {"token": in_flight.get("token"), "reply": reply},
                }))
                following = await self._foreign_turn_in_flight(thread_id)
                if not following:
                    return
                in_flight = following
                await self.send(text_data=json.dumps({
                    "event_type": "turn.in_flight", "data": following,
                }))
        except asyncio.CancelledError:
            pass
        except Disconnected:
            pass  # the page went away; disconnect() cancels us anyway
        except RuntimeError as exc:
            if "closed" not in str(exc):
                logger.exception("thread turn watch failed thread=%s", thread_id)
        except Exception:
            logger.exception("thread turn watch failed thread=%s", thread_id)

    async def _cancel_subagent_watch(self) -> None:
        task = self._subagent_watch_task
        self._subagent_watch_task = None
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _subagent_watch_loop(self, thread_id: str) -> None:
        try:
            while True:
                await asyncio.sleep(self.SUBAGENT_WATCH_INTERVAL_SECONDS)
                if not await self._subagent_watch_tick(thread_id):
                    return
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Sub-agent watchdog died for thread %s", thread_id)

    async def _subagent_watch_tick(self, thread_id: str) -> bool:
        """One watchdog pass. Returns True to keep watching, False to stop."""
        if self._stopped or str(self._current_thread_id) != str(thread_id):
            return False
        # A live stream delivers results itself via the post-stream claim;
        # keep watching without interfering.
        if self._stream_task and not self._stream_task.done():
            return True

        update = await self._subagents_updated_event(thread_id)
        active_count = update["active_count"]
        try:
            await self.send(text_data=json.dumps(update))
        except Exception:
            # Socket gone; disconnect cleanup cancels this task shortly.
            return False

        unreported = await self._get_unreported_subagent_run_ids(thread_id)
        if (
            unreported
            and self._has_tool("chat_subagent_create")
            and await self._foreign_turn_in_flight(thread_id)
        ):
            # Another socket's turn is running: keep watching, claim once it
            # has ended without delivering them (see subagent_completed).
            return True
        if (
            unreported
            and self._has_tool("chat_subagent_create")
            and await self._claim_unreported_subagents(thread_id)
        ):
            await self._handle_chat_message(
                {"thread_id": thread_id, "content": ""},
                seed_mode=True,
            )
            return True
        # Keep watching while runs are active or outcomes await a (possibly
        # lease-held) claim; stop once everything is delivered. Unclaimable
        # outcomes (sub-agent tool revoked mid-flight) don't hold the watch open.
        return bool(active_count or (unreported and self._has_tool("chat_subagent_create")))

    @database_sync_to_async
    def _consume_pending_initial_turn(self, thread_id) -> bool:
        """Atomically read+clear the pending_initial_turn flag on a thread.

        Returns True iff the flag was set (and has been cleared). The row is
        locked for the read-modify-write so two consumers loading the same
        thread simultaneously (e.g. two tabs) can't both consume the flag and
        double-fire the initial turn.
        """
        from django.db import transaction

        from chat.models import ChatThread

        with transaction.atomic():
            thread = (
                ChatThread.objects.select_for_update()
                .filter(id=thread_id, created_by=self.user)
                .first()
            )
            if thread is None:
                return False
            meta = thread.metadata or {}
            if not meta.get("pending_initial_turn"):
                return False
            meta.pop("pending_initial_turn", None)
            thread.metadata = meta
            thread.save(update_fields=["metadata"])
            return True

    async def _handle_canvas_save(self, data):
        """Save user edits to the canvas."""
        from chat.services import CANVAS_MAX_CHARS

        thread_id = data.get("thread_id") or getattr(self, "_active_thread_id", None)
        canvas_id = data.get("canvas_id")
        title = (data.get("title") or "Untitled document")[:255]
        content = data.get("content", "")
        content = content[:CANVAS_MAX_CHARS]
        if thread_id:
            await self._save_canvas(thread_id, title, content, canvas_id=canvas_id)

    async def _handle_canvas_open(self, data):
        """Return existing canvases or create a blank one."""
        thread_id = data.get("thread_id") or getattr(self, "_active_thread_id", None)
        if not thread_id:
            return
        canvases_data = await self._load_all_canvases(thread_id)
        if canvases_data:
            await self.send(text_data=json.dumps({
                "event_type": "canvases.loaded",
                "canvases": canvases_data["tabs"],
                "active_canvas": canvases_data["active"],
            }))
        else:
            # Create a blank canvas
            canvas_data = await self._get_or_create_canvas(thread_id)
            await self.send(text_data=json.dumps({
                "event_type": "canvases.loaded",
                "canvases": [{"id": canvas_data["id"], "title": canvas_data["title"], "is_active": True}],
                "active_canvas": canvas_data,
            }))

    async def _handle_canvas_accept(self, data):
        """Set accepted_checkpoint to the latest checkpoint."""
        thread_id = data.get("thread_id") or getattr(self, "_active_thread_id", None)
        canvas_id = data.get("canvas_id")
        if not thread_id:
            return
        result = await self._canvas_accept(thread_id, canvas_id=canvas_id)
        if result:
            event = {
                "event_type": "canvas.accepted",
                "accepted_content": result["accepted_content"],
            }
            if result.get("canvas_id"):
                event["canvas_id"] = result["canvas_id"]
            await self.send(text_data=json.dumps(event))
        else:
            await self.send(text_data=json.dumps({
                "event_type": "error",
                "data": {"message": "Could not accept canvas changes — no checkpoint found."},
            }))

    async def _handle_canvas_revert(self, data):
        """Restore canvas to its accepted checkpoint."""
        thread_id = data.get("thread_id") or getattr(self, "_active_thread_id", None)
        canvas_id = data.get("canvas_id")
        if not thread_id:
            return
        result = await self._canvas_revert(thread_id, canvas_id=canvas_id)
        if result:
            event = {
                "event_type": "canvas.reverted",
                "title": result["title"],
                "content": result["content"],
            }
            if result.get("canvas_id"):
                event["canvas_id"] = result["canvas_id"]
            await self.send(text_data=json.dumps(event))
        else:
            await self.send(text_data=json.dumps({
                "event_type": "error",
                "data": {"message": "Could not revert canvas — no accepted version found."},
            }))

    async def _handle_canvas_save_version(self, data):
        """Save current canvas state as a user checkpoint and set as accepted."""
        thread_id = data.get("thread_id") or getattr(self, "_active_thread_id", None)
        canvas_id = data.get("canvas_id")
        title = data.get("title", "")
        content = data.get("content", "")
        if not thread_id:
            return
        result = await self._canvas_save_version(thread_id, title, content, canvas_id=canvas_id)
        if result:
            event = {
                "event_type": "canvas.version_saved",
                "accepted_content": result["accepted_content"],
            }
            if result.get("canvas_id"):
                event["canvas_id"] = result["canvas_id"]
            await self.send(text_data=json.dumps(event))

    async def _handle_canvas_restore_version(self, data):
        """Restore canvas to a specific checkpoint by ID."""
        thread_id = data.get("thread_id") or getattr(self, "_active_thread_id", None)
        canvas_id = data.get("canvas_id")
        checkpoint_id = data.get("checkpoint_id")
        if not thread_id or not checkpoint_id:
            return
        result = await self._canvas_restore_version(thread_id, checkpoint_id, canvas_id=canvas_id)
        if result:
            event = {
                "event_type": "canvas.restored",
                "title": result["title"],
                "content": result["content"],
            }
            if result.get("canvas_id"):
                event["canvas_id"] = result["canvas_id"]
            await self.send(text_data=json.dumps(event))

    async def _handle_canvas_get_checkpoints(self, data):
        """Return list of checkpoints for the canvas."""
        thread_id = data.get("thread_id") or getattr(self, "_active_thread_id", None)
        canvas_id = data.get("canvas_id")
        if not thread_id:
            return
        checkpoints = await self._canvas_get_checkpoints(thread_id, canvas_id=canvas_id)
        await self.send(text_data=json.dumps({
            "event_type": "canvas.checkpoints",
            "checkpoints": checkpoints,
        }))

    async def _handle_canvas_switch(self, data):
        """Switch the active canvas to a different tab."""
        thread_id = data.get("thread_id") or getattr(self, "_active_thread_id", None)
        canvas_id = data.get("canvas_id")
        if not thread_id or not canvas_id:
            return
        result = await self._switch_canvas(thread_id, canvas_id)
        if result:
            event = {
                "event_type": "canvas.loaded",
                "canvas_id": result["id"],
                "title": result["title"],
                "content": result["content"],
                "accepted_content": result.get("accepted_content"),
                "pending_ai_review": result.get("pending_ai_review", False),
            }
            await self.send(text_data=json.dumps(event))

    async def _handle_canvas_delete(self, data):
        """Soft-delete a canvas (preserved + undoable) and post the Undo pill."""
        thread_id = data.get("thread_id") or getattr(self, "_active_thread_id", None)
        canvas_id = data.get("canvas_id")
        if not thread_id or not canvas_id:
            return
        result = await self._delete_canvas(thread_id, canvas_id)
        if result is None:
            return
        await self._broadcast_canvas_deleted(thread_id, result, actor="user")

    async def _broadcast_canvas_deleted(self, thread_id, result, emit=None, actor="assistant"):
        """Emit the tab/panel update, persist the Undo-pill marker, surface it live.

        Shared by the user trash-button path (`_handle_canvas_delete`, direct
        websocket send, ``actor="user"``) and the agent `canvas_delete` tool path
        (the tool_end watcher, which passes ``emit=self._sink.send_event`` to route
        through the streaming sink, ``actor="assistant"``). ``actor`` decides who the
        marker attributes the deletion to ("You" vs the assistant's name).
        """
        async def _default_emit(evt):
            await self.send(text_data=json.dumps(evt))
        emit = emit or _default_emit
        await emit({
            "event_type": "canvas.deleted",
            "deleted_id": result["deleted_id"],
            "canvases": result["canvases"],
            "active_canvas": result["active_canvas"],
        })
        title = result.get("deleted_title", "")
        message_id = await self._create_canvas_deleted_marker(
            thread_id, result["deleted_id"], title, actor,
        )
        await emit({
            "event_type": "chat.canvas_deleted_marker",
            "message_id": message_id,
            "canvas_id": result["deleted_id"],
            "canvas_title": title,
            "actor": actor,
        })

    async def _handle_canvas_create(self, data):
        """Add a blank canvas to a thread (the user's "+" tab) and open it."""
        from chat.services import MAX_CANVASES_PER_THREAD

        thread_id = data.get("thread_id") or getattr(self, "_active_thread_id", None)
        if not thread_id:
            return
        outcome = await self._create_blank_canvas(thread_id)
        if outcome is None:
            return
        if outcome == "cap":
            await self.send(text_data=json.dumps({
                "event_type": "canvas.create_failed",
                "message": (
                    f"This chat already has the maximum of {MAX_CANVASES_PER_THREAD} "
                    "canvases. Delete one first."
                ),
            }))
            return
        canvases_data = await self._load_all_canvases(thread_id)
        if not canvases_data:
            return
        await self.send(text_data=json.dumps({
            "event_type": "canvases.loaded",
            "canvases": canvases_data["tabs"],
            "active_canvas": canvases_data["active"],
        }))

    async def _handle_canvas_restore(self, data):
        """Restore a soft-deleted canvas (Undo) and resolve its pill."""
        thread_id = data.get("thread_id") or getattr(self, "_active_thread_id", None)
        canvas_id = data.get("canvas_id")
        message_id = data.get("message_id")
        if not thread_id or not canvas_id:
            return
        result = await self._restore_canvas(thread_id, canvas_id)
        if result is None:
            return
        # Re-add the tab + reopen by reusing the canvases.loaded contract.
        await self.send(text_data=json.dumps({
            "event_type": "canvases.loaded",
            "canvases": result["canvases"],
            "active_canvas": result["active_canvas"],
        }))
        if message_id:
            await self._mark_canvas_marker_restored(message_id)
            await self.send(text_data=json.dumps({
                "event_type": "chat.canvas_marker_restored",
                "message_id": str(message_id),
            }))

    @database_sync_to_async
    def _create_canvas_deleted_marker(self, thread_id, canvas_id, canvas_title, actor="assistant"):
        """Persist a UI-only 'canvas deleted' marker message (carries the Undo pill).

        Stored visible-to-user but flagged ``ui_only`` so `_load_history` keeps it
        out of the LLM context. ``actor`` ("user" or "assistant") records who
        deleted the canvas so the marker attributes it correctly on re-render.
        """
        from chat.models import ChatMessage
        msg = ChatMessage.objects.create(
            thread_id=thread_id,
            role="system",
            content="",
            metadata={
                "type": "canvas_deleted",
                "ui_only": True,
                "canvas_id": str(canvas_id),
                "canvas_title": canvas_title,
                "actor": actor,
            },
            is_hidden_from_user=False,
        )
        return str(msg.id)

    @database_sync_to_async
    def _mark_canvas_marker_restored(self, message_id):
        """Flag the deletion marker as restored so its pill drops the Undo button."""
        from chat.models import ChatMessage
        msg = ChatMessage.objects.filter(
            id=message_id, thread__created_by=self.user,
        ).first()
        if msg and isinstance(msg.metadata, dict) and msg.metadata.get("type") == "canvas_deleted":
            msg.metadata = {**msg.metadata, "restored": True}
            msg.save(update_fields=["metadata"])

    async def _send_heartbeats(self, interval=30):
        """Send periodic heartbeat events to keep the connection alive during long operations.

        Also runs while a turn waits for a concurrency slot, where the socket is
        more likely to close underneath it — hence the broad catch, which keeps a
        send on a half-closed socket from surfacing as "Task exception was never
        retrieved" instead of the harmless thing it is.
        """
        try:
            while True:
                await asyncio.sleep(interval)
                await self.send(text_data=json.dumps({"event_type": "heartbeat"}))
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.debug("heartbeat send failed; socket is going away", exc_info=True)

    async def _handle_stop(self, data):
        """Handle a stop request from the client."""
        self._stopped = True

        # Signal the streaming loop to stop
        if self._cancel_event:
            self._cancel_event.set()

        # Cancel the stream lifecycle task (post-processing, title gen, etc.)
        if self._stream_task and not self._stream_task.done():
            self._stream_task.cancel()

        # Cancel the guardrail pipeline task if still running
        if self._guardrail_task and not self._guardrail_task.done():
            self._guardrail_task.cancel()

        # Cancel any active subagents for this thread
        thread_id = data.get("thread_id") or getattr(self, "_active_thread_id", None)
        try:
            if thread_id:
                await self._cancel_active_subagents(thread_id)
                await self.send(text_data=json.dumps({
                    "event_type": "subagents.updated",
                    "active_count": 0,
                    "waiting_count": 0,
                    "runs": [],
                }))
        except Exception:
            logger.exception("Failed to cancel sub-agents on stop thread=%s", thread_id)
        finally:
            # Always ack: the page ignores the stopped turn's events until it does.
            await self.send(text_data=json.dumps({"event_type": "stream.cancelled"}))

    @database_sync_to_async
    def _cancel_active_subagents(self, thread_id):
        """Cancel all active subagent runs for a thread owned by the current user."""
        from django.utils import timezone

        from chat.models import ChatThread, SubAgentRun

        # Verify thread ownership — thread_id may come from client payload
        if not ChatThread.objects.filter(pk=thread_id, created_by=self.user).exists():
            return

        active_qs = SubAgentRun.objects.filter(
            thread_id=thread_id,
            status__in=[SubAgentRun.Status.PENDING, SubAgentRun.Status.RUNNING],
        )

        # Best-effort Celery task revocation — failures must not prevent
        # the database status update for remaining runs.
        for run in active_qs.exclude(celery_task_id=""):
            try:
                from celery.result import AsyncResult

                # Plain revoke() (no terminate=True): it discards a not-yet-started
                # run from the queue. A running run is stopped cooperatively by the
                # status=FAILED update below (run_subagent polls _is_cancelled).
                # terminate=True raises NotImplementedError on the --pool=threads
                # worker (it can't kill a thread), i.e. a no-op-that-errors (WILFRED-8D).
                AsyncResult(run.celery_task_id).revoke()
            except Exception:
                logger.warning(
                    "Failed to revoke Celery task %s for SubAgentRun %s",
                    run.celery_task_id,
                    run.id,
                )

        # Single bulk UPDATE instead of per-row save
        active_qs.update(
            status=SubAgentRun.Status.FAILED,
            error="Cancelled by user.",
            completed_at=timezone.now(),
        )

        # A cancelled run that was dispatched but not yet started is discarded
        # by Celery at delivery without running the task, so nothing else would
        # hand its slot to the next waiting run before the sweeper's next tick.
        try:
            from chat.subagent_limits import dispatch_pending_subagents

            dispatch_pending_subagents()
        except Exception:
            logger.warning(
                "Dispatch after cancelling sub-agents in thread %s failed",
                thread_id, exc_info=True,
            )

    async def _await_reply_persisted(self, turn) -> None:
        """Hold a follow-up message until the previous turn's delivered reply is saved.

        The browser re-enables the composer on the turn's final ``message_end``;
        the reply row is written right after it (_stream_response). A message in
        that gap used to cancel the turn before the write and lose the reply.
        A turn whose answer was NOT delivered (still streaming) is not waited
        for — a mid-stream message still supersedes it at once. Bounded by
        CHAT_REPLY_PERSIST_WAIT_SECONDS; this runs inside receive(), so it must
        stay short (normally one DB write).
        """
        if turn is None or not turn.answer_delivered or turn.reply_persisted.is_set():
            return
        from django.conf import settings

        timeout = float(getattr(settings, "CHAT_REPLY_PERSIST_WAIT_SECONDS", 30) or 0)
        try:
            await asyncio.wait_for(turn.reply_persisted.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning(
                "previous reply not saved after %.1fs; cancelling its turn anyway thread=%s",
                timeout, getattr(self, "_active_thread_id", None),
            )

    async def _handle_chat_message(self, data, *, seed_mode: bool = False):
        """Handle a user-sent (or server-seeded) chat message.

        When ``seed_mode`` is True, the caller has already persisted the user
        message and we skip the empty-content check, the slash-command path,
        message persistence, and the user-content guardrail pipeline. This is
        used by the "edit skill in chat" flow to auto-trigger Wilfred's first
        assistant turn against a hidden seed message.
        """
        content = (data.get("content") or "").strip()
        if not seed_mode:
            self._stopped = False
            # Cancel any running stream so the new message starts clean — but
            # first let a turn whose answer was already delivered finish saving
            # it (the composer unlocks on message_end, before the save lands).
            if self._stream_task and not self._stream_task.done():
                await self._await_reply_persisted(self._turn)
            if self._stream_task and not self._stream_task.done():
                if self._cancel_event:
                    self._cancel_event.set()
                self._stream_task.cancel()
                try:
                    await self._stream_task
                except asyncio.CancelledError:
                    pass
            if not content:
                await self.send(text_data=json.dumps({"error": "Empty message"}))
                return

            if len(content) > MESSAGE_MAX_CHARS:
                await self.send(text_data=json.dumps({
                    "error": f"Message is too long ({len(content):,} characters). "
                             f"The limit is {MESSAGE_MAX_CHARS:,} characters.",
                }))
                return

            if content.startswith("/"):
                await self._handle_slash_command(content, data)
                return

        thread_id = data.get("thread_id")
        # Validate before the value is ever persisted into message metadata: a
        # non-UUID here would raise on every later turn's attachment load.
        attachment_ids = _valid_uuids(data.get("attachment_ids"))

        # Per-message model and thinking overrides
        requested_model = data.get("model") or None
        if requested_model:
            from llm.model_registry import canonical_model_id

            requested_model = canonical_model_id(requested_model) or requested_model
        thinking_level = data.get("thinking_level")

        # Allow payload to specify data_room_ids (e.g. for new threads)
        payload_room_ids = data.get("data_room_ids")
        payload_rooms_validated: list[int] = []
        if payload_room_ids and isinstance(payload_room_ids, list):
            validated = []
            for rid in payload_room_ids:
                room = await self._validate_data_room(rid)
                if room:
                    validated.append(room["id"])
            self.data_room_ids = validated
            payload_rooms_validated = validated

        # Allow payload to specify skill_ids — resolved after thread creation
        # so the payload value can override DB state when needed. None (key
        # absent) = keep whatever the thread has; a list (including empty) = the
        # desired full set, access-gated, deduped, and capped.
        payload_skill_ids = data.get("skill_ids")
        # A brand-new chat can't persist its open canvas the normal way (that path
        # needs a thread that doesn't exist yet — chat.html saveCanvasNow bails on
        # !activeThreadId), so the client carries the pasted canvas on the FIRST
        # message. We persist + activate it right after thread creation, before the
        # turn assembles context, so turn 1 can see it. See _persist_pasted_canvas.
        payload_canvas_content = data.get("canvas_content")
        payload_canvas_title = data.get("canvas_title")
        payload_skills_validated: list[str] | None = None
        if isinstance(payload_skill_ids, list):
            from asgiref.sync import sync_to_async

            from agent_skills.resources import trim_ids_to_budget

            validated_skills, refused = await self._validate_skills(
                payload_skill_ids, thread_id
            )
            aim = self.resolved_prefs.max_context_tokens if self.resolved_prefs else None
            payload_skills_validated = await sync_to_async(trim_ids_to_budget)(
                [s["id"] for s in validated_skills], None, aim
            )
            if refused:
                # Keep the UI's pills honest: drop what the safety-scan gate
                # refused and say why.
                kept = set(payload_skills_validated)
                await self.send(text_data=json.dumps({
                    "event_type": "skills.set",
                    "skills": [s for s in validated_skills if s["id"] in kept],
                    "trimmed": [],
                    "refused": refused,
                }))

        try:
            # Get or create thread
            thread, created = await self._get_or_create_thread(thread_id)
            self._active_thread_id = str(thread.id)

            # Join the thread's broadcast group so sub-agent completion
            # notifications reach this consumer — for ANY thread this session
            # has not joined yet, not only one it created just now. The
            # attachment-upload and canvas-import flows pre-create the thread
            # over HTTP (/chat/api/threads/create/), so the first chat.message
            # arrives with created=False on a consumer that never loaded a
            # thread (_current_thread_id still None): the completion group_send
            # then has no member, subagent_completed and the watchdog tick bail
            # on the thread-id mismatch (the watchdog dies on its first tick),
            # and the orchestrator never wakes until the user types "continue"
            # (prod, 2026-10-15: every sub-agent round of a new chat started
            # with a PDF). Mirrors _handle_load_thread's switch.
            if self._current_thread_id != str(thread.id):
                if self._current_thread_id:
                    await self._safe_group_discard(f"thread_{self._current_thread_id}")
                    await self._cancel_subagent_watch()
                self._current_thread_id = str(thread.id)
                await self._safe_group_add(f"thread_{thread.id}")

            if created:
                # Persist session data_room_ids as M2M for new threads
                if self.data_room_ids:
                    await self._persist_data_room_links(thread.id, self.data_room_ids)
                # Apply payload skills to memory (and persist for new threads)
                if payload_skills_validated is not None:
                    self.active_skill_ids = payload_skills_validated
                if self.active_skill_ids:
                    await self._persist_thread_skills(str(thread.id), self.active_skill_ids)

                await self.send(text_data=json.dumps({
                    "event_type": "thread.created",
                    "thread_id": str(thread.id),
                }))

                # Persist a canvas the client pasted before this thread existed
                # (new-chat flow). Emitted AFTER thread.created so the client has
                # adopted activeThreadId first; the canvas.updated echo then lets it
                # adopt the new canvas_id (its next save targets this row instead of
                # creating a duplicate "Untitled document").
                if payload_canvas_content and payload_canvas_content.strip():
                    canvas_echo = await self._persist_pasted_canvas(
                        str(thread.id), payload_canvas_title, payload_canvas_content,
                    )
                    await self.send(text_data=json.dumps({
                        "event_type": "canvas.updated",
                        "canvas_id": canvas_echo["id"],
                        "title": canvas_echo["title"],
                        "content": canvas_echo["content"],
                        "accepted_content": canvas_echo["accepted_content"],
                        "pending_ai_review": canvas_echo["pending_ai_review"],
                        **({
                            "truncated": True,
                            "original_chars": canvas_echo["original_chars"],
                        } if canvas_echo["original_chars"] else {}),
                    }))
            else:
                # Sync session state from the thread's persisted data to
                # prevent stale values leaking from a previously loaded thread.
                thread_dr, skills_data = await asyncio.gather(
                    self._load_thread_data_rooms(str(thread.id)),
                    self._load_thread_skills(str(thread.id)),
                )
                self.data_room_ids = thread_dr["data_room_ids"] if thread_dr else []
                self.active_skill_ids = [s["id"] for s in skills_data]

                # Payload data rooms the thread doesn't have yet are attached —
                # the thread was pre-created over HTTP (file upload, canvas
                # import) after the user picked a room in the new-chat composer,
                # so the pick never reached the DB. Additive only: detaching goes
                # through detach_data_room, never through a message payload.
                if thread_dr is not None:
                    missing_rooms = [
                        rid for rid in payload_rooms_validated
                        if rid not in self.data_room_ids
                    ]
                    if missing_rooms:
                        await self._persist_data_room_links(thread.id, missing_rooms)
                        self.data_room_ids = self.data_room_ids + missing_rooms

                # Payload skills override DB state — handles the case where the
                # thread was created without skills (e.g. by file upload) but the
                # user attached some in the UI before sending. An empty list
                # clears; None (key absent) leaves the DB state untouched.
                if (
                    payload_skills_validated is not None
                    and payload_skills_validated != self.active_skill_ids
                ):
                    self.active_skill_ids = payload_skills_validated
                    await self._persist_thread_skills(
                        str(thread.id), payload_skills_validated
                    )

            # Persist user message (skipped in seed mode — caller pre-persisted it)
            user_message = None
            if not seed_mode:
                user_metadata = {}
                if attachment_ids:
                    user_metadata["attachment_ids"] = attachment_ids
                # The user painted an area of an image to change (mask painter).
                image_edit = await self._resolve_image_edit(data.get("image_edit"), thread)
                if image_edit:
                    user_metadata["image_edit"] = image_edit
                user_message = await self._create_message(
                    thread, "user", content, metadata=user_metadata or None,
                )

                # Link attachments to the saved message
                if attachment_ids:
                    await self._link_attachments(attachment_ids, thread, user_message)

            # Check if user is suspended mid-session
            if await self._check_suspension():
                await self.send(text_data=json.dumps({
                    "event_type": "guardrail.suspended",
                    "data": {"message": "Your account has been suspended. Please contact your system administrator."},
                }))
                return

            # Check if monthly budget is exceeded
            budget_exceeded = await self._check_budget_exceeded()
            if budget_exceeded:
                reason = budget_exceeded["exceeded_reason"]
                reset_date = budget_exceeded["reset_date"]
                if reason == "org":
                    msg = f"Your organization's monthly budget has been reached. Usage resets on {reset_date}."
                else:
                    msg = f"Your monthly usage budget has been reached. Usage resets on {reset_date}."
                await self.send(text_data=json.dumps({
                    "event_type": "budget.exceeded",
                    "data": {"message": msg, "reset_date": reset_date},
                }))
                return

            # --- Guardrail check: Layer 0 (heuristic, instant) ---
            # Skipped in seed mode — the seed text is server-controlled.
            from guardrails.service import check_heuristics, run_classifier_pipeline

            org_id = await self._get_org_id()
            if not seed_mode:
                heuristic_verdict = await check_heuristics(
                    text=content,
                    user=self.user,
                    thread_id=str(thread.id),
                    org_id=org_id,
                )

                if heuristic_verdict.action == "block":
                    await self._redact_messages(
                        thread, redact_assistant=False,
                        from_message_id=user_message.pk if user_message else None,
                    )
                    await self.send(text_data=json.dumps({
                        "event_type": "guardrail.blocked",
                        "data": {"message": heuristic_verdict.message, "redact": True},
                    }))
                    return

            # Fresh per-turn state. A superseded turn's guardrail task keeps a
            # reference to ITS OWN _TurnState, so a late verdict can never
            # intercept this turn's stream or redact this turn's message.
            turn = _TurnState(
                cancel_event=threading.Event(),
                stream_finished=asyncio.Event(),
                user_message_id=user_message.pk if user_message else None,
                attachment_ids=[] if seed_mode else [str(a) for a in attachment_ids],
            )
            self._turn = turn
            self._cancel_event = turn.cancel_event
            self._guardrail_task = None

            # Guardrail Layers 1+2 (classifier + reviewer). Skipped in seed mode
            # (server-controlled text).
            if not seed_mode:
                if heuristic_verdict.heuristic_result.is_suspicious:
                    # Hold mode: the Layer 0 heuristic flagged this as suspicious, so run
                    # the full pipeline to completion BEFORE streaming. An elevated-risk
                    # message must not stream tokens to the client ahead of the verdict
                    # (the parallel path below only redacts after the fact). Only this
                    # heuristic-flagged subset pays the extra round-trip.
                    hold_verdict = await run_classifier_pipeline(
                        text=content,
                        user=self.user,
                        heuristic_result=heuristic_verdict.heuristic_result,
                        thread_id=str(thread.id),
                        org_id=org_id,
                        message_id=turn.user_message_id,
                    )
                    if hold_verdict.action == "block":
                        await self._redact_messages(
                            thread, redact_assistant=False,
                            from_message_id=turn.user_message_id,
                        )
                        await self.send(text_data=json.dumps({
                            "event_type": "guardrail.blocked",
                            "data": {"message": hold_verdict.message, "redact": True},
                        }))
                        return
                    if hold_verdict.action == "suspend":
                        await self._redact_messages(
                            thread, redact_assistant=False,
                            from_message_id=turn.user_message_id,
                        )
                        await self.send(text_data=json.dumps({
                            "event_type": "guardrail.suspended",
                            "data": {"message": hold_verdict.message, "redact": True},
                        }))
                        return
                    if hold_verdict.action == "warn":
                        # Stream is safe to proceed; deliver the warning after it ends.
                        turn.warn_verdict = hold_verdict
                    # dismiss/allow → just proceed; the pipeline has already run.
                else:
                    # Clean heuristic: run Layers 1+2 in parallel with the LLM stream
                    # (see guardrails/service.py "parallel pipeline tradeoff").
                    turn.guardrail_task = asyncio.create_task(
                        self._run_guardrail_pipeline(
                            content, heuristic_verdict.heuristic_result,
                            thread, org_id, turn,
                        )
                    )
                    # Kept on self too so _handle_stop / disconnect can cancel
                    # the *current* turn's pipeline.
                    self._guardrail_task = turn.guardrail_task

            # Refresh preferences per message so toggles (e.g. the "+" menu
            # autonomy switch) take effect on the next turn without requiring
            # a WebSocket reconnect. get_preferences() is cheap.
            self.resolved_prefs = await self._resolve_preferences()

            # Resolve model early for dynamic history budget
            from core.preferences import resolve_thread_model
            prefs = self.resolved_prefs
            if requested_model and prefs and requested_model in prefs.allowed_models:
                model = requested_model
            else:
                model = resolve_thread_model(thread.model, prefs) if prefs else None

            try:
                thinking_level = _resolve_reasoning_level(model, thinking_level)
            except ValueError as exc:
                if not _is_retired_model_id(requested_model):
                    await self._sink.send_event({
                        "event_type": "error",
                        "data": {"message": str(exc), "error_code": "invalid_reasoning_level"},
                    })
                    return
                # A page loaded before the model was retired still sends the old
                # id with one of ITS levels; the successor may not offer it
                # ("off" on Sonnet 5 -> 5.5). Use the successor's default.
                thinking_level = _resolve_reasoning_level(model, None)

            # Remember the effective model on the thread so reopening honors it.
            if model and thread.model != model:
                await self._persist_thread_model(thread, model)

            # Automatic model choice: route in parallel with the rest of turn
            # start; _stream_and_finalize awaits the decision before assembly.
            # A concrete model request turns Automatic off for the thread.
            auto_route_task = None
            if prefs and self._wants_auto_model(thread, requested_model, prefs):
                auto_route_task = asyncio.create_task(
                    self._route_auto_turn(thread, prefs, model, turn)
                )
            elif requested_model and (thread.auto_route or {}).get("enabled"):
                await self._update_auto_route(thread, enabled=False, category=None)

            max_context_tokens = prefs.max_context_tokens if prefs else None

            # A server-seeded continuation (e.g. a background sub-agent finished)
            # on a "fresh" loop thread must not replay the whole 1:1 loop thread —
            # that backlog grows unbounded across passes and overflows the context
            # window. Scope it to the current pass instead. Human messages and
            # conversational loops keep full history.
            history_mode = "conversational"
            if seed_mode and await self._is_fresh_loop_thread(thread.id):
                history_mode = "loop_pass"

            # Launch streaming + post-processing as a background task so
            # the dispatch loop stays free for chat.stop and other messages.
            # Turn-input assembly happens inside that task rather than here, so
            # the history snapshot is taken when the turn actually starts.
            self._stream_task = asyncio.create_task(
                self._stream_and_finalize_tagged(
                    thread,
                    content=content,
                    requested_model=requested_model,
                    thinking_level=thinking_level,
                    resolved_model=model,
                    max_context_tokens=max_context_tokens,
                    history_mode=history_mode,
                    turn=turn,
                    seed_mode=seed_mode,
                    auto_route_task=auto_route_task,
                )
            )

        except Exception:
            logger.exception("Error handling chat message")
            await self.send(text_data=json.dumps({
                "event_type": "error",
                "data": {"message": "An error occurred processing your message."},
            }))

    async def _stream_and_finalize_tagged(self, thread, **kwargs):
        """``_stream_and_finalize`` under a Sentry isolation scope tagged with the
        thread id, so every event the turn emits — from this task, the heartbeat
        and guardrail tasks it spawns and the tool-call threads — is found with
        the same ``thread_id:<uuid>`` query as the thread's sub-agent runs
        (``chat/tasks.py``). Forked rather than set on the current scope: a
        consumer has no per-connection Sentry isolation, so a bare tag would
        land on the process-wide scope and leak into every connection's events.
        """
        with sentry_scope(thread_id=str(thread.id), agent_kind="main"):
            await self._stream_and_finalize(thread, **kwargs)

    async def _stream_and_finalize(
        self, thread, *,
        content, requested_model, thinking_level, resolved_model,
        max_context_tokens, history_mode, turn, seed_mode, auto_route_task=None,
    ):
        """Wait for a turn slot, assemble inputs, stream, and post-process.

        Runs as a background ``asyncio.Task`` so the dispatch loop stays
        free for ``chat.stop`` and other messages. All guardrail coordination
        goes through this turn's ``_TurnState`` so a superseded turn's late
        verdict can't leak into this one.

        The concurrency wait MUST happen here and never in
        ``_handle_chat_message``, which ``receive()`` awaits: a wait there would
        freeze the whole socket, and ``_handle_stop`` would have no
        ``_stream_task`` to cancel, leaving a queued turn unstoppable.

        The gate covers assembly, streaming and guardrail finalization only.
        Title generation and summarization run after the slot is released, so a
        turn whose answer already looks finished never holds a slot away from
        another tab.

        Before the slot is even requested the turn waits for the message's
        attachments to finish worker-side processing (``_wait_for_attachments``,
        bounded by ``CHAT_ATTACHMENT_READY_TIMEOUT_SECONDS``) — deliberately
        outside the gate so a slow render never occupies one of the system
        slots. The gate keeps its own timeout, so the two waits never add up
        inside the sub-agent report lease.
        """
        meta: dict = {}
        queue_hb: asyncio.Task | None = None

        async def _on_queued(reason, position):
            nonlocal queue_hb
            if reason != "thread_busy":
                turn.gate_queued = True  # see disconnect()
            await self._sink.send_event({
                "event_type": "turn.queued",
                "data": {"reason": reason, "position": position},
            })
            # Keep the browser's stream timeout resetting while we wait;
            # _stream_response starts its own heartbeat once streaming begins.
            if self._sink.wants_heartbeats and queue_hb is None:
                queue_hb = asyncio.create_task(self._send_heartbeats())

        async def _on_waiting(names, progress=None):
            # Sent when the hold starts and again whenever the worker's progress
            # summary changes ({name, stage, current, total} of the first pending
            # file, or None); the client retitles the bubble's spinner.
            nonlocal queue_hb
            await self._sink.send_event({
                "event_type": "turn.waiting_for_attachments",
                "data": {"names": names, "count": len(names), "progress": progress},
            })
            if self._sink.wants_heartbeats and queue_hb is None:
                queue_hb = asyncio.create_task(self._send_heartbeats())

        try:
            if not await self._wait_for_attachments(
                thread, turn, seed_mode=seed_mode, on_waiting=_on_waiting,
            ):
                # Stopped or superseded while waiting: same exit as below.
                if self._turn is turn:
                    self._cancel_event = None
                return

            # Automatic: the route ran alongside the attachment hold. Outside the
            # gate (it can take a few seconds) and before assembly (history
            # budgets depend on the model). _route_auto_turn never raises.
            if auto_route_task is not None:
                decision = await auto_route_task
                auto_route_task = None
                resolved_model = decision.model
                try:
                    thinking_level = _resolve_reasoning_level(resolved_model, decision.thinking_level)
                except ValueError:
                    thinking_level = _resolve_reasoning_level(resolved_model, None)
                await self._apply_auto_route(thread, decision, thinking_level, turn)

            # One turn at a time per thread, across tabs, devices and processes
            # (a detached turn, a loop turn on the worker): wait here — after the
            # attachment hold, before the gate, so no gate slot is held while
            # waiting — until the running turn has saved its reply, so this one
            # is assembled on a history that has it. Fail-open on cache trouble.
            lease = await thread_turn_lease.wait_until_free(
                str(thread.id),
                kind="seed" if seed_mode else "chat",
                user_message_id=turn.user_message_id,
                should_stop=lambda: (
                    self._stopped or turn.cancel_event.is_set() or self._turn is not turn
                ),
                on_waiting=lambda: _on_queued("thread_busy", 1),
            )
            if lease is None:
                # Stopped or superseded while waiting: same exit as above.
                if self._turn is turn:
                    self._cancel_event = None
                return
            turn.thread_lease = lease
            turn.lease_keepalive_task = asyncio.create_task(thread_turn_lease.keep_alive(lease))
            await self._announce_turn_started(thread.id, lease)
            if lease.waited and turn.user_message_id and not seed_mode:
                # The message was saved when it was sent — before the reply of the
                # turn it waited for. Move it after that reply, so history (and the
                # thread on reload) reads question → answer → this question.
                await self._move_user_message_to_now(turn.user_message_id)

            async with turn_gate.slot(self.user.pk, on_queued=_on_queued):
                if queue_hb is not None:
                    queue_hb.cancel()
                    queue_hb = None

                # A stop, a newer message, or a guardrail verdict may have landed
                # while this turn waited in line. Bail out without streaming; the
                # `finally` below still applies and redacts the verdict.
                if (
                    self._stopped
                    or turn.cancel_event.is_set()
                    or turn.guardrail_intercepted
                    or self._turn is not turn
                ):
                    if self._turn is turn:
                        self._cancel_event = None
                    return

                turn.slot_held = True

                # Gather history + context and build the layered system prompt.
                # Deliberately here and not in the dispatch loop: the snapshot
                # then reflects the moment the turn runs, which for a turn that
                # queued behind another tab is not the moment it was accepted.
                (static_system, history, semi_static_system, dynamic_context_data, meta,
                 tools, selected_tool_schemas) = (
                    await self._assemble_turn_inputs(
                        thread, content,
                        model=resolved_model, max_context_tokens=max_context_tokens,
                        history_mode=history_mode, thinking_level=thinking_level,
                    )
                )
                turn.pending_subagent_run_ids = list(meta.get("subagent_run_ids") or [])

                await self._stream_response(
                    thread, static_system, history,
                    semi_static_system=semi_static_system,
                    dynamic_context_data=dynamic_context_data,
                    requested_model=requested_model, thinking_level=thinking_level,
                    resolved_model=resolved_model,
                    turn=turn,
                    seed_mode=seed_mode,
                    tools=tools, selected_tool_schemas=selected_tool_schemas,
                )

                # Apply this turn's guardrail verdict: await the pipeline and redact
                # any intercepted content. Runs here on the normal path and again in
                # `finally` (idempotent) so a stop/disconnect race can't skip redaction.
                await self._finalize_guardrail(thread, turn)
                # When and on what this turn ran: the next turn's cache-warmth
                # check (chat.auto_model.is_cache_warm). Manual turns too, so
                # switching to Automatic keeps a warm model.
                await self._record_turn_end(thread, resolved_model, thinking_level)
                # The reply is saved (and redacted if intercepted): a turn queued
                # on this thread may start now, before title/cost work below.
                await self._release_thread_turn(turn)
            # --- slot released here ---

            if self._stopped or turn.guardrail_intercepted:
                # Stopped or intercepted → skip the post-stream work below.
                return

            # Send guardrail warning after stream if the pipeline flagged but allowed
            if turn.warn_verdict:
                await self._sink.send_event({
                    "event_type": "guardrail.warning",
                    "data": {"message": turn.warn_verdict.message},
                })

            # Send updated thread cost
            thread_cost = await self._get_thread_cost(str(thread.id))
            await self._sink.send_event({
                "event_type": "thread.cost_updated",
                "thread_cost_usd": thread_cost,
            })

            if not self._stopped and not seed_mode and not thread.title:
                await self._generate_thread_title(thread, content)

            # Checkpointed history (not fresh/scoped passes): fold the older
            # rounds into the summary once this turn pushed it past the fraction.
            if "over_budget" in meta and not meta.get("scoped"):
                self._schedule_checkpoint(thread, meta.get("budgets"))

        except turn_gate.TurnQueueTimeout:
            logger.warning(
                "chat turn gave up waiting for a slot thread=%s seed=%s",
                thread.id, seed_mode,
            )
            if self._turn is turn:
                self._cancel_event = None
            # A seeded continuation has no user message to resend, and its
            # reported_at lease expires on the same clock so the sub-agent
            # watchdog re-claims it. Telling a human to "send again" for a turn
            # they never sent would be worse than staying quiet.
            if not seed_mode and not self._stopped and not turn.cancel_event.is_set():
                await self._sink.send_event({
                    "event_type": "error",
                    "data": {
                        "message": (
                            "Wilfred is handling several requests right now. "
                            "Please send your message again."
                        ),
                        "error_code": "turn_queue_timeout",
                    },
                })
        except thread_turn_lease.ThreadBusyTimeout:
            # A user's turn that gives up is an error they see (WARNING). A seeded
            # continuation that gives up is the expected outcome of a running turn
            # that outlasts the wait — nothing is lost, the result is re-claimed —
            # so it is INFO: seven of these in a row were WILFRED-AR.
            logger.log(
                logging.INFO if seed_mode else logging.WARNING,
                "chat turn gave up waiting for the thread's running turn thread=%s seed=%s",
                thread.id, seed_mode,
            )
            if self._turn is turn:
                self._cancel_event = None
            # Same as the gate timeout: the user message stays saved; a seeded
            # continuation stays quiet (its reported_at lease re-claims it).
            if not seed_mode and not self._stopped and not turn.cancel_event.is_set():
                await self._sink.send_event({
                    "event_type": "error",
                    "data": {
                        "message": (
                            "Wilfred is still working on the previous message in this "
                            "chat. Please send yours again in a moment."
                        ),
                        "error_code": "thread_busy_timeout",
                    },
                })
        except HistoryTooLarge:
            # Logged (Sentry) and marked in the thread by _fit_history.
            if self._turn is turn:
                self._cancel_event = None
            if not self._stopped:
                await self._sink.send_event({
                    "event_type": "error",
                    "data": {
                        "message": history_too_large_message(),
                        "error_code": "history_too_large",
                    },
                })
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("Error in stream lifecycle")
            try:
                await self._sink.send_event({
                    "event_type": "error",
                    "data": {"message": "An error occurred processing your message."},
                })
            except Exception:
                pass
        finally:
            # Cancel without awaiting: this `finally` may be unwinding a
            # cancellation, and awaiting there can be interrupted by a second one.
            if queue_hb is not None:
                queue_hb.cancel()
            if auto_route_task is not None:
                auto_route_task.cancel()  # turn ended before it was awaited
            # Redaction of guardrail-intercepted content must run even when the
            # turn was stopped / cancelled / disconnected mid-flight (the try above
            # returns early on stop). Idempotent via turn.guardrail_redacted.
            await self._finalize_guardrail(thread, turn)
            # Free the thread for a queued turn (idempotent; normally already done
            # after the stream). Before the seed-continuation block below, so a
            # continuation never waits on its own parent's lease.
            await self._release_thread_turn(turn)

            # Render the decks this turn changed so the user's filmstrip refreshes
            # (worker task; the per-slide render cache makes an already-previewed
            # deck nearly free). Best-effort — must not break the turn.
            if turn.modified_slide_set_ids:
                try:
                    await self._dispatch_deck_previews(list(turn.modified_slide_set_ids))
                except Exception:
                    logger.exception("Failed to dispatch deck previews")

            # Resync the sub-agent status bar and arm the self-heal watchdog —
            # this turn may have dispatched sub-agents (the watchdog then covers
            # lost completion events) or consumed results while the bar was
            # stale. Best-effort; must not break the turn.
            if self._turn is turn and not self._stopped:
                try:
                    update = await self._subagents_updated_event(str(thread.id))
                    await self._sink.send_event(update)
                    if update["active_count"] > 0:
                        self._ensure_subagent_watch(str(thread.id))
                except Exception:
                    logger.exception("Failed to resync sub-agent status")

            # Seed a continuation for any sub-agent result that arrived while the
            # stream ran — the claim only sees runs still undelivered, so the
            # outcomes this turn just replayed (marked on persist) are excluded
            # while one that landed mid-stream is not. ONLY if this turn is
            # still the current, live turn of a connected session
            # (_should_seed_continuation): a cancelled / superseded turn must not
            # spawn a second concurrent stream, and a detached one finishes its
            # single turn and leaves the continuation to whichever live consumer
            # claims it.
            if (
                self._should_seed_continuation(turn)
                and await self._claim_unreported_subagents(str(thread.id))
            ):
                await self._handle_chat_message(
                    {"thread_id": str(thread.id), "content": ""},
                    seed_mode=True,
                )

    @database_sync_to_async
    def _move_user_message_to_now(self, message_id) -> None:
        from django.utils import timezone

        from chat.models import ChatMessage

        ChatMessage.objects.filter(pk=message_id, role="user").update(created_at=timezone.now())

    async def _release_thread_turn(self, turn) -> None:
        """Release this turn's per-thread lease (thread_turn_lease). Idempotent.

        The cache call runs as an executor job awaited through ``shield``: if the
        turn is being cancelled (again) while releasing, the job still finishes
        and the thread is not left locked until the lease's TTL.
        """
        if turn is None:
            return
        task = turn.lease_keepalive_task
        turn.lease_keepalive_task = None
        if task is not None:
            task.cancel()
        lease = turn.thread_lease
        turn.thread_lease = None
        if lease is None:
            return
        future = asyncio.get_running_loop().run_in_executor(None, thread_turn_lease.release, lease)
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("Failed to release the thread turn lease thread=%s", lease.thread_id)

    async def _finalize_guardrail(self, thread, turn):
        """Await this turn's guardrail pipeline and redact any intercepted content.

        Idempotent (guarded by ``turn.guardrail_redacted``) so it can run both on
        the normal post-stream path and again from ``finally`` — the latter ensures
        a stop/disconnect that races a guardrail block still redacts the flagged
        message and canvases instead of leaving them persisted.
        """
        if turn.guardrail_redacted:
            return
        if turn.guardrail_task and not turn.guardrail_task.done():
            try:
                await turn.guardrail_task
            except asyncio.CancelledError:
                pass
        if turn.guardrail_intercepted:
            turn.guardrail_redacted = True
            await self._redact_messages(thread, from_message_id=turn.user_message_id)
            redacted_ids = await self._redact_canvases(thread, turn)
            for cid in redacted_ids:
                canvas_data = await self._get_canvas_for_redaction_event(thread, cid)
                if canvas_data:
                    await self._sink.send_event(canvas_data)
            for deck_event in await self._redact_slide_decks(thread, turn):
                await self._sink.send_event(deck_event)

    @database_sync_to_async
    def _is_fresh_loop_thread(self, thread_id):
        """True when this thread is a loop thread whose history mode is ``fresh``.

        Used to scope auto-triggered continuations (sub-agent completions) to the
        current pass so a fresh loop's unbounded 1:1 thread isn't replayed wholesale.
        """
        from chat.models import Loop

        loop = Loop.objects.filter(thread_id=thread_id).only("history_mode").first()
        return loop is not None and loop.history_mode == Loop.HistoryMode.FRESH

    async def _assemble_turn_inputs(
        self, thread, content, *,
        model, max_context_tokens,
        history_mode="conversational",
        is_loop_turn=False, thinking_level=None,
    ):
        """Gather history + context and build the layered system prompt.

        Shared by the interactive turn (``_handle_chat_message``) and the
        headless loop turn (``run_turn_to_completion``). Returns the 7-tuple
        ``(static_system, history, semi_static_system, dynamic_context_data,
        meta, tools, selected_tool_schemas)``.

        The overhead sources (system prompts, tool schemas, and the semi-static/
        dynamic preamble) are built FIRST and measured with tiktoken, then history
        is windowed with ``reserved_tokens=<measured overhead>`` so
        ``max_context_tokens`` reflects the real per-turn footprint (skills with
        large instructions can be tens of thousands of tokens) rather than a flat
        guess. Tools are resolved once here and returned so ``_stream_response``
        reuses the same schema objects.

        ``history_mode`` (turn-level; distinct from the persisted
        ``Loop.history_mode`` field which is only ``fresh``/``conversational``):
          - ``"conversational"``: token-aware history from the thread (rolling
            summary + recent window) — the normal chat behaviour.
          - ``"fresh"``: no prior conversation; history is just the current user
            message (``content``) so each scheduled run starts clean.
          - ``"loop_pass"``: history scoped to the current loop pass (messages at
            or after the latest ``loop_run`` marker) — used for the auto-triggered
            continuation after a background sub-agent finishes on a fresh loop
            thread, so it sees its own pass + the sub-agent result but not the
            unbounded cross-pass backlog.
        """
        prefs = self.resolved_prefs

        from chat.prompts import (
            build_dynamic_context,
            build_last_message_preamble,
            build_semi_static_prompt,
            build_static_system_prompt,
        )

        # -- 1. Build the history-INDEPENDENT overhead sources first. None of
        #       these depend on the conversation history, so they can be built and
        #       measured before history is windowed. --
        doc_context = None
        if self.data_room_ids:
            doc_context = await self._get_document_context(self.data_room_ids, content)
        data_rooms = None
        if self.data_room_ids:
            data_rooms = await self._get_data_room_info(self.data_room_ids)
        org_name = await self._get_organization_name()
        try:
            canvases_info = await self._get_canvases_for_prompt(str(thread.id))
        except Exception:
            logger.exception("Failed to load canvases for thread %s", thread.id)
            canvases_info = None
        try:
            active_deck, slide_decks = await self._get_active_deck_for_prompt(str(thread.id))
        except Exception:
            logger.exception("Failed to load active deck for thread %s", thread.id)
            active_deck, slide_decks = None, None
        skill_objs = []
        for sid in self.active_skill_ids:
            skill_obj = await self._load_skill(sid)
            if skill_obj is not None:
                skill_objs.append(skill_obj)
        # Who attached each skill (for the slug line under # Relevant skills).
        # Omitted when the agent may not manage skills: the detach hint would
        # point at a tool that _resolve_selected_tools strips.
        skill_origins = (
            await self._load_thread_skill_origins(str(thread.id))
            if skill_objs and prefs and prefs.allow_agent_attach_skills
            else {}
        )
        tasks = await self._get_thread_tasks(str(thread.id))
        subagent_runs = await self._get_subagent_runs(str(thread.id)) if self._has_tool("chat_subagent_create") else None
        parallel_subagents = prefs.parallel_subagents if prefs else True
        static_system = build_static_system_prompt(
            organization_name=org_name,
            has_subagent_tool=self._has_tool("chat_subagent_create"),
            has_task_tool=self._has_tool("chat_task_update"),
            parallel_subagents=parallel_subagents,
        )
        available_skills_for_prompt = (
            prefs.allowed_skills
            if prefs and prefs.allow_agent_attach_skills
            else None
        )
        # Sub-agent specializations are only actionable when the orchestrator
        # can actually spawn sub-agents. Listed: the always-available ones plus
        # those an attached skill names in ``subagents`` (listing only —
        # chat_subagent_create still accepts any enabled specialization).
        from agent_skills.services import visible_specializations

        specializations_for_prompt = (
            visible_specializations(prefs.allowed_specializations, skill_objs)
            if prefs and self._has_tool("chat_subagent_create")
            else None
        )
        semi_static_system = build_semi_static_prompt(
            data_rooms=data_rooms,
            canvases=canvases_info["canvases"] if canvases_info else None,
            skills=skill_objs,
            soul=self._soul,
            organization_name=org_name,
            organization_description=self._org_description or None,
            user_context=self._user_context,
            available_skills=available_skills_for_prompt,
            specializations=specializations_for_prompt,
            skill_origins=skill_origins,
        )
        scratchpad = getattr(thread, "scratchpad", "") or ""
        tools, selected_tool_schemas = await self._resolve_selected_tools(
            is_loop_turn=is_loop_turn, thread_id=str(thread.id)
        )

        # Canvas-ingress manifests (# Your messages / # Attachments) — gated inside
        # the service on the tool names actually selected this turn, so they cost no
        # tokens when the skill isn't attached. `tools` is a list of NAME strings.
        from chat.services import build_canvas_ingress_manifests

        pasteable_messages, attachments_manifest = await database_sync_to_async(
            build_canvas_ingress_manifests
        )(str(thread.id), set(tools))

        # Model display info for the Runtime block (history-independent).
        model_runtime = {}
        if model:
            from llm.display import get_display_name
            from llm.model_info import get_context_window
            from llm.model_registry import get_model_info

            model_runtime = {
                "model_id": model,
                "model_display": get_display_name(model),
                "context_window_tokens": get_context_window(model),
                "context_window_assumed": get_model_info(model) is None,
            }

        # -- 2. Measure the per-turn overhead (system + tools + preamble) with a
        #       PROVISIONAL preamble. The runtime block needs history numbers we
        #       don't have yet (circular), so seed its history-dependent lines with
        #       worst-case placeholders — that makes build_dynamic_context emit both
        #       the footprint line and the ⚠️ nudge, so the reservation covers the
        #       final preamble's worst case (over-count = safe). --
        provisional_target = max_context_tokens or model_runtime.get("context_window_tokens") or 0
        provisional_runtime = {
            "configured_context_tokens": max_context_tokens,
            "history_budget_tokens": provisional_target,
            "included_history_tokens": provisional_target,
            "summary_tokens": 0,
            "history_summarized": True,
            "history_truncated": True,
            "estimated_input_tokens": provisional_target,
            **model_runtime,
        }
        provisional_dynamic_data = {
            "doc_context": doc_context,
            "active_slide_set": active_deck,
            "slide_decks": slide_decks,
            "tasks": tasks,
            "subagent_runs": subagent_runs if subagent_runs else None,
            "history_meta": None,
            "data_rooms": data_rooms,
            "runtime_stats": provisional_runtime,
            "scratchpad": scratchpad,
            "pasteable_messages": pasteable_messages,
            "attachments": attachments_manifest,
        }
        try:
            from core.tokens import measure_request_overhead

            provisional_preamble = build_last_message_preamble(
                semi_static_system=semi_static_system,
                dynamic_context=build_dynamic_context(**provisional_dynamic_data),
                is_loop_turn=is_loop_turn,
            )
            reserved_overhead = measure_request_overhead(
                system_prompt=static_system,
                preamble=provisional_preamble,
                tool_schemas=selected_tool_schemas,
            )
        except Exception:
            # Never let measurement break a turn — fall back to the flat
            # reservation (history_budget uses CONTEXT_INPUT_OVERHEAD_TOKENS when
            # reserved_tokens is None).
            logger.warning("Turn-overhead measurement failed; using flat reservation", exc_info=True)
            reserved_overhead = None

        # -- 3. Window history with the measured reservation + effort. --
        if history_mode == "fresh":
            from core.tokens import count_tokens
            from llm.model_info import get_history_budget

            history = [{"role": "user", "content": content, "tool_call_id": None}]
            history_budget = (
                get_history_budget(
                    model, max_context_tokens=max_context_tokens,
                    effort=thinking_level, reserved_tokens=reserved_overhead,
                )
                if model else MAX_HISTORY_TOKENS
            )
            meta = {
                "total_messages": 1, "included_messages": 1,
                "has_summary": False, "needs_summary": False,
                "history_budget_tokens": history_budget,
                "included_history_tokens": count_tokens(content),
                "summary_tokens": 0,
                "history_truncated": False,
                "reserved_overhead_tokens": reserved_overhead,
                "effort": thinking_level,
            }
        else:
            load_kwargs = dict(
                model=model, max_context_tokens=max_context_tokens,
                scope_to_current_pass=(history_mode == "loop_pass"),
                effort=thinking_level, reserved_tokens=reserved_overhead,
            )
            # A checkpoint scheduled after the previous turn rewrites the
            # history this turn would load: let it land first (bounded).
            await self._await_pending_checkpoint()
            history_result = await self._load_history(thread, **load_kwargs)
            meta = history_result["meta"]
            if meta.get("over_budget") and history_mode == "conversational":
                history_result = await self._fit_history(thread, history_result, load_kwargs)
                meta = history_result["meta"]
            history = history_result["messages"]

        # -- 4. Build the FINAL runtime_stats + dynamic_context_data with the real
        #       history numbers. --
        #       Token numbers are converted from estimate units to the provider's
        #       tokens: the model reads them next to its configured context.
        from llm.context_budget import as_provider_tokens

        runtime_stats = {
            "configured_context_tokens": max_context_tokens,
            "history_budget_tokens": as_provider_tokens(meta.get("history_budget_tokens"), model),
            "included_history_tokens": as_provider_tokens(meta.get("included_history_tokens"), model),
            "summary_tokens": as_provider_tokens(meta.get("summary_tokens", 0), model),
            "history_summarized": bool(meta.get("has_summary")),
            "history_truncated": bool(meta.get("history_truncated")),
            **model_runtime,
        }
        dynamic_context_data = {
            "doc_context": doc_context,
            "active_slide_set": active_deck,
            "slide_decks": slide_decks,
            "tasks": tasks,
            "subagent_runs": subagent_runs if subagent_runs else None,
            "history_meta": meta,
            "data_rooms": data_rooms,
            "runtime_stats": runtime_stats,
            "scratchpad": scratchpad,
            "pasteable_messages": pasteable_messages,
            "attachments": attachments_manifest,
        }
        return (
            static_system, history, semi_static_system, dynamic_context_data, meta,
            tools, selected_tool_schemas,
        )

    async def run_turn_to_completion(
        self, thread, content, *,
        history_mode="conversational", is_loop_turn=False,
        requested_model=None, thinking_level=None,
    ):
        """Run one agent turn to completion, awaiting the full stream.

        For headless callers (the loop runner) that have no live socket and want
        to block until the turn finishes. The caller must have already persisted
        the user message. Refreshes prefs, assembles inputs, streams + persists
        the response, and triggers summarization when conversational history
        needs it. Output goes wherever ``self._sink`` points.
        """
        self.resolved_prefs = await self._resolve_preferences()
        prefs = self.resolved_prefs
        from core.preferences import resolve_thread_model
        if requested_model and prefs and requested_model in prefs.allowed_models:
            model = requested_model
        else:
            model = resolve_thread_model(thread.model, prefs) if prefs else None
        thinking_level = _resolve_reasoning_level(model, thinking_level)
        max_context_tokens = prefs.max_context_tokens if prefs else None

        (static_system, history, semi_static_system, dynamic_context_data, meta,
         tools, selected_tool_schemas) = (
            await self._assemble_turn_inputs(
                thread, content,
                model=model, max_context_tokens=max_context_tokens,
                history_mode=history_mode,
                is_loop_turn=is_loop_turn, thinking_level=thinking_level,
            )
        )

        turn = _TurnState(
            cancel_event=threading.Event(),
            stream_finished=asyncio.Event(),
            pending_subagent_run_ids=list(meta.get("subagent_run_ids") or []),
        )
        self._turn = turn
        self._cancel_event = turn.cancel_event
        await self._stream_response(
            thread, static_system, history,
            semi_static_system=semi_static_system,
            dynamic_context_data=dynamic_context_data,
            requested_model=requested_model, thinking_level=thinking_level,
            resolved_model=model, turn=turn, seed_mode=False,
            is_loop_turn=is_loop_turn,
            tools=tools, selected_tool_schemas=selected_tool_schemas,
        )

        if history_mode == "conversational" and "over_budget" in meta and not meta.get("scoped"):
            await self._checkpoint_if_due(thread, meta.get("budgets"))

    async def _resolve_selected_tools(self, *, is_loop_turn: bool, thread_id=None):
        """Resolve ``(tool_names, tool_schema_objects)`` for this turn.

        History- and model-independent (inputs: resolved prefs, data-room state,
        whether the thread has sent attachments, active skills, ``is_loop_turn``).
        Extracted from ``_stream_response`` so
        tools resolve ONCE per turn — the same ``ContextAwareTool`` objects feed
        both the turn-start overhead measurement (``_assemble_turn_inputs``) and
        the outgoing request. Returns the name list (for ``ChatRequest(tools=…)``)
        and the schema objects (for measurement + ``_messages_with_turn_context``).
        """
        from chat.tool_groups import DATA_ROOM_TOOL_NAMES
        from llm.tools.registry import get_tool_registry

        prefs = self.resolved_prefs
        tool_registry = get_tool_registry()
        # Web tools always available; document tools only with data rooms; canvas tools always
        all_tools = prefs.allowed_tools if prefs else list(tool_registry.list_tools().keys())
        if self.data_room_ids:
            tools = list(all_tools)
        else:
            tools = [t for t in all_tools if t not in DATA_ROOM_TOOL_NAMES]

        # chat_attachment_view only when the thread has something to view: a sent
        # attachment, or an image of its own (a generated comp, a web image) that
        # the tool can show again by token.
        if (
            "chat_attachment_view" in tools
            and thread_id
            and not await self._thread_has_viewable_files(thread_id)
        ):
            tools = [t for t in tools if t != "chat_attachment_view"]

        # Extend with skill-specific tools, unioned across every attached skill
        # (filtered through prefs.allowed_skills). Whenever prefs exist, trust
        # the org-filtered allowed_skills list — even when it's empty. The raw
        # tool_names fallback is reserved for the case where there are genuinely
        # no prefs (no org/membership), so it can never bypass org per-skill
        # tool toggles.
        if self.active_skill_ids and prefs is not None:
            allowed_by_id = {s["id"]: s for s in prefs.allowed_skills}
            for sid in self.active_skill_ids:
                s = allowed_by_id.get(sid)
                # A skill missing from allowed_skills was disabled by the org —
                # do NOT fall back to raw tool_names as that would bypass
                # org-level filtering.
                if s is None:
                    continue
                for t in s["tool_names"]:
                    if t not in tools:
                        tools.append(t)
        elif self.active_skill_ids:
            # No prefs available (e.g. no org) — fall back to raw tool_names.
            for sid in self.active_skill_ids:
                skill_tool_names = await self._get_skill_tool_names(sid)
                for t in skill_tool_names:
                    if t not in tools:
                        tools.append(t)

        # Strip the agent's skill-management tools when the user has disabled
        # agent-driven skill attachment (the catalogue is also omitted from the
        # prompt above, and the attached-skill slug lines carry no detach hint).
        if prefs and not prefs.allow_agent_attach_skills:
            tools = [
                t for t in tools
                if t not in ("chat_skill_attach", "chat_skill_detach")
            ]

        # A loop's own headless turn must not spawn or reschedule loops, or a
        # loop whose prompt mentions automations could fork itself indefinitely.
        # Listing/stopping stay available (read-only / only pause).
        # Nobody is there to answer a question on a loop's headless turn.
        if is_loop_turn:
            tools = [
                t for t in tools
                if t not in ("chat_loop_create", "chat_loop_edit", "chat_ask_user_question")
            ]

        selected_tool_schemas = [
            tool for name in tools
            if (tool := tool_registry.get_tool(name)) is not None
        ]
        return tools, selected_tool_schemas

    async def _stream_response(
        self, thread, system_prompt, history,
        semi_static_system="",
        dynamic_context_data=None,
        requested_model=None, thinking_level=None, resolved_model=None,
        turn=None, seed_mode=False, is_loop_turn=False,
        tools=None, selected_tool_schemas=None,
    ):
        from llm import get_llm_service
        from llm.service.errors import LLMConfigurationError, LLMPolicyDenied, LLMProviderError
        from llm.types import ChatRequest, Message, RunContext

        from chat.prompts import build_dynamic_context

        dynamic_context_data = dict(dynamic_context_data or {})
        runtime_stats = dict(dynamic_context_data.get("runtime_stats") or {})
        if dynamic_context_data:
            dynamic_context_data["runtime_stats"] = runtime_stats
            dynamic_context = build_dynamic_context(**dynamic_context_data)
        else:
            dynamic_context = ""

        # System message contains ONLY the static prompt (never changes).
        # Semi-static content (date, skill, data rooms, canvas metadata) is
        # injected into the last user message alongside dynamic context, so
        # the system message + conversation history prefix always caches.
        messages = [Message(role="system", content=system_prompt)]
        for msg in history:
            tool_calls = None
            if msg.get("tool_calls"):
                from llm.types.messages import ToolCall
                tool_calls = [
                    ToolCall(
                        id=tc["id"], name=tc["name"],
                        arguments=tc.get("arguments", {}),
                    )
                    for tc in msg["tool_calls"]
                ]
            replay_meta = replay_metadata_for(msg, resolved_model)
            messages.append(Message(
                role=msg["role"],
                content=msg["content"],
                tool_call_id=msg.get("tool_call_id"),
                tool_calls=tool_calls,
                **({"metadata": replay_meta} if replay_meta else {}),
            ))
        _ensure_turn_starts_on_user(messages, seed_mode=seed_mode, thread_id=thread.id)

        # Budget object must exist before attachment enrichment so attachments
        # are metered against the same native-asset budget as the tools.
        context = RunContext.create(
            user_id=self.user.pk,
            conversation_id=str(thread.id),
            data_room_ids=self.data_room_ids,
        )
        context.max_context_tokens = self.resolved_prefs.max_context_tokens if self.resolved_prefs else None

        # Mark user messages that carried attachments and expand the current
        # turn's files into multimodal content blocks, metering each against the
        # run's native-asset budget. Earlier files are re-viewed on demand.
        await self._enrich_with_attachments(
            messages, history, resolved_model, context, thread_id=str(thread.id),
            not_ready_ids=getattr(turn, "attachments_not_ready", None),
            pointer_only="chat_attachment_view" in (tools or ()),
        )

        # Deduplicate tool results from prior turns to reduce token waste —
        # keep-oldest (a result is redacted when an EARLIER one covers it), so
        # each message's form depends only on what precedes it and the history
        # stays a byte-stable prefix between checkpoints. Keep-newest (and
        # redacting against this turn's retrieved documents) rewrote earlier
        # messages every turn.
        from chat.dedup import redact_new_duplicates
        messages = redact_new_duplicates(messages, 0)

        prefs = self.resolved_prefs

        # Stash the org-filtered skill -> tool_names map so chat_skill_attach can
        # unlock a newly-attached skill's tools mid-turn without re-deriving org
        # tool-toggle filtering (see RunContext.skill_tool_map and
        # SimpleChatPipeline._expand_tools_from_context). This is the full AVAILABLE
        # set, not just attached — the agent may attach any available skill mid-turn.
        if prefs is not None:
            context.skill_tool_map = {
                s["slug"]: s["tool_names"] for s in prefs.allowed_skills
            }

        # Use pre-resolved model from _handle_chat_message, or resolve here
        model = resolved_model
        if model is None:
            from core.preferences import resolve_thread_model
            if requested_model and prefs and requested_model in prefs.allowed_models:
                model = requested_model
            else:
                model = resolve_thread_model(thread.model, prefs) if prefs else None
        thinking_level = _resolve_reasoning_level(model, thinking_level)
        # Lets chat_attachment_view report whether the model can take the file natively.
        context.model_id = model

        # Tools are normally resolved once at turn assembly (_assemble_turn_inputs)
        # and passed in, so the same schema objects drive both the overhead
        # measurement and this request. Fall back to resolving here for defensive
        # direct callers (e.g. tests) that don't pre-resolve.
        if tools is None or selected_tool_schemas is None:
            tools, selected_tool_schemas = await self._resolve_selected_tools(
                is_loop_turn=is_loop_turn, thread_id=str(thread.id)
            )
        messages = _messages_with_turn_context(
            messages,
            semi_static_system=semi_static_system,
            dynamic_context_data=dynamic_context_data,
            is_loop_turn=is_loop_turn,
            tool_schemas=selected_tool_schemas,
        )

        if turn is None:
            # Defensive: direct callers (tests) may not provide a turn.
            turn = _TurnState(
                cancel_event=threading.Event(),
                stream_finished=asyncio.Event(),
            )
        self._cancel_event = turn.cancel_event

        # The org/user context aim lets the pipeline's mid-turn pruner size the
        # input ceiling to the same target as history windowing (else it falls
        # back to the model's hard window).
        max_context_tokens = prefs.max_context_tokens if prefs else None

        request = ChatRequest(
            messages=messages,
            model=model,
            stream=True,
            tools=tools,
            context=context,
            params={
                "thinking_level": thinking_level,
                "max_context_tokens": max_context_tokens,
                "_cancel_event": turn.cancel_event,
            },
        )
        if turn.auto_route is not None:
            request.params["_log_metadata"] = {"auto_route": turn.auto_route.log_metadata()}

        service = get_llm_service()
        from chat.repetition_guard import is_degenerate
        accumulated_content = ""
        accumulated_thinking = ""
        # Progress notes of the current round: text a ``text_break`` closed (a
        # commentary message before the answer in the same response).
        narration_parts: list[str] = []
        pending_tool_calls = []
        pending_tool_results = []
        stream_error = False
        degenerate_stop = False
        last_guard_len = 0

        def round_text() -> str:
            # The round's whole text as the provider joined it (end_data content).
            return "\n\n".join(p for p in [*narration_parts, accumulated_content] if p.strip())

        # Provider replay state for the final reply (Gemini thought-signed text
        # blocks), stored on the assistant message and sent back on later turns.
        replay_blocks = None
        final_persisted = False

        async def _persist_final() -> None:
            """Save what is still pending and the final reply, exactly once.

            Called as soon as the pipeline's single final ``message_end`` has been
            forwarded — the browser re-enables the composer on it, and the stream
            itself only ends after the LLMCallLog write (seconds on a big thread),
            so a follow-up message must never find the reply unsaved — and again
            after the loop as a fallback for streams that end without one.
            """
            nonlocal pending_tool_calls, pending_tool_results, accumulated_content
            nonlocal accumulated_thinking, narration_parts, final_persisted
            if final_persisted:
                return
            final_persisted = True
            # Persist any remaining tool loop messages (if stream ends after tools)
            if pending_tool_calls:
                await self._persist_tool_loop_messages(
                    thread, pending_tool_calls, pending_tool_results,
                    content=round_text(),
                    thinking=accumulated_thinking,
                )
                pending_tool_calls = []
                pending_tool_results = []
                accumulated_content = ""
                accumulated_thinking = ""
                narration_parts = []

            if narration_parts and not accumulated_content.strip():
                # Nothing followed the progress note: it is the answer.
                accumulated_content = round_text()
                narration_parts = []

            # Persist final assistant message (with thinking in metadata if present)
            if accumulated_content.strip():
                metadata = {}
                if accumulated_thinking:
                    metadata["thinking"] = accumulated_thinking
                if narration_parts:
                    # Progress notes the model wrote before this answer in the
                    # same response; shown in the turn's activity timeline.
                    metadata["narration"] = "\n\n".join(narration_parts)
                replay = build_assistant_replay(resolved_model, replay_blocks, accumulated_content)
                if replay:
                    metadata["replay"] = replay
                if turn is not None and turn.auto_route is not None:
                    metadata["auto_route"] = self._auto_route_display(turn.auto_route, thinking_level)
                # Any turn whose prompt replayed sub-agent outcomes is their
                # report — seeded continuations and manual user turns alike
                # (otherwise the post-stream claim would fire a redundant
                # seeded turn). Exactly the runs snapshotted at history load
                # are marked, so an outcome that landed mid-stream stays
                # unreported and seeds its own continuation. Marked AFTER
                # the row exists: a crash in between yields a duplicate
                # report, never a lost one.
                delivered = list(turn.pending_subagent_run_ids) if turn else []
                if delivered:
                    metadata["subagent_delivered_run_ids"] = delivered
                await self._create_message(
                    thread, "assistant", accumulated_content, metadata=metadata,
                )
                if delivered:
                    await self._mark_subagents_delivered(str(thread.id), delivered)
            accumulated_content = ""
            accumulated_thinking = ""
            narration_parts = []
            if turn is not None:
                turn.reply_persisted.set()
        heartbeat_task = (
            asyncio.create_task(self._send_heartbeats())
            if self._sink.wants_heartbeats else None
        )

        stream = service.astream("simple_chat", request, cancel_event=turn.cancel_event)
        try:
            async for event in stream:
                if event.event_type == "context_edit":
                    # Server-side only: save what the loop rewrote so later
                    # turns replay the same bytes (a stub stays a stub).
                    await self._apply_context_edit(
                        thread, event.data, pending_tool_calls, pending_tool_results,
                    )
                    continue
                event_data = event.model_dump()
                if event.event_type == "message_end":
                    # Internal replay state: keep it server-side.
                    replay_blocks = event_data.get("data", {}).pop("replay_blocks", None) or replay_blocks
                if (
                    event.event_type == "message_end"
                    and event.data.get("stop_reason") == "refusal"
                    and not accumulated_content.strip()
                ):
                    # Claude Fable reports some refusals as a successful HTTP
                    # response. Surface an actionable message even when the
                    # provider supplied no text block to render.
                    stream_error = True
                    await self._sink.send_event({
                        "event_type": "error",
                        "data": {
                            "message": "The selected model declined this request.",
                            "error_code": "model_refusal",
                        },
                    })
                # Never leak the raw provider exception string to the client. The
                # user-facing `message` (curated by classify_api_error) and
                # `error_code` are kept; `details` stays server-side only (it's
                # still recorded in LLMCallLog.error_message via log_stream).
                if event_data.get("event_type") == "error":
                    event_data.get("data", {}).pop("details", None)

                if (
                    event.event_type == "message_end"
                    and not stream_error
                    and not degenerate_stop
                ):
                    # The pipeline's single final message_end: the answer is
                    # complete and the browser unlocks on it. Flag the turn
                    # BEFORE forwarding (a follow-up that sees the unlock waits
                    # for the save instead of cancelling it), then save now
                    # rather than after the LLMCallLog write ends the stream.
                    # (An error path's usage-only message_end always follows an
                    # `error` event, so stream_error is already set for it.)
                    if turn is not None:
                        turn.answer_delivered = True
                    await self._sink.send_event(event_data)
                    await _persist_final()
                    continue

                await self._sink.send_event(event_data)

                # Accumulate assistant text from token events
                if event.event_type == "token":
                    token_text = event.data.get("text", "")
                    accumulated_content += token_text
                    # Detect a model degeneration (repetition) loop and stop it
                    # early. Throttle: scan at most once per ~500 new chars
                    # beyond a 1000-char floor (cheap, but not worth per-token).
                    if (
                        len(accumulated_content) >= 1000
                        and len(accumulated_content) - last_guard_len >= 500
                    ):
                        last_guard_len = len(accumulated_content)
                        if is_degenerate(accumulated_content):
                            degenerate_stop = True
                            await self._sink.send_event({
                                "event_type": "stream.degenerate",
                                "data": {
                                    "message": "Wilfred started repeating itself "
                                               "and was stopped. Try rephrasing or "
                                               "resending.",
                                },
                            })
                            turn.cancel_event.set()
                            break

                # Accumulate thinking/reasoning content
                elif event.event_type == "thinking":
                    # Text streamed before thinking in the same round stays text:
                    # interleaved-thinking models write user-facing prose, then reason.
                    accumulated_thinking += event.data.get("text", "")

                # A new text message in the same response: the text so far is a
                # progress note (the client files it as a narration row), not
                # part of the answer.
                elif event.event_type == "text_break":
                    if accumulated_content.strip():
                        narration_parts.append(accumulated_content)
                    accumulated_content = ""
                    last_guard_len = 0

                # Track tool calls for persistence
                elif event.event_type == "tool_start":
                    pending_tool_calls.append(event.data)
                elif event.event_type == "tool_end":
                    pending_tool_results.append(event.data)
                    # Intercept canvas tool results and broadcast canvas.updated
                    tool_name = event.data.get("tool_name", "")
                    if tool_name in CANVAS_UPDATED_TOOLS:
                        try:
                            result = json.loads(event.data.get("result", "{}"))
                            if result.get("status") == "ok" and result.get("canvas_id"):
                                canvas_id = result["canvas_id"]
                                turn.modified_canvas_ids.add(canvas_id)
                                canvas = await database_sync_to_async(self._resolve_canvas_id)(
                                    str(thread.id), canvas_id,
                                )
                                if canvas:
                                    from chat.services import canvas_diff_baseline
                                    accepted, pending_ai_review = await database_sync_to_async(
                                        canvas_diff_baseline
                                    )(canvas)
                                    canvas_event = {
                                        "event_type": "canvas.updated",
                                        "title": canvas.title,
                                        "content": canvas.content,
                                        "canvas_id": canvas_id,
                                        "accepted_content": accepted,
                                        "pending_ai_review": pending_ai_review,
                                    }
                                    await self._sink.send_event(canvas_event)
                        except (json.JSONDecodeError, AttributeError):
                            pass
                    # The tool already soft-deleted the canvas; recompute the
                    # post-delete tab state and surface the same canvas.deleted +
                    # Undo-pill the user trash button produces (via the sink).
                    if tool_name == "canvas_delete":
                        try:
                            result = json.loads(event.data.get("result", "{}"))
                            if result.get("status") == "ok" and result.get("canvas_id"):
                                from chat.services import live_canvas_state
                                state = await database_sync_to_async(live_canvas_state)(
                                    str(thread.id),
                                )
                                await self._broadcast_canvas_deleted(
                                    str(thread.id),
                                    {
                                        "deleted_id": str(result["canvas_id"]),
                                        "deleted_title": result.get("canvas_title", ""),
                                        "canvases": state["canvases"],
                                        "active_canvas": state["active_canvas"],
                                    },
                                    emit=self._sink.send_event,
                                    actor="assistant",
                                )
                        except (json.JSONDecodeError, AttributeError):
                            pass
                    # A save the agent couldn't get past the safety/PII scan after its
                    # retries was deferred to a quarantined draft — warn the user directly.
                    if tool_name == "canvas_save_to_document":
                        try:
                            result = json.loads(event.data.get("result", "{}"))
                            if result.get("verdict") == "deferred":
                                await self._sink.send_event({
                                    "event_type": "document.save_blocked",
                                    "doc_index": result.get("doc_index"),
                                    "reason": result.get("blocked_reason", ""),
                                    "reasons": result.get("reasons", []),
                                    "reviewer_finding": result.get("reviewer_finding", ""),
                                })
                        except (json.JSONDecodeError, AttributeError):
                            pass
                    # -- Slide deck tools: refresh the deck panel (render follows) --
                    if tool_name in SLIDES_UPDATED_TOOLS:
                        try:
                            result = json.loads(event.data.get("result", "{}"))
                            if result.get("status") == "ok" and result.get("deck_id"):
                                deck_id = str(result["deck_id"])
                                turn.modified_slide_set_ids.add(deck_id)
                                await self._sink.send_event({
                                    "event_type": "slidedeck.updated",
                                    "deck_id": deck_id,
                                    "title": result.get("title", ""),
                                    "slide_count": result.get("slide_count"),
                                    "slide_ids": result.get("slide_ids"),
                                    "changed_slide_ids": result.get("changed_slide_ids", []),
                                })
                                # Render now, not only at turn end, so the user
                                # watches each slide appear as it is written.
                                if result.get("changed_slide_ids"):
                                    try:
                                        await self._dispatch_deck_previews([deck_id], coalesce=True)
                                    except Exception:
                                        logger.exception("Failed to dispatch a mid-turn deck render")
                        except (json.JSONDecodeError, AttributeError):
                            pass
                    if tool_name == "slide_canvas_activate":
                        try:
                            result = json.loads(event.data.get("result", "{}"))
                            if result.get("status") == "ok":
                                await self._sink.send_event({
                                    "event_type": "slidedeck.active_changed",
                                    "activated": result.get("activated", []),
                                })
                        except (json.JSONDecodeError, AttributeError):
                            pass
                    if tool_name == "slide_canvas_delete":
                        try:
                            result = json.loads(event.data.get("result", "{}"))
                            if result.get("status") == "ok" and result.get("deck_id"):
                                await self._sink.send_event({
                                    "event_type": "slidedeck.deleted",
                                    "deck_id": str(result["deck_id"]),
                                    "deck_title": result.get("deck_title", ""),
                                })
                        except (json.JSONDecodeError, AttributeError):
                            pass
                    # The tool restored + activated the deck; send the same
                    # slidedeck.state the UI's own restore produces, so the panel
                    # switches to it (slidedeck.updated assumes it is showing).
                    if tool_name == "slides_restore_deck":
                        try:
                            result = json.loads(event.data.get("result", "{}"))
                            restored = await database_sync_to_async(self._restored_deck_event)(
                                str(thread.id), result,
                            )
                            if restored:
                                await self._sink.send_event(restored)
                        except (json.JSONDecodeError, AttributeError):
                            pass
                    # The agent asked the user: the page opens the question modal
                    # (the pipeline ends the turn right after this round).
                    if tool_name == "chat_ask_user_question":
                        try:
                            result = json.loads(event.data.get("result", "{}"))
                            if result.get("status") == "ok":
                                from chat.question_tools import normalize_questions

                                call_id = event.data.get("tool_call_id", "")
                                args = next(
                                    (tc.get("arguments") for tc in pending_tool_calls
                                     if tc.get("tool_call_id") == call_id),
                                    None,
                                ) or {}
                                await self._sink.send_event({
                                    "event_type": "question.asked",
                                    "tool_call_id": call_id,
                                    "questions": normalize_questions(args),
                                })
                        except (json.JSONDecodeError, AttributeError):
                            pass
                    # Intercept task tool results and broadcast tasks.updated
                    if tool_name == "chat_task_update":
                        try:
                            result = json.loads(event.data.get("result", "{}"))
                            if result.get("status") == "ok":
                                await self._sink.send_event({
                                    "event_type": "tasks.updated",
                                    "tasks": result.get("tasks", []),
                                })
                        except (json.JSONDecodeError, AttributeError):
                            pass
                    # Intercept chat_skill_attach / chat_skill_detach results:
                    # both report the full resulting set, mirrored on
                    # self.active_skill_ids and emitted as a single skills.set
                    # event so the frontend pill UI updates automatically.
                    if tool_name in ("chat_skill_attach", "chat_skill_detach"):
                        try:
                            result = json.loads(event.data.get("result", "{}"))
                            if result.get("status") == "ok":
                                skills = result.get("skills", [])
                                self.active_skill_ids = [
                                    str(s["id"]) for s in skills
                                ]
                                await self._sink.send_event({
                                    "event_type": "skills.set",
                                    "skills": skills,
                                })
                        except (json.JSONDecodeError, AttributeError, KeyError):
                            pass
                elif event.event_type == "error":
                    stream_error = True
                elif event.event_type == "message_start" and pending_tool_calls:
                    # Tool loop completed, new LLM turn starting — persist
                    # intermediate messages, including any narration text and
                    # thinking emitted before the tool calls (otherwise that
                    # text vanishes from the UI on reload and from the LLM's
                    # own history).
                    await self._persist_tool_loop_messages(
                        thread, pending_tool_calls, pending_tool_results,
                        content=round_text(),
                        thinking=accumulated_thinking,
                    )
                    pending_tool_calls = []
                    pending_tool_results = []
                    accumulated_content = ""
                    accumulated_thinking = ""
                    narration_parts = []
                    last_guard_len = 0

            # Don't persist partial content from error-interrupted or
            # degeneration-aborted streams. Normally the reply was already saved
            # at message_end; this covers a stream that ended without one.
            if not stream_error and not degenerate_stop:
                await _persist_final()

        except LLMConfigurationError:
            logger.exception("LLM misconfigured for streaming response")
            await self._sink.send_event({
                "event_type": "error",
                "data": {"message": "AI service is not configured. Please contact support."},
            })
        except LLMPolicyDenied:
            logger.exception("LLM policy denied streaming response")
            await self._sink.send_event({
                "event_type": "error",
                "data": {"message": "This request is not allowed by the current policy."},
            })
        except LLMProviderError as exc:
            logger.exception("LLM provider error during streaming response")
            error_data = {"message": str(exc) or "The AI service encountered an error. Please try again."}
            if hasattr(exc, "error_code"):
                error_data["error_code"] = exc.error_code
            await self._sink.send_event({
                "event_type": "error",
                "data": error_data,
            })
        except Exception:
            logger.exception("Unexpected error streaming LLM response")
            await self._sink.send_event({
                "event_type": "error",
                "data": {"message": "Failed to get AI response."},
            })
        finally:
            # Close the generator now (a no-op once it is exhausted). On an early
            # exit — an exception in the loop body, a cancellation — this stops
            # astream's producer thread at its next event instead of letting it
            # run the rest of the tool loop for nobody.
            try:
                await stream.aclose()
            except Exception:
                logger.debug("closing the LLM stream failed", exc_info=True)
            if heartbeat_task is not None:
                heartbeat_task.cancel()
                try:
                    await heartbeat_task
                except asyncio.CancelledError:
                    pass
            # Nothing (more) will be saved for this turn: release any follow-up
            # waiting in _await_reply_persisted (error / cancel paths too).
            turn.reply_persisted.set()
            turn.stream_finished.set()
            self._cancel_event = None

    async def _run_guardrail_pipeline(
        self, text, heuristic_result, thread, org_id, turn,
    ):
        """Run classifier+reviewer pipeline concurrently with the LLM stream.

        If the verdict is block/suspend and the stream is still running,
        cancel the stream and send the guardrail event to the client.

        All state lives on this turn's ``_TurnState``: if a new message
        superseded this turn before the verdict landed, the verdict still
        applies to — and redacts — *this turn's* user message, never the
        newer one.
        """
        from guardrails.service import STREAM_INTERCEPT_ACTIONS, run_classifier_pipeline

        try:
            verdict = await run_classifier_pipeline(
                text=text,
                user=self.user,
                heuristic_result=heuristic_result,
                thread_id=str(thread.id),
                org_id=org_id,
                message_id=turn.user_message_id,
            )
        except asyncio.CancelledError:
            logger.debug("guardrail: pipeline cancelled (user stopped)")
            return
        except Exception:
            logger.exception("guardrail: pipeline error, failing open")
            return

        if verdict.action in STREAM_INTERCEPT_ACTIONS and not turn.stream_finished.is_set():
            # Stream still running — intercept it
            turn.guardrail_intercepted = True
            turn.cancel_event.set()

            if verdict.action == "block":
                await self.send(text_data=json.dumps({
                    "event_type": "guardrail.blocked",
                    "data": {"message": verdict.message, "redact": True},
                }))
            elif verdict.action == "suspend":
                await self.send(text_data=json.dumps({
                    "event_type": "guardrail.suspended",
                    "data": {"message": verdict.message, "redact": True},
                }))
        elif verdict.action in STREAM_INTERCEPT_ACTIONS:
            # Stream already finished — redact persisted messages and notify frontend
            turn.guardrail_intercepted = True
            await self._redact_messages(thread, from_message_id=turn.user_message_id)
            redacted_ids = await self._redact_canvases(thread, turn)
            for cid in redacted_ids:
                canvas_data = await self._get_canvas_for_redaction_event(thread, cid)
                if canvas_data:
                    await self.send(text_data=json.dumps(canvas_data))
            for deck_event in await self._redact_slide_decks(thread, turn):
                await self.send(text_data=json.dumps(deck_event))

            if verdict.action == "block":
                await self.send(text_data=json.dumps({
                    "event_type": "guardrail.blocked",
                    "data": {"message": verdict.message, "redact": True},
                }))
            elif verdict.action == "suspend":
                await self.send(text_data=json.dumps({
                    "event_type": "guardrail.suspended",
                    "data": {"message": verdict.message, "redact": True},
                }))
        elif verdict.action == "warn":
            # Store for post-stream delivery
            turn.warn_verdict = verdict

    # -- Summarization helpers --

    # -- History checkpoints (chat/history_checkpoint.py) --

    def _summary_model(self):
        prefs = self.resolved_prefs
        return prefs.feature_models.get("message_summary", prefs.medium_model) if prefs else None

    def _feature_params(self, feature_key, model) -> dict:
        """``params`` carrying the org's reasoning level for a feature call
        (core.preferences.feature_reasoning_level); {} = registry default."""
        from core.preferences import feature_reasoning_level

        prefs = self.resolved_prefs
        if not prefs or not model:
            return {}
        level = feature_reasoning_level(prefs.feature_reasoning, feature_key, model)
        return {"thinking_level": level} if level else {}

    def _summary_thinking_level(self):
        return self._feature_params("message_summary", self._summary_model()).get("thinking_level")

    def _schedule_checkpoint(self, thread, budgets):
        """After a turn: run a checkpoint if one is due (summarise only on a
        conversation overflow; stub / drop tool output otherwise). Its own task —
        a new message cancels ``_stream_task``, which used to lose the summary."""
        if not budgets:
            return
        running = getattr(self, "_checkpoint_task", None)
        if running is not None and not running.done():
            return
        self._checkpoint_task = asyncio.create_task(
            self._checkpoint_if_due(thread, budgets),
        )

    async def _checkpoint_if_due(self, thread, budgets):
        from chat.history_checkpoint import needs_checkpoint, run_checkpoint

        if not budgets:
            return
        try:
            if not await database_sync_to_async(needs_checkpoint)(thread, budgets):
                return
            result = await run_checkpoint(
                thread, user_id=self.user.pk, model=self._summary_model(),
                thinking_level=self._summary_thinking_level(),
                budgets=budgets, reason="threshold",
            )
            await self._send_compacted_notice(result)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("History checkpoint failed for thread %s", thread.id)

    async def _send_compacted_notice(self, result) -> None:
        """Live "your chat was compacted" pill (persisted by run_checkpoint)."""
        if not result.notice_id:
            return
        try:
            await self._sink.send_event({
                "event_type": "chat.notice",
                "kind": "history_compacted",
                "message_id": result.notice_id,
            })
        except Exception:
            logger.debug("Compacted notice not delivered", exc_info=True)

    async def _await_pending_checkpoint(self):
        """Let a checkpoint still running from the previous turn land before
        this turn loads its history: proceeding without it would only break the
        cache on the turn after, when it lands. Visible (the spinner says the
        conversation is being compacted) and bounded — the history still fits
        on this path — and it keeps running past the wait. A stop ends the wait."""
        from django.conf import settings

        task = getattr(self, "_checkpoint_task", None)
        if task is None or task.done():
            return
        await self._sink.send_event({"event_type": "turn.compacting_history", "data": {}})
        hb = (
            asyncio.create_task(self._send_heartbeats())
            if getattr(self._sink, "wants_heartbeats", False) else None
        )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + getattr(settings, "CONTEXT_CHECKPOINT_WAIT_SECONDS", 300)
        try:
            while not task.done():
                cancel = getattr(self, "_cancel_event", None)
                if getattr(self, "_stopped", False) or (cancel is not None and cancel.is_set()):
                    return
                remaining = deadline - loop.time()
                if remaining <= 0:
                    logger.info("History checkpoint still running; turn proceeds without it")
                    return
                await asyncio.wait({task}, timeout=min(1.0, remaining))
        finally:
            if hb is not None:
                hb.cancel()

    async def _fit_history(self, thread, history_result, load_kwargs):
        """The window no longer fits: checkpoint now rather than take the
        sliding-window fallback (which breaks the cache every turn). A failed or
        insufficient checkpoint gets one retry that keeps only the current round
        (keep_rounds=0 would fold the message being answered); a history that
        still doesn't fit refuses the turn with ``HistoryTooLarge``."""
        from chat.history_checkpoint import (
            NOTICE_HISTORY_TOO_LARGE, HistoryTooLarge, create_notice_marker,
        )

        budgets = history_result["meta"].get("budgets")
        if await self._checkpoint_now(thread, budgets):
            history_result = await self._load_history(thread, **load_kwargs)
            if not history_result["meta"].get("over_budget"):
                return history_result
        logger.warning(
            "History checkpoint did not fit thread=%s; retrying with only the current round kept",
            thread.id,
        )
        if await self._checkpoint_now(
            thread, budgets, keep_rounds=1, force_summary=True, reason="over_budget_retry",
        ):
            history_result = await self._load_history(thread, **load_kwargs)
            if not history_result["meta"].get("over_budget"):
                return history_result
        meta = history_result["meta"]
        logger.error(
            "History does not fit after checkpoint retry: thread=%s messages=%s "
            "window_tokens=%s budget=%s summary_tokens=%s",
            thread.id, meta.get("total_messages"), meta.get("window_tokens"),
            meta.get("history_budget_tokens"), meta.get("summary_tokens"),
        )
        await database_sync_to_async(create_notice_marker)(thread.id, NOTICE_HISTORY_TOO_LARGE)
        raise HistoryTooLarge(str(thread.id))

    async def _checkpoint_now(self, thread, budgets, *, keep_rounds=None,
                              force_summary=False, reason="over_budget") -> bool:
        """Synchronous checkpoint at turn start, when the history no longer fits.
        Retitles the waiting spinner and keeps the socket alive meanwhile."""
        from chat.history_checkpoint import run_checkpoint

        await self._sink.send_event({"event_type": "turn.compacting_history", "data": {}})
        hb = (
            asyncio.create_task(self._send_heartbeats())
            if getattr(self._sink, "wants_heartbeats", False) else None
        )
        try:
            result = await run_checkpoint(
                thread, user_id=self.user.pk, model=self._summary_model(),
                thinking_level=self._summary_thinking_level(),
                budgets=budgets, keep_rounds=keep_rounds,
                force_summary=force_summary, reason=reason,
            )
            await self._send_compacted_notice(result)
            return result.saved
        except Exception:
            logger.exception("Synchronous history checkpoint failed for thread %s", thread.id)
            return False
        finally:
            if hb is not None:
                hb.cancel()

    # -- Document context helpers --

    async def _get_document_context(self, data_room_ids, user_message):
        """Search data room documents and return context for the system prompt."""
        try:
            doc_context = await self._search_and_build_doc_context(
                data_room_ids, user_message,
            )
            return doc_context
        except Exception:
            logger.exception("Failed to build document context")
            total = await self._count_data_room_documents(data_room_ids)
            return {"total_doc_count": total, "documents": []}

    @database_sync_to_async
    def _search_and_build_doc_context(self, data_room_ids, user_message):
        from documents.models import DataRoomDocument
        from documents.services.retrieval import hybrid_search_chunks

        total_count = DataRoomDocument.objects.filter(
            data_room_id__in=data_room_ids,
            status=DataRoomDocument.Status.READY,
            is_archived=False,
        ).count()

        if total_count == 0:
            return {"total_doc_count": 0, "documents": []}

        # Run hybrid search to find relevant chunks
        try:
            results = hybrid_search_chunks(
                data_room_ids=data_room_ids, query=user_message, k=10,
            )
        except Exception:
            logger.exception("Document context: hybrid search failed")
            results = []

        # Collect unique documents from results (up to 5)
        seen_doc_ids = []
        for r in results:
            doc_id = r.get("document_id")
            if doc_id and doc_id not in seen_doc_ids:
                seen_doc_ids.append(doc_id)
            if len(seen_doc_ids) >= 5:
                break

        # Fetch document metadata
        documents = []
        if seen_doc_ids:
            from documents.models import DataRoomDocumentTag

            docs = DataRoomDocument.objects.filter(
                pk__in=seen_doc_ids,
                status=DataRoomDocument.Status.READY,
                is_archived=False,
            ).select_related("data_room").values(
                "pk", "doc_index", "original_filename", "description",
                "token_count", "data_room__name", "data_room_id",
                "uploaded_at", "file_metadata_date", "document_date",
            )

            doc_map = {d["pk"]: d for d in docs}

            # Fetch document_type tags
            doc_type_map = dict(
                DataRoomDocumentTag.objects.filter(
                    version__document_id__in=seen_doc_ids,
                    version__is_searchable=True,
                    key="document_type",
                ).values_list("version__document_id", "value")
            )

            multi_room = len(data_room_ids) > 1
            for doc_id in seen_doc_ids:
                d = doc_map.get(doc_id)
                if d:
                    entry = {
                        "doc_index": d["doc_index"],
                        "filename": d["original_filename"],
                        "description": d["description"] or "",
                        "token_count": d["token_count"],
                        "document_type": doc_type_map.get(doc_id, ""),
                        "uploaded_at": d["uploaded_at"].strftime("%Y-%m-%d") if d.get("uploaded_at") else None,
                        "file_metadata_date": d["file_metadata_date"].isoformat() if d.get("file_metadata_date") else None,
                        "document_date": d["document_date"].isoformat() if d.get("document_date") else None,
                    }
                    if multi_room:
                        entry["data_room_name"] = d["data_room__name"]
                        entry["data_room_id"] = d["data_room_id"]
                    documents.append(entry)

        return {"total_doc_count": total_count, "documents": documents}

    @database_sync_to_async
    def _count_data_room_documents(self, data_room_ids):
        from documents.models import DataRoomDocument

        return DataRoomDocument.objects.filter(
            data_room_id__in=data_room_ids,
            status=DataRoomDocument.Status.READY,
            is_archived=False,
        ).count()

    # -- Data room helpers --

    @database_sync_to_async
    def _validate_data_room(self, data_room_id):
        from documents.models import DataRoom
        from documents.views import _user_can_access_data_room

        try:
            room = DataRoom.objects.get(pk=data_room_id)
        except DataRoom.DoesNotExist:
            return None
        if not _user_can_access_data_room(self.user, room):
            return None
        return {"id": room.pk, "name": room.name}

    @database_sync_to_async
    def _get_data_room_info(self, data_room_ids):
        from django.db.models import Count, Q

        from documents.models import DataRoom
        from documents.views import _user_can_access_data_room

        rooms = DataRoom.objects.filter(pk__in=data_room_ids).annotate(
            document_count=Count("documents", filter=Q(documents__is_archived=False)),
        )
        return [
            {
                "id": r.pk,
                "name": r.name,
                "description": r.description or "",
                "document_count": r.document_count,
            }
            for r in rooms
            if _user_can_access_data_room(self.user, r)
        ]

    @database_sync_to_async
    def _persist_data_room_link(self, thread_id, data_room_id):
        from chat.models import ChatThread, ChatThreadDataRoom

        if not ChatThread.objects.filter(pk=thread_id, created_by=self.user).exists():
            return
        ChatThreadDataRoom.objects.get_or_create(
            thread_id=thread_id, data_room_id=data_room_id,
        )

    @database_sync_to_async
    def _persist_data_room_links(self, thread_id, data_room_ids):
        from chat.models import ChatThreadDataRoom

        ChatThreadDataRoom.objects.bulk_create(
            [
                ChatThreadDataRoom(thread_id=thread_id, data_room_id=room_id)
                for room_id in data_room_ids
            ],
            ignore_conflicts=True,
        )

    @database_sync_to_async
    def _remove_data_room_link(self, thread_id, data_room_id):
        from chat.models import ChatThread, ChatThreadDataRoom

        if not ChatThread.objects.filter(pk=thread_id, created_by=self.user).exists():
            return
        ChatThreadDataRoom.objects.filter(
            thread_id=thread_id, data_room_id=data_room_id,
        ).delete()

    @database_sync_to_async
    def _load_thread_data_rooms(self, thread_id):
        from chat.models import ChatThread
        from documents.views import _user_can_access_data_room

        try:
            thread = ChatThread.objects.get(pk=thread_id, created_by=self.user)
        except ChatThread.DoesNotExist:
            return None

        rooms = [
            r for r in thread.data_rooms.all()
            if _user_can_access_data_room(self.user, r)
        ]
        return {
            "data_room_ids": [r.pk for r in rooms],
            "data_rooms": [{"id": r.pk, "name": r.name} for r in rooms],
        }

    # -- Cost helpers --

    @database_sync_to_async
    def _get_thread_cost(self, thread_id):
        from django.db.models import Sum

        from llm.models import LLMCallLog

        result = LLMCallLog.objects.filter(
            conversation_id=str(thread_id),
        ).aggregate(total=Sum("cost_usd"))
        total = result["total"]
        return float(total) if total is not None else 0.0

    # -- Task helpers --

    @database_sync_to_async
    def _get_thread_tasks(self, thread_id):
        from chat.models import ThreadTask
        return list(
            ThreadTask.objects.filter(thread_id=thread_id)
            .order_by("order", "created_at")
            .values("id", "title", "status")
        )

    # -- Sub-agent helpers --

    @database_sync_to_async
    def _get_subagent_runs(self, thread_id):
        from django.db.models.functions import Length

        from chat.branching import readable_runs
        # canvas_chars, not the canvas itself: the status section only needs to
        # know a report exists (up to 20 runs × a 225k-char canvas otherwise).
        # On a branch the list includes the source's finished runs its history
        # reports on, so the model can still read those reports.
        return list(
            readable_runs(thread_id)
            .annotate(canvas_chars=Length("canvas"))
            .order_by("-created_at")[:20]
            .values("id", "status", "prompt", "model_tier", "result", "error",
                    "created_at", "dispatched_at", "started_at", "completed_at",
                    "canvas_chars")
        )

    @database_sync_to_async
    def _get_subagent_panel(self, thread_id) -> dict:
        from chat.subagent_service import active_subagent_runs_payload
        return active_subagent_runs_payload(thread_id)

    async def _subagents_updated_event(self, thread_id) -> dict:
        """The ``subagents.updated`` frame: counts + the per-run list for the panel."""
        panel = await self._get_subagent_panel(thread_id)
        runs = panel["runs"]
        return {
            "event_type": "subagents.updated",
            "active_count": len(runs),
            "waiting_count": sum(1 for r in runs if r["state"] == "queued"),
            "runs": runs,
            "server_now": panel["server_now"],
        }

    # -- Canvas helpers --

    @database_sync_to_async
    def _load_all_canvases(self, thread_id):
        """Load all canvases for a thread, returning tabs list + active canvas detail."""
        from chat.models import ChatCanvas, ChatThread
        try:
            thread = ChatThread.objects.get(pk=thread_id, created_by=self.user)
        except ChatThread.DoesNotExist:
            return None
        canvases = list(
            ChatCanvas.objects.filter(thread_id=thread_id, deleted_at__isnull=True)
            .select_related("accepted_checkpoint")
            .order_by("created_at")
        )
        if not canvases:
            return None
        active_id = thread.active_canvas_id
        tabs = []
        for c in canvases:
            tabs.append({
                "id": str(c.pk),
                "title": c.title,
                "is_active": str(c.pk) == str(active_id) if active_id else False,
            })
        # If no active canvas set, default to first
        active_canvas = None
        if active_id:
            active_canvas = next((c for c in canvases if c.pk == active_id), None)
        if not active_canvas:
            active_canvas = canvases[0]
            tabs[0]["is_active"] = True
        from chat.services import canvas_diff_baseline
        accepted_content, pending_ai_review = canvas_diff_baseline(active_canvas)
        return {
            "tabs": tabs,
            "active": {
                "id": str(active_canvas.pk),
                "title": active_canvas.title,
                "content": active_canvas.content,
                "accepted_content": accepted_content,
                "pending_ai_review": pending_ai_review,
            },
        }

    @database_sync_to_async
    def _get_canvases_for_prompt(self, thread_id):
        """The "# Canvas workspace" list for the prompt: one entry per live canvas
        (title, size, tokens, which tab is open, whether it changed since the agent
        last read it). No canvas text — the model reads canvases with canvas_read.
        """
        from chat.models import ChatThread
        from chat.services import canvas_prompt_entry, live_canvases

        try:
            thread = ChatThread.objects.get(pk=thread_id, created_by=self.user)
        except ChatThread.DoesNotExist:
            return None
        canvases = list(live_canvases(thread.id))
        if not canvases:
            return None
        return {
            "canvases": [
                canvas_prompt_entry(c, open_id=thread.active_canvas_id) for c in canvases
            ],
        }

    @database_sync_to_async
    def _get_active_deck_for_prompt(self, thread_id):
        """``(active deck | None, [{"title","active"}...])`` — see
        chat.slides.service.active_deck_for_prompt (shared with the edit-point
        deck block provider wired in _stream_response)."""
        from chat.slides.service import active_deck_for_prompt

        return active_deck_for_prompt(thread_id)

    def _resolve_canvas_id(self, thread_id, canvas_id=None):
        """Resolve a canvas by ID or fall back to active canvas. Sync helper."""
        from chat.models import ChatCanvas, ChatThread
        if canvas_id:
            try:
                return ChatCanvas.objects.select_related("accepted_checkpoint").get(
                    pk=canvas_id, thread_id=thread_id, thread__created_by=self.user,
                    deleted_at__isnull=True,
                )
            except ChatCanvas.DoesNotExist:
                return None
        try:
            thread = ChatThread.objects.get(pk=thread_id, created_by=self.user)
        except ChatThread.DoesNotExist:
            return None
        if thread.active_canvas_id:
            try:
                return ChatCanvas.objects.select_related("accepted_checkpoint").get(
                    pk=thread.active_canvas_id,
                    thread=thread,
                    deleted_at__isnull=True,
                )
            except ChatCanvas.DoesNotExist:
                pass
        # Fall back to first canvas
        return (
            ChatCanvas.objects.filter(thread=thread, deleted_at__isnull=True)
            .select_related("accepted_checkpoint")
            .order_by("created_at")
            .first()
        )

    def _dedupe_canvas_title(self, thread_id, title, exclude_pk=None):
        """Return a title not used by a *different* live canvas in this thread.

        Thin wrapper over ``chat.services.dedupe_canvas_title`` so the consumer
        and the soft-delete/restore service paths share one implementation
        (which excludes soft-deleted canvases — their titles are free to reuse).
        """
        from chat.services import dedupe_canvas_title
        return dedupe_canvas_title(thread_id, title, exclude_pk=exclude_pk)

    @database_sync_to_async
    def _save_canvas(self, thread_id, title, content, canvas_id=None):
        from django.db import IntegrityError, transaction

        from chat.models import ChatCanvas, ChatThread
        from chat.services import focus_canvas
        title = (title or "")[:255]  # column limit; longer is a DB error
        canvas = self._resolve_canvas_id(thread_id, canvas_id)
        if canvas is None and not ChatThread.objects.filter(
            pk=thread_id, created_by=self.user
        ).exists():
            # No canvas to update and the requester doesn't own the thread.
            return
        exclude_pk = canvas.pk if canvas else None
        # Titles are unique per thread (unique_canvas_title_per_thread): saving a
        # canvas with a title another canvas already holds (e.g. two "Untitled
        # document"s) used to raise an unhandled IntegrityError (WILFRED-69).
        # Resolve a non-colliding title first — never dropping the user's content
        # edit — and retry on the unique violation in case a concurrent save
        # raced in with the same title.
        for attempt in range(3):
            candidate = self._dedupe_canvas_title(thread_id, title, exclude_pk=exclude_pk)
            try:
                with transaction.atomic():
                    if canvas:
                        canvas.title = candidate
                        canvas.content = content
                        canvas.save(update_fields=["title", "content", "updated_at"])
                    else:
                        canvas = ChatCanvas.objects.create(
                            thread_id=thread_id, title=candidate, content=content,
                        )
                        focus_canvas(thread_id, canvas)
                return
            except IntegrityError:
                if attempt == 2:
                    raise

    @database_sync_to_async
    def _persist_pasted_canvas(self, thread_id, title, content):
        """Create + activate a canvas the client pasted before the thread existed.

        Mirrors ``_save_canvas``'s create branch (dedupe title, create, activate)
        and returns the ``active_canvas`` echo shape (id/title/content + diff
        baseline) so the caller can push a ``canvas.updated`` event and the client
        adopts the new canvas_id. Ownership is already guaranteed — this only runs
        for a thread just created for ``self.user``. No checkpoint is created,
        matching how a UI-authored canvas has no baseline until the first AI edit.
        """
        from chat.models import ChatCanvas
        from chat.services import (
            canvas_diff_baseline,
            clip_to_canvas,
            focus_canvas,
        )

        content, original_chars = clip_to_canvas(content)
        title = (title or "Untitled document")[:255]
        candidate = self._dedupe_canvas_title(thread_id, title)
        canvas = ChatCanvas.objects.create(
            thread_id=thread_id, title=candidate, content=content,
            truncated_from_chars=original_chars,
        )
        focus_canvas(thread_id, canvas)
        accepted_content, pending_ai_review = canvas_diff_baseline(canvas)
        return {
            "id": str(canvas.pk),
            "title": canvas.title,
            "content": canvas.content,
            "accepted_content": accepted_content,
            "pending_ai_review": pending_ai_review,
            "original_chars": original_chars,
        }

    @database_sync_to_async
    def _get_or_create_canvas(self, thread_id):
        from chat.models import ChatCanvas, ChatThread
        from chat.services import focus_canvas
        # Verify thread ownership
        if not ChatThread.objects.filter(pk=thread_id, created_by=self.user).exists():
            return None
        canvas = (
            ChatCanvas.objects.filter(thread_id=thread_id, deleted_at__isnull=True)
            .select_related("accepted_checkpoint")
            .order_by("created_at")
            .first()
        )
        if not canvas:
            canvas = ChatCanvas.objects.create(
                thread_id=thread_id, title="Untitled document", content="",
            )
            focus_canvas(thread_id, canvas)
        from chat.services import canvas_diff_baseline
        accepted_content, pending_ai_review = canvas_diff_baseline(canvas)
        return {
            "id": str(canvas.pk),
            "title": canvas.title,
            "content": canvas.content,
            "accepted_content": accepted_content,
            "pending_ai_review": pending_ai_review,
        }

    @database_sync_to_async
    def _canvas_accept(self, thread_id, canvas_id=None):
        from chat.models import CanvasCheckpoint
        canvas = self._resolve_canvas_id(thread_id, canvas_id)
        if not canvas:
            return None
        latest = CanvasCheckpoint.objects.filter(canvas=canvas).order_by("-order").first()
        if not latest:
            return None
        canvas.accepted_checkpoint = latest
        canvas.save(update_fields=["accepted_checkpoint"])
        return {"accepted_content": latest.content, "canvas_id": str(canvas.pk)}

    @database_sync_to_async
    def _canvas_revert(self, thread_id, canvas_id=None):
        from chat.models import CanvasCheckpoint
        from chat.services import create_canvas_checkpoint
        canvas = self._resolve_canvas_id(thread_id, canvas_id)
        if not canvas or not canvas.accepted_checkpoint:
            return None
        canvas.title = canvas.accepted_checkpoint.title
        canvas.content = canvas.accepted_checkpoint.content
        canvas.save(update_fields=["title", "content", "updated_at"])
        # Reverting discards the unreviewed AI edit. Advance the baseline to the
        # restored state so the canvas reads as clean (latest == accepted). Without
        # this, the rejected ai_edit stays `latest`, and a later user edit + reload
        # would falsely surface a pending diff.
        latest = CanvasCheckpoint.objects.filter(canvas=canvas).order_by("-order").first()
        if latest is None or latest.pk != canvas.accepted_checkpoint_id:
            cp = create_canvas_checkpoint(canvas, source="user_save", description="Reverted AI changes")
            canvas.accepted_checkpoint = cp
            canvas.save(update_fields=["accepted_checkpoint"])
        return {"title": canvas.title, "content": canvas.content, "canvas_id": str(canvas.pk)}

    @database_sync_to_async
    def _canvas_save_version(self, thread_id, title, content, canvas_id=None):
        from chat.models import CanvasCheckpoint
        from chat.services import clip_to_canvas, create_canvas_checkpoint
        title = (title or "")[:255]  # column limit; longer is a DB error
        canvas = self._resolve_canvas_id(thread_id, canvas_id)
        if not canvas:
            return None
        # Clip before the dedupe check: the checkpoint stores clipped content, so an
        # over-cap save would otherwise never match and checkpoint on every click.
        content, _original_chars = clip_to_canvas(content)
        # Skip if content matches latest checkpoint
        latest = CanvasCheckpoint.objects.filter(canvas=canvas).order_by("-order").first()
        if latest and latest.content == content and latest.title == title:
            return {"accepted_content": content, "canvas_id": str(canvas.pk)}
        canvas.title = title or canvas.title
        canvas.content = content
        canvas.save(update_fields=["title", "content", "updated_at"])
        cp = create_canvas_checkpoint(canvas, source="user_save", description="User saved version")
        canvas.accepted_checkpoint = cp
        canvas.save(update_fields=["accepted_checkpoint"])
        return {"accepted_content": cp.content, "canvas_id": str(canvas.pk)}

    @database_sync_to_async
    def _canvas_restore_version(self, thread_id, checkpoint_id, canvas_id=None):
        from chat.models import CanvasCheckpoint
        from chat.services import create_canvas_checkpoint
        canvas = self._resolve_canvas_id(thread_id, canvas_id)
        if not canvas:
            return None
        try:
            checkpoint = CanvasCheckpoint.objects.get(pk=checkpoint_id, canvas=canvas)
        except CanvasCheckpoint.DoesNotExist:
            return None
        if checkpoint.source == "redacted":
            return None
        canvas.title = checkpoint.title
        canvas.content = checkpoint.content
        canvas.save(update_fields=["title", "content", "updated_at"])
        cp = create_canvas_checkpoint(canvas, source="restore", description="Restored to checkpoint #%d" % checkpoint.order)
        canvas.accepted_checkpoint = cp
        canvas.save(update_fields=["accepted_checkpoint"])
        return {"title": canvas.title, "content": canvas.content, "canvas_id": str(canvas.pk)}

    @database_sync_to_async
    def _canvas_get_checkpoints(self, thread_id, canvas_id=None):
        from chat.models import CanvasCheckpoint
        canvas = self._resolve_canvas_id(thread_id, canvas_id)
        if not canvas:
            return []
        checkpoints = CanvasCheckpoint.objects.filter(canvas=canvas).order_by("-order")
        return [
            {
                "id": cp.pk,
                "source": cp.source,
                "description": cp.description,
                "order": cp.order,
                "created_at": cp.created_at.isoformat(),
            }
            for cp in checkpoints
        ]

    @database_sync_to_async
    def _switch_canvas(self, thread_id, canvas_id):
        from chat.models import ChatCanvas
        from chat.services import focus_canvas
        try:
            canvas = ChatCanvas.objects.select_related("accepted_checkpoint").get(
                pk=canvas_id, thread_id=thread_id, thread__created_by=self.user,
                deleted_at__isnull=True,
            )
        except ChatCanvas.DoesNotExist:
            return None
        focus_canvas(thread_id, canvas)
        from chat.services import canvas_diff_baseline
        accepted_content, pending_ai_review = canvas_diff_baseline(canvas)
        return {
            "id": str(canvas.pk),
            "title": canvas.title,
            "content": canvas.content,
            "accepted_content": accepted_content,
            "pending_ai_review": pending_ai_review,
        }

    @database_sync_to_async
    def _delete_canvas(self, thread_id, canvas_id):
        """Soft-delete a canvas the user owns; promote a survivor to active.

        Returns ``{deleted_id, deleted_title, canvases, active_canvas}`` describing
        the post-delete state (``active_canvas`` is ``None`` when no live canvas
        remains), or ``None`` if the canvas isn't found, already deleted, or not
        owned. Content and version history are preserved for Undo — see
        ``chat.services.restore_canvas``.
        """
        from chat.models import ChatCanvas
        from chat.services import soft_delete_canvas
        try:
            canvas = ChatCanvas.objects.get(
                pk=canvas_id, thread_id=thread_id, thread__created_by=self.user,
                deleted_at__isnull=True,
            )
        except (ChatCanvas.DoesNotExist, ValueError, TypeError):
            return None
        return soft_delete_canvas(thread_id, canvas)

    @database_sync_to_async
    def _create_blank_canvas(self, thread_id):
        """Create a blank, focused canvas in a thread the user owns.

        Returns ``"created"``, ``"cap"`` when the thread is at
        ``MAX_CANVASES_PER_THREAD``, or ``None`` when the thread isn't found or
        isn't owned. Runs under the thread's row lock so two clicks can't both
        pass the cap check or pick the same deduped title.
        """
        from django.core.exceptions import ValidationError
        from django.db import transaction

        from chat.models import ChatCanvas, ChatThread
        from chat.services import (
            MAX_CANVASES_PER_THREAD,
            create_canvas_checkpoint,
            dedupe_canvas_title,
            focus_canvas,
        )

        with transaction.atomic():
            try:
                ChatThread.objects.select_for_update().get(
                    pk=thread_id, created_by=self.user,
                )
            except (ChatThread.DoesNotExist, ValueError, TypeError, ValidationError):
                return None
            live = ChatCanvas.objects.filter(thread_id=thread_id, deleted_at__isnull=True)
            if live.count() >= MAX_CANVASES_PER_THREAD:
                return "cap"
            title = dedupe_canvas_title(thread_id, "Untitled document")
            canvas = ChatCanvas.objects.create(thread_id=thread_id, title=title, content="")
            # Accepted baseline, so the agent's first edit diffs against the blank canvas.
            cp = create_canvas_checkpoint(canvas, source="original", description="New canvas")
            canvas.accepted_checkpoint = cp
            canvas.save(update_fields=["accepted_checkpoint"])
            focus_canvas(thread_id, canvas)
        return "created"

    @database_sync_to_async
    def _restore_canvas(self, thread_id, canvas_id):
        """Restore a soft-deleted canvas the user owns.

        Returns ``{restored_id, title, canvases, active_canvas}`` or ``None`` if the
        canvas isn't found, isn't deleted, or isn't owned.
        """
        from chat.models import ChatCanvas
        from chat.services import restore_canvas
        try:
            canvas = ChatCanvas.objects.get(
                pk=canvas_id, thread_id=thread_id, thread__created_by=self.user,
                deleted_at__isnull=False,
            )
        except (ChatCanvas.DoesNotExist, ValueError, TypeError):
            return None
        return restore_canvas(thread_id, canvas)

    # -- Skill helpers --

    @database_sync_to_async
    def _validate_skills(self, skill_ids, thread_id=None):
        """Access-gate a list of skill ids, dedupe, and preserve order.

        Returns ``(skills, refused)``: ``skills`` is a list of
        ``{id, name, emoji}`` dicts for the ids the user can actually access
        (unknown or inaccessible ids are silently dropped — the same guarantee
        the payload path relied on for single skills); ``refused`` lists
        ``{name, reason}`` for skills the safety-scan gate turned away.

        The gate applies only to skills NOT already attached to ``thread_id`` —
        the same "newly attached only" rule as ``chat_skill_attach`` — so a
        skill that fell out of approval after an edit is never silently
        detached by the next ``skills.set``.
        """
        from django.core.exceptions import ValidationError

        from agent_skills.resources import bulk_skill_approval
        from agent_skills.services import (
            expand_required_skills,
            get_available_skills,
            get_skill_for_user,
            skill_requires,
        )
        from chat.models import ChatThreadSkill

        found = []
        seen = set()
        for raw in (skill_ids or []):
            sid = str(raw)
            if not sid or sid in seen:
                continue
            seen.add(sid)
            skill = get_skill_for_user(self.user, sid)
            if skill is None:
                continue
            found.append(skill)

        # Close the set under ``requires`` against the user's available set: a
        # required toolkit rides along (before its dependent, same origin); a
        # dependent whose requirement isn't available to this user is refused
        # with the reason, like the safety-scan gate below.
        refused = []
        found, _auto, missing = expand_required_skills(
            found, get_available_skills(self.user)
        )
        if missing:
            by_slug = {s.slug: s for s in found}
            for dep_slug, reqs in missing.items():
                dep = by_slug.get(dep_slug)
                refused.append({
                    "name": dep.name if dep is not None else dep_slug,
                    "reason": _skill_requires_refusal_reason(reqs[0]),
                })
            found = [s for s in found if s.slug not in missing]

        attached: set[str] = set()
        if thread_id and found:
            try:
                attached = {
                    str(i) for i in ChatThreadSkill.objects.filter(
                        thread_id=thread_id, thread__created_by=self.user,
                    ).values_list("skill_id", flat=True)
                }
            except (ValueError, ValidationError):
                attached = set()  # a malformed client thread id gates everything
        verdicts = bulk_skill_approval(
            self.user, [s for s in found if str(s.pk) not in attached]
        )

        out = []
        refused_slugs: set[str] = set()
        for skill in found:
            sid = str(skill.pk)
            verdict = verdicts.get(sid)
            if verdict is not None and not verdict["approved"]:
                refused.append({
                    "name": skill.name,
                    "reason": _skill_scan_refusal_reason(verdict["scan_state"]),
                })
                refused_slugs.add(skill.slug)
                continue
            # Requirements precede their dependents in ``found``, so a dependent
            # of a skill the gate just refused is refused here, not stranded.
            blocked = [r for r in skill_requires(skill) if r in refused_slugs]
            if blocked:
                refused.append({
                    "name": skill.name,
                    "reason": (
                        f"it requires {blocked[0]}, which hasn't passed the safety scan"
                    ),
                })
                refused_slugs.add(skill.slug)
                continue
            out.append({
                "id": sid, "slug": skill.slug, "name": skill.name,
                "emoji": skill.emoji, "kind": skill.kind,
            })
        return out, refused

    @database_sync_to_async
    def _persist_thread_skills(self, thread_id, skill_ids):
        from chat.models import ChatThread
        from chat.thread_skills import replace_thread_skills

        thread = ChatThread.objects.filter(
            pk=thread_id, created_by=self.user
        ).first()
        if thread is None:
            return
        # Lock-serialized: this can race the agent's attach/detach tools on the
        # same thread (chat.thread_skills). The user's declarative set: new rows
        # are user-attached; rows that survive keep their origin, so a skill the
        # agent attached stays detachable by the agent.
        replace_thread_skills(thread, skill_ids, attached_by="user")

    @database_sync_to_async
    def _load_thread_skills(self, thread_id):
        """Return the thread's attached skills (active only), in attach order.

        Each entry is ``{id, name, emoji, attached_by}`` — the same shape the
        skills.set event and the attach/detach tool results use, so the frontend
        has a single skill shape to render (it ignores ``attached_by``).
        """
        from chat.models import ChatThreadSkill

        rows = (
            ChatThreadSkill.objects.filter(
                thread_id=thread_id,
                thread__created_by=self.user,
                skill__is_active=True,
            ).select_related("skill")
        )
        return [
            {
                "id": str(r.skill.pk),
                "slug": r.skill.slug,
                "name": r.skill.name,
                "emoji": r.skill.emoji,
                "kind": r.skill.kind,
                "attached_by": r.attached_by,
            }
            for r in rows
        ]

    @database_sync_to_async
    def _load_thread_skill_origins(self, thread_id):
        """``{skill_id: attached_by}`` for the thread's attachment rows
        (owner-filtered). Feeds the per-skill slug line in the prompt so the
        model knows which attached skills it may detach."""
        from chat.models import ChatThreadSkill

        return {
            str(sid): who
            for sid, who in ChatThreadSkill.objects.filter(
                thread_id=thread_id, thread__created_by=self.user,
            ).values_list("skill_id", "attached_by")
        }

    @database_sync_to_async
    def _load_skill(self, skill_id):
        from agent_skills.services import get_skill_for_user

        skill = get_skill_for_user(self.user, skill_id)
        if skill is None:
            return None
        # Prefetch templates for prompt building
        from django.db.models import prefetch_related_objects

        prefetch_related_objects([skill], "templates")
        return skill

    @database_sync_to_async
    def _get_skill_tool_names(self, skill_id):
        from agent_skills.services import filter_to_skill_tools, get_skill_for_user

        # Re-check access: a thread can retain a skill the user has since lost
        # access to (left the org, or an admin disabled it). Resolve through the
        # access gate and allow-list to skills-section tools so a stale
        # attached-skill id can't surface tools the user shouldn't get.
        skill = get_skill_for_user(self.user, skill_id)
        if skill is None:
            return []
        return filter_to_skill_tools(skill.tool_names or [], skill_audience=skill.audience)

    # -- Database helpers --

    @database_sync_to_async
    def _get_or_create_thread(self, thread_id):
        from chat.models import ChatThread

        if thread_id:
            try:
                thread = ChatThread.objects.get(
                    id=thread_id,
                    created_by=self.user,
                )
                return thread, False
            except ChatThread.DoesNotExist:
                pass

        thread = ChatThread.objects.create(
            created_by=self.user,
        )
        return thread, True

    @database_sync_to_async
    def _create_message(self, thread, role, content, tool_call_id=None, metadata=None, is_hidden_from_user=False):
        from chat.models import ChatMessage
        from core.tokens import count_tokens

        return ChatMessage.objects.create(
            thread=thread,
            role=role,
            content=content,
            tool_call_id=tool_call_id,
            metadata=metadata or {},
            token_count=count_tokens(content),
            is_hidden_from_user=is_hidden_from_user,
        )

    @database_sync_to_async
    def _persist_thread_model(self, thread, model):
        """Store the thread's effective model so it survives reopen.

        Uses a direct UPDATE (not save()) so it doesn't bump retain_until.
        """
        from chat.models import ChatThread

        ChatThread.objects.filter(pk=thread.id).update(model=model)
        thread.model = model

    @database_sync_to_async
    def _get_thread_stored_model(self, thread_id):
        from chat.models import ChatThread

        return ChatThread.objects.filter(pk=thread_id).values_list(
            "model", flat=True,
        ).first() or ""

    @database_sync_to_async
    def _get_thread_model_state(self, thread_id):
        """(stored model, auto_route state) for the picker on thread load."""
        from chat.models import ChatThread

        row = ChatThread.objects.filter(pk=thread_id).values_list("model", "auto_route").first()
        return (row[0] or "", row[1]) if row else ("", None)

    # --- Automatic model choice (chat/auto_model.py) ---

    @staticmethod
    def _wants_auto_model(thread, requested_model, prefs) -> bool:
        """Whether this turn runs on Automatic.

        The client sends ``model: "auto"``. Messages without a model (server
        seeds) follow the thread: on Automatic if it already is, or if it has
        never run on a model and the org defaults new chats to Automatic.
        """
        from chat.auto_model import AUTO_MODEL_ID

        if requested_model == AUTO_MODEL_ID:
            return True
        if requested_model:
            return False
        state = thread.auto_route or {}
        if state.get("enabled"):
            return True
        return bool(not state and not thread.model and prefs.chat_auto_default)

    async def _route_auto_turn(self, thread, prefs, provisional_model, turn):
        """Run chat.auto_model.route_turn for this turn (never raises)."""
        from chat.auto_model import DEFAULT_CATEGORY, RouteDecision, resolve_category, route_turn

        try:
            skills, facts = await self._auto_route_inputs(thread.id, list(turn.attachment_ids))
            return await route_turn(
                thread_id=thread.id,
                org_id=await self._get_org_id(),
                prefs=prefs,
                state=thread.auto_route,
                thread_model=provisional_model,
                summary_up_to=thread.summary_up_to_message_id,
                skills=skills,
                facts=facts,
            )
        except Exception:
            logger.exception("auto_model: routing crashed thread=%s", thread.id)
            model, level = resolve_category(prefs, DEFAULT_CATEGORY)
            return RouteDecision(model, level, DEFAULT_CATEGORY, "fallback")

    @database_sync_to_async
    def _auto_route_inputs(self, thread_id, attachment_ids):
        """The thread's attached skills and the turn facts the router sees."""
        from chat.auto_model import build_route_facts

        return build_route_facts(thread_id, attachment_ids)

    @staticmethod
    def _auto_route_display(decision, thinking_level) -> dict:
        """The chip under an Automatic reply (also saved on the message)."""
        from chat.auto_model import CATEGORIES_BY_KEY
        from llm.display import get_display_name, reasoning_level_label

        cat = CATEGORIES_BY_KEY.get(decision.category or "")
        return {
            "model": decision.model,
            "model_display": get_display_name(decision.model),
            "category": decision.category,
            "category_label": cat.label if cat else "",
            "thinking_level": thinking_level,
            "thinking_label": reasoning_level_label(thinking_level) if thinking_level else "",
            "source": decision.source,
        }

    async def _apply_auto_route(self, thread, decision, thinking_level, turn):
        """Adopt a route: persist model + state, tell the client, tag the turn."""
        turn.auto_route = decision
        if decision.model and thread.model != decision.model:
            await self._persist_thread_model(thread, decision.model)
        changes = {}
        previous = thread.auto_route or {}
        if decision.category and (
            not previous.get("enabled") or previous.get("category") != decision.category
        ):
            # The message that put the thread on this category: the router's
            # current_category_decision_point on later turns.
            changes["decided_by_message_id"] = (
                str(turn.user_message_id) if turn.user_message_id else None
            )
        await self._update_auto_route(
            thread, enabled=True, category=decision.category,
            model=decision.model, thinking_level=thinking_level, **changes,
        )
        await self._sink.send_event({
            "event_type": "turn.auto_routed",
            "data": self._auto_route_display(decision, thinking_level),
        })

    @database_sync_to_async
    def _update_auto_route(self, thread, **changes):
        """Merge *changes* into ChatThread.auto_route (direct UPDATE: no retain bump)."""
        from chat.models import ChatThread

        stored = ChatThread.objects.filter(pk=thread.id).values_list("auto_route", flat=True).first()
        state = {**(stored or {}), **changes}
        ChatThread.objects.filter(pk=thread.id).update(auto_route=state)
        thread.auto_route = state

    async def _record_turn_end(self, thread, model, thinking_level):
        from django.utils import timezone

        from chat.models import ChatThread

        def _summary_cutoff():
            return ChatThread.objects.filter(pk=thread.id).values_list(
                "summary_up_to_message_id", flat=True,
            ).first()

        try:
            summary_up_to = await database_sync_to_async(_summary_cutoff)()
            await self._update_auto_route(
                thread, model=model, thinking_level=thinking_level,
                last_turn_at=timezone.now().isoformat(),
                summary_up_to=str(summary_up_to) if summary_up_to else None,
            )
        except Exception:
            logger.exception("auto_model: failed to record turn end thread=%s", thread.id)

    @database_sync_to_async
    def _redact_messages(self, thread, *, redact_user=True, redact_assistant=True, from_message_id=None):
        """Overwrite content and mark messages as redacted after a guardrail block.

        Anchors on ``from_message_id`` (the user message the guardrail verdict
        was issued for) when given, so a late verdict redacts the offending
        message even if the user has since sent newer ones. Falls back to the
        most recent user message when no anchor is provided.
        """
        from chat.models import ChatMessage

        REDACTED_TEXT = "[This message was removed by the content safety system.]"

        last_user = None
        if from_message_id is not None:
            last_user = ChatMessage.objects.filter(
                thread=thread, role="user", pk=from_message_id,
            ).first()
        if last_user is None:
            last_user = (
                ChatMessage.objects.filter(thread=thread, role="user")
                .order_by("-created_at")
                .first()
            )
        if not last_user:
            return

        if redact_user:
            ChatMessage.objects.filter(pk=last_user.pk).update(
                content=REDACTED_TEXT,
                is_redacted=True,
                metadata={},
                token_count=0,
            )

        if redact_assistant:
            ChatMessage.objects.filter(
                thread=thread,
                role__in=["assistant", "tool"],
                created_at__gte=last_user.created_at,
            ).update(
                content=REDACTED_TEXT,
                is_redacted=True,
                metadata={},
                token_count=0,
            )

    @database_sync_to_async
    def _redact_canvases(self, thread, turn=None):
        """Redact canvases modified during a guardrail-blocked turn.

        Anchors the cutoff on the turn's user message when available (so a
        late verdict targets the right turn), falling back to the most recent
        user message.
        """
        from chat.models import CanvasCheckpoint, ChatCanvas, ChatMessage

        REDACTED_TEXT = "[This message was removed by the content safety system.]"

        last_user = None
        if turn is not None and turn.user_message_id is not None:
            last_user = ChatMessage.objects.filter(
                thread=thread, role="user", pk=turn.user_message_id,
            ).first()
        if last_user is None:
            last_user = (
                ChatMessage.objects.filter(thread=thread, role="user")
                .order_by("-created_at")
                .first()
            )
        if not last_user:
            return []

        cutoff = last_user.created_at

        # Find canvases via checkpoints created during this turn
        turn_cps = CanvasCheckpoint.objects.filter(
            canvas__thread=thread,
            source__in=["ai_edit", "original"],
            created_at__gte=cutoff,
        )
        affected_ids = set(str(cp.canvas_id) for cp in turn_cps)
        if turn is not None:
            affected_ids |= turn.modified_canvas_ids

        if not affected_ids:
            return []

        redacted = []
        for canvas_id in affected_ids:
            try:
                canvas = ChatCanvas.objects.get(pk=canvas_id, thread=thread)
            except ChatCanvas.DoesNotExist:
                continue

            # Mark turn checkpoints as redacted
            CanvasCheckpoint.objects.filter(
                canvas=canvas,
                source__in=["ai_edit", "original"],
                created_at__gte=cutoff,
            ).update(
                content=REDACTED_TEXT,
                source="redacted",
                description="Redacted by content safety system",
            )

            # Roll back to last pre-turn checkpoint, or redact content
            pre_turn_cp = (
                CanvasCheckpoint.objects.filter(canvas=canvas, created_at__lt=cutoff)
                .exclude(source="redacted")
                .order_by("-order")
                .first()
            )
            if pre_turn_cp:
                canvas.content = pre_turn_cp.content
                canvas.title = pre_turn_cp.title
                canvas.accepted_checkpoint = pre_turn_cp
            else:
                canvas.content = REDACTED_TEXT
                canvas.accepted_checkpoint = None

            canvas.save(update_fields=["content", "title", "accepted_checkpoint", "updated_at"])
            redacted.append(str(canvas.pk))

        return redacted

    @database_sync_to_async
    def _redact_slide_decks(self, thread, turn=None):
        """Revert decks modified during a guardrail-blocked turn to their pre-turn
        checkpoint (deck sibling of _redact_canvases). Returns event payloads."""
        import copy

        from chat.models import ChatMessage, SlideSet, SlideSetCheckpoint

        last_user = None
        if turn is not None and turn.user_message_id is not None:
            last_user = ChatMessage.objects.filter(
                thread=thread, role="user", pk=turn.user_message_id
            ).first()
        if last_user is None:
            last_user = (
                ChatMessage.objects.filter(thread=thread, role="user")
                .order_by("-created_at")
                .first()
            )
        if not last_user:
            return []
        cutoff = last_user.created_at

        turn_cps = SlideSetCheckpoint.objects.filter(
            slide_set__thread=thread, source__in=["ai_edit", "original"], created_at__gte=cutoff
        )
        affected_ids = set(str(cp.slide_set_id) for cp in turn_cps)
        if turn is not None:
            affected_ids |= turn.modified_slide_set_ids
        if not affected_ids:
            return []

        events = []
        for deck_id in affected_ids:
            deck = SlideSet.objects.filter(pk=deck_id, thread=thread).first()
            if deck is None:
                continue
            SlideSetCheckpoint.objects.filter(
                slide_set=deck, source__in=["ai_edit", "original"], created_at__gte=cutoff
            ).update(content={}, source="redacted", description="Redacted by content safety system")
            pre = (
                SlideSetCheckpoint.objects.filter(slide_set=deck, created_at__lt=cutoff)
                .exclude(source="redacted")
                .order_by("-order")
                .first()
            )
            if pre:
                deck.content = copy.deepcopy(pre.content)
                deck.title = pre.title or deck.title
            else:
                deck.content = {"version": 1, "size": {"w": 960, "h": 540}, "slides": []}
            deck.save(update_fields=["content", "title", "updated_at"])
            # Ensure the reverted deck is re-rendered at turn-end (clears the
            # "Updating…" pills this event triggers, with the correct pre-turn
            # images) even if tool_end never registered it this turn.
            if turn is not None:
                turn.modified_slide_set_ids.add(str(deck.pk))
            slide_ids = [s.get("id") for s in (deck.content.get("slides") or [])]
            events.append({
                "event_type": "slidedeck.updated",
                "deck_id": str(deck.pk),
                "title": deck.title,
                "slide_ids": slide_ids,
                "changed_slide_ids": slide_ids,
            })
        return events

    @database_sync_to_async
    def _get_canvas_for_redaction_event(self, thread, canvas_id):
        """Build a canvas.updated event payload for a redacted canvas."""
        from chat.models import ChatCanvas

        try:
            c = ChatCanvas.objects.get(pk=canvas_id, thread=thread)
        except ChatCanvas.DoesNotExist:
            return None
        from chat.services import canvas_diff_baseline
        accepted_content, pending_ai_review = canvas_diff_baseline(c)
        return {
            "event_type": "canvas.updated",
            "canvas_id": str(c.pk),
            "title": c.title,
            "content": c.content,
            "accepted_content": accepted_content,
            "pending_ai_review": pending_ai_review,
        }

    @database_sync_to_async
    def _resolve_image_edit(self, raw, thread):
        """Validate a client ``image_edit`` ({image, mask}) for this thread.

        Returns ``{"image": <uuid>, "mask": <uuid>}`` or ``None``. The mask must
        be one stored for this thread (``chat_upload_image_mask``) and the image
        one the user may access; anything else is dropped, so a stale or forged
        pair never reaches the model.
        """
        from chat.assets import user_can_access_asset
        from chat.models import Asset

        if not isinstance(raw, dict):
            return None
        ids = _valid_uuids([raw.get("image"), raw.get("mask")])
        if len(ids) != 2:
            return None
        image_id, mask_id = ids
        mask = Asset.objects.filter(id=mask_id, thread=thread, role=Asset.ROLE_MASK).first()
        image = Asset.objects.filter(
            id=image_id, kind=Asset.KIND_IMAGE, role=Asset.ROLE_EMBEDDED
        ).first()
        if mask is None or image is None or not user_can_access_asset(self.user, image):
            logger.warning("image_edit dropped: thread=%s image=%s mask=%s", thread.id, image_id, mask_id)
            return None
        return {"image": str(image.id), "mask": str(mask.id)}

    @database_sync_to_async
    def _link_attachments(self, attachment_ids, thread, message):
        from chat.models import ChatAttachment

        ChatAttachment.objects.filter(
            id__in=attachment_ids,
            thread=thread,
            uploaded_by=self.user,
            message__isnull=True,
        ).update(message=message)

    async def _enrich_with_attachments(
        self, messages, history, model, context=None, *, thread_id=None, not_ready_ids=None,
        pointer_only=False,
    ):
        """Mark user messages that carried attachments, and send the files of
        the CURRENT turn only.

        ``pointer_only`` (the turn has ``chat_attachment_view``): the current turn
        gets the markers plus ``ATTACHMENT_POINTER_NOTE`` instead of the files —
        the model views them with the tool, so their content lives in a tool
        result that is saved, stubbed and pruned like any other, rather than in a
        user message that changes form on the next turn.

        ``not_ready_ids``: attachments whose worker-side processing had not
        finished when the hold timed out; their markers say "still processing".

        Every user message with attachments gets one ``[Attached: #N name (kind)]``
        marker per file (numbers from ``list_thread_attachments`` — the same ones
        ``chat_attachment_view`` resolves). Only user entries after the last
        assistant entry (the message just sent; for the minutes seed turn, the
        disclaimer message) are expanded into multimodal content blocks; older
        messages keep just the markers and the agent re-views files on demand.

        When ``context`` is provided, each native (image/PDF) block is metered
        against the run's native-asset budget (pathway ``"attachment"``) and
        tagged for send-time priority pruning; an image that can't fit degrades
        to a text note and an oversized/too-many-pages PDF degrades to its
        extracted text (which also keeps requests under Anthropic's 32 MB limit).
        """
        import base64

        from django.conf import settings

        from chat.pdf_attach import pdf_page_count
        from chat.models import ChatAttachment
        from chat.services import (
            SUPPORTED_DOCX_TYPES,
            SUPPORTED_EMAIL_TYPES,
            SUPPORTED_IMAGE_TYPES,
            SUPPORTED_PDF_TYPES,
            SUPPORTED_PPTX_TYPES,
            SUPPORTED_TEXT_TYPES,
            attachment_marker,
            build_image_content_block,
            build_pdf_content_block,
            build_text_content_block,
            detect_provider,
        )
        from chat.slide_view import format_numbers
        from llm.core.native_limits import provider_native_b64_ceiling
        from llm.display import supports_modality

        Render = ChatAttachment.PageRenderState
        vision_tokens = getattr(settings, "VISION_IMAGE_TOKENS", 1_600)

        def _tag(block, b64len, label, est_tokens=None):
            # Markers the send-time enforcer reads for priority pruning; stripped
            # before the provider sees the block. _wf_est_tokens lets count_tokens
            # charge the provider's real token cost for this native block.
            block["_wf_pathway"] = "attachment"
            block["_wf_b64len"] = b64len
            block["_wf_label"] = label or "attachment"
            if est_tokens:
                block["_wf_est_tokens"] = int(est_tokens)
            return block

        if not any(m.get("attachment_ids") or m.get("message_id") for m in history):
            return
        if thread_id is None and context is not None:
            thread_id = context.conversation_id
        if not thread_id:
            return

        index = await self._load_thread_attachment_index(thread_id)
        if not index:
            return
        not_ready = {str(x) for x in (not_ready_ids or ())}

        def _marker(n, a):
            return attachment_marker(n, a, still_processing=str(a.id) in not_ready)

        by_id = {str(a.id): (n, a) for n, a in index}
        by_message: dict = {}
        for n, a in index:
            if a.message_id:
                by_message.setdefault(str(a.message_id), []).append((n, a))

        # Determine provider from model
        provider = detect_provider(model or "")

        last_assistant = max(
            (i for i, m in enumerate(history) if m.get("role") == "assistant"), default=-1
        )

        # messages[0] is system prompt, so history[i] corresponds to messages[i+1]
        for i, msg in enumerate(history):
            if msg.get("role") != "user":
                continue
            # Metadata ids resolve to this thread's rows; a branched thread's
            # copied metadata points at the source thread, so fall back to the
            # rows linked to this message.
            atts: list = []
            seen: set = set()
            for att_id in msg.get("attachment_ids") or []:
                hit = by_id.get(str(att_id))
                if hit and hit[1].id not in seen:
                    seen.add(hit[1].id)
                    atts.append(hit)
            for hit in by_message.get(str(msg.get("message_id") or ""), []):
                if hit[1].id not in seen:
                    seen.add(hit[1].id)
                    atts.append(hit)
            # Same ownership rule as before: only the requesting user's uploads.
            atts = [(n, a) for n, a in atts if a.uploaded_by_id == self.user.pk]
            if not atts:
                continue
            message_obj = messages[i + 1]  # offset by system message
            if message_obj.role != "user":
                continue

            text = message_obj.content if isinstance(message_obj.content, str) else ""
            markers = "\n".join(_marker(n, a) for n, a in atts)
            header = f"{text}\n\n{markers}" if text else markers
            if i <= last_assistant:
                # An earlier turn: the files were shown on their own turn; now
                # only the markers remain (the agent can re-view by number).
                message_obj.content = header
                continue
            if pointer_only:
                message_obj.content = f"{header}\n\n{ATTACHMENT_POINTER_NOTE}"
                continue

            content_blocks = [{"type": "text", "text": header}]
            # Slides shown natively on the upload turn, across every deck on
            # this message; the rest are viewed on demand (chat_attachment_view).
            slides_left = max(0, int(getattr(settings, "CHAT_ATTACHMENT_INITIAL_SLIDES", 20)))
            for _n, att in atts:
                att_id = att.id
                try:
                    file_bytes = await self._read_attachment_file(att)
                    ct = att.content_type

                    if ct in SUPPORTED_IMAGE_TYPES:
                        # Prefer the native image block; fall back to a note when
                        # the chat model can't see images.
                        if supports_modality(model or "", "image"):
                            b64 = base64.b64encode(file_bytes).decode("ascii")
                            if context is not None and not context.reserve_native_asset(
                                len(b64), "attachment"
                            ):
                                block = build_text_content_block(
                                    "(Image attachment omitted — the native-asset budget "
                                    "for this request is exhausted.)",
                                    att.original_filename,
                                )
                            else:
                                block = _tag(
                                    build_image_content_block(b64, ct, provider),
                                    len(b64), att.original_filename,
                                    est_tokens=getattr(settings, "VISION_IMAGE_TOKENS", 1_600),
                                )
                        else:
                            block = build_text_content_block(
                                "(The current model cannot view images; this attachment was not shown.)",
                                att.original_filename,
                            )
                    elif ct in SUPPORTED_PDF_TYPES:
                        # Always extract once: embedded images become viewable
                        # message-scoped Assets and the text+tokens are
                        # cached on the attachment. Feed the model the native PDF
                        # when it can read one (best fidelity), else the extracted
                        # text (which now carries the image descriptions).
                        extracted = await self._attachment_text(att, file_bytes)
                        if supports_modality(model or "", "pdf"):
                            # Degrade to extracted text (never base64 the file) when
                            # the PDF has too many pages or, on its own, exceeds the
                            # provider request ceiling — the latter is the fix for
                            # oversized native PDFs 400ing at the provider.
                            page_cap = getattr(settings, "NATIVE_REQUEST_MAX_PDF_PAGES", 100)
                            n_pages = pdf_page_count(file_bytes)
                            if n_pages and att.page_count != n_pages:
                                await self._save_attachment_page_count(att, n_pages)
                            ceiling = provider_native_b64_ceiling(provider)
                            est_b64 = (len(file_bytes) + 2) // 3 * 4
                            if (0 < page_cap < n_pages) or est_b64 > ceiling:
                                block = build_text_content_block(extracted, att.original_filename)
                            else:
                                b64 = base64.b64encode(file_bytes).decode("ascii")
                                if context is not None and not context.reserve_native_asset(
                                    len(b64), "attachment"
                                ):
                                    block = build_text_content_block(extracted, att.original_filename)
                                else:
                                    block = _tag(
                                        build_pdf_content_block(b64, att.original_filename, provider),
                                        len(b64), att.original_filename,
                                        est_tokens=max(1, n_pages) * getattr(settings, "PDF_PAGE_TOKENS", 2_300),
                                    )
                        else:
                            block = build_text_content_block(extracted, att.original_filename)
                    elif ct in SUPPORTED_PPTX_TYPES:
                        # A deck: its slide-by-slide text (cached by the worker,
                        # else extracted now) plus the worker's slide renders as
                        # image blocks — up to the per-message allowance — and a
                        # note telling the model how to see the rest.
                        extracted = await self._attachment_text(att, file_bytes)
                        content_blocks.append(build_text_content_block(extracted, att.original_filename))
                        name = att.original_filename
                        total = int(att.page_count or 0)
                        state = att.page_render_state
                        still_processing = (
                            str(att_id) in not_ready
                            or att.processing_state == ChatAttachment.ProcessingState.PENDING
                            or state == Render.PENDING
                        )
                        if still_processing:
                            note = (
                                f"(Slide images of '{name}' are still being prepared — use "
                                "chat_attachment_view to see the slides in a later reply.)"
                            )
                        elif state not in (Render.READY, Render.PARTIAL):
                            note = f"(No slide images are available for '{name}'; extracted text only.)"
                        elif not supports_modality(model or "", "image"):
                            note = f"(The current model cannot view images; '{name}' is shown as extracted text.)"
                        elif slides_left <= 0:
                            note = (
                                f"(The slide-image allowance for this message is used up; use "
                                f"chat_attachment_view with pages= to see the slides of '{name}'.)"
                            )
                        else:
                            shown: list = []
                            budget_hit = False
                            for slide_no, jpeg in await self._load_attachment_slide_renders(att, slides_left):
                                b64 = base64.b64encode(jpeg).decode("ascii")
                                if context is not None and not context.reserve_native_asset(
                                    len(b64), "attachment"
                                ):
                                    budget_hit = True
                                    break
                                content_blocks.append(_tag(
                                    build_image_content_block(b64, "image/jpeg", provider),
                                    len(b64), f"{name} slide {slide_no}", est_tokens=vision_tokens,
                                ))
                                shown.append(slide_no)
                            slides_left -= len(shown)
                            if shown:
                                last = max(shown)
                                note = (
                                    f"(Slides {format_numbers(shown)} of {total or last} of '{name}' "
                                    "are attached above as images"
                                )
                                if budget_hit:
                                    note += "; the native-asset budget for this request stopped there"
                                elif total and last < total:
                                    note += (
                                        f"; use chat_attachment_view with pages='{last + 1}-{total}' "
                                        "to see the rest"
                                    )
                                note += ".)"
                            elif budget_hit:
                                note = (
                                    f"(Slide images of '{name}' omitted — the native-asset budget "
                                    "for this request is exhausted.)"
                                )
                            else:
                                note = f"(No slide images are stored for '{name}'; extracted text only.)"
                        content_blocks.append({"type": "text", "text": note})
                        continue
                    elif ct in SUPPORTED_DOCX_TYPES or ct in SUPPORTED_EMAIL_TYPES:
                        # An email's text lists its files, each attached as its
                        # own row (chat/email_attachments.py) and enriched here too.
                        extracted = await self._attachment_text(att, file_bytes)
                        block = build_text_content_block(extracted, att.original_filename)
                    elif ct in SUPPORTED_TEXT_TYPES:
                        decoded = file_bytes.decode("utf-8", errors="replace")
                        block = build_text_content_block(decoded, att.original_filename)
                    else:
                        continue

                    content_blocks.append(block)
                except Exception:
                    logger.exception("Failed to read attachment %s", att_id)

            # Re-render the markers: a PDF's page count may have just been learned.
            content_blocks[0]["text"] = (
                f"{text}\n\n" if text else ""
            ) + "\n".join(_marker(n, a) for n, a in atts)
            message_obj.content = content_blocks

    async def _wait_for_attachments(self, thread, turn, *, seed_mode, on_waiting) -> bool:
        """Hold the turn until the message's attachments finish worker-side
        processing (``ChatAttachment.processing_state`` leaves PENDING).

        Returns False when the turn was stopped or superseded while waiting (the
        caller exits like the post-slot check). Returns True when everything is
        ready, when there is nothing to wait for, when the hold is disabled
        (``CHAT_ATTACHMENT_READY_TIMEOUT_SECONDS`` = 0), or when the deadline
        passes — in which case the still-pending ids are recorded on
        ``turn.attachments_not_ready`` and the turn proceeds with what it has
        (lazy extraction for pdf/docx, text only for a deck). ``on_waiting(names,
        progress)`` is awaited the first time it actually waits and again whenever
        the progress summary (the first pending file's live worker stage) changes;
        unchanged polls never resend.

        At the deadline, a hold whose pending files showed worker progress within
        the last ``CHAT_ATTACHMENT_READY_EXTEND_SECONDS`` is extended by that much
        and re-checked, never past ``CHAT_ATTACHMENT_READY_MAX_SECONDS`` from the
        start (defaults 180 → 240 → 300). Progress already present at the first
        poll is the baseline, not activity.
        """
        from django.conf import settings

        def _seconds(name, default):
            try:
                return float(getattr(settings, name, default) or 0)
            except (TypeError, ValueError):
                return float(default)

        timeout = _seconds("CHAT_ATTACHMENT_READY_TIMEOUT_SECONDS", 180)
        extend = _seconds("CHAT_ATTACHMENT_READY_EXTEND_SECONDS", 60)
        max_total = _seconds("CHAT_ATTACHMENT_READY_MAX_SECONDS", 300)
        ids = [str(x) for x in (turn.attachment_ids or [])]
        if seed_mode and not ids:
            # The minutes seed turn carries no ids: the files sit on the user
            # messages enrichment expands (those after the last assistant message).
            ids = await self._seed_attachment_ids(str(thread.id))
        if timeout <= 0 or not ids:
            return True

        loop = asyncio.get_running_loop()
        start = loop.time()
        # Measured from start (not summed onto loop.time()) so the cap is exact.
        allowed = timeout
        can_extend = extend > 0 and max_total > timeout
        announced = False
        last_sent = None
        # Progress across ALL pending files (the client summary shows only the
        # first): any change between polls counts as activity.
        last_activity_sig = None
        last_activity_at = None
        extensions = 0
        while True:
            pending = await self._pending_attachments(str(thread.id), ids)
            if not pending:
                return True
            if self._stopped or turn.cancel_event.is_set() or self._turn is not turn:
                return False
            now = loop.time()
            activity_sig = tuple(
                (str(pk), tuple(sorted((progress or {}).items()))) for pk, _name, progress in pending
            )
            if last_activity_sig is not None and activity_sig != last_activity_sig:
                last_activity_at = now
            last_activity_sig = activity_sig
            names = [name for _pk, name, _progress in pending]
            summary = _attachment_progress_summary(pending)
            signature = (tuple(names), tuple(sorted(summary.items())) if summary else None)
            if not announced or signature != last_sent:
                announced = True
                last_sent = signature
                try:
                    await on_waiting(names, summary)
                except Exception:  # noqa: BLE001 — a failed notice must not abort the turn
                    logger.warning("attachment hold: could not notify the client", exc_info=True)
            now = loop.time()
            if now - start >= allowed:
                recent = last_activity_at is not None and now - last_activity_at <= extend
                if can_extend and recent and allowed < max_total:
                    allowed = min(allowed + extend, max_total)
                    extensions += 1
                    logger.info(
                        "attachment hold: extending by %.0fs for %s attachment(s) on thread %s "
                        "(progress %.0fs ago; %.0fs waited, extension %d)",
                        extend, len(pending), thread.id, now - last_activity_at, now - start, extensions,
                    )
                else:
                    turn.attachments_not_ready = {str(pk) for pk, _name, _progress in pending}
                    last_progress = (
                        f"{now - last_activity_at:.0f}s ago" if last_activity_at is not None else "none"
                    )
                    logger.warning(
                        "attachment hold: %s attachment(s) still processing after %.0fs "
                        "(base %.0fs + %d extension(s); last progress %s) on thread %s; "
                        "proceeding without them",
                        len(pending), now - start, timeout, extensions, last_progress, thread.id,
                    )
                    return True
            await asyncio.sleep(_ATTACHMENT_POLL_INTERVAL_S)

    @database_sync_to_async
    def _pending_attachments(self, thread_id, ids):
        """``[(id, filename, progress)]`` of the given attachments still PENDING
        (this user's only); ``progress`` is the worker's live ``{stage, current,
        total}`` dict or None — one cache round-trip in the same thread hop."""
        from chat.models import ChatAttachment
        from documents.services.progress import attachments as att_progress

        rows = list(
            ChatAttachment.objects.filter(
                thread_id=thread_id,
                uploaded_by=self.user,
                id__in=ids,
                processing_state=ChatAttachment.ProcessingState.PENDING,
            ).values_list("id", "original_filename")
        )
        if not rows:
            return []
        progress = att_progress.read_many([str(pk) for pk, _name in rows])
        return [(pk, name, progress.get(str(pk))) for pk, name in rows]

    @database_sync_to_async
    def _seed_attachment_ids(self, thread_id):
        """Ids of this user's attachments on user messages after the last
        assistant message — the same set ``_enrich_with_attachments`` expands."""
        from chat.models import ChatAttachment, ChatMessage

        last_assistant_at = (
            ChatMessage.objects.filter(thread_id=thread_id, role="assistant")
            .order_by("-created_at")
            .values_list("created_at", flat=True)
            .first()
        )
        qs = ChatAttachment.objects.filter(
            thread_id=thread_id, uploaded_by=self.user, message__isnull=False, message__role="user",
        )
        if last_assistant_at is not None:
            qs = qs.filter(message__created_at__gt=last_assistant_at)
        return [str(pk) for pk in qs.values_list("id", flat=True)]

    @database_sync_to_async
    def _load_thread_attachment_index(self, thread_id):
        """``[(number, ChatAttachment)]`` for the thread — the numbering the
        attachment tools and the ``# Attachments`` manifest share."""
        from chat.services import list_thread_attachments

        return list_thread_attachments(thread_id)

    @database_sync_to_async
    def _thread_has_viewable_files(self, thread_id) -> bool:
        """A sent attachment, or an image owned by the thread or one of its
        messages or canvases (``chat_attachment_view(images=…)`` shows those)."""
        from django.db.models import Q

        from chat.models import Asset, ChatAttachment

        if ChatAttachment.objects.filter(thread_id=thread_id, message__isnull=False).exists():
            return True
        return Asset.objects.filter(
            Q(thread_id=thread_id) | Q(message__thread_id=thread_id) | Q(canvas__thread_id=thread_id),
            kind=Asset.KIND_IMAGE, role=Asset.ROLE_EMBEDDED,
        ).exists()

    @database_sync_to_async
    def _save_attachment_page_count(self, att, n_pages):
        att.page_count = n_pages
        att.save(update_fields=["page_count"])

    @database_sync_to_async
    def _load_attachment_slide_renders(self, att, limit: int) -> list:
        """``[(slide_number, jpeg_bytes)]`` for the first ``limit`` stored slide
        renders of a pptx attachment, in slide order."""
        from chat.models import Asset

        out: list = []
        if limit <= 0:
            return out
        renders = (
            Asset.objects.filter(attachment=att, role=Asset.ROLE_PAGE_RENDER)
            .exclude(page_number__isnull=True)
            .order_by("page_number")[:limit]
        )
        for asset in renders:
            if not asset.blob:
                continue
            try:
                with asset.blob.open("rb") as fh:
                    out.append((asset.page_number, fh.read()))
            except Exception:
                logger.exception("Failed to read slide render %s of attachment %s", asset.page_number, att.id)
        return out

    @database_sync_to_async
    def _read_attachment_file(self, attachment):
        attachment.file.open("rb")
        try:
            return attachment.file.read()
        finally:
            attachment.file.close()

    @database_sync_to_async
    def _attachment_text(self, attachment, file_bytes):
        """Return the extracted text for a docx/pdf/pptx attachment — normally
        the worker cached it right after upload; otherwise extract now (embedded
        images become attachment-owned Assets exactly once) and cache it. Reused
        verbatim on later turns so per-turn replay never re-extracts."""
        from chat.services import get_or_extract_attachment_text

        return get_or_extract_attachment_text(attachment, file_bytes, user=self.user)

    async def _persist_tool_loop_messages(self, thread, tool_calls, tool_results, *, content="", thinking=""):
        """Persist assistant tool-call message and tool result messages.

        These intermediate messages are needed in the LLM conversation history
        but are hidden from the chat UI as standalone bubbles
        (``is_hidden_from_user=True``). ``content`` carries any narration text
        the model streamed before calling tools, and ``thinking`` any
        reasoning — both are preserved so the LLM keeps its own words in
        history and the chat view can surface them in the turn's activity
        timeline on reload.

        A ``context_edit`` that already rewrote this round (``ctx_body`` /
        ``ctx_arguments``, see ``_apply_context_edit``) is saved alongside the
        raw content, so later turns replay what the model last saw.
        """
        from chat.history_checkpoint import CTX_BODY, CTX_CALLS, CTX_REASON, CTX_TOKENS
        from core.tokens import count_tokens

        # 1. Assistant message requesting tools (narration in body, tool_calls in metadata)
        tc_data = [
            {
                "id": tc.get("tool_call_id", ""),
                "name": tc.get("tool_name", ""),
                "arguments": tc.get("arguments", {}),
            }
            for tc in tool_calls
        ]
        metadata = {"tool_calls": tc_data}
        if any("ctx_arguments" in tc for tc in tool_calls):
            metadata[CTX_CALLS] = [
                {**d, "arguments": tc["ctx_arguments"]} if "ctx_arguments" in tc else d
                for d, tc in zip(tc_data, tool_calls)
            ]
        if thinking:
            metadata["thinking"] = thinking
        await self._create_message(
            thread, "assistant", content or "", metadata=metadata,
            is_hidden_from_user=True,
        )
        # 2. Tool result messages
        for tr in tool_results:
            result_meta = None
            if "ctx_body" in tr:
                result_meta = {
                    CTX_BODY: tr["ctx_body"],
                    CTX_TOKENS: count_tokens(tr["ctx_body"]),
                    CTX_REASON: "midturn",
                }
            await self._create_message(
                thread, "tool", tr.get("result", ""),
                tool_call_id=tr.get("tool_call_id", ""),
                metadata=result_meta,
                is_hidden_from_user=True,
            )

    async def _apply_context_edit(self, thread, edit, pending_tool_calls, pending_tool_results):
        """Save a tool-loop ``context_edit``: rewrites of this round's not-yet-
        persisted calls/results ride on the pending entries; the rest go to the
        stored rows. Best effort — a failure only costs a cache miss later."""
        from chat.history_checkpoint import persist_context_edit

        results = dict(edit.get("results") or {})
        calls = dict(edit.get("calls") or {})
        for tr in pending_tool_results:
            cid = tr.get("tool_call_id")
            if cid in results:
                tr["ctx_body"] = results.pop(cid)
        for tc in pending_tool_calls:
            cid = tc.get("tool_call_id")
            if cid in calls:
                tc["ctx_arguments"] = calls.pop(cid)
        rest = {"results": results, "calls": calls, "dropped": edit.get("dropped") or []}
        if not (results or calls or rest["dropped"]):
            return
        try:
            await database_sync_to_async(persist_context_edit)(thread.id, rest)
        except Exception:
            logger.exception("Failed to save context edit for thread %s", thread.id)

    async def _generate_thread_title(self, thread, first_user_message):
        """Generate a short title for a new thread using a cheap LLM call."""
        try:
            from llm import get_llm_service
            from llm.types import ChatRequest, Message, RunContext

            prompt = (
                "Generate a short title (max 5 words) for a chat that starts with: "
                f"{first_user_message[:500]}. Reply with ONLY the title."
            )
            context = RunContext.create(
                user_id=self.user.pk,
                conversation_id=str(thread.id),
            )
            prefs = self.resolved_prefs
            title_model = prefs.feature_models.get("thread_title", prefs.cheap_model) if prefs else None

            request = ChatRequest(
                messages=[Message(role="user", content=prompt)],
                model=title_model or None,
                stream=False,
                tools=[],
                context=context,
                params=self._feature_params("thread_title", title_model),
            )
            service = get_llm_service()
            response = await service.arun("simple_chat", request)
            title = response.message.content.strip().strip('"').strip("'")[:255]
            if title:
                await self._update_thread_title(thread, title)
                await self.send(text_data=json.dumps({
                    "event_type": "thread.title_updated",
                    "thread_id": str(thread.id),
                    "title": title,
                }))
        except Exception:
            logger.exception("Failed to generate thread title")

    @database_sync_to_async
    def _update_thread_title(self, thread, title):
        from chat.models import ChatThread

        ChatThread.objects.filter(pk=thread.pk).update(title=title)

    @database_sync_to_async
    def _load_history(self, thread, model=None, max_context_tokens=None, scope_to_current_pass=False,
                      effort=None, reserved_tokens=None):
        """Load the conversation history: the rolling summary plus every message
        after its cutoff, raw (``chat/history_checkpoint.py``).

        Between checkpoints this is append-only, so consecutive turns share a
        byte-identical prefix (prompt cache). ``meta["needs_summary"]`` says a
        checkpoint is due (past ``CONTEXT_CHECKPOINT_FRACTION`` of the budget).
        Only when the window no longer fits (``meta["over_budget"]``) does it fall
        back to the old sliding window: a recency overlap, older messages up to
        the budget, and stubbing/trimming of old tool output.

        When *model* is provided the token budget comes from
        ``get_history_budget`` (aim, window, effort, measured overhead). Falls
        back to the legacy ``MAX_HISTORY_TOKENS`` constant when unknown.

        When *scope_to_current_pass* is True, history is restricted to messages at
        or after the latest ``loop_run`` marker (the current fresh-loop pass) and
        the cross-pass rolling summary is ignored — so an auto-triggered
        continuation (a background sub-agent finishing) sees its own pass + the
        sub-agent result without replaying the unbounded 1:1 loop thread. It also
        forces ``needs_summary`` False: a scoped pass must never trigger
        summarization, which would write a partial summary onto the loop thread.
        Falls back to normal (unscoped) behaviour if no marker exists.

        Returns a dict with:
        - ``messages``: list of message dicts to send to the LLM
        - ``meta``: dict with total_messages, included_messages, has_summary,
          needs_summary
        """
        from django.conf import settings

        from chat.history_checkpoint import (
            checkpoint_due,
            effective_tokens,
            history_usage,
            is_dropped,
            replayed_body,
            replayed_calls,
        )
        from chat.models import ChatMessage
        from llm.context_budget import HistoryBudgets, history_budgets

        if model:
            budgets = history_budgets(
                model, max_context_tokens, effort=effort, reserved_tokens=reserved_tokens,
            )
        else:
            budgets = HistoryBudgets(
                history=MAX_HISTORY_TOKENS, conversation=MAX_HISTORY_TOKENS // 6,
                summary_target=MAX_HISTORY_TOKENS // 20, stub_cap=MAX_HISTORY_TOKENS // 20,
            )
        max_history_tokens = budgets.history
        overlap_tokens = min(4_000, max_history_tokens // 10)

        # Refresh summary fields which may have been updated by a background task
        thread.refresh_from_db(fields=["summary", "summary_token_count", "summary_up_to_message_id"])

        # Loop-pass scoping: bound history to the current pass (>= the latest
        # loop_run marker) and drop the cross-pass summary from the budget.
        pass_start = None
        if scope_to_current_pass:
            marker = (
                ChatMessage.objects
                .filter(thread=thread, role="user", metadata__loop_run=True)
                .order_by("-created_at").first()
            )
            if marker is not None:
                pass_start = marker.created_at
        scoped = pass_start is not None
        summary_token_count = 0 if scoped else thread.summary_token_count

        # Snapshot the undelivered sub-agent outcomes BEFORE the message query:
        # persisting this turn's final reply marks exactly these runs delivered.
        # Snapshot semantics ("existed at load") rather than "included in the
        # prompt" on purpose — an outcome excluded by the budget or folded into
        # the rolling summary must still count as consumed, or its claim would
        # re-seed a turn that excludes it again, forever. Taken first so a
        # message inserted between the two queries is shown-but-unmarked
        # (replayed once more later, harmless), never marked-but-unshown.
        pending_run_ids, pending_msg_ids = self._unreported_subagent_outcomes_sync(thread.id)
        pending_run_ids = [str(run_id) for run_id in pending_run_ids]
        pass_scope = None
        if pass_start is not None:
            from django.db.models import Q

            # A scoped loop pass still shows an outcome that predates it (a
            # sub-agent dispatched in the previous pass finishing late): the
            # alternative is marking it delivered unseen.
            pass_scope = Q(created_at__gte=pass_start)
            if pending_msg_ids:
                pass_scope |= Q(pk__in=pending_msg_ids)

        # Load ALL messages newest-first (needed to build the overlap window).
        msgs_qs = (
            ChatMessage.objects.filter(thread=thread)
            .exclude(is_redacted=True)
            # UI-only markers (e.g. canvas-deleted pills) never reach the LLM.
            # has_key is NULL-safe — `exclude(metadata__ui_only=True)` would also
            # drop every message whose metadata lacks the key (NULL gotcha).
            .exclude(metadata__has_key="ui_only")
        )
        if pass_scope is not None:
            msgs_qs = msgs_qs.filter(pass_scope)
        # Calls the stub cap dropped (with their results) are never replayed.
        all_msgs, dropped_call_ids = [], set()
        for m in msgs_qs.order_by("-created_at"):
            if not is_dropped(m):
                all_msgs.append(m)
            elif m.role == "tool" and m.tool_call_id:
                dropped_call_ids.add(m.tool_call_id)
        total_messages = len(all_msgs)

        if not all_msgs:
            return {
                "messages": [],
                "meta": {
                    "total_messages": 0,
                    "included_messages": 0,
                    "has_summary": False,
                    "needs_summary": False,
                    "over_budget": False,
                    "scoped": scoped,
                    "history_budget_tokens": max_history_tokens,
                    "included_history_tokens": 0,
                    "summary_tokens": 0,
                    "history_truncated": False,
                    "subagent_run_ids": pending_run_ids,
                    "has_subagent_results": bool(pending_run_ids),
                    "reserved_overhead_tokens": reserved_tokens,
                    "effort": effort,
                    "budgets": budgets.as_dict(),
                },
            }

        # 1. The checkpointed window: every message after the summary cutoff,
        #    replayed as last sent (saved stubs / trimmed calls, else raw) —
        #    append-only between checkpoints, so each turn's request extends the
        #    previous one byte for byte (prompt cache). A pending sub-agent
        #    outcome is shown even if a checkpoint folded it. A scoped loop pass
        #    has no summary, so no cutoff either.
        cutoff_at = None
        if thread.summary_up_to_message_id and not scoped:
            cutoff_msg = ChatMessage.objects.filter(id=thread.summary_up_to_message_id).first()
            if cutoff_msg is not None:
                cutoff_at = cutoff_msg.created_at
        pending_set = set(pending_msg_ids or ())
        window = [
            m for m in all_msgs
            if cutoff_at is None or m.created_at > cutoff_at or m.pk in pending_set
        ]
        window_tokens = sum(effective_tokens(m) for m in window)
        over_budget = summary_token_count + window_tokens > max_history_tokens

        if not over_budget:
            included = list(reversed(window))
            # A checkpoint is due (conversation over its budget, tool pressure,
            # or too many stubs); the consumer runs it after this turn.
            usage = history_usage(thread, window)
            if scoped:
                usage.history -= thread.summary_token_count or 0
                usage.conversation -= thread.summary_token_count or 0
            needs_summary = checkpoint_due(usage, budgets)
        else:
            # Safety net — the window no longer fits (a checkpoint that hasn't
            # landed, or the kept rounds alone are too big): the old sliding
            # window. Breaks the prompt cache; the consumer runs a checkpoint
            # before falling back here, so this is rare.
            logger.info(
                "History over budget for thread %s (%d + %d > %d tokens); sliding-window fallback",
                thread.id, summary_token_count, window_tokens, max_history_tokens,
            )
            # 1a. Overlap window: newest messages up to overlap_tokens.
            #     Always includes at least one message regardless of size.
            overlap: list = []
            overlap_tokens_used = 0
            for msg in window:
                overlap_tokens_used += effective_tokens(msg)
                overlap.append(msg)
                if overlap_tokens_used >= overlap_tokens:
                    break
            # 1b. Fill the remaining budget with the older window messages.
            remaining_budget = max(
                0, max_history_tokens - summary_token_count - overlap_tokens_used
            )
            add_msgs = window[len(overlap):]
            additional: list = []
            used = 0
            for msg in add_msgs:
                used += effective_tokens(msg)
                if used > remaining_budget:
                    break
                additional.append(msg)
            needs_summary = True
            # Chronological order: additional + overlap (both reversed)
            included = list(reversed(additional)) + list(reversed(overlap))

        # 3a. Undelivered sub-agent outcomes go last. One that landed while the
        #     previous turn was still streaming is timestamped before that turn's
        #     later tool rounds and final reply; left there, the turn it wakes
        #     would end on the agent's own messages (Gemini then demands thought
        #     signatures for calls we don't keep across turns → 400) and the
        #     preamble would land on a buried message. Rows are never modified,
        #     so once delivered an outcome reverts to timestamp order (one prompt
        #     cache miss from that point). Done before 3b: everything below is
        #     index-based.
        if pending_msg_ids:
            pending_set = set(pending_msg_ids)
            included = (
                [m for m in included if m.pk not in pending_set]
                + [m for m in included if m.pk in pending_set]
            )

        included_history_tokens = summary_token_count + sum(
            effective_tokens(msg) for msg in included
        )

        # 3b. Safety net only: stub old tool results. Tool output is
        #     reproducible, so outside the most recent N user turns it collapses
        #     to a short "call the tool again" placeholder (preserving
        #     tool_call_id + the matching assistant tool_calls entry), and big
        #     call arguments are trimmed (4b-4d). The boundary moves every turn,
        #     rewriting mid-history, so a history that fits stays raw instead
        #     (append-only; the checkpoint is what bounds it).
        call_meta = _tool_call_meta_map(included)
        if over_budget:
            raw_tool_turns = getattr(settings, "CONTEXT_RAW_TOOL_TURNS", 2)
            stub_before_idx = _tool_stub_boundary(included, raw_tool_turns)
            # -1 (or None) switches between-turn editing off entirely — including
            # the recency opt-out below (_tool_stub_boundary returns 0 for
            # "disabled" AND "too few turns", so test the setting, not the boundary).
            try:
                between_turn_trim = raw_tool_turns is not None and int(raw_tool_turns) >= 0
            except (TypeError, ValueError):
                between_turn_trim = True
        else:
            stub_before_idx = 0
            between_turn_trim = False

        # 4. Build message list
        messages: list[dict] = []
        trim_eligible_ids: set[str] = set()
        # Calls / results inside the raw window: recency protects them unless their
        # tool opts out (trim_despite_recency).
        recent_call_ids: set[str] = set()
        raw_results: list[tuple[str, str]] = []
        if thread.summary and not scoped:
            messages.append({
                "role": "system",
                "content": f"Summary of earlier conversation:\n{thread.summary}",
            })
        for idx, m in enumerate(included):
            content = (replayed_body(m) if m.role == "tool" else m.content) or ""
            if m.role == "tool" and idx < stub_before_idx:
                from chat.tool_stub import build_tool_result_stub

                name, args = call_meta.get(m.tool_call_id, ("", None))
                content = build_tool_result_stub(name, args, result=content)
            elif m.role == "tool" and m.tool_call_id and between_turn_trim:
                raw_results.append((m.tool_call_id, content))
            elif m.role == "user" and m.metadata and m.metadata.get("image_edit"):
                # The area the user painted on an image: the same marker every
                # turn (stored content stays what the user typed).
                from chat.services import image_edit_marker

                edit = m.metadata["image_edit"]
                content = f"{content}\n\n{image_edit_marker(edit.get('image'), edit.get('mask'))}"
            msg_dict = {
                "role": m.role,
                # Coerce NULL content (e.g. an assistant message with only
                # tool_calls) to "" so the merge loop's .startswith()/concat below
                # can't raise AttributeError and abort the whole turn.
                "content": content,
                "tool_call_id": m.tool_call_id,
            }
            if m.metadata and m.metadata.get("tool_calls"):
                calls = [tc for tc in replayed_calls(m) if tc.get("id") not in dropped_call_ids]
                if not calls and not content.strip():
                    continue  # every call dropped by the stub cap
                if calls:
                    msg_dict["tool_calls"] = calls
                ids = [tc.get("id") for tc in calls if tc.get("id")]
                if idx < stub_before_idx:
                    trim_eligible_ids.update(ids)
                elif between_turn_trim:
                    recent_call_ids.update(ids)
            if m.metadata and m.metadata.get("attachment_ids"):
                msg_dict["attachment_ids"] = m.metadata["attachment_ids"]
            if m.role == "assistant" and m.metadata and m.metadata.get("replay"):
                msg_dict["replay"] = m.metadata["replay"]
            if m.role == "user":
                # Lets attachment enrichment find the files linked to this message
                # (branched threads carry the source thread's ids in metadata).
                msg_dict["message_id"] = str(m.id)
            messages.append(msg_dict)

        # 4b. Shrink big arguments of those same old calls (canvas text, slide
        #     JSON, scratchpad notes …) per each tool's trim_args_at_edit_point —
        #     the content stays reachable (canvas_read, slides_read, document_read,
        #     the scratchpad preamble). Same window as the result stubbing above,
        #     plus the raw window for tools that opt out of recency protection.
        #     (The call dicts are captured before any rewrite so later_calls carry
        #     the original arguments.)
        all_call_dicts = [tc for msg in messages for tc in msg.get("tool_calls") or []]
        trim_notes: dict[str, str] = {}
        if trim_eligible_ids or recent_call_ids:
            from llm.pipelines.edit_points import trim_history_call_args

            trims = trim_history_call_args(
                all_call_dicts, trim_eligible_ids, recent_ids=recent_call_ids,
            )
            trim_notes = {cid: t.note for cid, t in trims.items() if t.note}
            if trims:
                for msg in messages:
                    if msg.get("tool_calls") and any(
                        tc.get("id") in trims for tc in msg["tool_calls"]
                    ):
                        msg["tool_calls"] = [
                            {**tc, "arguments": trims[tc["id"]].args} if tc.get("id") in trims else tc
                            for tc in msg["tool_calls"]
                        ]

        # 4c. Shrink big bodies of raw-window results whose tool opts out of
        #     recency protection per trim_result_at_edit_point. Dicts only; the
        #     stored rows are never modified.
        if raw_results:
            from llm.pipelines.edit_points import trim_history_results

            new_bodies = trim_history_results(raw_results, all_call_dicts)
            for msg in messages:
                if msg["role"] == "tool" and msg.get("tool_call_id") in new_bodies:
                    msg["content"] = new_bodies[msg["tool_call_id"]]

        # 4d. The trimmed calls' notes ("…omitted from this transcript. Call
        #     canvas_read…") go on their results (stubbed or raw), never in the
        #     argument slot the model would copy back (WILFRED-9Q).
        if trim_notes:
            from llm.pipelines.edit_points import attach_trim_notes

            messages = attach_trim_notes(messages, trim_notes)

        # 5. Strip orphan tool results whose tool_call_id doesn't match any
        #    assistant tool_calls entry (e.g. from history truncation or
        #    legacy sub-agent messages created before migration 0016).
        valid_call_ids: set[str] = set()
        for msg in messages:
            for tc in msg.get("tool_calls") or []:
                if tc.get("id"):
                    valid_call_ids.add(tc["id"])
        messages = [
            msg for msg in messages
            if msg["role"] != "tool"
            or not msg.get("tool_call_id")
            or msg["tool_call_id"] in valid_call_ids
        ]

        # 6. Merge consecutive user messages when at least one is a sub-agent
        #    outcome (result or failure), so providers requiring strict role
        #    alternation (Anthropic) don't reject the request.  This happens
        #    when multiple sub-agents finish simultaneously and their hidden
        #    messages land in the DB before the consumer processes the first
        #    completion notification.
        _SA_PREFIXES = ("[Sub-agent result:", "[Sub-agent failed:")
        merged: list[dict] = []
        for msg in messages:
            if (
                merged
                and msg["role"] == "user"
                and merged[-1]["role"] == "user"
                and (
                    merged[-1]["content"].startswith(_SA_PREFIXES)
                    or msg["content"].startswith(_SA_PREFIXES)
                )
            ):
                prev = merged[-1]
                combined = {**prev, "content": prev["content"] + "\n\n---\n\n" + msg["content"]}
                # Keep both messages' attachments; the message_id follows whichever
                # side carried files (for enrichment's linked-rows fallback).
                ids = list(prev.get("attachment_ids") or []) + list(msg.get("attachment_ids") or [])
                if ids:
                    combined["attachment_ids"] = ids
                if msg.get("attachment_ids") and not prev.get("attachment_ids") and msg.get("message_id"):
                    combined["message_id"] = msg["message_id"]
                merged[-1] = combined
            else:
                merged.append(msg)
        messages = merged

        return {
            "messages": messages,
            "meta": {
                "total_messages": total_messages,
                "included_messages": len(included),
                # A scoped loop pass hides the cross-pass summary and must never
                # trigger summarization (it would summarize a partial pass onto
                # the loop thread), so both flags are forced False when scoped.
                "has_summary": bool(thread.summary) and not scoped,
                # A checkpoint is due (history past CONTEXT_CHECKPOINT_FRACTION).
                "needs_summary": needs_summary and not scoped,
                # The window didn't fit: this history is the sliding-window
                # fallback (the caller runs a checkpoint first and reloads).
                "over_budget": over_budget,
                "history_budget_tokens": max_history_tokens,
                # What the whole window (summary + every replayed row) costs.
                "window_tokens": summary_token_count + window_tokens,
                # Conversation / summary / stub shares (estimate units) for the
                # checkpoint (chat/history_checkpoint.py).
                "budgets": budgets.as_dict(),
                "included_history_tokens": included_history_tokens,
                "summary_tokens": summary_token_count,
                "history_truncated": total_messages > len(included),
                # Undelivered sub-agent outcomes that existed when this history
                # was loaded (snapshot above). Persisting the turn's final
                # assistant message marks exactly these runs delivered, so the
                # unreported-claim logic counts this turn as their report (no
                # duplicate seeded turn) without swallowing a later arrival.
                "subagent_run_ids": pending_run_ids,
                "has_subagent_results": bool(pending_run_ids),
                "reserved_overhead_tokens": reserved_tokens,
                "effort": effort,
                "scoped": scoped,
            },
        }

    # -- Slash command handling --

    async def _handle_slash_command(self, content, data):
        """Dispatch slash commands typed by the user."""
        parts = content.split(None, 1)
        command = parts[0].lower()
        args = parts[1].strip() if len(parts) > 1 else ""

        handlers = {
            "/clear": self._cmd_clear,
            "/new": self._cmd_clear,
            "/cost": self._cmd_cost,
            "/name": self._cmd_name,
            "/tag": self._cmd_tag,
            "/untag": self._cmd_untag,
            "/compact": self._cmd_compact,
            "/pii": self._cmd_pii,
        }

        handler = handlers.get(command)
        if handler:
            await handler(args, data)
        else:
            available = ", ".join(sorted(handlers.keys()))
            await self._send_command_result(
                command, "error",
                f"Unknown command {command}. Available commands: {available}",
            )

    async def _send_command_result(self, command, status, message, extra=None):
        """Send a command.result event to the client."""
        payload = {
            "event_type": "command.result",
            "command": command,
            "status": status,
            "message": message,
        }
        if extra:
            payload.update(extra)
        await self.send(text_data=json.dumps(payload))

    async def _cmd_clear(self, args, data):
        """Handle /clear and /new — navigate to new chat."""
        await self._send_command_result(
            "/clear", "ok", "Starting new chat...",
            extra={"action": "navigate"},
        )

    async def _cmd_cost(self, args, data):
        """Handle /cost — show total LLM cost for the thread."""
        thread_id = data.get("thread_id")
        if not thread_id:
            await self._send_command_result("/cost", "ok", "Thread cost: $0.00")
            return
        # Verify ownership — thread_id comes from the client and must not expose
        # another user's spend.
        if not await self._get_thread_by_id(thread_id):
            await self._send_command_result("/cost", "error", "Thread not found.")
            return
        cost = await self._get_thread_cost(thread_id)
        if cost < 0.01:
            formatted = f"${cost:.4f}"
        else:
            formatted = f"${cost:.2f}"
        await self._send_command_result("/cost", "ok", f"Thread cost: {formatted}")

    async def _cmd_pii(self, args, data):
        """Handle /pii — summarize GDPR PII categories across the thread's used documents."""
        thread_id = data.get("thread_id") or getattr(self, "_active_thread_id", None)
        if not thread_id:
            await self._send_command_result(
                "/pii", "error", "No active thread. Send a message first, then run /pii.",
            )
            return

        keys = await self._get_thread_pii_keys(thread_id)
        if keys is None:
            await self._send_command_result("/pii", "error", "Thread not found.")
            return

        from documents.pii_labels import format_thread_pii_report

        message = format_thread_pii_report(keys)
        await self._send_command_result("/pii", "ok", message)

    @database_sync_to_async
    def _get_thread_pii_keys(self, thread_id):
        """Distinct pii_* tag keys across documents the thread has used.

        Returns ``None`` if the thread doesn't exist or isn't owned by the current
        user (thread_id arrives from the client), otherwise a list of category keys.
        """
        from chat.models import ChatThread
        from documents.models import DataRoomDocumentTag

        if not ChatThread.objects.filter(pk=thread_id, created_by=self.user).exists():
            return None

        return list(
            DataRoomDocumentTag.objects.filter(
                version__document__thread_usages__thread_id=thread_id,
                key__startswith="pii_",
            )
            .values_list("key", flat=True)
            .distinct()
        )

    async def _cmd_name(self, args, data):
        """Handle /name — rename the current thread."""
        thread_id = data.get("thread_id")
        if not thread_id:
            await self._send_command_result(
                "/name", "error", "No active thread to rename.",
            )
            return

        new_title = args.strip()[:255] if args else ""
        if not new_title:
            await self._send_command_result(
                "/name", "error", "Usage: /name <new title>",
            )
            return

        thread = await self._get_thread_by_id(thread_id)
        if not thread:
            await self._send_command_result(
                "/name", "error", "Thread not found.",
            )
            return

        await self._update_thread_title(thread, new_title)
        await self.send(text_data=json.dumps({
            "event_type": "thread.title_updated",
            "thread_id": str(thread_id),
            "title": new_title,
        }))
        await self._send_command_result(
            "/name", "ok", f"Renamed thread to \"{new_title}\"",
        )

    async def _cmd_tag(self, args, data):
        """Handle /tag — set or auto-pick a thread emoji."""
        thread_id = data.get("thread_id")
        if not thread_id:
            await self._send_command_result(
                "/tag", "error", "No active thread to tag.",
            )
            return

        thread = await self._get_thread_by_id(thread_id)
        if not thread:
            await self._send_command_result(
                "/tag", "error", "Thread not found.",
            )
            return

        hint = args.strip()[:100] if args else None
        try:
            emoji = await self._auto_pick_emoji(thread, hint=hint)
            await self._update_thread_emoji(thread_id, emoji)
            await self._send_command_result(
                "/tag", "ok", f"Tagged thread with {emoji}",
                extra={"emoji": emoji, "thread_id": str(thread_id)},
            )
        except Exception:
            logger.exception("Failed to auto-pick emoji")
            await self._send_command_result(
                "/tag", "error", "Failed to pick emoji.",
            )

    async def _cmd_untag(self, args, data):
        """Handle /untag — remove the thread emoji."""
        thread_id = data.get("thread_id")
        if not thread_id:
            await self._send_command_result(
                "/untag", "error", "No active thread to untag.",
            )
            return

        thread = await self._get_thread_by_id(thread_id)
        if not thread:
            await self._send_command_result(
                "/untag", "error", "Thread not found.",
            )
            return

        await self._update_thread_emoji(thread_id, "")
        await self._send_command_result(
            "/untag", "ok", "Removed thread tag.",
            extra={"emoji": "", "thread_id": str(thread_id)},
        )

    async def _auto_pick_emoji(self, thread, *, hint=None):
        """Pick an emoji for a thread using a cheap LLM call."""
        import unicodedata

        # If the hint is already a single emoji, use it directly
        if hint:
            stripped = hint.strip()
            chars = [c for c in stripped if not unicodedata.category(c).startswith("M")]
            if len(chars) == 1 and unicodedata.category(chars[0]).startswith("So"):
                return stripped

        from llm import get_llm_service
        from llm.types import ChatRequest, Message, RunContext

        # Get recent messages for context
        from chat.models import ChatMessage

        recent = await database_sync_to_async(
            lambda: list(
                ChatMessage.objects.filter(thread=thread)
                .order_by("-created_at")[:5]
                .values_list("content", flat=True)
            )
        )()
        context_text = "\n".join(reversed(recent))[:500]

        prompt = (
            "Pick a single emoji that best represents this conversation. "
            "Reply with ONLY the emoji, nothing else.\n\n"
        )
        if hint:
            prompt += f"The user asked that you tag it with: {hint}\n\n"
        prompt += context_text
        context = RunContext.create(
            user_id=self.user.pk,
            conversation_id=str(thread.id),
        )
        prefs = self.resolved_prefs
        emoji_model = prefs.feature_models.get("thread_emoji", prefs.cheap_model) if prefs else None

        request = ChatRequest(
            messages=[Message(role="user", content=prompt)],
            model=emoji_model or None,
            stream=False,
            tools=[],
            context=context,
            params=self._feature_params("thread_emoji", emoji_model),
        )
        service = get_llm_service()
        response = await service.arun("simple_chat", request)
        emoji = response.message.content.strip()[:10]
        return emoji

    async def _cmd_compact(self, args, data):
        """Handle /compact — force summarization of all unsummarised messages."""
        thread_id = data.get("thread_id")
        if not thread_id:
            await self._send_command_result(
                "/compact", "error", "No active thread to compact.",
            )
            return

        thread = await self._get_thread_by_id(thread_id)
        if not thread:
            await self._send_command_result(
                "/compact", "error", "Thread not found.",
            )
            return

        try:
            from chat.history_checkpoint import run_checkpoint
            from llm.context_budget import history_budgets

            # A forced checkpoint that keeps no rounds: everything so far goes
            # into the summary (same selection, lock and cutoff as automatic ones).
            prefs = self.resolved_prefs
            chat_model = thread.model or (prefs.top_model if prefs else None)
            budgets = history_budgets(
                chat_model, prefs.max_context_tokens if prefs else None,
            ) if chat_model else None
            result = await run_checkpoint(
                thread, user_id=self.user.pk, model=self._summary_model(),
                thinking_level=self._summary_thinking_level(),
                budgets=budgets, keep_rounds=0, force_summary=True, reason="compact",
            )
            if not result.folded_count:
                await self._send_command_result(
                    "/compact", "ok", "Nothing to compact — all messages already summarised.",
                )
                return
            if not result.saved:
                await self._send_command_result(
                    "/compact", "error",
                    "The conversation was being summarised at the same time — try again.",
                )
                return
            await self._send_command_result(
                "/compact", "ok",
                f"Compacted {result.folded_count} messages into a "
                f"{result.summary_tokens}-token summary.",
            )
        except Exception:
            logger.exception("Failed to compact thread")
            await self._send_command_result(
                "/compact", "error", "Failed to compact conversation.",
            )

    @database_sync_to_async
    def _get_thread_by_id(self, thread_id):
        """Get a ChatThread owned by the current user."""
        from chat.models import ChatThread

        return ChatThread.objects.filter(
            pk=thread_id, created_by=self.user,
        ).first()

    @database_sync_to_async
    def _update_thread_emoji(self, thread_id, emoji):
        from chat.models import ChatThread

        ChatThread.objects.filter(pk=thread_id).update(emoji=emoji)

