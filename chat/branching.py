"""What a branched chat takes with it besides its messages (``chat.views.thread_branch``)."""

from __future__ import annotations

import json
import logging
import re

from django.conf import settings

logger = logging.getLogger(__name__)

_SCRATCHPAD_FULL = "Scratchpad is full"


# ChatThread.metadata key on a branch: {source attachment id: its copy's id},
# for every attachment the branch inherited (carried along branch to branch).
ATTACHMENT_MAP_KEY = "branch_attachment_map"


def inherited_run_ids(thread_id) -> list:
    """Sub-agent runs the thread's history reports on: the ids its hidden
    result notices name. On a branch the notices are copies, so these are the
    source thread's runs (a branch of a branch copies them again)."""
    import uuid

    from chat.models import ChatMessage

    ids = []
    for raw in ChatMessage.objects.filter(
        thread_id=thread_id, metadata__source="subagent",
    ).values_list("metadata__subagent_run_id", flat=True):
        try:
            ids.append(uuid.UUID(str(raw)))
        except (ValueError, TypeError):
            continue
    return ids


def readable_runs(thread_id):
    """The sub-agent runs a thread's assistant may read or continue: its own,
    plus finished runs of the same user that its copied history reports on.

    Read access only. Delivery, Stop, the run panel and the parallel policy
    stay on the thread's own runs: a branch never claims or cancels a run of
    the thread it came from.
    """
    from django.db.models import Q

    from chat.models import ChatThread, SubAgentRun

    own = Q(thread_id=thread_id)
    owner_id = (
        ChatThread.objects.filter(pk=thread_id).values_list("created_by_id", flat=True).first()
    )
    ids = inherited_run_ids(thread_id) if owner_id else []
    if not ids:
        return SubAgentRun.objects.filter(own)
    return SubAgentRun.objects.filter(
        own
        | Q(
            pk__in=ids,
            user_id=owner_id,
            status__in=[SubAgentRun.Status.COMPLETED, SubAgentRun.Status.FAILED],
        )
    )


def shared_attachments_on(thread_id, entries: list | None) -> list[dict]:
    """A run's ``shared_attachments`` as they exist on *thread_id*.

    Continuing a run inherited from the source thread starts a run on the
    branch, where the shared files are copies under new ids and numbers. Files
    that were not copied (attached after the branch point) are left out.
    """
    from chat.models import ChatThread
    from chat.services import list_thread_attachments

    number_of = {str(att.pk): n for n, att in list_thread_attachments(thread_id)}
    mapping = (
        ChatThread.objects.filter(pk=thread_id).values_list("metadata", flat=True).first() or {}
    ).get(ATTACHMENT_MAP_KEY) or {}
    out = []
    for entry in entries or []:
        att_id = str((entry or {}).get("id") or "")
        att_id = att_id if att_id in number_of else str(mapping.get(att_id) or "")
        if att_id in number_of:
            out.append({"id": att_id, "number": number_of[att_id]})
    return out


def _scratchpad_rounds(msgs) -> list[list[tuple[int, str]]]:
    """The successful ``scratchpad_append`` calls in *msgs*, one list per
    assistant row, each ``(scratchpad_chars after the append, note)`` in the
    order the appends landed."""
    results = {m.tool_call_id: m.content for m in msgs if m.role == "tool" and m.tool_call_id}
    rounds = []
    for m in msgs:
        if m.role != "assistant":
            continue
        notes = []
        for call in (m.metadata or {}).get("tool_calls") or []:
            if not isinstance(call, dict) or call.get("name") != "scratchpad_append":
                continue
            try:
                result = json.loads(results.get(call.get("id")) or "")
            except (ValueError, TypeError):
                continue
            if not isinstance(result, dict) or result.get("status") != "ok":
                continue
            chars = result.get("scratchpad_chars")
            args = call.get("arguments")
            note = str((args if isinstance(args, dict) else {}).get("note") or "").strip()
            if isinstance(chars, int) and note:
                notes.append((chars, note))
        if notes:
            rounds.append(sorted(notes, key=lambda n: n[0]))
    return rounds


def scratchpad_at(source, msgs) -> str:
    """The source thread's scratchpad as it was after the last of *msgs*.

    Notes carry no timestamp, but each successful append's result row records
    the scratchpad's length right after it. The scratchpad only grows at the
    end until its cap drops the front, so that length cuts the current text at
    the branch point. When the cut can't be trusted (the cap was hit later, or
    the text there isn't the note we expect) the notes are replayed from the
    copied rows instead.
    """
    rounds = _scratchpad_rounds(msgs)
    if not rounds:
        return ""
    current = source.scratchpad or ""
    length = rounds[-1][-1][0]
    cut = current[:length]
    capped_later = source.messages.filter(
        role="tool", created_at__gt=msgs[-1].created_at, content__contains=_SCRATCHPAD_FULL,
    ).exists()
    if (
        not capped_later
        and len(cut) == length
        and any(cut.endswith(note) for _, note in rounds[-1])
    ):
        return cut

    cap = int(getattr(settings, "SCRATCHPAD_MAX_CHARS", 20_000))
    text = ""
    for notes in rounds:
        for _, note in notes:
            text = f"{text}\n\n{note}" if text else note
            text = text[-cap:]
    return text


# --- Canvases and decks ------------------------------------------------------

_IMAGE_TOKEN_RE = re.compile(r"(\[\[image:)([0-9a-fA-F-]{36})")


def message_metadata_for_branch(metadata):
    """A copied message's metadata. A "canvas deleted" marker names a canvas
    of the source thread, so its Undo could do nothing on the branch."""
    if (
        isinstance(metadata, dict)
        and metadata.get("type") == "canvas_deleted"
        and not metadata.get("restored")
    ):
        return {**metadata, "branch_copy": True}
    return metadata


def _clone_images(texts: list[str], thread, user) -> dict[str, str]:
    """``{source asset id: copy's id}`` for the images *texts* reference.

    Every picture the user owns through a chat (generated, uploaded, imported
    into a canvas) is copied onto *thread*. Data-room images are left alone:
    the branch has the same rooms attached. An id the user may not open, or
    whose bytes can't be read, keeps its token.
    """
    from chat.assets import clone_asset_to_thread, user_can_access_asset
    from chat.models import Asset

    import uuid

    ids = set()
    for text in texts:
        for m in _IMAGE_TOKEN_RE.finditer(text or ""):
            try:
                ids.add(uuid.UUID(m.group(2)))
            except ValueError:
                continue
    mapping = {}
    for asset in Asset.objects.filter(
        pk__in=ids, version__isnull=True, kind=Asset.KIND_IMAGE, role=Asset.ROLE_EMBEDDED,
    ):
        if not user_can_access_asset(user, asset):
            continue
        clone = clone_asset_to_thread(asset, thread, created_by=user)
        if clone is None:
            logger.warning(
                "Could not copy image asset %s onto branched thread %s", asset.id, thread.id,
            )
            continue
        mapping[str(asset.id)] = str(clone.id)
    return mapping


def _retoken(text: str, mapping: dict[str, str]) -> str:
    if not mapping or not text:
        return text
    return _IMAGE_TOKEN_RE.sub(
        lambda m: m.group(1) + mapping.get(m.group(2).lower(), m.group(2)), text,
    )


def copy_workspace(source, new, user) -> list:
    """Copy the source thread's live canvases and decks onto *new*, as they
    are now (not as of the branch point). Returns the new decks' ids: their
    slide previews are not copied, so the caller queues a render after commit
    (``queue_deck_previews``).

    Version history, pending-review state and render caches stay behind: each
    copy starts from one checkpoint of its current content. What the agent
    has seen is reset too, since the copied history may show an older text.
    The per-thread caps don't apply (a copy of a compliant thread).
    """
    from chat.models import ChatCanvas, ChatThread, SlideComment, SlideSet
    from chat.services import create_canvas_checkpoint
    from chat.slides.service import create_deck_checkpoint

    canvases = list(source.canvases.filter(deleted_at__isnull=True).order_by("created_at", "id"))
    decks = list(source.slide_sets.filter(deleted_at__isnull=True).order_by("created_at", "id"))
    deck_texts = [json.dumps(d.content or {}) for d in decks]
    mapping = _clone_images([c.content for c in canvases] + deck_texts, new, user)

    for canvas in canvases:
        copy = ChatCanvas.objects.create(
            thread=new,
            title=canvas.title,
            content=_retoken(canvas.content, mapping),
            source_document_id=canvas.source_document_id,
            truncated_from_chars=canvas.truncated_from_chars,
        )
        checkpoint = create_canvas_checkpoint(copy, "original", "Copied from the original chat")
        # created_at is auto_now_add; the tabs are ordered by it.
        ChatCanvas.objects.filter(pk=copy.pk).update(
            created_at=canvas.created_at, accepted_checkpoint=checkpoint,
        )
        if canvas.pk == source.active_canvas_id:
            ChatThread.objects.filter(pk=new.pk).update(active_canvas=copy)
            new.active_canvas = copy

    deck_ids = []
    for deck, text in zip(decks, deck_texts):
        copy = SlideSet.objects.create(
            thread=new,
            title=deck.title,
            content=json.loads(_retoken(text, mapping)),
            base_template=deck.base_template,
            is_active=deck.is_active,
            last_activated_at=deck.last_activated_at,
        )
        create_deck_checkpoint(copy, source="original", description="Copied from the original chat")
        SlideSet.objects.filter(pk=copy.pk).update(created_at=deck.created_at)
        # Comments the user has not sent yet; slide ids live in the deck JSON.
        for comment in deck.comments.filter(status=SlideComment.Status.OPEN).order_by("created_at"):
            SlideComment.objects.create(
                slide_set=copy, slide_id=comment.slide_id, author_id=comment.author_id,
                text=comment.text, status=comment.status,
            )
        deck_ids.append(copy.pk)
    return deck_ids


def queue_deck_previews(deck_ids) -> None:
    """Start a preview render for each deck (best-effort): nothing renders a
    deck just because it is opened, so a copied deck would sit on "Awaiting
    render" until its next edit."""
    from chat.models import SlideRenderRun
    from chat.tasks import render_deck_task

    for deck_id in deck_ids:
        run = SlideRenderRun.objects.create(
            slide_set_id=deck_id, purpose=SlideRenderRun.Purpose.USER_PREVIEW, slide_ids=[],
        )
        try:
            task = render_deck_task.delay(str(run.id))
            SlideRenderRun.objects.filter(pk=run.id).update(celery_task_id=task.id)
        except Exception:
            logger.exception("Could not enqueue deck render for %s", deck_id)
            SlideRenderRun.objects.filter(pk=run.id).update(
                status=SlideRenderRun.Status.FAILED, error="Could not enqueue render.",
            )
