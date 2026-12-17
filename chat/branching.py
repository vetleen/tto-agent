"""What a branched chat takes with it besides its messages (``chat.views.thread_branch``)."""

from __future__ import annotations

import json
import logging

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
