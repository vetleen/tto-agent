"""What a branched chat takes with it besides its messages (``chat.views.thread_branch``)."""

from __future__ import annotations

import json
import logging

from django.conf import settings

logger = logging.getLogger(__name__)

_SCRATCHPAD_FULL = "Scratchpad is full"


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
