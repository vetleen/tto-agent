"""Chat services — summarisation, image description, and docx import helpers."""

from __future__ import annotations

import base64
import logging
import re
from collections.abc import Iterable
from typing import TYPE_CHECKING

from core.file_types import (
    CHAT_KINDS,
    KIND_DOCX,
    KIND_EMAIL,
    KIND_IMAGE,
    KIND_PDF,
    KIND_PPTX,
    KIND_TEXT,
    canonical_mimes_for_kinds,
)
from core.files import sha256_of_bytes
from core.styles import FOOTNOTE_MARKER
from llm.core.model_factory import detect_provider

if TYPE_CHECKING:
    from django.core.files.uploadedfile import UploadedFile

    from chat.models import ChatMessage

logger = logging.getLogger(__name__)

# The SIZE rule, in characters: enforced at the editor (chat.html mirrors it),
# every write path and the DB clip. The CONTEXT rule is separate and in tokens:
# canvas_read pages a canvas by llm.context_budget.canvas_read_token_cap(aim).
CANVAS_MAX_CHARS = 225_000


def clip_to_canvas(content: str | None) -> tuple[str, int | None]:
    """Cut *content* to CANVAS_MAX_CHARS.

    Returns ``(content, original_chars)``; ``original_chars`` is None when nothing
    was cut. Every canvas write path goes through this so truncation is never
    silent — callers report it with :func:`truncation_result_fields` and record it
    on ``ChatCanvas.truncated_from_chars``.
    """
    content = content or ""
    if len(content) > CANVAS_MAX_CHARS:
        return content[:CANVAS_MAX_CHARS], len(content)
    return content, None


def truncation_result_fields(original_chars: int, *, hint: str = "") -> dict:
    """Standard tool-result keys telling the model its canvas content was cut."""
    pct = max(1, round(CANVAS_MAX_CHARS * 100 / original_chars))
    note = (
        f"TRUNCATED: the canvas holds only the first {CANVAS_MAX_CHARS:,} of "
        f"{original_chars:,} characters (~{pct}%); the rest is NOT in the canvas. "
        f"Tell the user, and do not save this canvas over its source document."
    )
    if hint:
        note = f"{note} {hint}"
    return {
        "truncated": True,
        "original_chars": original_chars,
        "kept_chars": CANVAS_MAX_CHARS,
        "truncation_note": note,
    }


def oversized_content_rejection(content: str | None) -> dict | None:
    """The tool result for a model-authored canvas body over the cap, or None.

    A payload this large is a runaway, not a document: refusing it up front
    (nothing written, no checkpoint) keeps the clip path for content that
    arrives whole from elsewhere (imports, document_open_to_canvas, pastes).
    """
    n = len(content or "")
    if n <= CANVAS_MAX_CHARS:
        return None
    return {
        "status": "error",
        "message": (
            f"Rejected: content is {n:,} characters; the canvas limit is "
            f"{CANVAS_MAX_CHARS:,}. Nothing was written. Shorten it or split it "
            "across canvases."
        ),
    }


def oversized_edit_rejection(
    pairs: Iterable[tuple[str, str]], *, write_tool: str = "canvas_write",
) -> dict | None:
    """The tool result for an edit call whose replacement text alone exceeds
    the canvas cap, or None. Checked before any matching, so nothing changes."""
    rejected = [
        {"index": i, "new_text_chars": len(new_text or "")}
        for i, (_old, new_text) in enumerate(pairs)
        if len(new_text or "") > CANVAS_MAX_CHARS
    ]
    if not rejected:
        return None
    first = rejected[0]
    return {
        "status": "error",
        "applied": 0,
        "message": (
            f"Rejected: edit {first['index'] + 1} has a new_text of "
            f"{first['new_text_chars']:,} characters; the canvas limit is "
            f"{CANVAS_MAX_CHARS:,}. Nothing was changed. Re-issue a short, targeted "
            f"edit, or use {write_tool} for a full rewrite under the limit."
        ),
        "rejected_edits": rejected,
    }


# A failed edit whose replacement text is larger than this gets a steer: a model
# that retries such an edit verbatim burns minutes per attempt.
LARGE_REPLACEMENT_HINT_CHARS = 10_000


def large_replacement_hint(
    failed: list[dict], *, write_tool: str = "canvas_write",
) -> str | None:
    """A hint for the edit result when a failed edit's ``new_text`` is far too
    large for a targeted edit (``new_text_chars`` comes from edit_utils)."""
    largest = max((f.get("new_text_chars") or 0 for f in failed), default=0)
    if largest <= LARGE_REPLACEMENT_HINT_CHARS:
        return None
    return (
        f"A replacement text of {largest:,} characters is far larger than a "
        "targeted edit; re-issue a short edit (a few lines of old_text to "
        f"new_text) or use {write_tool} to rewrite the document."
    )


MAX_CANVASES_PER_THREAD = 20
EMAIL_BLOCK_RE = re.compile(r"```email\s*\n(.*?)```", re.DOTALL)

# ATX heading (up to 3 leading spaces, 1-6 hashes, then a space or end-of-line).
# `#hashtag` / `###Bad` (no space) are intentionally not headings.
_ATX_HEADING_RE = re.compile(r"^( {0,3})(#{1,6})(\s.*|)$")
# Fenced code delimiter: 3+ backticks or tildes, optionally indented/with info.
_CODE_FENCE_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
# A blockquote prefix is part of the block container rather than the content.
# Capturing it separately lets export normalizers insert a quote-preserving
# blank line (``>``) without changing the quoted content itself.
_BLOCKQUOTE_PREFIX_RE = re.compile(r"^(?P<quote>(?: {0,3}>[ \t]?)*)(?P<content>.*)$")
# Marked/CommonMark accepts lists that interrupt a paragraph; Python-Markdown
# requires a blank line there. Keep the item body non-empty because an empty
# marker cannot interrupt a paragraph in CommonMark either.
_LIST_ITEM_RE = re.compile(
    r"^(?P<indent> {0,3})(?:(?P<bullet>[-+*])|(?P<number>\d{1,9})(?P<delimiter>[.)]))[ \t]+(?P<body>\S.*)$"
)
_THEMATIC_BREAK_RE = re.compile(r"^ {0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$")
# GFM table delimiter row (``|---|:--:|``, ``--- | ---``). Whether it has a pipe
# at all is checked separately, because a single-column delimiter needs one.
_TABLE_DELIMITER_RE = re.compile(r"^ {0,3}\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$")


def _iter_markdown_lines_skipping_code(lines):
    """Yield ``(line, in_code)`` tracking fenced code blocks.

    A fence opens on the first ``` ``` ``` / ``~~~`` run and closes on a later
    run of the same character that is at least as long, mirroring CommonMark.
    """
    fence_char = None
    fence_len = 0
    for line in lines:
        fence = _CODE_FENCE_RE.match(line)
        if fence:
            marker = fence.group(2)
            if fence_char is None:
                fence_char, fence_len = marker[0], len(marker)
                yield line, True  # the fence line itself is "in code"
                continue
            if marker[0] == fence_char and len(marker) >= fence_len:
                fence_char, fence_len = None, 0
            yield line, True
            continue
        yield line, fence_char is not None


def canvas_content_sha(content: str | None) -> str:
    """sha256 hex of the canvas text — the identity of one canvas state."""
    import hashlib

    return hashlib.sha256((content or "").encode("utf-8")).hexdigest()


# Headings listed in a canvas outline; a 225k canvas of one-line sections could
# otherwise return an outline bigger than the page it accompanies.
CANVAS_OUTLINE_MAX_HEADINGS = 200


def canvas_outline(content: str | None, *, tokens: int | None = None) -> dict:
    """Structure of a canvas for a model that cannot see all of it at once.

    ``headings`` are ATX headings outside fenced code (``_ATX_HEADING_RE``), each
    with the 1-based line range it governs (to the line before the next heading;
    the last runs to the end). ``table_rows`` counts ``|``-prefixed lines outside
    code so a heading-less table canvas still reports its shape.
    ``headings_omitted`` is set when more than CANVAS_OUTLINE_MAX_HEADINGS exist.
    """
    from core.tokens import count_tokens

    content = content or ""
    lines = content.split("\n") if content else []
    headings: list[dict] = []
    table_rows = 0
    omitted = 0
    for number, (line, in_code) in enumerate(_iter_markdown_lines_skipping_code(lines), start=1):
        if in_code:
            continue
        if line.lstrip().startswith("|"):
            table_rows += 1
            continue
        m = _ATX_HEADING_RE.match(line)
        if not m:
            continue
        if len(headings) >= CANVAS_OUTLINE_MAX_HEADINGS:
            omitted += 1
            continue
        text = m.group(3).strip().rstrip("#").strip()
        headings.append({"level": len(m.group(2)), "text": text[:120], "start_line": number})
    for i, h in enumerate(headings):
        h["end_line"] = headings[i + 1]["start_line"] - 1 if i + 1 < len(headings) else len(lines)
    outline = {
        "total_lines": len(lines),
        "chars": len(content),
        "tokens": tokens if tokens is not None else count_tokens(content),
        "headings": headings,
        "table_rows": table_rows,
    }
    if omitted:
        outline["headings_omitted"] = omitted
    return outline


def canvas_size_fields(content: str | None) -> dict:
    """The whole canvas's size for a write/edit result, so the agent knows the
    line range without guessing (lines counted as ``read_canvas_range`` does)."""
    from core.tokens import count_tokens

    content = content or ""
    return {
        "total_lines": len(content.split("\n")) if content else 0,
        "chars": len(content),
        "tokens": count_tokens(content) if content else 0,
    }


def read_canvas_range(
    content: str | None, *, start_line: int = 1, end_line: int | None = None, max_tokens: int,
) -> dict:
    """A line-addressed, token-paged view of a canvas (``canvas_read`` and
    ``subagent_canvas_read`` share it).

    Lines are 1-based and inclusive. The requested range comes back whole when it
    fits in *max_tokens*; otherwise the first page, cut at a line boundary, plus
    the canvas outline and ``next_start_line``. Returns
    ``{"status": "error", "message": ...}`` for a range past the end or inverted.
    """
    from core.tokens import count_tokens_per_line

    content = content or ""
    if not content:
        return {
            "start_line": 1, "end_line": 0, "lines_returned": 0, "total_lines": 0,
            "chars": 0, "tokens": 0, "truncated": False, "content": "",
        }
    lines = content.split("\n")
    total = len(lines)
    if start_line > total:
        return {"status": "error", "message": f"start_line {start_line} is past the end (total_lines={total})."}
    if end_line is not None and end_line < start_line:
        return {"status": "error", "message": "end_line must be >= start_line."}
    end = min(end_line or total, total)

    # One batch count for the whole canvas: it gives the page cut AND the
    # canvas total the outline reports, in a single tokenizer call.
    per_line = count_tokens_per_line(lines)
    canvas_tokens = sum(per_line)
    region_counts = per_line[start_line - 1:end]
    region_tokens = sum(region_counts)

    if region_tokens <= max_tokens:
        text = "\n".join(lines[start_line - 1:end])
        return {
            "start_line": start_line, "end_line": end, "lines_returned": end - start_line + 1,
            "total_lines": total, "chars": len(text), "tokens": region_tokens,
            "truncated": False, "content": text,
        }

    used = 0
    kept = 0
    for n in region_counts:
        if used + n > max_tokens:
            break
        used += n
        kept += 1
    result: dict = {"start_line": start_line, "total_lines": total, "truncated": True}
    if kept == 0:
        # A single line over the page cap (minified text, a giant table row).
        text = lines[start_line - 1][: max_tokens * 4]
        used = max_tokens
        kept = 1
        result["partial_line"] = True
    else:
        text = "\n".join(lines[start_line - 1:start_line - 1 + kept])
    last = start_line + kept - 1
    result.update({
        "end_line": last, "lines_returned": kept, "chars": len(text), "tokens": used,
        "next_start_line": last + 1,
        "outline": canvas_outline(content, tokens=canvas_tokens),
        "note": (
            f"Returned lines {start_line:,}–{last:,} of {total:,} (~{used:,} tokens; the "
            f"whole canvas is ~{canvas_tokens:,} tokens). Continue with "
            f"start_line={last + 1}, or read one section by the line range shown in outline."
        ),
        "content": text,
    })
    return result


def _split_blockquote_prefix(line):
    """Return ``(literal_prefix, quote_depth, content)`` for one Markdown line."""
    match = _BLOCKQUOTE_PREFIX_RE.match(line)
    prefix = match.group("quote")
    return prefix, prefix.count(">"), match.group("content")


def normalize_list_boundaries(markdown: str) -> str:
    """Make preview-style tight lists parse as lists during server export.

    The browser preview uses Marked (CommonMark/GFM), which lets ``1. item`` or
    ``- item`` interrupt the preceding paragraph. Python-Markdown, used by the
    DOCX/PDF pipeline, instead keeps those lines in the paragraph unless a blank
    line comes first. Insert that missing boundary in the transient export copy,
    and translate recognized ``1)`` list runs to the dotted form that
    Python-Markdown supports.

    Fenced code is never rewritten. Blockquote prefixes are retained, so a
    tight quoted list gets a quote-only separator rather than leaving the quote.
    """
    if not markdown:
        return markdown

    lines = markdown.split("\n")
    out = []

    # Per blockquote depth, remember whether the previous block has ended and
    # which list indents are active. Keeping an active list through lazy
    # continuation lines prevents extra blanks between items.
    at_boundary = {0: True}
    active_lists = {}
    fences = {}

    for line in lines:
        quote_prefix, quote_depth, content = _split_blockquote_prefix(line)
        fence = _CODE_FENCE_RE.match(content)
        active_fence = fences.get(quote_depth)

        if active_fence is not None:
            out.append(line)
            if fence:
                marker = fence.group(2)
                if marker[0] == active_fence[0] and len(marker) >= active_fence[1]:
                    del fences[quote_depth]
                    at_boundary[quote_depth] = True
                    active_lists = {key: value for key, value in active_lists.items() if key[0] != quote_depth}
            continue

        if fence:
            marker = fence.group(2)
            fences[quote_depth] = (marker[0], len(marker))
            out.append(line)
            active_lists = {key: value for key, value in active_lists.items() if key[0] != quote_depth}
            continue

        # A completely blank line separates blocks at every quote depth. A
        # quote-only line separates blocks within that quoted container.
        if not line.strip():
            out.append(line)
            at_boundary = {depth: True for depth in at_boundary}
            at_boundary[0] = True
            active_lists.clear()
            continue
        if not content.strip():
            out.append(line)
            at_boundary[quote_depth] = True
            active_lists = {key: value for key, value in active_lists.items() if key[0] != quote_depth}
            continue

        # Headings and thematic breaks already close a paragraph, so a list on
        # the next line needs no inserted blank. They do close any prior list.
        if _ATX_HEADING_RE.match(content) or _THEMATIC_BREAK_RE.match(content):
            out.append(line)
            at_boundary[quote_depth] = True
            active_lists = {key: value for key, value in active_lists.items() if key[0] != quote_depth}
            continue

        item = _LIST_ITEM_RE.match(content)
        if item:
            indent = len(item.group("indent"))
            key = (quote_depth, indent)
            signature = (
                ("bullet", item.group("bullet"))
                if item.group("bullet")
                else ("ordered", item.group("delimiter"))
            )
            same_list = active_lists.get(key) == signature
            nested_list = any(
                depth == quote_depth and open_indent < indent for depth, open_indent in active_lists
            )
            switches_list_type = key in active_lists and not same_list
            inside_list = same_list or nested_list
            separated = at_boundary.get(quote_depth, True)
            number = item.group("number")
            interrupts_paragraph = item.group("bullet") is not None or number == "1"
            recognized = separated or inside_list or switches_list_type or interrupts_paragraph

            if recognized:
                if not separated and not inside_list:
                    out.append(quote_prefix.rstrip())

                # Python-Markdown does not recognize CommonMark's ``N)`` form.
                # Change only runs that Marked recognizes as lists; numeric prose
                # such as ``Planning\n2) later`` remains untouched.
                if item.group("delimiter") == ")":
                    delimiter_start = item.start("delimiter")
                    content = content[:delimiter_start] + "." + content[delimiter_start + 1 :]
                    line = quote_prefix + content

                out.append(line)
                active_lists[key] = signature
                at_boundary[quote_depth] = False
                continue

        out.append(line)
        at_boundary[quote_depth] = False

    return "\n".join(out)


def _table_cell_count(content):
    """Count the cells of one GFM table row (outer pipes optional, ``\\|`` escaped)."""
    row = content.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|") and not row.endswith("\\|"):
        row = row[:-1]
    return len(re.split(r"(?<!\\)\|", row))


def _is_table_header(content, next_content):
    """True when ``content`` + ``next_content`` open a table Marked would render."""
    if "|" not in content or not _TABLE_DELIMITER_RE.match(next_content):
        return False
    if "|" not in next_content and "|" not in content.strip().strip("|"):
        return False
    return _table_cell_count(content) == _table_cell_count(next_content)


def normalize_table_boundaries(markdown: str) -> str:
    """Make preview-style tables right after prose parse as tables during export.

    Marked (the canvas preview, GFM) lets a table interrupt the preceding
    paragraph; Python-Markdown's ``tables`` extension only starts a table at the
    beginning of a block, so the whole table is folded into the paragraph as
    literal pipes. Insert the missing blank line in the transient export copy.

    Only a header row followed by a matching delimiter row counts, and only
    when the previous line is ordinary prose at the same blockquote depth.
    Fenced code is never rewritten; quoted tables get a quote-only separator.
    """
    if not markdown:
        return markdown

    lines = markdown.split("\n")
    split = [_split_blockquote_prefix(line) for line in lines]
    out = []
    fences = {}
    # Per quote depth: what the previous line was ("blank", "prose", "other",
    # or "table" while a table is running).
    previous = {}

    for i, line in enumerate(lines):
        quote_prefix, quote_depth, content = split[i]
        fence = _CODE_FENCE_RE.match(content)
        active_fence = fences.get(quote_depth)

        if active_fence is not None:
            out.append(line)
            if fence:
                marker = fence.group(2)
                if marker[0] == active_fence[0] and len(marker) >= active_fence[1]:
                    del fences[quote_depth]
                    previous[quote_depth] = "other"
            continue
        if fence:
            marker = fence.group(2)
            fences[quote_depth] = (marker[0], len(marker))
            out.append(line)
            previous[quote_depth] = "other"
            continue

        if not line.strip():
            out.append(line)
            previous = {depth: "blank" for depth in previous}
            continue
        if not content.strip():
            out.append(line)
            previous[quote_depth] = "blank"
            continue

        prior = previous.get(quote_depth, "blank")
        if prior != "table" and i + 1 < len(lines):
            _, next_depth, next_content = split[i + 1]
            if next_depth == quote_depth and _is_table_header(content, next_content):
                if prior == "prose":
                    out.append(quote_prefix.rstrip())
                out.append(line)
                previous[quote_depth] = "table"
                continue

        out.append(line)
        if prior == "table":
            continue  # GFM keeps every following non-blank line in the table
        if _ATX_HEADING_RE.match(content) or _THEMATIC_BREAK_RE.match(content) or _LIST_ITEM_RE.match(content):
            previous[quote_depth] = "other"
        else:
            previous[quote_depth] = "prose"

    return "\n".join(out)


def normalize_heading_levels(markdown: str) -> str:
    """Promote ATX headings so the shallowest level present becomes ``#`` (H1).

    The whole document is shifted by the same delta, preserving the relative
    hierarchy (``## / ###`` → ``# / ##``). Fenced code blocks are skipped so a
    ``#`` comment inside code is never mistaken for a heading. Returns the input
    unchanged when there are no headings or the top level is already ``#``.
    """
    return nest_heading_levels(markdown, 0)


def nest_heading_levels(markdown: str, parent_level: int) -> str:
    """Shift ATX headings so the shallowest becomes ``parent_level + 1``.

    Used to nest user/model-written markdown under a prompt section (e.g. a
    skill under ``## Skill instructions:`` → ``parent_level=2``) so its headings
    don't compete with the prompt's own sections. The whole text moves by one
    delta, preserving its hierarchy; levels past 6 clamp to ``######``. Fenced
    code is skipped and only real headings (``#`` run followed by a space or
    end of line) match, so ``# comment`` in code and ``#hashtag`` stay as they
    are. Returns the input unchanged when it has no headings.
    """
    if not markdown or "#" not in markdown:
        return markdown

    lines = markdown.split("\n")

    min_level = 7
    for line, in_code in _iter_markdown_lines_skipping_code(lines):
        if in_code:
            continue
        m = _ATX_HEADING_RE.match(line)
        if m:
            min_level = min(min_level, len(m.group(2)))

    shift = parent_level + 1 - min_level
    if min_level >= 7 or shift == 0:
        return markdown

    out = []
    for line, in_code in _iter_markdown_lines_skipping_code(lines):
        m = None if in_code else _ATX_HEADING_RE.match(line)
        if m:
            indent, hashes, rest = m.group(1), m.group(2), m.group(3)
            new_level = min(6, max(1, len(hashes) + shift))
            out.append(f"{indent}{'#' * new_level}{rest}")
        else:
            out.append(line)
    return "\n".join(out)


# Markdown footnote citations: inline reference `[^id]` and definition `[^id]: text`.
_FOOTNOTE_DEF_RE = re.compile(r"^(\s*)\[\^([^\]]+)\]:\s?(.*)$")
_FOOTNOTE_REF_RE = re.compile(r"\[\^([^\]]+)\]")


def render_citations(markdown: str) -> str:
    """Turn Markdown footnote citations into export-friendly markup.

    LLM canvases use footnote syntax (``text.[^1]`` plus a ``[^1]: source``
    list), which the stock ``markdown`` render leaves as literal ``[^1]`` text.
    We can't use the ``footnotes`` extension: these docs reuse labels per
    section (each section has its own Sources list), which the extension would
    collide and relocate. Instead, line by line: inline references become
    ``<sup>`` superscripts and definitions become numbered list items, keeping
    each Sources list where it is. Fenced code blocks are skipped.
    """
    if not markdown or "[^" not in markdown:
        return markdown

    out = []
    for line, in_code in _iter_markdown_lines_skipping_code(markdown.split("\n")):
        if in_code:
            out.append(line)
            continue
        definition = _FOOTNOTE_DEF_RE.match(line)
        if definition:
            label, rest = definition.group(2), definition.group(3)
            # Numeric labels → a real ordered-list item (clean references list);
            # non-numeric labels can't start an <ol>, so keep a bracketed marker.
            # The marker after the number tags the item so the export can shrink
            # the sources list (see core.styles.FOOTNOTE_MARKER).
            out.append(f"{label}. {FOOTNOTE_MARKER}{rest}" if label.isdigit() else f"\\[{label}\\] {rest}")
        else:
            out.append(_FOOTNOTE_REF_RE.sub(lambda m: f"<sup>{m.group(1)}</sup>", line))
    return "\n".join(out)


def live_canvases(thread_id):
    """The thread's non-deleted canvases, oldest first."""
    from chat.models import ChatCanvas

    return (
        ChatCanvas.objects.filter(thread_id=thread_id, deleted_at__isnull=True)
        .select_related("accepted_checkpoint")
        .order_by("created_at")
    )


def canvas_targeting_error(titles: list[str]) -> str:
    """The error a canvas tool returns when the thread has several canvases and
    the call named none of them."""
    listing = ", ".join(f'"{t}"' for t in titles)
    return (
        f"This thread has {len(titles)} canvases, so canvas_name is required. "
        f"Available canvases: {listing}."
    )


def resolve_canvas(thread_id, canvas_name=None):
    """Resolve a canvas by title.

    Without a title: the thread's only live canvas; an error listing the titles
    when there are several (the model must say which one — the user may have
    switched tabs since); "No canvas exists" when there are none.
    Returns (canvas, error_msg). One of the two is always None.
    """
    from chat.models import ChatCanvas

    if canvas_name:
        try:
            canvas = ChatCanvas.objects.select_related("accepted_checkpoint").get(
                thread_id=thread_id, title=canvas_name, deleted_at__isnull=True,
            )
            return canvas, None
        except ChatCanvas.DoesNotExist:
            return None, f"No canvas named '{canvas_name}' in this thread."

    canvases = list(live_canvases(thread_id)[: MAX_CANVASES_PER_THREAD + 1])
    if not canvases:
        return None, "No canvas exists in this thread."
    if len(canvases) == 1:
        return canvases[0], None
    return None, canvas_targeting_error([c.title for c in canvases])


def focus_canvas(thread_id, canvas):
    """Point the thread's editor at *canvas* — the tab the browser opens.

    This is all "activating" a canvas ever meant to the user. It says nothing
    about the model's context: no canvas text is injected into the prompt; the
    agent reads canvases with canvas_read.
    """
    from chat.models import ChatThread

    ChatThread.objects.filter(pk=thread_id).update(active_canvas=canvas)


def record_agent_canvas_view(canvas) -> None:
    """The agent has seen (or authored) the canvas as it is now.

    Stamps ``agent_seen_sha`` and refreshes the sha-keyed token cache while the
    content is in hand. Call sites: canvas_read (any range), canvas_write,
    canvas_edit — nothing else (opens/pastes/imports show the agent no text).
    """
    from core.tokens import count_tokens
    from chat.models import ChatCanvas

    sha = canvas_content_sha(canvas.content)
    tokens = count_tokens(canvas.content or "")
    ChatCanvas.objects.filter(pk=canvas.pk).update(
        agent_seen_sha=sha, content_sha=sha, token_count=tokens,
    )
    canvas.agent_seen_sha = sha
    canvas.content_sha = sha
    canvas.token_count = tokens


def canvas_prompt_entry(canvas, *, open_id=None) -> dict:
    """One row of the prompt's "# Canvas workspace" list.

    Recounts tokens only when the content changed since the cached count
    (``content_sha``), so a turn with unchanged canvases costs one sha256 each.
    """
    from core.tokens import count_tokens
    from chat.models import ChatCanvas

    sha = canvas_content_sha(canvas.content)
    if canvas.token_count is None or canvas.content_sha != sha:
        logger.debug("canvas %s: recounting tokens (content changed)", canvas.pk)
        canvas.token_count = count_tokens(canvas.content or "")
        canvas.content_sha = sha
        ChatCanvas.objects.filter(pk=canvas.pk).update(content_sha=sha, token_count=canvas.token_count)
    if not canvas.agent_seen_sha:
        seen_state = "never"
    elif canvas.agent_seen_sha == sha:
        seen_state = "unchanged"
    else:
        seen_state = "changed"
    return {
        "title": canvas.title,
        "chars": len(canvas.content or ""),
        "lines": len(canvas.content.split("\n")) if canvas.content else 0,
        "tokens": canvas.token_count,
        "is_open": open_id is not None and canvas.pk == open_id,
        "seen_state": seen_state,
        "truncated_from_chars": canvas.truncated_from_chars,
    }


def dedupe_canvas_title(thread_id, title, exclude_pk=None):
    """Return a title not used by another *live* canvas in this thread.

    Appends " (2)", " (3)", … until free, within the 255-char column limit.
    Soft-deleted canvases' titles don't count — the unique constraint ignores
    them — so a freed title becomes available again.
    """
    from chat.models import ChatCanvas

    title = (title or "")[:255] or "Untitled document"
    qs = ChatCanvas.objects.filter(thread_id=thread_id, deleted_at__isnull=True)
    if exclude_pk is not None:
        qs = qs.exclude(pk=exclude_pk)
    taken = set(qs.values_list("title", flat=True))
    if title not in taken:
        return title
    i = 2
    while True:
        suffix = f" ({i})"
        candidate = title[: 255 - len(suffix)] + suffix
        if candidate not in taken:
            return candidate
        i += 1


def live_canvas_state(thread_id):
    """Tabs + active-canvas detail for the thread's non-deleted canvases.

    Re-promotes the oldest surviving canvas to active when the thread's
    active pointer no longer targets a live one. ``active_canvas`` is None
    when no live canvas remains (the zero-state).
    """
    from chat.models import ChatCanvas, ChatThread

    survivors = list(
        ChatCanvas.objects.filter(thread_id=thread_id, deleted_at__isnull=True)
        .select_related("accepted_checkpoint")
        .order_by("created_at")
    )
    if not survivors:
        return {"canvases": [], "active_canvas": None}
    thread = ChatThread.objects.get(pk=thread_id)
    active = next((c for c in survivors if c.pk == thread.active_canvas_id), None)
    if active is None:
        active = survivors[0]
        focus_canvas(thread_id, active)
    tabs = [
        {"id": str(c.pk), "title": c.title, "is_active": c.pk == active.pk}
        for c in survivors
    ]
    accepted_content, pending_ai_review = canvas_diff_baseline(active)
    return {
        "canvases": tabs,
        "active_canvas": {
            "id": str(active.pk),
            "title": active.title,
            "content": active.content,
            "accepted_content": accepted_content,
            "pending_ai_review": pending_ai_review,
        },
    }


def soft_delete_canvas(thread_id, canvas):
    """Soft-delete a canvas: hide it from the agent + UI, preserve content/history.

    If it was the active canvas, the thread pointer is re-pointed to the oldest
    surviving canvas (or left NULL when none remain — the zero-state). Returns
    the ``canvas.deleted`` event contract:
    ``{deleted_id, deleted_title, canvases, active_canvas}``.
    """
    from django.utils import timezone

    from chat.models import ChatThread

    deleted_title = canvas.title
    canvas.deleted_at = timezone.now()
    canvas.save(update_fields=["deleted_at", "updated_at"])
    # active_canvas is SET_NULL, but the row survives a soft-delete so the DB
    # won't null it — clear it explicitly before re-promoting a survivor.
    ChatThread.objects.filter(pk=thread_id, active_canvas=canvas).update(active_canvas=None)
    state = live_canvas_state(thread_id)
    return {
        "deleted_id": str(canvas.pk),
        "deleted_title": deleted_title,
        "canvases": state["canvases"],
        "active_canvas": state["active_canvas"],
    }


def restore_canvas(thread_id, canvas):
    """Restore a soft-deleted canvas, de-duplicating its title against live ones.

    A same-titled live canvas may have been created while this one was deleted,
    so the restored title is de-duplicated first to satisfy the conditional
    unique constraint. Returns ``{restored_id, title, canvases, active_canvas}``.
    """
    canvas.title = dedupe_canvas_title(thread_id, canvas.title, exclude_pk=canvas.pk)
    canvas.deleted_at = None
    canvas.save(update_fields=["title", "deleted_at", "updated_at"])
    focus_canvas(thread_id, canvas)
    state = live_canvas_state(thread_id)
    return {
        "restored_id": str(canvas.pk),
        "title": canvas.title,
        "canvases": state["canvases"],
        "active_canvas": state["active_canvas"],
    }


def snapshot_user_edits(canvas):
    """Checkpoint uncommitted user edits before the AI mutates a canvas.

    If the canvas content has drifted from its latest checkpoint (the user
    edited in the UI but no checkpoint captured it yet), save a ``user_save``
    checkpoint first so an AI write/edit can never silently clobber user work
    — it stays recoverable from version history.
    """
    from chat.models import CanvasCheckpoint

    latest = (
        CanvasCheckpoint.objects.filter(canvas=canvas)
        .order_by("-order")
        .first()
    )
    if latest is None:
        drifted = bool(canvas.content)  # nothing to preserve on a blank canvas
    else:
        drifted = latest.content != canvas.content or latest.title != canvas.title
    if drifted:
        create_canvas_checkpoint(
            canvas, source="user_save",
            description="Auto-saved before AI edit",
        )


def canvas_diff_baseline(canvas):
    """Return ``(baseline_content_or_None, pending_ai_review)`` for a canvas.

    The canvas is "dirty" (an unreviewed AI/import edit is awaiting accept/revert)
    when its latest checkpoint is neither the accepted one nor an in-place
    redaction relabel. Every reviewed/clean path advances ``accepted_checkpoint``
    in the same operation, so ``latest != accepted`` (excluding ``redacted``) is
    the correct detector.

    - Clean canvas -> ``(current content, False)``: the user's own edits never
      diff against themselves.
    - Unreviewed AI/import edit -> ``(accepted_checkpoint.content, True)``: the
      combined diff (AI changes plus any later user edits) against the pre-edit
      baseline.
    """
    from chat.models import CanvasCheckpoint

    acc = canvas.accepted_checkpoint
    if acc is None:
        return (None, False)
    latest = (
        CanvasCheckpoint.objects.filter(canvas=canvas)
        .order_by("-order")
        .first()
    )
    pending = latest is not None and latest.pk != acc.pk and latest.source != "redacted"
    return (acc.content, True) if pending else (canvas.content, False)


def create_canvas_checkpoint(canvas, source, description=""):
    """Create a new checkpoint for the given canvas, using its current title/content.

    For AI edits, if the latest checkpoint is already an ai_edit, update it
    in-place so that multiple tool calls in one assistant turn produce only
    one checkpoint.
    """
    from chat.models import CanvasCheckpoint

    latest = (
        CanvasCheckpoint.objects.filter(canvas=canvas)
        .order_by("-order")
        .first()
    )

    # Coalesce consecutive AI edits into a single checkpoint, but never
    # update the accepted checkpoint (that's the diff baseline).
    if (
        source == "ai_edit"
        and latest
        and latest.source == "ai_edit"
        and latest.pk != canvas.accepted_checkpoint_id
    ):
        latest.title = canvas.title
        latest.content = canvas.content
        latest.description = description
        latest.save(update_fields=["title", "content", "description"])
        return latest

    last_order = latest.order if latest else 0
    return CanvasCheckpoint.objects.create(
        canvas=canvas,
        title=canvas.title,
        content=canvas.content,
        source=source,
        description=description,
        order=last_order + 1,
    )


def save_canvas_to_data_room(canvas, data_room, user, *, enqueue=True):
    """Save a canvas's content as a markdown document in *data_room*.

    The created document goes through the normal pipeline (chunk → embed → guardrails
    → PII scan). With ``enqueue=True`` (default) that runs asynchronously; pass
    ``enqueue=False`` to create the document held (the caller then scans it
    synchronously via ``documents.services.sync_scan``). The caller is responsible for
    verifying that *user* may write to *data_room*. Returns ``(doc, version)`` — the
    created ``DataRoomDocument`` and its v0 ``DataRoomDocumentVersion``.
    """
    from django.core.files.base import ContentFile

    from documents.models import DataRoomDocument, DataRoomDocumentTag, DataRoomDocumentVersion
    from documents.services.versioning import create_version

    title = canvas.title or "Untitled document"
    content = canvas.content or ""

    safe_title = (
        "".join(c for c in title if c.isalnum() or c in " _-").strip() or "document"
    )
    filename = f"{safe_title}.md"
    file_bytes = content.encode("utf-8")
    file_content = ContentFile(file_bytes, name=filename)

    doc = DataRoomDocument.objects.create(
        data_room=data_room,
        uploaded_by=user,
        original_file=file_content,
        original_filename=filename,
        name=title,
        mime_type="text/markdown",
        size_bytes=len(file_bytes),
        content_sha256=sha256_of_bytes(file_bytes),
        status=DataRoomDocument.Status.UPLOADED,
    )
    # v0 carries the canvas markdown as working content; create_version advances
    # current_version and enqueues processing (chunk → embed → guardrails → PII).
    version = create_version(
        doc,
        content=content,
        origin=DataRoomDocumentVersion.Origin.CANVAS_EXPORT,
        created_by=user,
        native_filename=filename,
        mime_type="text/markdown",
        size_bytes=len(file_bytes),
        enqueue=enqueue,
    )
    DataRoomDocumentTag.objects.create(
        version=version, key="source", value="canvas_export"
    )

    return doc, version


CANVAS_MAX_IMAGES = 25

# Derived from the unified capability table (core/file_types.py). Chat accepts
# image/pdf/docx/pptx/text/email kinds (no audio, no spreadsheets). Uses the
# canonical (official) MIME per type — not the broader browser-variant set used
# for data-room cross-checks — so e.g. a real .xls labelled application/vnd.ms-
# excel isn't silently accepted as text.
SUPPORTED_IMAGE_TYPES = frozenset(canonical_mimes_for_kinds({KIND_IMAGE}))
SUPPORTED_PDF_TYPES = frozenset(canonical_mimes_for_kinds({KIND_PDF}))
SUPPORTED_TEXT_TYPES = frozenset(canonical_mimes_for_kinds({KIND_TEXT}))
SUPPORTED_DOCX_TYPES = frozenset(canonical_mimes_for_kinds({KIND_DOCX}))
SUPPORTED_PPTX_TYPES = frozenset(canonical_mimes_for_kinds({KIND_PPTX}))
SUPPORTED_EMAIL_TYPES = frozenset(canonical_mimes_for_kinds({KIND_EMAIL}))
SUPPORTED_ATTACHMENT_TYPES = frozenset(canonical_mimes_for_kinds(CHAT_KINDS))

# Text/docx cap (these are NOT downscaled, so their bytes reach the model as-is).
# Images and PDFs get their own, larger caps via max_size_for_content_type.
MAX_ATTACHMENT_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_PDF_ATTACHMENT_SIZE = 30 * 1024 * 1024  # 30 MB (default; settings-overridable)
# Ceiling on the combined size of all attachments on a single thread. Guards
# against unbounded storage growth from repeated uploads / re-attaches. Branching
# is exempt — it copies a subset of an already-compliant thread.
MAX_THREAD_ATTACHMENT_BYTES = 200 * 1024 * 1024  # 200 MB


def max_size_for_content_type(content_type: str) -> int:
    """Return the maximum upload size in bytes for a given content type.

    Images are downscaled to the vision cap at ingest, so they get a generous
    cap (settings ``CHAT_ATTACHMENT_IMAGE_MAX_SIZE_BYTES``); PDFs get their own
    (``CHAT_ATTACHMENT_PDF_MAX_SIZE_BYTES``); text/docx stay at the tighter
    ``MAX_ATTACHMENT_SIZE`` since their bytes are not downscaled.
    """
    from django.conf import settings

    if content_type in SUPPORTED_PDF_TYPES:
        return getattr(settings, "CHAT_ATTACHMENT_PDF_MAX_SIZE_BYTES", MAX_PDF_ATTACHMENT_SIZE)
    if content_type in SUPPORTED_IMAGE_TYPES:
        return getattr(settings, "CHAT_ATTACHMENT_IMAGE_MAX_SIZE_BYTES", 26_214_400)
    if content_type in SUPPORTED_PPTX_TYPES:
        # Decks are rendered slide-by-slide on the worker (never sent as-is), so
        # they get the PDF-sized cap rather than the tight text/docx one.
        return getattr(settings, "CHAT_ATTACHMENT_PPTX_MAX_SIZE_BYTES", MAX_PDF_ATTACHMENT_SIZE)
    if content_type in SUPPORTED_EMAIL_TYPES:
        # An email is split into its text plus its attachments, each of which is
        # then held to its own type's cap — so the envelope gets the PDF cap.
        return getattr(settings, "CHAT_ATTACHMENT_EMAIL_MAX_SIZE_BYTES", MAX_PDF_ATTACHMENT_SIZE)
    return MAX_ATTACHMENT_SIZE


def build_image_content_block(b64_data: str, media_type: str, provider: str) -> dict:
    """Build a provider-specific image content block for multimodal messages."""
    if provider == "anthropic":
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": b64_data,
            },
        }
    else:
        # OpenAI / Gemini style
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{media_type};base64,{b64_data}"},
        }


def build_pdf_content_block(b64_data: str, filename: str, provider: str) -> dict:
    """Build a provider-specific content block for a PDF attachment."""
    if provider == "anthropic":
        return {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": b64_data,
            },
        }
    elif provider == "openai":
        return {
            "type": "file",
            "file": {
                "filename": filename,
                "file_data": f"data:application/pdf;base64,{b64_data}",
            },
        }
    else:
        # Gemini / fallback — data URI style
        return {
            "type": "image_url",
            "image_url": {"url": f"data:application/pdf;base64,{b64_data}"},
        }


def build_text_content_block(text: str, filename: str) -> dict:
    """Wrap plain text from an attached file into a content block."""
    return {
        "type": "text",
        "text": f"[Attached file: {filename}]\n\n{text}",
    }


# Cap on embedded images described by the legacy describe-only docx path
# (extract_docx_text / describe_image_sink). Chat/meeting attachments go through
# chat.assets.AttachmentImageDescriber, capped by
# settings.CHAT_ATTACHMENT_MAX_DESCRIBED_IMAGES (unique pictures).
DOCX_MAX_DESCRIBED_IMAGES = 10


def extract_docx_text(file_bytes: bytes, *, user=None) -> str:
    """Extract text from a .docx file as markdown.

    Without *user*, images become simple ``[Image N]`` placeholders. With a
    user, the first :data:`DOCX_MAX_DESCRIBED_IMAGES` images are described via a
    vision-capable model and the rest get a format-only label.
    """
    from core.docx import docx_to_markdown, placeholder_image_sink

    if user is None:
        sink = placeholder_image_sink
    else:
        sink = describe_image_sink(user, max_described=DOCX_MAX_DESCRIBED_IMAGES)
    return docx_to_markdown(file_bytes, image_sink=sink)


def extract_pdf_text(file_bytes: bytes) -> str:
    """Extract plain text from a PDF — the fallback when the chat model has no
    native PDF input support."""
    import io

    try:
        from pypdf import PdfReader
    except ImportError:  # pragma: no cover
        from PyPDF2 import PdfReader  # type: ignore

    from core.pdf import form_field_blocks

    reader = PdfReader(io.BytesIO(file_bytes))
    # Filled-in form answers live outside the page text (see core.pdf).
    forms = form_field_blocks(file_bytes)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if forms.get(i):
            text = (text.rstrip() + "\n\n" + forms[i]) if text.strip() else forms[i]
        pages.append(text)
    return "\n\n".join(pages).strip()


def pptx_to_markdown(file_bytes: bytes, *, image_sink=None) -> str:
    """Slide-by-slide Markdown for a pptx attachment (``## Slide N`` sections,
    tables/charts as Markdown tables, notes as blockquotes); embedded pictures go
    through ``image_sink``. Thin bytes wrapper over the data-room extractor."""
    import io

    from documents.services.chunking import pptx_to_markdown as _pptx_to_markdown

    return _pptx_to_markdown(io.BytesIO(file_bytes), image_sink=image_sink)


def _report_progress(progress, stage: str, current: int = 0, total: int = 0) -> None:
    """Call the optional ``(stage, current, total)`` progress hook. Best effort:
    progress is feedback, never a reason for an extraction to fail."""
    if progress is None:
        return
    try:
        progress(stage, current, total)
    except Exception:
        logger.debug("attachment progress hook failed (stage=%s)", stage, exc_info=True)


def extract_attachment_text(att, file_bytes: bytes, *, user, progress=None) -> str:
    """Extract a docx/pdf/pptx/email chat attachment to text with inline
    ``[[image:uuid|Image N: description]]`` tokens, persisting embedded pictures
    as attachment-owned Assets.

    Uses the same two-phase describer as the data-room pipeline
    (``chat.assets.AttachmentImageDescriber``): the extractor walk stores each
    unique picture with a fallback label, then the vision calls run concurrently
    and the real descriptions are substituted into the text — so the returned
    text (which the caller caches on ``att.extracted_content``) already carries
    the final labels. The attachment owns its pictures (not the message):
    processing runs on the worker right after upload, before the file is linked
    to any message, and the same owner later holds the pptx slide renders.

    ``progress`` is an optional ``(stage, current, total)`` callable — stages
    ``extracting`` and ``describing_images`` — used by the worker task to feed
    the composer pill / held-turn bubble. ``extracting`` ticks per page for a
    PDF (``current`` of ``total`` pages) and per stored picture otherwise
    (``total`` 0); the turn hold reads those ticks as activity.
    """
    from chat.assets import AttachmentImageDescriber
    from core.file_types import KIND_PDF, kind_for_mime

    describer = AttachmentImageDescriber(att, user)
    _report_progress(progress, "extracting")

    def sink(image, idx):
        token = describer.sink(image, idx)
        _report_progress(progress, "extracting", idx, 0)
        return token

    kind = kind_for_mime(att.content_type)
    if kind == KIND_PDF:
        from core.pdf import pdf_to_text

        text = pdf_to_text(
            file_bytes,
            image_sink=describer.sink,
            page_progress=lambda page, n: _report_progress(progress, "extracting", page, n),
        )
    elif kind == KIND_EMAIL:
        from chat.email_attachments import email_attachment_text

        text = email_attachment_text(att, file_bytes, image_sink=sink)
    elif kind == KIND_PPTX:
        text = pptx_to_markdown(file_bytes, image_sink=sink)
    else:
        from core.docx import docx_to_markdown

        text = docx_to_markdown(file_bytes, image_sink=sink)

    if describer.total:
        _report_progress(progress, "describing_images", 0, describer.total)
        described = describer.run_descriptions(
            progress_cb=lambda c, t: _report_progress(progress, "describing_images", c, t),
        )
        text = describer.substitute(text, described)
    return text


def get_or_extract_attachment_text(att, file_bytes, *, user, progress=None) -> str:
    """Cached :func:`extract_attachment_text`: extract (and persist embedded
    images) exactly once, storing the result on ``att.extracted_content`` so
    per-turn enrichment replay reuses it instead of re-extracting and recreating
    assets. ``progress`` is passed through to the extraction."""
    if att.extracted_content:
        return att.extracted_content
    text = extract_attachment_text(att, file_bytes, user=user, progress=progress)
    att.extracted_content = text
    att.save(update_fields=["extracted_content"])
    return text


def _attachment_markers(messages) -> dict:
    """Map message-id -> a marker noting files shared on that message.

    Attachments live in message metadata (and are enriched into the LLM request
    only transiently), so they're invisible to the summariser. Surfacing the
    filenames keeps the rolling summary aware that the user shared an image/file
    even after the original message is folded away.
    """
    from chat.models import ChatAttachment

    ids: list = []
    for m in messages:
        ids.extend((getattr(m, "metadata", None) or {}).get("attachment_ids") or [])
    if not ids:
        return {}

    grouped: dict = {}
    for message_id, filename in ChatAttachment.objects.filter(id__in=ids).values_list(
        "message_id", "original_filename"
    ):
        grouped.setdefault(str(message_id), []).append(filename or "file")
    return {mid: f"[shared file(s): {', '.join(names)}]" for mid, names in grouped.items()}


async def generate_summary(
    messages: list[ChatMessage],
    existing_summary: str = "",
    *,
    user_id: int,
    conversation_id,
    model: str | None = None,
    target_tokens: int = 5_000,
    thinking_level: str | None = None,
) -> str:
    """Summarise *messages* into a rolling summary of about *target_tokens*.

    When *existing_summary* is provided it is folded into the new summary
    so that the LLM produces a single coherent summary covering all prior
    history. The prompt lives in ``chat/summary_prompt.py``. *thinking_level*
    is the org's pin for ``message_summary`` (None = the model's default).
    """
    from django.conf import settings as django_settings

    from chat.summary_prompt import build_summary_prompt
    from llm import get_llm_service
    from llm.types import ChatRequest, Message, RunContext

    parts: list[str] = []
    if existing_summary:
        parts.append(
            f"Previous conversation summary:\n{existing_summary}\n"
        )
    from asgiref.sync import sync_to_async

    att_markers = await sync_to_async(_attachment_markers)(messages)
    parts.append("Messages to summarise:")
    for msg in messages:
        line = f"[{msg.role}]: {msg.content}"
        marker = att_markers.get(str(msg.id))
        if marker:
            line += f" {marker}"
        parts.append(line)

    user_prompt = "\n".join(parts)

    system_prompt = build_summary_prompt(target_tokens)

    context = RunContext.create(
        user_id=user_id,
        conversation_id=conversation_id,
    )
    request = ChatRequest(
        messages=[
            Message(role="system", content=system_prompt),
            Message(role="user", content=user_prompt),
        ],
        model=model or django_settings.LLM_DEFAULT_MEDIUM_MODEL,
        stream=True,
        tools=[],
        context=context,
        params={"thinking_level": thinking_level} if thinking_level else {},
    )

    # Streamed: a ~13k-token summary took 70-120 s and a non-streaming call trips
    # the client's 120 s read timeout (WILFRED-A8); streaming resets it per chunk.
    service = get_llm_service()
    response = await service.arun_via_stream("simple_chat", request)
    if (response.metadata or {}).get("output_truncated"):
        # A cut summary would replace the history it folds; fail like an error.
        from llm.service.errors import LLMProviderError

        raise LLMProviderError("summary output truncated")
    return response.message.content.strip()


# The one image-description prompt, shared by chat attachments, the docx/pdf/pptx
# sinks and the data-room pipeline. Transcription first (it is what search and
# the model need; it may be long), then a short description — the earlier
# "single short paragraph" wording fought the verbatim-transcription request.
IMAGE_DESCRIPTION_PROMPT = (
    "Describe this image for someone who cannot see it. First the text: if the image "
    "contains text, a table, or a chart's labels and values, transcribe it verbatim and "
    "completely, keeping the reading order (use simple Markdown for tables). Then add one "
    "or two sentences on what the image shows: subject, layout, and notable visual details. "
    "Describe only what is actually visible; never guess or invent. Output only the "
    "transcription and description, with no preamble."
)


def resolve_vision_model(user) -> str | None:
    """The model image descriptions run on for *user* when the caller has no
    explicit choice: the ``image_description`` feature model (cheap tier by
    default), then the cheap → mid → primary tiers, first one that takes images.
    ``None`` when nothing the user may use has vision. Resolved once per
    attachment by ``chat.assets.AttachmentImageDescriber``."""
    from core.preferences import get_preferences
    from llm.display import supports_vision

    prefs = get_preferences(user)
    preferred = prefs.feature_models.get("image_description", prefs.cheap_model)
    for candidate in (preferred, prefs.cheap_model, prefs.medium_model, prefs.top_model):
        if candidate and supports_vision(candidate):
            return candidate
    return None


def image_description_level(user, model: str | None) -> str | None:
    """The org's reasoning level for chat image descriptions on *model* (its pin,
    else the model's lowest — core.preferences.feature_reasoning_level). A
    tier fallback from :func:`resolve_vision_model` is not the pinned model, so
    it gets the lowest level."""
    from core.preferences import feature_reasoning_level, get_preferences

    if user is None or not model:
        return None
    prefs = get_preferences(user)
    return feature_reasoning_level(prefs.feature_reasoning, "image_description", model)


def describe_image(
    image_bytes: bytes,
    content_type: str,
    user,
    alt_text: str | None = None,
    model: str | None = None,
    conversation_id: str | None = None,
    thinking_level: str | None = None,
    log_ids: dict | None = None,
) -> str | None:
    """Use a vision-capable model to describe an image.

    *log_ids* (``llm.retention.document_log_ids``) tags the row with the
    data-room document the picture belongs to, so deleting it redacts the row.

    *conversation_id* attributes the call's ``LLMCallLog`` row to a chat thread
    so it counts toward that thread's cost (``/cost``). *thinking_level* is the
    org's pin for the calling feature (``image_description`` /
    ``document_image_description``); without one the call asks for the least
    reasoning the model accepts.

    When *model* is given it is used directly (the caller must have picked a
    vision-capable model, e.g. via ``resolve_org_feature_model`` for data-room
    ingestion). Otherwise :func:`resolve_vision_model` picks the user's first
    vision-capable model. Returns the description text, or None on failure /
    when no vision model is available.
    """
    from llm import get_llm_service
    from llm.display import get_minimal_thinking_level, supports_vision
    from llm.types import ChatRequest, Message, RunContext

    if model is not None:
        if not supports_vision(model):
            return None
    else:
        model = resolve_vision_model(user)
        if model is not None and thinking_level is None:
            thinking_level = image_description_level(user, model)

    if model is None:
        return None

    media_type = content_type or "image/png"
    if media_type not in SUPPORTED_IMAGE_TYPES:
        logger.info("describe_image: skipping unsupported image type %s (%d bytes)", media_type, len(image_bytes))
        return None

    b64 = base64.b64encode(image_bytes).decode("ascii")

    prompt = IMAGE_DESCRIPTION_PROMPT
    if alt_text:
        prompt += f"\nThe original alt text was: {alt_text}"

    # Determine provider to use the right content block format
    provider = detect_provider(model)
    image_block = build_image_content_block(b64, media_type, provider)

    content_blocks: list = [
        {"type": "text", "text": prompt},
        image_block,
    ]

    # Transcribing an image is mechanical: the model's curated chat default
    # (e.g. Luna's high) spends ~90% of the output tokens — and the wait —
    # on reasoning, so unless the org pinned a level ask for the least the
    # model accepts.
    params: dict = {}
    level = thinking_level or get_minimal_thinking_level(model)
    if level is not None:
        params["thinking_level"] = level

    context = RunContext.create(
        user_id=user.pk, conversation_id=conversation_id, **(log_ids or {}),
    )
    request = ChatRequest(
        messages=[Message(role="user", content=content_blocks)],
        model=model,
        stream=False,
        tools=[],
        context=context,
        params=params,
    )

    try:
        service = get_llm_service()
        response = service.run("simple_chat", request)
        return response.message.content.strip()
    except Exception:
        logger.exception("Failed to describe image")
        return None


def describe_image_sink(user, *, max_described=None, model=None, over_limit_label=None):
    """Return a docx ``image_sink`` that describes embedded images.

    The first *max_described* images (all when ``None``) are described via a
    vision-capable model, yielding ``[Image N: <description>]``. Beyond the
    limit, *over_limit_label* is used if given, else a format-only label. On a
    failed/empty description the format-only label is used too.
    """

    def sink(image, idx: int) -> str:
        over_limit = max_described is not None and idx > max_described
        if over_limit and over_limit_label is not None:
            return f"[Image {idx}: {over_limit_label}]"
        if not over_limit:
            with image.open() as img_file:
                img_bytes = img_file.read()
            description = describe_image(
                img_bytes, image.content_type, user, alt_text=image.alt_text, model=model
            )
            if description:
                return f"[Image {idx}: {description}]"
        # Fallback: label with the image format (e.g. "TIFF image", "EMF image").
        fmt = (image.content_type or "").split("/")[-1].upper().lstrip("X-")
        label = f"{fmt} image" if fmt else "image"
        return f"[Image {idx}: {label}]"

    return sink


def generate_canvas_title(
    doc_title: str, doc_content: str, user, *, conversation_id: str | None = None,
) -> str | None:
    """Generate a short title for an imported canvas document using the cheap LLM.

    *conversation_id* attributes the call to the thread's cost (``/cost``).
    Returns the title string or None on failure (never raises).
    """
    from core.preferences import feature_reasoning_level, get_preferences
    from llm import get_llm_service
    from llm.types import ChatRequest, Message, RunContext

    prefs = get_preferences(user)
    prompt = (
        f"Generate a short title (max 5 words) for a document titled: {doc_title}. "
        f"Document starts with: {doc_content[:1000]}. "
        "Reply with ONLY the title."
    )

    model = prefs.feature_models.get("canvas_title", prefs.cheap_model)
    level = feature_reasoning_level(prefs.feature_reasoning, "canvas_title", model)
    context = RunContext.create(user_id=user.pk, conversation_id=conversation_id)
    request = ChatRequest(
        messages=[Message(role="user", content=prompt)],
        model=model,
        stream=False,
        tools=[],
        context=context,
        params={"thinking_level": level} if level else {},
    )

    try:
        service = get_llm_service()
        response = service.run("simple_chat", request)
        title = response.message.content.strip().strip("\"'")
        return title[:255] if title else None
    except Exception:
        logger.exception("Failed to generate canvas title")
        return None


def import_docx_to_canvas(
    uploaded_file: UploadedFile, user, *, canvas=None, progress=None,
) -> tuple[str, str, int | None]:
    """Convert a .docx upload to markdown for a canvas.

    When *canvas* is given, embedded images are stored as canvas-scoped
    Assets and referenced by ``[[image:uuid|...]]`` tokens (so they survive
    into the canvas and its export). Without a canvas, images are described
    inline as ``[Image N: ...]`` text. Returns (title, content, original_chars),
    where ``original_chars`` is the pre-truncation length, or None when it fit.
    """
    from core.docx import docx_to_markdown

    if canvas is not None:
        from chat.assets import canvas_asset_sink

        sink = canvas_asset_sink(
            canvas, user, max_described=CANVAS_MAX_IMAGES, progress=progress,
        )
    else:
        sink = describe_image_sink(
            user,
            max_described=CANVAS_MAX_IMAGES,
            over_limit_label="image skipped – import limit reached",
        )
    content = docx_to_markdown(uploaded_file, image_sink=sink)

    content, original_chars = clip_to_canvas(content)

    # Derive title from filename
    original_name = uploaded_file.name or "document"
    title = original_name.rsplit(".", 1)[0][:255] or "Untitled document"

    return title, content, original_chars


def _canvas_title_from_filename(uploaded_file) -> str:
    original_name = uploaded_file.name or "document"
    return original_name.rsplit(".", 1)[0][:255] or "Untitled document"


def import_file_to_canvas(
    uploaded_file: UploadedFile, user, *, canvas=None, progress=None,
) -> tuple[str, str, int | None]:
    """Convert a supported upload (docx / pdf / text) to markdown for a canvas.

    Dispatches by file kind, reusing the same extractors as chat attachments and
    the data-room pipeline. docx delegates to :func:`import_docx_to_canvas`; pdf
    uses ``core.pdf.pdf_to_text`` (embedded images become ``[[image:uuid|...]]``
    tokens when *canvas* is given, matching docx); text is decoded as UTF-8.
    Returns ``(title, content, original_chars)`` (``original_chars`` is the
    pre-truncation length, or None when it fit) — ``content`` may be empty when a file
    has no extractable text (e.g. a scanned PDF); the caller decides how to react.
    Raises ``ValueError`` for an unsupported kind (the view gates on
    ``CANVAS_IMPORT_KINDS`` first, so this is defensive).
    """
    from core.file_types import (
        KIND_DOCX,
        KIND_PDF,
        KIND_TEXT,
        canonical_extension,
        kind_for_extension,
        kind_for_mime,
    )

    ext = (uploaded_file.name or "").rsplit(".", 1)[-1] if uploaded_file.name and "." in uploaded_file.name else ""
    kind = kind_for_mime(getattr(uploaded_file, "content_type", "") or "") or kind_for_extension(
        canonical_extension(ext)
    )

    if kind == KIND_DOCX:
        # Reuse the docx path (and stay patchable in tests that mock
        # import_docx_to_canvas at the module level).
        if progress is not None:
            return import_docx_to_canvas(uploaded_file, user, canvas=canvas, progress=progress)
        return import_docx_to_canvas(uploaded_file, user, canvas=canvas)

    if kind == KIND_PDF:
        from core.pdf import pdf_to_text

        if canvas is not None:
            from chat.assets import canvas_asset_sink

            sink = canvas_asset_sink(
                canvas, user, max_described=CANVAS_MAX_IMAGES, progress=progress,
            )
        else:
            sink = describe_image_sink(
                user,
                max_described=CANVAS_MAX_IMAGES,
                over_limit_label="image skipped – import limit reached",
            )
        content = pdf_to_text(uploaded_file.read(), image_sink=sink)
    elif kind == KIND_TEXT:
        content = uploaded_file.read().decode("utf-8", errors="replace")
    else:
        raise ValueError(f"Unsupported file kind for canvas import: {kind!r}")

    content, original_chars = clip_to_canvas(content)

    return _canvas_title_from_filename(uploaded_file), content, original_chars


def list_pasteable_user_messages(thread_id):
    """Return ``[(number, ChatMessage), ...]`` for the thread's user messages.

    Numbered 1..N by ``created_at`` and filtered to the messages the user
    actually sees (the same excludes ``_load_history`` uses), so the ordinal an
    agent references via ``canvas_paste_user_text`` matches the manifest injected
    into its context.
    """
    from chat.models import ChatMessage

    msgs = list(
        ChatMessage.objects.filter(thread_id=thread_id, role=ChatMessage.Role.USER)
        .exclude(is_redacted=True)
        .exclude(is_hidden_from_user=True)
        .exclude(metadata__has_key="ui_only")
        .order_by("created_at")
    )
    return list(enumerate(msgs, start=1))


def list_thread_attachments(thread_id):
    """Return ``[(number, ChatAttachment), ...]`` for the thread, 1..N by upload order.

    The single numbering shared by the ``# Attachments`` manifest, the
    ``[Attached: #N …]`` history markers and the attachment tools — includes
    drafts and attachments on redacted messages so numbers never shift.
    """
    from chat.models import ChatAttachment

    atts = list(
        ChatAttachment.objects.filter(thread_id=thread_id)
        .select_related("message")
        .order_by("created_at")
    )
    # An uploaded image's own Asset (chat.assets.store_attachment_upload_image):
    # its token goes in the marker and the attachment tools' results.
    from chat.assets import attachment_image_asset_ids

    image_ids = attachment_image_asset_ids(
        [a.id for a in atts if (a.content_type or "").startswith("image/")]
    )
    for a in atts:
        a.image_asset_id = image_ids.get(a.id)
    return list(enumerate(atts, start=1))


_ATTACHMENT_KIND_LABELS = {
    "image": "image",
    "pdf": "PDF",
    "docx": "Word document",
    "pptx": "presentation",
    "text": "text file",
    "email": "email",
}


def attachment_kind(att) -> str:
    """The core.file_types kind of a chat attachment ("image", "pdf", …, or "file")."""
    from core.file_types import canonical_extension, kind_for_extension, kind_for_mime

    name = att.original_filename or ""
    ext = name.rsplit(".", 1)[-1] if "." in name else ""
    return kind_for_mime(att.content_type) or kind_for_extension(canonical_extension(ext)) or "file"


def attachment_kind_label(att, kind: str | None = None) -> str:
    """Human label for an attachment's type, with the page count for PDFs and the
    slide count for presentations when known."""
    kind = kind or attachment_kind(att)
    label = _ATTACHMENT_KIND_LABELS.get(kind, "file")
    pages = getattr(att, "page_count", None)
    if kind == "pdf" and pages:
        label += f", {pages} page{'' if pages == 1 else 's'}"
    elif kind == "pptx" and pages:
        label += f", {pages} slide{'' if pages == 1 else 's'}"
    return label


def attachment_marker(number: int, att, *, still_processing: bool = False) -> str:
    """The in-history marker for a file the user attached to a message.

    ``still_processing`` flags a file whose worker-side processing had not
    finished when the turn started (the hold timed out), so the model knows it
    is seeing extracted text at best and can re-view the file later.

    An uploaded image that has its own Asset (``att.image_asset_id``, set by
    ``list_thread_attachments``) also names its ``[[image:…]]`` token, which the
    image tools take as an input image. The asset exists from upload or not at
    all, so a marker never changes after its message was sent.
    """
    label = attachment_kind_label(att)
    image_asset_id = getattr(att, "image_asset_id", None)
    if image_asset_id:
        label += f", {attachment_image_token(image_asset_id)}"
    if still_processing:
        label += "; still processing"
    return f"[Attached: #{number} {att.original_filename} ({label})]"


def attachment_image_token(asset_id) -> str:
    """The ``[[image:<uuid>|]]`` token for an uploaded image's Asset."""
    return f"[[image:{asset_id}|]]"


def image_edit_marker(image_id, mask_id) -> str:
    """The in-history marker for a user message sent with a painted edit area
    (``ChatMessage.metadata["image_edit"]``): names the image and the mask the
    assistant passes to ``chat_generate_image``."""
    return f"[Edit marked area of [[image:{image_id}|]] using mask {mask_id}]"


def build_canvas_ingress_manifests(thread_id, selected_tool_names, *, message_limit=20):
    """Build the (# Your messages, # Attachments) dynamic-context manifests.

    Each is gated on the corresponding tool actually being available this turn, so
    they cost no tokens when the Canvas Tools skill isn't attached.
    ``selected_tool_names`` must be the set of tool-NAME strings for the turn (what
    ``_resolve_selected_tools`` returns) — gating on tool objects here was the bug
    that silently dropped both manifests. Returns ``(pasteable_messages, attachments)``;
    ``attachments`` is ``{"items": [...], "can_view", "can_open_to_canvas"}`` and is
    shown when either attachment tool is available.
    """
    from core.file_types import KIND_IMAGE

    names = set(selected_tool_names or ())

    pasteable_messages = None
    if "canvas_paste_user_text" in names:
        pairs = list_pasteable_user_messages(thread_id)
        total = len(pairs)
        shown = pairs[-message_limit:] if total > message_limit else pairs
        pasteable_messages = {
            "messages": [
                {"number": n, "preview": " ".join((m.content or "").split())[:80]}
                for n, m in shown
            ],
            "total": total,
            "omitted": total - len(shown),
        }

    attachments = None
    can_view = "chat_attachment_view" in names
    can_open = "chat_attachment_open_to_canvas" in names
    if can_view or can_open:
        items = []
        for n, att in list_thread_attachments(thread_id):
            kind = attachment_kind(att)
            items.append({
                "number": n,
                "filename": att.original_filename,
                "kind": kind,
                "kind_label": attachment_kind_label(att, kind),
                "size_bytes": att.size_bytes,
                "is_image": kind == KIND_IMAGE,
                "is_sent": att.message_id is not None,
                "is_redacted": bool(att.message_id and att.message.is_redacted),
            })
        attachments = {"items": items, "can_view": can_view, "can_open_to_canvas": can_open}

    return pasteable_messages, attachments


# ---------------------------------------------------------------------------
# Email block rendering (for .docx export)
# ---------------------------------------------------------------------------

_EMAIL_HEADER_FIELDS = ("To", "Cc", "Bcc", "Subject")


def _parse_email_block(raw: str) -> tuple[dict[str, str], str]:
    """Parse an email block into (headers_dict, body_text).

    Headers are lines at the top matching ``Key: value`` for known fields.
    The body starts after the first blank line or the first non-header line.
    """
    lines = raw.split("\n")
    headers: dict[str, str] = {}
    body_start = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            body_start = i + 1
            break
        found = False
        for field in _EMAIL_HEADER_FIELDS:
            if stripped.lower().startswith(field.lower() + ":"):
                headers[field] = stripped[len(field) + 1 :].strip()
                found = True
                break
        if not found:
            body_start = i
            break
    else:
        # All lines were headers, no body
        body_start = len(lines)
    body = "\n".join(lines[body_start:]).strip()
    return headers, body


def replace_email_with_html(content: str) -> str:
    """Replace ```email blocks with styled HTML tables for docx export."""
    matches = list(EMAIL_BLOCK_RE.finditer(content))
    if not matches:
        return content

    for m in reversed(matches):
        headers, body = _parse_email_block(m.group(1))

        rows = ""
        for field in _EMAIL_HEADER_FIELDS:
            if field in headers:
                from html import escape
                rows += (
                    f'<tr><td style="padding:4px 8px;font-weight:bold;'
                    f'vertical-align:top;">{field}:</td>'
                    f'<td style="padding:4px 8px;">'
                    f'{escape(headers[field])}</td></tr>'
                )

        escaped_body = ""
        if body:
            from html import escape
            escaped_body = escape(body).replace("\n", "<br/>")

        replacement = (
            '<table style="border:1px solid #ccc;border-collapse:collapse;'
            'width:100%;margin:1em 0;">'
            f"{rows}"
            "</table>"
        )
        if escaped_body:
            replacement += (
                '<div style="padding:8px;border:1px solid #ccc;'
                f'border-top:none;margin-bottom:1em;">{escaped_body}</div>'
            )

        content = content[: m.start()] + replacement + content[m.end() :]

    return content
