import io
import json
import logging
import re
import threading
from contextlib import contextmanager

from django.conf import settings

from django.contrib.auth.decorators import login_required
from django.http import FileResponse, Http404, HttpResponseBadRequest, JsonResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.http import require_http_methods, require_POST

from chat.auto_model import AUTO_MODEL_ID
from chat.models import ChatAttachment, ChatCanvas, ChatThread, ThreadTask
from documents.models import DataRoom, DataRoomDocument, DataRoomDocumentTag

logger = logging.getLogger(__name__)

# The picker's label for Automatic (chat/auto_model.py); drop "(beta)" once it settles.
AUTO_MODEL_LABEL = "Automatic (beta)"


def _image_mask_enabled(prefs) -> bool:
    """True when the user's image model can edit a painted area."""
    from llm.image_generation_registry import get_image_generation_model_info

    info = get_image_generation_model_info(getattr(prefs, "image_model", "") or "")
    return bool(info and info.supports_mask)


def _get_accessible_data_rooms(user):
    """Return data rooms the user owns, each annotated with its active
    (non-archived) document count for display in the attach modal."""
    from django.db.models import Count, Q

    return list(
        DataRoom.objects.filter(created_by=user, is_archived=False)
        .annotate(
            document_count=Count("documents", filter=Q(documents__is_archived=False))
        )
        .order_by("-updated_at")
        .values("pk", "uuid", "name", "document_count")
    )


# Access gate for serving/reusing asset bytes. Promoted to chat.assets (beside
# the byte resolvers) so tool code can authorize an asset without importing the
# views; re-exported here under the private name every call site already uses.
from chat.assets import user_can_access_asset as _user_can_access_asset  # noqa: E402


@login_required
@require_http_methods(["GET"])
def serve_image_asset(request, asset_id):
    """Stream an Asset's bytes when the user may access its owner.

    Access is re-checked on every request. Only known-safe image types are
    served inline (so an <img> can render them); anything else is forced to
    download with a generic content type.
    """
    from chat.assets import image_asset_source
    from chat.models import Asset
    from core.file_types import KIND_IMAGE, extension_for_mime, kind_for_mime

    asset = get_object_or_404(Asset, id=asset_id)
    if not _user_can_access_asset(request.user, asset):
        raise Http404

    # A reference asset (empty blob) resolves to the data-room version's native
    # image; a normal asset serves its own blob.
    source, ct = image_asset_source(asset)
    if source is None:
        raise Http404
    displayable = kind_for_mime(ct) == KIND_IMAGE
    # The full S3 fetch happens inside the FileResponse constructor (its header
    # setup touches seek/tell, which downloads the object), so a missing blob —
    # FileNotFoundError from HeadObject or NoSuchKey during GetObject — lands
    # here, not mid-stream. A row can outlive its object (e.g. a worker killed
    # mid-upload), which is a broken asset, not a server error.
    try:
        resp = FileResponse(
            source.open("rb"),
            content_type=ct if displayable else "application/octet-stream",
        )
    except Exception as exc:
        logger.warning("Asset %s blob unreadable (%s)", asset.id, type(exc).__name__)
        raise Http404
    disposition = "inline" if displayable else "attachment"
    # Append an extension derived from the content type so a "Save image as"
    # download lands a usable file (browsers fall back to this filename / the
    # extension-less URL otherwise).
    ext = extension_for_mime(ct)
    filename = f"{asset.id}.{ext}" if ext else str(asset.id)
    resp["Content-Disposition"] = f'{disposition}; filename="{filename}"'
    resp["X-Content-Type-Options"] = "nosniff"
    return resp


_IMAGE_TOKEN_RE = re.compile(r"\[\[image:([0-9a-fA-F-]{36})\|([^\]]*)\]\]")

# A token interior may end with an explicit display width: ``...|NN%``. We treat
# only a FINAL ``|NN%`` as the size, so a ``|`` inside a caption is preserved.
# Keep this rule in sync with the JS mirror in templates/chat/chat.html
# (renderMarkdown / renderImageBlocks).
_IMAGE_SIZE_RE = re.compile(r"^(.*)\|(\d{1,3})%$", re.DOTALL)


def _split_image_label_size(label):
    """Split a token interior into ``(label, pct)``. A trailing ``|NN%`` segment is
    the display width as a percent of the available width, clamped to [10, 100];
    ``pct`` is None when no explicit size is given (render at full width)."""
    m = _IMAGE_SIZE_RE.match(label or "")
    if not m:
        return (label or ""), None
    base, num = m.group(1), int(m.group(2))
    return base, max(10, min(100, num))


# Matches an already-rendered <img> (e.g. a client-converted mermaid block) OR an
# image-asset token. Scanning both in one pass yields a document-ordered list of
# display widths that stays aligned with the docx's inline shapes after export.
_IMG_OR_TOKEN_RE = re.compile(
    r"<img\b[^>]*>|\[\[image:([0-9a-fA-F-]{36})\|([^\]]*)\]\]"
)


def _embed_image_tokens(content, user, *, inline_width=False):
    """Replace ``[[image:<uuid>|label]]`` tokens with ``<img>`` data-URLs for
    export. Tokens the user can't access (or that no longer resolve) become a
    neutral placeholder instead of vanishing. Runs server-side (sync).

    Returns ``(content, pcts)`` where ``pcts`` holds one entry per rendered image
    in document order — the requested display width (10-100) or None for full
    width — so the docx caller can resize the matching inline shapes. Pre-existing
    <img> tags (mermaid) reserve a None slot to keep the positional alignment;
    placeholder substitutions (inaccessible/missing images) produce no <img> and
    so get no slot.

    For PDF export (``inline_width=True``) the display width is written straight
    onto the ``<img>`` as ``style="max-width:NN%"`` — CSS handles sizing, so the
    docx post-resize loop isn't needed."""
    import base64

    from chat.assets import IMAGE_UNAVAILABLE_TEXT, image_asset_source
    from chat.models import Asset

    placeholder = f"<em>{IMAGE_UNAVAILABLE_TEXT}</em>"
    pcts = []

    def repl(m):
        # A pre-existing <img> (mermaid etc.): leave untouched, reserve a slot.
        if m.group(1) is None:
            pcts.append(None)
            return m.group(0)
        uuid = m.group(1)
        label, pct = _split_image_label_size(m.group(2))
        try:
            asset = Asset.objects.get(id=uuid)
        except (Asset.DoesNotExist, ValueError):
            return placeholder
        if not _user_can_access_asset(user, asset):
            return placeholder
        source, ct = image_asset_source(asset)
        if source is None:
            return placeholder
        try:
            with source.open("rb") as f:
                data = f.read()
        except Exception:
            return placeholder
        b64 = base64.b64encode(data).decode("ascii")
        # Collapse whitespace so a multi-paragraph description stays a single-line
        # alt — a blank line in the tag makes Markdown split the paragraph and
        # escape the whole <img>, dumping the raw data-URL as text in the export.
        alt = re.sub(r"\s+", " ", label or "").strip().replace('"', "'").replace("<", "").replace(">", "")
        pcts.append(pct)
        style = f' style="max-width:{pct}%"' if (inline_width and pct and pct < 100) else ""
        return f'<img src="data:{ct or "image/png"};base64,{b64}" alt="{alt}"{style} />'

    return _IMG_OR_TOKEN_RE.sub(repl, content), pcts


_FILE_TOKEN_RE = re.compile(r"\[\[file:([0-9a-fA-F-]{36})\|([^\]]*)\]\]")


def _content_disposition(filename: str) -> str:
    """Build an ``attachment`` Content-Disposition that survives odd filenames.

    Strips header-injection chars, emits an ASCII ``filename="..."`` fallback plus
    an RFC 5987 ``filename*=UTF-8''...`` for unicode names.
    """
    from urllib.parse import quote

    safe = (filename or "").replace("\r", "").replace("\n", "").replace('"', "")
    ascii_name = safe.encode("ascii", "ignore").decode("ascii").strip() or "download"
    disp = f'attachment; filename="{ascii_name}"'
    if safe and safe != ascii_name:
        disp += f"; filename*=UTF-8''{quote(safe)}"
    return disp


@login_required
@require_http_methods(["GET"])
def serve_file_asset(request, asset_id):
    """Stream a data-room file for download — the ``[[file:uuid]]`` token target.

    Always forces a download with a generic content type; never reflects a stored
    mime (defence-in-depth, the same rule serve_image_asset applies to non-image
    bytes). Access is re-checked on every request, and the bytes resolve to the
    document's LATEST native file, so an old token tracks the newest upload.
    """
    from chat.assets import file_asset_source
    from chat.models import Asset

    asset = get_object_or_404(Asset, id=asset_id)
    if not _user_can_access_asset(request.user, asset):
        raise Http404

    source, filename, _ct = file_asset_source(asset)
    if source is None:
        raise Http404
    # See serve_image_asset: a missing S3 object surfaces inside the
    # FileResponse constructor and means a broken asset, not a server error.
    try:
        resp = FileResponse(source.open("rb"), content_type="application/octet-stream")
    except Exception as exc:
        logger.warning("Asset %s blob unreadable (%s)", asset.id, type(exc).__name__)
        raise Http404
    resp["Content-Disposition"] = _content_disposition(filename or str(asset.id))
    resp["X-Content-Type-Options"] = "nosniff"
    return resp


@login_required
@require_http_methods(["GET"])
def serve_file_asset_meta(request, asset_id):
    """JSON metadata for a file chip (name + size) without serving the bytes.

    The client holds only the token uuid, so the chip fetches this to render the
    filename and size. Returns ``{"available": false}`` (404) when the token no
    longer resolves or the viewer lost access.
    """
    from chat.assets import file_asset_source
    from chat.models import Asset

    asset = get_object_or_404(Asset, id=asset_id)
    if not _user_can_access_asset(request.user, asset):
        return JsonResponse({"available": False}, status=404)

    source, filename, ct = file_asset_source(asset)
    if source is None:
        return JsonResponse({"available": False}, status=404)
    try:
        size = source.size
    except Exception:
        size = 0
    return JsonResponse(
        {"available": True, "name": filename or "", "size_bytes": size, "mime": ct}
    )


def _embed_file_tokens(content, base_url, user):
    """Replace ``[[file:<uuid>|label]]`` tokens with download hyperlinks for docx
    export. Inaccessible/missing tokens become a neutral placeholder. Runs
    server-side (sync). *base_url* is an absolute origin with no trailing slash."""
    import html

    from chat.assets import FILE_UNAVAILABLE_TEXT, file_asset_source
    from chat.models import Asset

    placeholder = f"<em>{FILE_UNAVAILABLE_TEXT}</em>"

    def repl(m):
        uuid, label = m.group(1), (m.group(2) or "")
        try:
            asset = Asset.objects.get(id=uuid)
        except (Asset.DoesNotExist, ValueError):
            return placeholder
        if not _user_can_access_asset(user, asset):
            return placeholder
        source, filename, _ct = file_asset_source(asset)
        if source is None:
            return placeholder
        text = (label or filename or "Download file").strip()
        # Hardcoded path (mirrors the client and serve_image_asset's URL shape) so a
        # token carrying uppercase hex can't trigger a NoReverseMatch mid-export.
        href = f"{base_url}/chat/file/{uuid}/"
        return f'<a href="{html.escape(href, quote=True)}">{html.escape(text)}</a>'

    return _FILE_TOKEN_RE.sub(repl, content)


def _thread_attachment_bytes(thread) -> int:
    """Total stored bytes of every attachment on a thread (drafts included)."""
    from django.db.models import Sum

    return (
        ChatAttachment.objects.filter(thread=thread).aggregate(total=Sum("size_bytes"))[
            "total"
        ]
        or 0
    )


def _store_upload_image_asset(att, data, user):
    """Give an image attachment its own Asset (``store_attachment_upload_image``)
    and remember the id on the row object for ``attachment_json``. Never fails
    the upload: without the asset the image is still a normal attachment."""
    from chat.assets import store_attachment_upload_image

    try:
        asset = store_attachment_upload_image(att, data, created_by=user)
    except Exception:
        logger.exception("Could not store the image asset of attachment %s", att.id)
        asset = None
    att.image_asset_id = asset.id if asset is not None else None
    return asset


@login_required
@require_POST
def reattach_attachment(request, thread_id, attachment_id):
    """Re-attach a previously-uploaded file to the user's next message.

    Copies the stored bytes into a fresh ChatAttachment (message=NULL) so it
    rides along on the next message like a new upload. We copy rather than share
    the file because the per-attachment file-delete signal would otherwise take
    the original's bytes with it.
    """
    from django.core.files.base import ContentFile

    from chat.services import MAX_THREAD_ATTACHMENT_BYTES, SUPPORTED_EMAIL_TYPES, SUPPORTED_PPTX_TYPES

    thread = get_object_or_404(ChatThread, id=thread_id, created_by=request.user)
    old = get_object_or_404(ChatAttachment, id=attachment_id, thread=thread)
    if _thread_attachment_bytes(thread) + old.size_bytes > MAX_THREAD_ATTACHMENT_BYTES:
        return JsonResponse(
            {"error": f"This chat has reached its {MAX_THREAD_ATTACHMENT_BYTES // (1024 * 1024)} MB attachment limit."},
            status=400,
        )
    try:
        with old.file.open("rb") as f:
            data = f.read()
    except Exception:
        return JsonResponse({"error": "That file is no longer available."}, status=404)

    from chat.email_attachments import attachment_json

    if old.content_type in SUPPORTED_EMAIL_TYPES:
        # An email is re-split like a fresh upload: its files become new rows
        # and its text is re-extracted so "#N" names them.
        from chat.attachment_processing import dispatch_after_commit, initial_processing_state
        from chat.email_attachments import split_email_attachment

        new = ChatAttachment(
            thread=thread,
            uploaded_by=request.user,
            original_filename=old.original_filename,
            content_type=old.content_type,
            size_bytes=old.size_bytes,
            processing_state=initial_processing_state(old.content_type),
        )
        new.file.save(old.original_filename[:255] or "file", ContentFile(data), save=True)
        budget = MAX_THREAD_ATTACHMENT_BYTES - _thread_attachment_bytes(thread)
        split = split_email_attachment(new, data, byte_budget=budget)
        dispatch_after_commit(new)
        return JsonResponse({
            **attachment_json(new),
            "children": [attachment_json(c) for c in split.children],
            "warnings": split.warnings,
        })

    new = ChatAttachment(
        thread=thread,
        uploaded_by=request.user,
        original_filename=old.original_filename,
        content_type=old.content_type,
        size_bytes=old.size_bytes,
        page_count=old.page_count,
        # The cached extraction (with its [[image:]] tokens) is reused; only a
        # deck's slide renders have to be produced again for the copy.
        extracted_content=old.extracted_content,
    )
    new.file.save(old.original_filename[:255] or "file", ContentFile(data), save=True)
    _store_upload_image_asset(new, data, request.user)
    if old.content_type in SUPPORTED_PPTX_TYPES:
        from chat.attachment_processing import mark_for_reprocessing

        mark_for_reprocessing(new)
    return JsonResponse(attachment_json(new))


def _group_threads_by_time(threads):
    """Bucket threads (already ordered by ``-updated_at``) into Today / Yesterday /
    Earlier by their ``updated_at`` in the active local timezone.

    Returns a list of ``{"label", "threads"}`` dicts, omitting empty groups. The
    sidebar always presents the Today group first; JS recreates it when a new or
    just-touched thread needs to land there.
    """
    from datetime import timedelta

    from django.utils import timezone

    today = timezone.localdate()
    yesterday = today - timedelta(days=1)
    today_items, yesterday_items, earlier_items = [], [], []
    for t in threads:
        dt = t.updated_at
        if timezone.is_aware(dt):
            dt = timezone.localtime(dt)
        d = dt.date()
        if d >= today:
            today_items.append(t)
        elif d == yesterday:
            yesterday_items.append(t)
        else:
            earlier_items.append(t)
    groups = []
    if today_items:
        groups.append({"label": "Today", "threads": today_items})
    if yesterday_items:
        groups.append({"label": "Yesterday", "threads": yesterday_items})
    if earlier_items:
        groups.append({"label": "Earlier", "threads": earlier_items})
    return groups


def _annotate_tool_batches(thread, rounds):
    """Attach ``tool_batch`` (one row per tool call) to each tool-loop round.

    Each row is ``{"label", "is_error", "reason"}`` (plus ``"images"`` when the call
    produced pictures that still exist), computed from the stored result exactly as
    the live ``tool_end`` event computed it (``llm.tools.display.tool_end_display`` /
    ``tool_result_image_ids``).
    The results are hidden ``role="tool"`` messages, loaded in one query.
    """
    from chat.models import ChatMessage
    from llm.tools.display import tool_end_display, tool_result_image_ids
    from llm.tools.registry import get_tool_registry

    calls_by_round = []
    call_ids = []
    for m in rounds:
        calls = [
            tc for tc in (m.metadata or {}).get("tool_calls") or []
            if isinstance(tc, dict)
        ]
        calls_by_round.append(calls)
        call_ids.extend(tc["id"] for tc in calls if tc.get("id"))
    if not call_ids:
        for m in rounds:
            m.tool_batch = []
            m.tool_batch_failed = 0
        return

    results = dict(
        ChatMessage.objects.filter(
            thread=thread, role="tool", tool_call_id__in=call_ids
        ).values_list("tool_call_id", "content")
    )
    registry = get_tool_registry()
    pending = []  # (round, rows, per-row image ids)
    wanted_images: set[str] = set()
    for m, calls in zip(rounds, calls_by_round):
        batch, batch_images = [], []
        for tc in calls:
            tool = registry.get_tool(tc.get("name") or "")
            result_str = results.get(tc.get("id"), "")
            label, is_error = tool_end_display(tool, result_str)
            args = tc.get("arguments")
            reason = args.get("reason") if isinstance(args, dict) else None
            batch.append({
                "label": label,
                "is_error": is_error,
                "reason": reason if isinstance(reason, str) else "",
            })
            ids = tool_result_image_ids(tool, result_str)
            batch_images.append(ids)
            wanted_images.update(ids)
        pending.append((m, batch, batch_images))

    # Thumbnails only for images that still exist and belong to this thread's
    # owner (a branch's copied results name the source thread's images), in one
    # query — a deleted asset shows nothing rather than a broken picture.
    live_images: set[str] = set()
    if wanted_images:
        from chat.models import Asset

        live_images = {
            str(pk) for pk in Asset.objects.filter(
                id__in=wanted_images,
                kind=Asset.KIND_IMAGE,
                role=Asset.ROLE_EMBEDDED,
                thread__created_by_id=thread.created_by_id,
            ).values_list("id", flat=True)
        }
    for m, batch, batch_images in pending:
        for row, ids in zip(batch, batch_images):
            images = [i for i in ids if i in live_images]
            if images:  # rows without pictures stay {label, is_error, reason}
                row["images"] = images
        m.tool_batch = batch
        m.tool_batch_failed = sum(1 for row in batch if row["is_error"])


# A turn's activity timeline (thinking, narration, tool batches) folds into one
# collapsed history block once it has more rows than this. Mirrored into chat.html's
# JS as TIMELINE_COLLAPSE_AFTER so live streams and reloads agree.
TIMELINE_COLLAPSE_AFTER = 5
NARRATION_SNIPPET_CHARS = 80


def _plural(n, word):
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _format_duration(seconds):
    """``45s`` / ``2m 14s`` / ``1h 3m`` — same format as chat.html's formatDuration()."""
    s = max(0, int(round(seconds)))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60}s"
    return f"{s // 3600}h {(s % 3600) // 60}m"


def _narration_snippet(text):
    flat = " ".join(text.split())
    if len(flat) > NARRATION_SNIPPET_CHARS:
        flat = flat[:NARRATION_SNIPPET_CHARS].rstrip() + "…"
    return f"“{flat}”"


def _round_rows(m):
    """Timeline rows for one hidden tool-loop round, in live-stream order."""
    rows = []
    thinking = (m.metadata or {}).get("thinking")
    if thinking:
        rows.append({"kind": "thinking", "text": thinking})
    if m.content.strip():
        rows.append({"kind": "narration", "text": m.content, "snippet": _narration_snippet(m.content)})
    batch = getattr(m, "tool_batch", None)
    if batch:
        rows.append({"kind": "tools", "rows": list(batch), "failed": m.tool_batch_failed})
    return rows


def _build_activity(rows, *, start=None, end=None):
    """Summarise a turn's timeline rows. Past TIMELINE_COLLAPSE_AFTER rows the whole
    timeline sits in one collapsed history block, where adjacent tool batches merge."""
    thoughts = sum(1 for r in rows if r["kind"] == "thinking")
    tools = sum(len(r["rows"]) for r in rows if r["kind"] == "tools")
    failed = sum(r["failed"] for r in rows if r["kind"] == "tools")
    collapsed = len(rows) > TIMELINE_COLLAPSE_AFTER
    if collapsed:
        merged = []
        for r in rows:
            if r["kind"] == "tools" and merged and merged[-1]["kind"] == "tools":
                prev = merged[-1]
                merged[-1] = {
                    "kind": "tools",
                    "rows": prev["rows"] + r["rows"],
                    "failed": prev["failed"] + r["failed"],
                }
            else:
                merged.append(r)
        rows = merged
    parts = []
    if start and end:
        parts.append(f"Worked for {_format_duration((end - start).total_seconds())}")
    if thoughts:
        parts.append(_plural(thoughts, "thought"))
    if tools:
        parts.append(_plural(tools, "tool"))
    if failed:
        parts.append(f"{failed} failed")
    return {
        "rows": rows,
        "collapsed": collapsed,
        "thoughts": thoughts,
        "tools": tools,
        "summary": " · ".join(parts),
    }


class _ActivityItem:
    """A turn's tool-loop rounds with no final answer to hang them on (a stopped or
    failed turn, or one still in flight): renders as a timeline-only bubble."""

    role = "activity"
    is_redacted = False
    pk = None

    def __init__(self, activity, created_at, is_boundary=False):
        self.activity = activity
        self.created_at = created_at
        self.is_boundary = is_boundary


def _fold_turn_activity(messages):
    """Fold hidden tool-loop rounds (``is_intermediate``) into ``activity`` on the
    turn's final assistant message, so a turn renders as ONE bubble: its activity
    timeline, then the answer — the same DOM the live stream builds. The final
    message's own thinking is the timeline's last row. Rounds with no final answer
    become an ``_ActivityItem``. "Worked for" runs from the turn's visible user
    message to the answer; turns without one (seeded continuations) omit it."""
    out = []
    pending = []
    anchor = None

    def flush_pending():
        rows = [r for m in pending for r in _round_rows(m)]
        if rows:
            out.append(_ActivityItem(
                _build_activity(rows, start=anchor, end=pending[-1].created_at),
                pending[-1].created_at,
                is_boundary=any(getattr(m, "is_boundary", False) for m in pending),
            ))
        pending.clear()

    for m in messages:
        if getattr(m, "is_intermediate", False):
            pending.append(m)
            continue
        if m.role == "assistant" and not m.is_redacted:
            rows = [r for p in pending for r in _round_rows(p)]
            thinking = (m.metadata or {}).get("thinking")
            if thinking:
                rows.append({"kind": "thinking", "text": thinking})
            narration = (m.metadata or {}).get("narration")
            if narration:
                # A progress note written before this answer in the same response.
                rows.append({"kind": "narration", "text": narration, "snippet": _narration_snippet(narration)})
            m.activity = _build_activity(rows, start=anchor, end=m.created_at) if rows else None
            if any(getattr(p, "is_boundary", False) for p in pending):
                m.is_boundary = True
            pending.clear()
            anchor = None
            out.append(m)
            continue
        flush_pending()
        if m.role == "user":
            anchor = m.created_at
        out.append(m)
    flush_pending()
    return out


def load_thread_message_page(thread, user, *, before=None, turns=20):
    """Load one turn-bounded page of a thread's messages for display.

    A "turn" is a visible user message plus everything up to (but not including)
    the next visible user message — its hidden-assistant narration ("Thought
    further" blocks), tool messages, and final answer all ride along. Pages hold
    the newest ``turns`` turns; pass ``before`` (a ``created_at`` cursor) to load
    the ``turns`` turns immediately older than a prior page.

    Returns ``(messages, cursor, has_more, compressed_above)``:
      * ``messages`` — oldest-first; hidden tool-loop rounds are folded into the
        turn's final message as ``activity`` (see ``_fold_turn_activity``), plus
        ``attachment_items`` / ``attachment_images``, and ``is_summarized`` /
        ``is_boundary`` (compression-divider flags), as the template expects.
      * ``cursor`` — the ``created_at`` of the oldest loaded turn's user message
        (feed it back as ``before`` for the next page), or ``None`` once this page
        reaches the start of the thread.
      * ``has_more`` — whether older turns remain.
      * ``compressed_above`` — whether the summary boundary sits above every message
        on this page (render the "earlier messages summarized" divider at the top).
    """
    from collections import defaultdict

    from django.db.models import Q

    from chat.models import Asset, ChatMessage

    # Turn boundaries are VISIBLE user messages. A hidden user message (e.g. a
    # sub-agent result injected as role=user) rides along inside its turn and does
    # not start a new one. Fetch one extra to learn whether older turns remain.
    vu = thread.messages.filter(role="user", is_hidden_from_user=False)
    if before is not None:
        vu = vu.filter(created_at__lt=before)
    starts = list(
        vu.order_by("-created_at").values_list("created_at", flat=True)[: turns + 1]
    )
    has_more = len(starts) > turns
    # Inclusive lower bound = the oldest turn we keep on this page. When fewer than
    # a full page of turns remains, sweep to the start of the thread (lower_bound
    # None) so any leading non-user messages are included too.
    lower_bound = starts[turns - 1] if has_more else None
    cursor = lower_bound

    # Display filter: visible messages, plus hidden assistant tool-loop messages
    # that carry narration/thinking (rendered as collapsed "Thought further"
    # blocks). The half-open range [lower_bound, before) keeps each turn atomic:
    # lower_bound is a turn's first (earliest) message, so >= lower_bound pulls the
    # whole turn and the previous page's < lower_bound cannot touch it.
    disp = thread.messages.filter(
        Q(is_hidden_from_user=False)
        | Q(is_hidden_from_user=True, role="assistant", is_redacted=False)
    )
    if lower_bound is not None:
        disp = disp.filter(created_at__gte=lower_bound)
    if before is not None:
        disp = disp.filter(created_at__lt=before)
    chat_messages = list(disp.order_by("created_at"))

    # Hidden-assistant tool-loop rounds render as collapsed "Thoughts" / "Thought
    # further" / tool-group rows, in the same order the live stream shows them.
    # Drop rounds with nothing to show.
    filtered = []
    for m in chat_messages:
        if m.is_hidden_from_user:
            meta = m.metadata or {}
            has_content = (
                bool(m.content.strip())
                or bool(meta.get("thinking"))
                or bool(meta.get("tool_calls"))
            )
            if not has_content:
                continue
            m.is_intermediate = True
        filtered.append(m)
    chat_messages = filtered
    _annotate_tool_batches(thread, [m for m in chat_messages if getattr(m, "is_intermediate", False)])

    # Annotate user messages with attachments (id used for re-attach) and any
    # images extracted from their docx/pdf uploads (served via chat_image_asset).
    msg_ids = [m.pk for m in chat_messages if m.role == "user"]
    if msg_ids:
        att_qs = ChatAttachment.objects.filter(
            message_id__in=msg_ids
        ).values("id", "message_id", "original_filename", "content_type")
        att_map = defaultdict(list)
        for a in att_qs:
            att_map[a["message_id"]].append({
                "id": str(a["id"]),
                "name": a["original_filename"],
                "content_type": a["content_type"],
            })
        img_qs = Asset.objects.filter(
            message_id__in=msg_ids
        ).values("id", "message_id", "description")
        img_map = defaultdict(list)
        for a in img_qs:
            img_map[a["message_id"]].append({
                "id": str(a["id"]),
                "description": a["description"],
            })
        # Uploaded images: each image attachment's own Asset
        # (chat.assets.store_attachment_upload_image), shown as a thumbnail that
        # opens the lightbox. Pictures extracted from a pdf/docx upload stay out.
        upload_qs = Asset.objects.filter(
            attachment__message_id__in=msg_ids,
            attachment__content_type__startswith="image/",
            role=Asset.ROLE_EMBEDDED,
            kind=Asset.KIND_IMAGE,
        ).order_by("created_at").values("id", "attachment__message_id", "alt_text")
        for a in upload_qs:
            img_map[a["attachment__message_id"]].append({
                "id": str(a["id"]),
                "description": a["alt_text"],
            })
        for m in chat_messages:
            m.attachment_items = att_map.get(m.pk, [])
            m.attachment_images = img_map.get(m.pk, [])

    # Mark which shown messages fall at/before the compression boundary, so the UI
    # can show a divider and flag attachments no longer re-sent to the model on each
    # turn. Per page this sets EITHER a per-message boundary OR compressed_above,
    # never both — which is what keeps the paginated top-divider handling
    # self-consistent as older pages are prepended.
    compressed_above = False
    if thread.summary_up_to_message_id:
        boundary = ChatMessage.objects.filter(
            pk=thread.summary_up_to_message_id
        ).only("created_at").first()
        boundary_dt = boundary.created_at if boundary else None
        if boundary_dt:
            summarized = []
            for m in chat_messages:
                m.is_summarized = m.created_at <= boundary_dt
                if m.is_summarized:
                    summarized.append(m)
            if summarized:
                summarized[-1].is_boundary = True
            elif chat_messages:
                compressed_above = True

    chat_messages = _fold_turn_activity(chat_messages)
    return chat_messages, cursor, has_more, compressed_above


def _slide_theme_presets():
    """Preset colour themes for the slide-panel theme picker (best-effort)."""
    try:
        from chat.slides.theme import preset_swatches
        return preset_swatches()
    except Exception:  # noqa: BLE001
        return []


def _slide_user_themes(user):
    """The user's saved custom slide themes for the picker (best-effort)."""
    try:
        from chat.slides.theme import user_slide_theme_swatches
        return user_slide_theme_swatches(user)
    except Exception:  # noqa: BLE001
        return []


def _slide_org_theme(user):
    """The user's org slide-theme swatch for the in-deck picker (best-effort)."""
    try:
        from accounts.models import Membership
        from chat.slides.theme import org_slide_theme_swatch

        m = Membership.objects.filter(user=user).select_related("org").first()
        return org_slide_theme_swatch(m.org if m else None)
    except Exception:  # noqa: BLE001
        return None


def _slide_editor_fonts_json(user):
    """The org's uploaded font families (JSON) for the shared theme editor's font
    picker — so a user can pick a brand font uploaded for canvas/slides. Best-effort."""
    try:
        import json as _json

        from accounts.models import get_user_org
        from core.fonts import org_font_families

        org = get_user_org(user)
        return _json.dumps(org_font_families(org) if org else [])
    except Exception:  # noqa: BLE001
        return "[]"


@login_required
@require_http_methods(["GET"])
def chat_home(request):
    """Main chat page. Loads a thread via ?thread=<uuid> if provided."""
    thread = None
    chat_messages = []
    thread_loop_id = None
    history_compressed_above = False
    history_cursor = ""
    history_has_more = False

    if request.GET.get("thread"):
        thread_id = request.GET["thread"]
        thread = ChatThread.objects.filter(
            id=thread_id, created_by=request.user
        ).first()
        if thread:
            from django.utils import timezone

            from chat.models import Loop

            loop = Loop.objects.filter(thread=thread).first()
            # Auto-restore archived threads when opened — except paused loops,
            # whose archived state mirrors their paused state (revive them from
            # the Loops page or the restore action, not by merely opening).
            if thread.is_archived and not (
                loop and loop.status == Loop.Status.PAUSED
            ):
                thread.is_archived = False
                thread.save(update_fields=["is_archived"])
            # If this thread is a loop, mark it seen (clears the unread badge) and
            # expose its id so /loop in this thread opens the edit modal.
            if loop:
                loop.last_seen_at = timezone.now()
                loop.save(update_fields=["last_seen_at"])
                thread_loop_id = str(loop.id)
            # Load the newest page of turns for display. Older pages are fetched
            # lazily by the load_older_messages endpoint. See
            # load_thread_message_page for the turn-boundary and annotation logic.
            chat_messages, cursor, history_has_more, history_compressed_above = (
                load_thread_message_page(thread, request.user)
            )
            history_cursor = cursor.isoformat() if cursor else ""

    all_threads = ChatThread.objects.filter(created_by=request.user).order_by("-updated_at")
    threads = [t for t in all_threads if not t.is_archived]
    archived_threads = [t for t in all_threads if t.is_archived]

    # Annotate threads that are loops so the sidebar can show a loop icon + an
    # unread dot when a scheduled run produced a result the user hasn't opened.
    # Paused loops live in the Archived section, so annotate those too.
    from chat.models import Loop

    loop_map = {
        loop.thread_id: loop
        for loop in Loop.objects.filter(thread__in=all_threads)
    }
    for t in [*threads, *archived_threads]:
        loop = loop_map.get(t.id)
        t.is_loop = loop is not None
        t.loop_unread = loop.is_unread if loop else False
        t.loop_id = str(loop.id) if loop else ""
        t.loop_paused = (loop.status == Loop.Status.PAUSED) if loop else False

    thread_groups = _group_threads_by_time(threads)

    # User's data rooms (owned + shared) for the attach modal
    data_rooms = _get_accessible_data_rooms(request.user)

    # If thread selected, get its tasks
    thread_tasks_json = "[]"
    if thread:
        thread_tasks = list(
            ThreadTask.objects.filter(thread=thread)
            .order_by("order", "created_at")
            .values("id", "title", "status")
        )
        if thread_tasks:
            # Convert UUIDs to strings for JSON serialization
            for t in thread_tasks:
                t["id"] = str(t["id"])
            thread_tasks_json = json.dumps(thread_tasks)

    # Compute thread cost
    thread_cost_usd = 0.0
    if thread:
        from django.db.models import Sum

        from llm.models import LLMCallLog

        result = LLMCallLog.objects.filter(
            conversation_id=str(thread.id),
        ).aggregate(total=Sum("cost_usd"))
        thread_cost_usd = float(result["total"]) if result["total"] is not None else 0.0

    # Active sub-agents for status bar (waiting = still queued for an execution slot)
    # + the per-run list for the panel's rows and timers.
    subagent_panel = {"runs": [], "server_now": None}
    if thread:
        from chat.subagent_service import active_subagent_runs_payload

        subagent_panel = active_subagent_runs_payload(thread.id)
    active_subagent_count = len(subagent_panel["runs"])
    waiting_subagent_count = sum(1 for r in subagent_panel["runs"] if r["state"] == "queued")

    # If thread selected, get its attached data rooms
    thread_data_rooms = []
    thread_skills = []
    if thread:
        from chat.models import ChatThreadSkill

        thread_data_rooms = list(
            thread.data_rooms.values("pk", "uuid", "name")
        )
        thread_skills = [
            {
                "id": str(r.skill_id),
                "name": r.skill.name,
                "emoji": r.skill.emoji,
                "kind": r.skill.kind,
            }
            for r in ChatThreadSkill.objects.filter(
                thread=thread, skill__is_active=True
            ).select_related("skill")
        ]

    # Resolve preferences (model choices, allowed skills, etc.)
    from django.conf import settings as django_settings

    from core.file_types import CANVAS_IMPORT_KINDS, CHAT_KINDS, accept_attr
    from core.preferences import get_preferences
    from llm.display import (
        get_capability_level,
        get_default_thinking_level,
        get_display_name,
        get_model_meta_tooltip,
        get_model_warning,
        get_price_level,
        get_thinking_levels,
        supports_thinking,
        supports_vision,
    )
    from llm.model_benchmarks import build_model_guide

    prefs = get_preferences(request.user)

    # Skills for the skill modal — use prefs.allowed_skills which respects
    # org admin enable/disable settings, rather than raw get_available_skills()
    skills_json = json.dumps([
        {
            "id": s["id"],
            "slug": s["slug"],
            "name": s["name"],
            "emoji": s.get("emoji", ""),
            "description": s.get("description", ""),
            # Safety-scan verdict: the picker greys out a skill the consumer's
            # skills.set gate (and the agent's chat_skill_attach) would refuse.
            "approved": s.get("approved", True),
            "scan_state": s.get("scan_state", ""),
            # Toolkits don't count toward the picker's cap; a skill's required
            # toolkits are auto-selected and locked with it; a skill whose
            # requirement isn't available is greyed out with the reason.
            "kind": s.get("kind", "playbook"),
            "requires": s.get("requires", []),
            "requires_unmet": s.get("requires_unmet", []),
        }
        for s in prefs.allowed_skills
    ])
    model_choices = [
        {
            "id": m,
            "display_name": get_display_name(m),
            "supports_thinking": supports_thinking(m),
            "supports_vision": supports_vision(m),
            "thinking_levels": get_thinking_levels(m),
            "default_thinking_level": get_default_thinking_level(m),
            "price_level": get_price_level(m),
            "capability_level": get_capability_level(m),
            "meta_tooltip": get_model_meta_tooltip(m),
            # Note under the picker while this model is selected (or None).
            "warning": get_model_warning(m),
        }
        for m in prefs.allowed_models
    ]
    # "Automatic" (chat/auto_model.py) heads the picker. No reasoning control:
    # each category carries its own level.
    model_choices.insert(0, {
        "id": AUTO_MODEL_ID,
        "display_name": AUTO_MODEL_LABEL,
        "supports_thinking": False,
        "supports_vision": True,
        "thinking_levels": [],
        "default_thinking_level": None,
        "price_level": 0,
        "capability_level": 0,
        "meta_tooltip": "Picks a model for each request from your organization's Automatic model choices",
        "warning": None,
    })

    pending_initial_turn = bool(
        thread and (thread.metadata or {}).get("pending_initial_turn")
    )

    # One-shot composer draft seeded by "branch from a user message" — pop it so a
    # later reload starts clean.
    draft_input = ""
    if thread and (thread.metadata or {}).get("draft_input"):
        draft_input = thread.metadata.pop("draft_input")
        thread.save(update_fields=["metadata"])

    # Files uploaded into the composer but not sent yet come back as pills.
    pending_attachments = _unsent_attachments(thread, request.user) if thread else []

    # Model picker default: the loaded thread's effective model (honoring its
    # stored choice, with tier fallback), or the organization's chat default for
    # a new thread.
    from core.preferences import resolve_thread_model

    preferred_chat_model = prefs.feature_models.get("chat", prefs.top_model)
    effective_model = (
        resolve_thread_model(thread.model, prefs) if thread else preferred_chat_model
    )
    # Automatic: the thread is on it, or it never ran and the org defaults to it.
    thread_auto = (
        bool((thread.auto_route or {}).get("enabled"))
        or (thread.auto_route is None and not thread.model and prefs.chat_auto_default)
    ) if thread else prefs.chat_auto_default
    if thread_auto:
        effective_model = AUTO_MODEL_ID
    if prefs.chat_auto_default:
        preferred_chat_model = AUTO_MODEL_ID

    from chat.services import MAX_ATTACHMENT_SIZE, max_size_for_content_type

    return render(
        request,
        "chat/chat.html",
        {
            # Text size (Accessibility settings) as CSS multipliers, e.g. "1.25".
            "chat_font_scale": f"{prefs.chat_font_scale / 100:g}",
            "canvas_font_scale": f"{prefs.canvas_font_scale / 100:g}",
            "thread": thread,
            # Attachment upload caps (bytes) — the frontend derives its limit and
            # label from these so client + server agree (images downscaled → larger).
            "attachment_image_max_bytes": max_size_for_content_type("image/png"),
            "attachment_pdf_max_bytes": max_size_for_content_type("application/pdf"),
            "attachment_pptx_max_bytes": max_size_for_content_type(
                "application/vnd.openxmlformats-officedocument.presentationml.presentation"
            ),
            "attachment_email_max_bytes": max_size_for_content_type("message/rfc822"),
            "attachment_other_max_bytes": MAX_ATTACHMENT_SIZE,
            "thread_loop_id": thread_loop_id,
            "threads": threads,
            "thread_groups": thread_groups,
            "archived_threads": archived_threads,
            "messages": chat_messages,
            "timeline_collapse_after": TIMELINE_COLLAPSE_AFTER,
            "history_compressed_above": history_compressed_above,
            "history_cursor": history_cursor,
            "history_has_more": history_has_more,
            "data_rooms": data_rooms,
            "thread_data_rooms": thread_data_rooms,
            "skills_json": skills_json,
            "thread_skills_json": json.dumps(thread_skills),
            "model_choices_json": json.dumps(model_choices),
            # "What model should I pick?" modal: benchmark scores for the
            # org's enabled models (rendered via json_script).
            "model_guide": build_model_guide(prefs.allowed_models),
            "default_model": effective_model,
            "default_model_display": AUTO_MODEL_LABEL if effective_model == AUTO_MODEL_ID else get_display_name(effective_model),
            "preferred_chat_model": preferred_chat_model,
            "preferred_chat_model_display": AUTO_MODEL_LABEL if preferred_chat_model == AUTO_MODEL_ID else get_display_name(preferred_chat_model),
            "thread_tasks_json": thread_tasks_json,
            "thread_cost_usd": thread_cost_usd,
            "pending_initial_turn": pending_initial_turn,
            "draft_input": draft_input,
            "pending_attachments": pending_attachments,
            # "Edit area" in the image lightbox (the image model takes a mask).
            "image_mask_enabled": _image_mask_enabled(prefs),
            "allow_agent_attach_skills": prefs.allow_agent_attach_skills,
            # Chime when a turn ends while the user is away (Notifications settings).
            "reply_sound_enabled": prefs.reply_sound_enabled,
            "active_subagent_count": active_subagent_count,
            "waiting_subagent_count": waiting_subagent_count,
            "subagent_panel": subagent_panel,
            "assistant_name": django_settings.ASSISTANT_NAME,
            # File-picker accept list derived from the unified capability table.
            # Includes image/* so iOS Safari offers the photo library instead of
            # defaulting to the camera/video flow.
            "attach_accept": accept_attr(CHAT_KINDS),
            # Canvas file import accepts only text-yielding kinds (Word/PDF/text).
            "canvas_import_accept": accept_attr(CANVAS_IMPORT_KINDS),
            "slide_theme_presets": _slide_theme_presets(),
            "slide_user_themes": _slide_user_themes(request.user),
            "slide_org_theme": _slide_org_theme(request.user),
            "slide_editor_fonts_json": _slide_editor_fonts_json(request.user),
        },
    )


@login_required
@require_http_methods(["GET"])
def load_older_messages(request, thread_id):
    """Return the page of turns immediately older than ``?before=<cursor>``.

    Powers the chat history "Show earlier messages" control. Renders the same
    per-message markup as the initial page (via the shared ``_message_list.html``
    partial) so the client can prepend it verbatim, and returns the cursor for the
    next page plus flags for the "more?" button and the compression divider.
    """
    from django.conf import settings as django_settings
    from django.template.loader import render_to_string
    from django.utils.dateparse import parse_datetime

    thread = get_object_or_404(ChatThread, id=thread_id, created_by=request.user)

    before = None
    raw = request.GET.get("before")
    if raw:
        before = parse_datetime(raw)
        if before is None:
            return HttpResponseBadRequest("invalid cursor")

    messages, cursor, has_more, compressed_above = load_thread_message_page(
        thread, request.user, before=before
    )
    html = render_to_string(
        "chat/_message_list.html",
        {
            "messages": messages,
            "assistant_name": django_settings.ASSISTANT_NAME,
            "user": request.user,
            "compressed_above": compressed_above,
        },
        request=request,
    )
    return JsonResponse({
        "html": html,
        "cursor": cursor.isoformat() if cursor else "",
        "has_more": has_more,
        "compressed_above": compressed_above,
    })


@login_required
@require_POST
def thread_delete(request, thread_id):
    thread = get_object_or_404(
        ChatThread, id=thread_id, created_by=request.user
    )
    thread.delete()
    return JsonResponse({"ok": True})


@login_required
@require_POST
def thread_archive(request, thread_id):
    thread = get_object_or_404(
        ChatThread, id=thread_id, created_by=request.user
    )
    thread.is_archived = not thread.is_archived
    thread.save(update_fields=["is_archived"])
    # A loop thread's archived state mirrors its paused state: archiving a live
    # loop pauses it; restoring a paused loop restarts it.
    from chat.models import Loop

    loop = Loop.objects.filter(thread=thread).first()
    if loop is not None:
        from django.utils import timezone

        from chat.loop_service import pause_loop, restart_loop

        loop.thread = thread  # reuse the already-saved instance
        if thread.is_archived and loop.status == Loop.Status.ACTIVE:
            pause_loop(loop)
        elif not thread.is_archived and loop.status == Loop.Status.PAUSED:
            restart_loop(loop, timezone.now())
    return JsonResponse({"ok": True, "is_archived": thread.is_archived})


@login_required
@require_POST
def thread_rename(request, thread_id):
    thread = get_object_or_404(
        ChatThread, id=thread_id, created_by=request.user
    )
    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({"error": "Invalid JSON"}, status=400)
    title = body.get("title", "").strip()[:255]
    if not title:
        return JsonResponse({"error": "Please enter a title."}, status=400)
    thread.title = title
    thread.save(update_fields=["title"])
    return JsonResponse({"ok": True, "title": thread.title})


@login_required
@require_POST
def thread_emoji(request, thread_id):
    thread = get_object_or_404(
        ChatThread, id=thread_id, created_by=request.user
    )
    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({"error": "Invalid JSON"}, status=400)
    emoji = body.get("emoji", "")[:8]
    thread.emoji = emoji
    thread.save(update_fields=["emoji"])
    return JsonResponse({"ok": True, "emoji": thread.emoji})


def _fix_table_trailing_content(doc):
    """Repair html2docx's broken output after each table.

    html2docx emits several blank ``" "`` paragraphs after a table and leaks the
    next block's text into the last one; when that block is a heading it also
    leaves the heading element empty, so the heading silently renders as body
    text. For each table we: (1) move a heading's text back out of the Normal
    paragraph it leaked into, (2) drop the spurious blanks, and (3) keep exactly
    one empty paragraph after the table — for spacing, and so Word won't merge
    two otherwise-adjacent tables. Image/drawing paragraphs are preserved.
    """
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    body = doc.element.body
    P, TBL = qn("w:p"), qn("w:tbl")

    def is_blank(p):
        if p.findall(".//" + qn("w:drawing")) or p.findall(".//" + qn("w:pict")):
            return False
        return "".join(t.text or "" for t in p.iter(qn("w:t"))).strip() == ""

    def is_heading(p):
        pPr = p.find(qn("w:pPr"))
        ps = pPr.find(qn("w:pStyle")) if pPr is not None else None
        return ps is not None and (ps.get(qn("w:val")) or "").startswith("Heading")

    def lstrip_para(p):
        for t in p.iter(qn("w:t")):
            t.text = (t.text or "").lstrip()
            if t.text:
                break

    for table in list(doc.tables):
        tbl = table._tbl

        # Collect the run of paragraphs immediately following the table.
        run = []
        sib = tbl.getnext()
        while sib is not None and sib.tag == P:
            run.append(sib)
            sib = sib.getnext()

        # Split into leading blanks and the first text-bearing ("leaked") para.
        blanks, leaked = [], None
        for p in run:
            if is_blank(p):
                blanks.append(p)
            else:
                leaked = p
                break

        if leaked is not None:
            after = leaked.getnext()
            if (after is not None and after.tag == P and is_blank(after)
                    and is_heading(after) and not is_heading(leaked)):
                # Heading text leaked into a Normal paragraph — move it back.
                for r in leaked.findall(qn("w:r")):
                    after.append(r)
                lstrip_para(after)
                body.remove(leaked)
            else:
                lstrip_para(leaked)

        for blank in blanks:
            body.remove(blank)

        # One spacer after the table (skip if the table ends the document).
        if leaked is not None or (sib is not None and sib.tag == TBL):
            tbl.addnext(OxmlElement("w:p"))


# html2docx drops <hr>, so we swap each one for a paragraph carrying this
# private-use marker, then render it as a divider rule in _render_dividers.
_HR_DIVIDER_MARKER = "\uE000"  # private-use char, never in real content
_HR_RE = re.compile(r"<hr\s*/?>")

# Canvas content is user-controlled. Legitimate images are embedded upstream as
# data: URLs; any other <img src> (e.g. markdown ![](http://\u2026)) would make the
# DOCX renderer (html2docx.load_external_image \u2192 urllib.urlopen) fetch a
# remote/file URL server-side \u2014 SSRF / local-file read. Drop non-data <img> tags
# at the shared HTML choke point. (The PDF path also has safe_url_fetcher.)
_IMG_TAG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_IMG_SRC_RE = re.compile(r"""\bsrc\s*=\s*["']([^"']*)["']""", re.IGNORECASE)


def _strip_remote_images(html: str) -> str:
    def _repl(m):
        tag = m.group(0)
        src_m = _IMG_SRC_RE.search(tag)
        src = (src_m.group(1) if src_m else "").strip()
        return tag if src.lower().startswith("data:") else ""

    return _IMG_TAG_RE.sub(_repl, html)


def _render_dividers(doc):
    """Turn the assistant's ``---`` thematic breaks into a divider rule.

    Markdown ``---`` becomes ``<hr>``, which html2docx silently drops. We
    replaced each one with a marker paragraph (see ``canvas_export``); here we
    clear the marker and render the paragraph as a thin light-grey rule with
    breathing room above and below — a clean section break.
    """
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    for para in doc.paragraphs:
        if para.text.strip() != _HR_DIVIDER_MARKER:
            continue
        for run in list(para.runs):
            run._r.getparent().remove(run._r)
        para.paragraph_format.space_before = Pt(10)
        para.paragraph_format.space_after = Pt(10)
        pPr = para._p.get_or_add_pPr()
        old = pPr.find(qn("w:pBdr"))
        if old is not None:
            pPr.remove(old)
        pBdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "6")  # ~0.75pt
        bottom.set(qn("w:space"), "1")
        bottom.set(qn("w:color"), "CCCCCC")
        pBdr.append(bottom)
        # pBdr precedes shd/spacing/ind/jc/rPr in the pPr schema order.
        pPr.insert_element_before(pBdr, "w:shd", "w:tabs", "w:spacing", "w:ind",
                                  "w:jc", "w:rPr", "w:sectPr")


def _strip_space_after_line_breaks(doc):
    """Drop the leading space html2docx adds after a markdown hard break.

    A markdown hard break becomes ``<br/>`` followed by the source newline;
    html2docx turns that newline into a leading space on the continued line, so
    a hard-wrapped block (e.g. a "Prepared for: / Platform: / Status:" header)
    renders with a stray space at the start of every line but the first. We
    strip the whitespace of the first text run after each break.
    """
    from docx.oxml.ns import qn

    BR, T = qn("w:br"), qn("w:t")
    for para in doc.element.body.iter(qn("w:p")):
        after_break = False
        for el in para.iter():
            if el.tag == BR:
                after_break = True
            elif el.tag == T:
                if after_break and el.text:
                    el.text = el.text.lstrip()
                after_break = False


def _safe_doc_title(title: str) -> str:
    """Sanitise a canvas title for use as a download filename stem."""
    return "".join(c for c in (title or "") if c.isalnum() or c in " _-").strip() or "document"


def _canvas_content_to_html(content, base_url, user, *, inline_image_width=False):
    """Shared markdown→HTML front of the export pipeline (DOCX and PDF).

    Promotes headings, renders citations and email blocks, resolves file/image
    tokens, and converts to an HTML body. Returns ``(html_content, image_pcts)``.
    Runs sync (touches the DB resolving tokens); the async view wraps it.
    """
    import markdown as md

    from chat.markdown_export import MarkExtension
    from chat.services import (
        normalize_heading_levels,
        normalize_list_boundaries,
        normalize_table_boundaries,
        render_citations,
        replace_email_with_html,
    )

    # Promote headings so the doc's top level is H1 (LLMs often start at ##).
    content = normalize_heading_levels(content)
    # Footnote citations [^1] → superscripts + numbered Sources list.
    content = render_citations(content)
    # Marked (canvas preview) accepts lists and tables directly after prose,
    # while the Python-Markdown exporter requires a blank block boundary.
    content = normalize_list_boundaries(content)
    content = normalize_table_boundaries(content)
    content = replace_email_with_html(content)
    # Resolve file-download tokens to absolute hyperlinks first (they persist as
    # links, not embedded bytes), then image-asset tokens to embedded <img>
    # data-URLs (same path mermaid images take), so exported docs keep their
    # images. image_pcts is the document-ordered display width for each rendered
    # image (None = full width); used by the docx resize loop.
    content = _embed_file_tokens(content, base_url, user)
    content, image_pcts = _embed_image_tokens(content, user, inline_width=inline_image_width)
    html_content = md.markdown(content, extensions=["tables", "fenced_code", MarkExtension()])
    html_content = _strip_remote_images(html_content)
    return html_content, image_pcts


class ExportBusy(Exception):
    """Every export render slot stayed taken for EXPORT_RENDER_SLOT_WAIT_SECONDS."""


_EXPORT_RENDER_SLOTS = None


@contextmanager
def _export_render_slot(kind="canvas"):
    """Bound concurrent export renders (canvas and deck) per process. A 225k-char
    canvas renders in seconds but holds tens of MB; a burst of them drove the
    staging web dyno to R14/R15 on 2026-10-15. Raises ExportBusy instead of
    queueing forever. ``kind`` only labels the log lines."""
    global _EXPORT_RENDER_SLOTS
    if _EXPORT_RENDER_SLOTS is None:
        _EXPORT_RENDER_SLOTS = threading.BoundedSemaphore(
            max(1, int(getattr(settings, "EXPORT_RENDER_SLOTS", 2)))
        )
    import time

    wait = float(getattr(settings, "EXPORT_RENDER_SLOT_WAIT_SECONDS", 20))
    t0 = time.monotonic()
    if not _EXPORT_RENDER_SLOTS.acquire(timeout=wait):
        logger.warning("%s export: no render slot after %.1fs", kind, time.monotonic() - t0)
        raise ExportBusy()
    t1 = time.monotonic()
    try:
        yield
    finally:
        _EXPORT_RENDER_SLOTS.release()
        logger.info(
            "%s export render took=%.2fs waited=%.2fs thread=%s",
            kind, time.monotonic() - t1, t1 - t0, threading.current_thread().name,
        )


def _export_busy_response():
    return JsonResponse({"error": "Export is busy — try again in a moment."}, status=503)


def _resolve_pdf_css(html_content, org, user=None):
    """Fonts, effective styles (org + the user's overrides) and logo for a PDF
    export → ``(css, warnings)``.

    Touches the DB/storage (font files, logo blob), so it runs on the request
    thread; ``warnings`` lists fonts that fell back / were visually substituted
    (for the X-Font-Fallbacks header).
    """
    from core.fonts import resolve_fonts
    from core.styles import build_pdf_css, get_effective_styles, resolve_export_logo

    styles = get_effective_styles(org, user)
    resolutions = resolve_fonts(styles, org, user=user)
    logo = resolve_export_logo(styles, org, user)
    # Embed an emoji fallback only when the content has symbol/emoji characters
    # (>= U+2190 skips ordinary smart quotes/dashes), so ✅/❌ render instead of a
    # .notdef box without bloating every PDF with the emoji font.
    symbol_fallback = any(ord(c) >= 0x2190 for c in html_content)
    css = build_pdf_css(styles, resolutions, logo, symbol_fallback=symbol_fallback)
    warnings = [
        {"requested": r.requested, "actual": r.actual, "fidelity": r.fidelity, "note": r.note}
        for r in resolutions.values()
        if r.fidelity in ("fallback", "visual") and r.note
    ]
    return css, warnings


def _render_pdf_in_slot(html_content, title, css):
    """WeasyPrint render. Pure CPU (the URL fetcher only allows ``data:`` URIs,
    chat.pdf_export.safe_url_fetcher), so it runs off the request thread."""
    from chat.pdf_export import render_canvas_pdf

    with _export_render_slot():
        return render_canvas_pdf(html_content, title=title, css=css)


def _build_pptx_in_slot(build_kwargs):
    """python-pptx build from ``prepare_pptx_build`` output: no DB, no storage,
    so it runs off the request thread."""
    from chat.slides.pptx_build import build_deck_pptx

    with _export_render_slot("deck"):
        return build_deck_pptx(**build_kwargs)


def _render_canvas_pdf_bytes(html_content, title, org, user=None):
    """Resolve fonts/styles and render the canvas HTML to PDF in one sync call →
    ``(pdf_bytes, warnings)``. The export view uses the two halves separately so
    the render can leave the request thread."""
    css, warnings = _resolve_pdf_css(html_content, org, user)
    return _render_pdf_in_slot(html_content, title, css), warnings


def _render_canvas_docx_bytes(html_content, title, image_pcts, doc_styles, logo):
    """HTML → .docx bytes. Pure python-docx work (no DB, no storage): the caller
    resolves the org styles and logo first, so this can run off the request
    thread (``thread_sensitive=False``) inside an export render slot."""
    with _export_render_slot():
        from chat.markdown_export import html2docx_with_highlight as html2docx

        # html2docx drops <hr>; swap each for a marker paragraph we style as a rule.
        html_content = _HR_RE.sub(f"<p>{_HR_DIVIDER_MARKER}</p>", html_content)
        full_html = f"<html><body>{html_content}</body></html>"
        buf = html2docx(full_html, title=title)

        # html2docx sets gridCol widths to span the full page but leaves
        # cell widths at 0 and table width at auto. With autofit Word
        # auto-sizes from content, making tables narrower than the page.
        # Fix: set table width to 100%, copy gridCol widths into cells,
        # and switch to fixed layout so Word honours the widths exactly.
        from docx import Document as DocxDocument
        from docx.oxml.ns import qn

        doc = DocxDocument(buf)
        for table in doc.tables:
            table.autofit = False
            tblW = table._tbl.tblPr.find(qn("w:tblW"))
            if tblW is not None:
                tblW.set(qn("w:type"), "pct")
                tblW.set(qn("w:w"), "5000")  # 5000 = 100%
            grid_cols = table._tbl.tblGrid.findall(qn("w:gridCol"))
            col_widths = [int(gc.get(qn("w:w"))) for gc in grid_cols]
            for row in table.rows:
                for i, cell in enumerate(row.cells):
                    if i < len(col_widths):
                        tcW = cell._tc.tcPr.find(qn("w:tcW"))
                        if tcW is not None:
                            tcW.set(qn("w:w"), str(col_widths[i]))
                            tcW.set(qn("w:type"), "dxa")

        # Repair html2docx's post-table output (leaked headings, junk blanks, spacing).
        _fix_table_trailing_content(doc)
        # Drop the leading space html2docx adds after each markdown hard break.
        _strip_space_after_line_breaks(doc)
        # Render `---` thematic breaks as a divider rule (html2docx drops <hr>).
        _render_dividers(doc)

        # Apply per-image display widths from the optional ``|NN%`` token suffix.
        # image_pcts is aligned 1:1 with the doc's inline shapes in document order
        # (mermaid <img>s reserve a None slot); resize each sized shape, scaling
        # height to preserve the aspect ratio. pct >= 100 / None keeps html2docx's
        # default sizing.
        section = doc.sections[0]
        text_width = section.page_width - section.left_margin - section.right_margin
        shapes = doc.inline_shapes
        for i, pct in enumerate(image_pcts):
            if i >= len(shapes):
                break
            if pct is None or pct >= 100:
                continue
            shape = shapes[i]
            if not shape.width:
                continue
            target = int(text_width * pct / 100)
            ratio = target / shape.width
            shape.height = int(shape.height * ratio)
            shape.width = target

        # Apply the effective document styles (org + the user's overrides),
        # resolved by the caller on the request thread (the logo is a storage read).
        from core.styles import apply_doc_styles

        apply_doc_styles(doc, doc_styles, logo)

        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()


@login_required
@require_http_methods(["POST"])
async def canvas_export(request, thread_id, canvas_id=None):
    """Export the canvas as a .docx (default) or .pdf (``?format=pdf``) file.

    The client sends JSON ``{"content": "..."}`` with mermaid blocks already
    rendered as ``<img>`` tags (rendered in the browser), so the server never
    runs a headless browser over untrusted canvas content. The markdown→HTML
    front of the pipeline is shared; the two formats branch at the render step.
    """
    from asgiref.sync import sync_to_async

    thread = await sync_to_async(get_object_or_404)(ChatThread, id=thread_id, created_by=request.user)
    if canvas_id:
        canvas = await sync_to_async(get_object_or_404)(ChatCanvas, pk=canvas_id, thread=thread)
    else:
        canvas = await sync_to_async(get_object_or_404)(ChatCanvas, pk=thread.active_canvas_id, thread=thread)

    # Client already replaced mermaid blocks with <img> tags.
    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return HttpResponseBadRequest("Invalid JSON")
    content = body.get("content", canvas.content)
    fmt = (request.GET.get("format") or "docx").lower()
    base_url = request.build_absolute_uri("/").rstrip("/")

    from accounts.models import get_membership

    membership = await sync_to_async(get_membership)(request.user)
    org = membership.org if membership else None

    import time as _time

    _t = _time.monotonic()
    logger.info("canvas export: canvas=%s fmt=%s chars=%d", canvas.id, fmt, len(content or ""))
    html_content, image_pcts = await sync_to_async(_canvas_content_to_html)(
        content, base_url, request.user, inline_image_width=(fmt == "pdf")
    )
    logger.info("canvas export: html ready canvas=%s took=%.2fs", canvas.id, _time.monotonic() - _t)

    # --- PDF branch (HTML → WeasyPrint) ---
    if fmt == "pdf":
        try:
            css, font_warnings = await sync_to_async(_resolve_pdf_css)(html_content, org, request.user)
            pdf_bytes = await sync_to_async(_render_pdf_in_slot, thread_sensitive=False)(
                html_content, canvas.title, css,
            )
        except ExportBusy:
            return _export_busy_response()
        except Exception:
            logger.exception("PDF export failed for canvas %s", canvas.id)
            return JsonResponse({"error": "Couldn't render the PDF."}, status=500)
        resp = FileResponse(
            io.BytesIO(pdf_bytes),
            as_attachment=True,
            filename=f"{_safe_doc_title(canvas.title)}.pdf",
            content_type="application/pdf",
        )
        if font_warnings:
            resp["X-Font-Fallbacks"] = json.dumps(font_warnings)
        return resp

    # --- DOCX branch (HTML → html2docx) ---
    from core.styles import get_effective_styles, resolve_export_logo

    doc_styles = await sync_to_async(get_effective_styles)(org, request.user)  # user prefs read
    logo = await sync_to_async(resolve_export_logo)(doc_styles, org, request.user)  # storage read
    try:
        docx_bytes = await sync_to_async(_render_canvas_docx_bytes, thread_sensitive=False)(
            html_content, canvas.title, image_pcts, doc_styles, logo,
        )
    except ExportBusy:
        return _export_busy_response()
    buf = io.BytesIO(docx_bytes)

    filename = f"{_safe_doc_title(canvas.title)}.docx"
    return FileResponse(
        buf,
        as_attachment=True,
        filename=filename,
        content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


@login_required
@require_POST
def canvas_import(request, thread_id, canvas_id=None):
    """Accept a Word/PDF/text file for import into a canvas and queue the work.

    Returns 202 with ``job_id`` / ``status_url``; the worker fills the canvas
    (chat/canvas_import.py) and the page polls ``status_url``.
    """
    thread = get_object_or_404(ChatThread, id=thread_id, created_by=request.user)

    uploaded = request.FILES.get("file")
    if not uploaded:
        return HttpResponseBadRequest("No file uploaded.")

    from core.file_types import (
        CANVAS_IMPORT_KINDS,
        canonical_extension,
        kind_for_extension,
        kind_for_mime,
    )
    from chat.services import MAX_ATTACHMENT_SIZE, focus_canvas

    # Validate file type against the canvas-import allow-list (Word/PDF/text).
    ct = uploaded.content_type or ""
    ext = uploaded.name.rsplit(".", 1)[-1] if uploaded.name and "." in uploaded.name else ""
    kind = kind_for_mime(ct) or kind_for_extension(canonical_extension(ext))
    if kind not in CANVAS_IMPORT_KINDS:
        return JsonResponse(
            {"error": "Only Word (.docx), PDF, and text files can be imported."},
            status=400,
        )

    # Validate file size
    if uploaded.size > MAX_ATTACHMENT_SIZE:
        return JsonResponse(
            {"error": f"That file is too large (max {MAX_ATTACHMENT_SIZE // (1024 * 1024)} MB)."},
            status=400,
        )

    # Derive the title from the filename (matches import_docx_to_canvas) so the
    # target canvas exists *before* import — embedded images attach to it.
    original_name = uploaded.name or "document"
    title = original_name.rsplit(".", 1)[0][:255] or "Untitled document"

    created_canvas = False
    if canvas_id:
        canvas = get_object_or_404(ChatCanvas, pk=canvas_id, thread=thread, deleted_at__isnull=True)
        canvas.title = title
    else:
        from django.db import IntegrityError
        try:
            canvas = ChatCanvas.objects.get(thread=thread, title=title, deleted_at__isnull=True)
        except ChatCanvas.DoesNotExist:
            from chat.services import MAX_CANVASES_PER_THREAD

            if ChatCanvas.objects.filter(thread=thread, deleted_at__isnull=True).count() >= MAX_CANVASES_PER_THREAD:
                return JsonResponse(
                    {"error": f"This chat already has the maximum of {MAX_CANVASES_PER_THREAD} canvases. Delete one first."},
                    status=400,
                )
            try:
                canvas = ChatCanvas.objects.create(thread=thread, title=title, content="")
                created_canvas = True
            except IntegrityError:
                canvas = ChatCanvas.objects.get(thread=thread, title=title, deleted_at__isnull=True)

    from chat.canvas_import import dispatch_import
    from chat.models import CanvasImportJob

    # One import per canvas at a time: a second would race the first's overwrite.
    if not created_canvas and CanvasImportJob.objects.filter(
        canvas=canvas, state__in=[CanvasImportJob.State.PENDING, CanvasImportJob.State.RUNNING],
    ).exists():
        return JsonResponse({"error": "An import into this canvas is already running."}, status=409)

    # Extraction (PDF parse, docx conversion, a vision call per picture) and the
    # thread-title call run on the worker: inline they hit the 30 s router
    # timeout on big files and blocked the web dyno (chat/canvas_import.py).
    job = CanvasImportJob.objects.create(
        thread=thread,
        canvas=canvas,
        created_by=request.user,
        file=uploaded,
        original_filename=original_name[:255],
        content_type=(uploaded.content_type or "")[:255],
        size_bytes=uploaded.size or 0,
        created_canvas=created_canvas,
    )
    focus_canvas(thread.pk, canvas)
    if not dispatch_import(job.pk):
        return JsonResponse({"error": "Couldn't start the import. Try again."}, status=503)

    from django.urls import reverse

    return JsonResponse(
        {
            "job_id": str(job.pk),
            "status_url": reverse("chat_canvas_import_status", kwargs={"job_id": job.pk}),
            "canvas_id": str(canvas.pk),
            "title": title,
        },
        status=202,
    )


@login_required
@require_POST
def thread_create(request):
    """Create a new empty thread and return its ID."""
    thread = ChatThread.objects.create(created_by=request.user)
    return JsonResponse({"thread_id": str(thread.id)})


@login_required
@require_POST
def thread_branch(request, thread_id):
    """Fork a conversation into a new independent thread.

    Copies the source thread's messages up to a chosen point, plus its *current*
    data-room/skill attachments, the files on the copied messages (byte-copied to
    fresh storage), and chunk-usage analytics up to the branch point. There is no
    replay — the new thread is a static copy the user can continue.

    Also carried over (chat/branching.py): the canvases and decks as they are
    now, the scratchpad as it stood at the branch point, and read access to the
    source's finished sub-agent runs. The rolling summary and the task list
    start empty.

    The branch button is only rendered on user / final-assistant bubbles, so the
    branch point is always one of:
      * assistant message -> copy messages with created_at <= its timestamp.
      * user message     -> copy messages strictly before it, and stash the user
        message's text in metadata["draft_input"] so the new thread pre-fills the
        composer for an edit-and-resend.
    """
    from django.core.files.base import ContentFile
    from django.db import transaction

    from chat.branching import (
        ATTACHMENT_MAP_KEY,
        copy_workspace,
        message_metadata_for_branch,
        queue_deck_previews,
        scratchpad_at,
    )
    from chat.models import (
        ChatMessage,
        ChatThreadDataRoom,
        ChatThreadSkill,
        ThreadChunkUsage,
    )

    source = get_object_or_404(ChatThread, id=thread_id, created_by=request.user)
    try:
        message_id = json.loads(request.body or "{}").get("message_id")
    except (ValueError, TypeError):
        return HttpResponseBadRequest("Invalid JSON")
    if not message_id:
        return JsonResponse({"error": "message_id is required"}, status=400)
    bp = get_object_or_404(ChatMessage, id=message_id, thread=source)

    user_mode = bp.role == ChatMessage.Role.USER
    if user_mode:
        msgs = list(source.messages.filter(created_at__lt=bp.created_at).order_by("created_at"))
    else:
        msgs = list(source.messages.filter(created_at__lte=bp.created_at).order_by("created_at"))

    metadata = {"branched_from": {"thread_id": str(source.id), "message_id": str(bp.id)}}
    if user_mode:
        metadata["draft_input"] = bp.content

    with transaction.atomic():
        new = ChatThread.objects.create(
            created_by=request.user,
            model=source.model,
            emoji=source.emoji,
            title=("Branch: " + (source.title or "Untitled"))[:255],
            metadata=metadata,
            # The assistant's notes as they stood at the branch point.
            scratchpad=scratchpad_at(source, msgs),
        )

        # Current data-room and skill attachments (order preserved by the
        # auto-increment id tie-break, matching ChatThreadSkill's ordering).
        ChatThreadDataRoom.objects.bulk_create([
            ChatThreadDataRoom(thread=new, data_room_id=link.data_room_id)
            for link in source.thread_data_rooms.order_by("attached_at", "id")
        ])
        ChatThreadSkill.objects.bulk_create([
            ChatThreadSkill(
                thread=new, skill_id=link.skill_id, attached_by=link.attached_by,
            )
            for link in source.thread_skills.order_by("attached_at", "id")
        ])

        # Messages. created_at is auto_now_add, so bulk_create stamps "now" and
        # would scramble ordering=["created_at"] — restore the original timestamps
        # with a follow-up bulk_update (which does not re-fire auto_now_add).
        copies = [
            ChatMessage(
                thread=new,
                role=m.role,
                content=m.content,
                tool_call_id=m.tool_call_id,
                metadata=message_metadata_for_branch(m.metadata),
                token_count=m.token_count,
                is_redacted=m.is_redacted,
                is_hidden_from_user=m.is_hidden_from_user,
            )
            for m in msgs
        ]
        ChatMessage.objects.bulk_create(copies)
        for src, copy in zip(msgs, copies):
            copy.created_at = src.created_at
        if copies:
            ChatMessage.objects.bulk_update(copies, ["created_at"])
        id_map = {src.id: copy for src, copy in zip(msgs, copies)}

        # Files on the copied messages: byte-copy to a fresh storage path (the
        # reattach_attachment pattern). Branch is exempt from the per-thread cap —
        # it copies a subset of an already-compliant thread.
        copied_att_ids: dict = {}  # copied message -> {source att id: copy att id}
        att_copies: dict = {}  # source att id -> (source parent id, copy)
        for att in ChatAttachment.objects.filter(message_id__in=id_map.keys()).order_by("created_at"):
            try:
                with att.file.open("rb") as fh:
                    data = fh.read()
            except Exception:
                logger.warning(
                    "Skipping unreadable attachment %s while branching thread %s",
                    att.id, source.id,
                )
                continue
            copy = ChatAttachment(
                thread=new,
                message=id_map[att.message_id],
                uploaded_by=request.user,
                original_filename=att.original_filename,
                content_type=att.content_type,
                size_bytes=att.size_bytes,
                extracted_content=att.extracted_content,
                page_count=att.page_count,
                email_ordinal=att.email_ordinal,
            )
            copy.file.save(att.original_filename[:255] or "file", ContentFile(data), save=True)
            _store_upload_image_asset(copy, data, request.user)
            att_copies[att.id] = (att.parent_id, copy)
            if att.page_render_state != ChatAttachment.PageRenderState.NONE:
                # A deck's slide renders belong to the source row; re-render for the copy.
                from chat.attachment_processing import mark_for_reprocessing

                mark_for_reprocessing(copy)
            copied_att_ids.setdefault(copy.message_id, {})[str(att.id)] = str(copy.id)

        # Files split out of an email follow their email onto the branch.
        for parent_id, copy in att_copies.values():
            if parent_id in att_copies:
                ChatAttachment.objects.filter(pk=copy.pk).update(parent=att_copies[parent_id][1])

        # Which copy stands for which source file: a sub-agent run inherited
        # from the source names its shared files by the source's ids
        # (chat.branching.shared_attachments_on). Carried along branch to branch.
        att_map = {str(src_id): str(copy.id) for src_id, (_, copy) in att_copies.items()}
        for origin_id, src_id in ((source.metadata or {}).get(ATTACHMENT_MAP_KEY) or {}).items():
            if src_id in att_map:
                att_map[origin_id] = att_map[src_id]
        if att_map:
            new.metadata = {**new.metadata, ATTACHMENT_MAP_KEY: att_map}
            new.save(update_fields=["metadata"])

        # Point the copied messages' metadata at the copies (not the source
        # thread's rows), so enrichment and markers resolve on the branch.
        for copy_msg in copies:
            mapping = copied_att_ids.get(copy_msg.id)
            ids = (copy_msg.metadata or {}).get("attachment_ids")
            if mapping and ids:
                new_meta = {
                    **copy_msg.metadata,
                    "attachment_ids": [mapping.get(str(i), str(i)) for i in ids],
                }
                ChatMessage.objects.filter(pk=copy_msg.pk).update(metadata=new_meta)

        # Chunk-usage analytics up to the branch point.
        usage_filter = (
            {"created_at__lt": bp.created_at}
            if user_mode
            else {"created_at__lte": bp.created_at}
        )
        ThreadChunkUsage.objects.bulk_create([
            ThreadChunkUsage(thread=new, chunk_id=u.chunk_id, document_id=u.document_id)
            for u in source.chunk_usages.filter(**usage_filter)
        ])

        # Canvases and decks, as they are now. Slide previews are rendered
        # afresh once the copy is committed.
        deck_ids = copy_workspace(source, new, request.user)
        if deck_ids:
            transaction.on_commit(lambda: queue_deck_previews(deck_ids))

    return JsonResponse({"thread_id": str(new.id)})


@login_required
@require_POST
def canvas_save_to_data_room(request, thread_id, canvas_id=None):
    """Save canvas content as a markdown document in a data room."""
    thread = get_object_or_404(ChatThread, id=thread_id, created_by=request.user)
    if canvas_id:
        canvas = get_object_or_404(ChatCanvas, pk=canvas_id, thread=thread)
    else:
        canvas = get_object_or_404(ChatCanvas, pk=thread.active_canvas_id, thread=thread)

    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({"error": "Invalid JSON"}, status=400)
    data_room_id = body.get("data_room_id")
    if not data_room_id:
        return JsonResponse({"error": "data_room_id required"}, status=400)

    data_room = get_object_or_404(DataRoom, pk=data_room_id)

    from documents.views import _user_can_modify_data_room

    if not _user_can_modify_data_room(request.user, data_room):
        return JsonResponse({"error": "Access denied"}, status=403)

    from chat.services import save_canvas_to_data_room as save_canvas_to_data_room_service
    from documents.views import _queued_payload

    # Hand the version to the async pipeline and return at once: chunk → embed → scan
    # routinely takes 25–45s, past Heroku's 30s router timeout (WILFRED-8R — the user
    # saw a failure, retried, and got a duplicate document). The button polls
    # ``verdict_url`` until the verdict is in. A blocked save is still KEPT as an
    # accessible quarantined draft; the polled verdict carries the reason.
    doc, version = save_canvas_to_data_room_service(canvas, data_room, request.user, enqueue=True)

    resp = {
        **_queued_payload(data_room, doc, version),
        "saved": True,
        "document_id": doc.id,
        "filename": doc.original_filename,
        "data_room_name": data_room.name,
    }
    if canvas.truncated_from_chars:
        # Always a new document here, so nothing is overwritten — but the user
        # should know the saved copy is partial.
        resp["truncated"] = True
        resp["original_chars"] = canvas.truncated_from_chars
        resp["kept_chars"] = len(canvas.content)
    return JsonResponse(resp)


@login_required
@require_http_methods(["GET"])
def skills_for_user(request):
    """JSON API returning the user's available skills."""
    from core.preferences import get_preferences

    prefs = get_preferences(request.user)
    return JsonResponse({
        "skills": [
            {
                "id": s["id"],
                "name": s["name"],
                "description": s.get("description", ""),
                "approved": s.get("approved", True),
                "scan_state": s.get("scan_state", ""),
                "kind": s.get("kind", "playbook"),
                "requires_unmet": s.get("requires_unmet", []),
            }
            for s in prefs.allowed_skills
        ]
    })


@login_required
@require_POST
def upload_attachments(request, thread_id):
    """Upload file attachments for a chat message.

    Security note: the stored ``content_type`` is client-asserted (the browser's
    reported MIME type, only validated against an allow-list below). It is trusted
    solely for routing the file to the LLM (image vs. pdf vs. text block) and is
    never echoed back to a browser. Attachments are not served back as downloads;
    if a serve-back endpoint is ever added it MUST send ``Content-Disposition:
    attachment`` + ``X-Content-Type-Options: nosniff`` and must NOT reflect this
    stored value as the response ``Content-Type`` (it could be a mislabeled file).
    """
    from django.core.files.base import ContentFile

    from chat.attachment_processing import dispatch_after_commit, initial_processing_state
    from chat.email_attachments import attachment_json, split_email_attachment
    from chat.services import (
        MAX_THREAD_ATTACHMENT_BYTES,
        SUPPORTED_ATTACHMENT_TYPES,
        SUPPORTED_DOCX_TYPES,
        SUPPORTED_EMAIL_TYPES,
        SUPPORTED_IMAGE_TYPES,
        max_size_for_content_type,
    )
    from core.images import optimize_for_vision

    thread = get_object_or_404(ChatThread, id=thread_id, created_by=request.user)

    files = request.FILES.getlist("files")
    if not files:
        return JsonResponse({"error": "No files uploaded"}, status=400)

    results = []
    # Files inside an uploaded email that could not be attached (with reasons).
    warnings: list[str] = []
    for f in files:
        ct = f.content_type
        # Browsers sometimes report .docx/.dotx/.pptx (and Outlook .msg) as
        # application/octet-stream
        if ct not in SUPPORTED_ATTACHMENT_TYPES:
            if f.name and f.name.lower().endswith((".docx", ".dotx", ".pptx", ".msg", ".eml")):
                from core.file_types import canonical_mime_for_extension

                ct = canonical_mime_for_extension(f.name.rsplit(".", 1)[-1]) or next(iter(SUPPORTED_DOCX_TYPES))
                f.content_type = ct
            if ct not in SUPPORTED_ATTACHMENT_TYPES:
                return JsonResponse(
                    {"error": f"Unsupported file type: {ct}"},
                    status=400,
                )
        max_size = max_size_for_content_type(ct)
        if f.size > max_size:
            return JsonResponse(
                {"error": f"{f.name} is too large (max {max_size // (1024 * 1024)} MB)."},
                status=400,
            )

    if _thread_attachment_bytes(thread) + sum(f.size for f in files) > MAX_THREAD_ATTACHMENT_BYTES:
        return JsonResponse(
            {"error": f"This chat has reached its {MAX_THREAD_ATTACHMENT_BYTES // (1024 * 1024)} MB attachment limit."},
            status=400,
        )

    for f in files:
        # Images are downscaled/transcoded to the vision cap before storage —
        # a phone photo is otherwise sent at a resolution the model discards.
        # Chat attachments are ephemeral, so we replace in place (no original kept).
        if f.content_type in SUPPORTED_IMAGE_TYPES:
            raw = f.read()
            opt = optimize_for_vision(raw)
            if opt is not None:
                data, media = opt
                ext = {"image/jpeg": "jpg", "image/png": "png"}.get(media)
                base = f.name.rsplit(".", 1)[0] if "." in f.name else f.name
                stored_name = (f"{base}.{ext}" if ext else f.name)[:255]
                att = ChatAttachment.objects.create(
                    thread=thread,
                    uploaded_by=request.user,
                    file=ContentFile(data, name=stored_name),
                    original_filename=stored_name,
                    content_type=media,
                    size_bytes=len(data),
                )
                # Its own Asset, so the image can be edited, marked and upscaled
                # like a generated one (the history marker carries the token).
                _store_upload_image_asset(att, data, request.user)
            else:
                # Not a decodable image despite the MIME — store the raw bytes as-is.
                att = ChatAttachment.objects.create(
                    thread=thread,
                    uploaded_by=request.user,
                    file=ContentFile(raw, name=f.name[:255]),
                    original_filename=f.name[:255],
                    content_type=f.content_type,
                    size_bytes=len(raw),
                )
            results.append(attachment_json(att))
            continue
        # pdf/docx/pptx/email are processed on the worker (text extraction, page
        # count, slide renders); the consumer holds the next turn until they are READY.
        att = ChatAttachment.objects.create(
            thread=thread,
            uploaded_by=request.user,
            file=f,
            original_filename=f.name[:255],
            content_type=f.content_type,
            size_bytes=f.size,
            processing_state=initial_processing_state(f.content_type),
        )
        results.append(attachment_json(att))
        if att.content_type in SUPPORTED_EMAIL_TYPES:
            # Split the email's files out into attachments of their own (listed
            # after the email, carrying its id as parent_id) before its text is
            # extracted, so the text can name them.
            with att.file.open("rb") as fh:
                data = fh.read()
            budget = MAX_THREAD_ATTACHMENT_BYTES - _thread_attachment_bytes(thread)
            split = split_email_attachment(att, data, byte_budget=budget)
            results.extend(attachment_json(c) for c in split.children)
            warnings.extend(split.warnings)
        dispatch_after_commit(att)

    return JsonResponse({"attachments": results, "warnings": warnings})


@login_required
@require_POST
def upload_image_mask(request, thread_id):
    """Store the area the user painted over an image, for a masked edit.

    POST ``asset_id`` (the image) + ``mask`` (a PNG the image's size, painted
    area white). Returns ``{"mask_id", "asset_id"}``; the page sends both back
    with the next message (``image_edit``) and the assistant passes them to
    ``chat_generate_image``.
    """
    from django.core.exceptions import ValidationError

    from chat.assets import MASK_MAX_UPLOAD_BYTES, ImageMaskError, store_thread_mask
    from chat.models import Asset
    from core.preferences import get_preferences

    thread = get_object_or_404(ChatThread, id=thread_id, created_by=request.user)

    if not _image_mask_enabled(get_preferences(request.user)):
        return JsonResponse(
            {"error": "The image model in use can't edit a marked area."}, status=400
        )

    try:
        asset = Asset.objects.get(id=request.POST.get("asset_id") or "")
    except (Asset.DoesNotExist, ValueError, ValidationError):
        return JsonResponse({"error": "Image not found."}, status=404)
    if (
        asset.kind != Asset.KIND_IMAGE
        or asset.role != Asset.ROLE_EMBEDDED
        or not _user_can_access_asset(request.user, asset)
    ):
        return JsonResponse({"error": "Image not found."}, status=404)

    upload = request.FILES.get("mask")
    if upload is None:
        return JsonResponse({"error": "No marked area was sent."}, status=400)
    if upload.size > MASK_MAX_UPLOAD_BYTES:
        return JsonResponse({"error": "The marked area is too large to save."}, status=400)
    try:
        mask = store_thread_mask(thread, asset, upload.read(), created_by=request.user)
    except ImageMaskError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    return JsonResponse({"mask_id": str(mask.id), "asset_id": str(asset.id)})


@login_required
@require_http_methods(["GET"])
def canvas_import_status(request, job_id):
    """State of one canvas import (polled by the canvas panel).

    ``progress`` is the worker's ``{stage, current, total}`` while it runs; once
    ready the full ``canvas.updated`` payload is included as ``canvas`` so the
    page can apply it even if the pushed event never arrived.
    """
    from chat.canvas_import import canvas_updated_payload
    from chat.models import CanvasImportJob
    from documents.services.progress import canvas_imports as import_progress

    job = get_object_or_404(
        CanvasImportJob.objects.select_related("canvas"), id=job_id, created_by=request.user,
    )
    resp = {"id": str(job.id), "thread_id": str(job.thread_id), "state": job.state, "error": job.error or ""}
    if job.state in (CanvasImportJob.State.PENDING, CanvasImportJob.State.RUNNING):
        resp["progress"] = import_progress.read(str(job.id))
    elif job.state == CanvasImportJob.State.READY and job.canvas is not None:
        resp["canvas"] = canvas_updated_payload(job.canvas, job=job)
        resp["thread_title"] = job.thread_title or ""
    return JsonResponse(resp)


def _unsent_attachments(thread, user) -> list[dict]:
    """The composer's unsent files: rows not yet linked to a message, uploaded since
    the thread's latest message (older unlinked rows are leftovers from pills removed
    before an earlier send). Same entries as the upload response, parents before
    their email children."""
    from chat.email_attachments import attachment_json
    from chat.models import ChatMessage

    rows = ChatAttachment.objects.filter(thread=thread, uploaded_by=user, message__isnull=True)
    last_message_at = (
        ChatMessage.objects.filter(thread=thread)
        .order_by("-created_at").values_list("created_at", flat=True).first()
    )
    if last_message_at:
        rows = rows.filter(created_at__gt=last_message_at)
    from chat.assets import attachment_image_asset_ids

    rows = list(rows.order_by("created_at", "email_ordinal"))
    image_ids = attachment_image_asset_ids([a.id for a in rows])
    for a in rows:
        a.image_asset_id = image_ids.get(a.id)
    return [attachment_json(a) for a in rows]


@login_required
@require_POST
def discard_attachment(request, attachment_id):
    """Remove an unsent file from the composer (the pill's "x"), with the files split
    out of it when it is an email. A file already sent with a message is kept: 404."""
    att = get_object_or_404(
        ChatAttachment,
        id=attachment_id,
        uploaded_by=request.user,
        thread__created_by=request.user,
        message__isnull=True,
    )
    # Descendants first: ``parent`` is SET_NULL, so a nested email's files would
    # otherwise survive as top-level rows and come back as pills.
    ids, frontier = [att.id], [att.id]
    while frontier:
        frontier = list(
            ChatAttachment.objects.filter(parent_id__in=frontier, message__isnull=True)
            .values_list("id", flat=True)
        )
        ids.extend(frontier)
    ChatAttachment.objects.filter(id__in=ids).delete()  # post_delete removes each file
    return JsonResponse({"ok": True})


@login_required
@require_http_methods(["GET"])
def attachment_status(request, attachment_id):
    """Processing state of one attachment (polled by the composer's pills).

    ``progress`` is the worker's live ``{stage, current, total}`` dict while the
    row is pending (``documents.services.progress.attachments``), else ``None``.
    """
    from documents.services.progress import attachments as att_progress

    att = get_object_or_404(
        ChatAttachment.objects.select_related("thread"),
        id=attachment_id,
        thread__created_by=request.user,
    )
    pending = att.processing_state == ChatAttachment.ProcessingState.PENDING
    return JsonResponse({
        "id": str(att.id),
        "processing_state": att.processing_state,
        "page_render_state": att.page_render_state,
        "page_count": att.page_count,
        "error": att.processing_error or "",
        "progress": att_progress.read(str(att.id)) if pending else None,
    })


@login_required
@require_http_methods(["GET"])
def data_rooms_for_user(request):
    """JSON API returning the user's data rooms for the attach dropdown."""
    rooms = _get_accessible_data_rooms(request.user)
    for r in rooms:
        r["uuid"] = str(r["uuid"])
    return JsonResponse({"data_rooms": rooms})


# Sidebar search: caps keep the response small and bound the icontains scan.
SEARCH_TITLE_LIMIT = 10
SEARCH_CONTENT_LIMIT = 10
SEARCH_CONTENT_MIN_QUERY = 3
SEARCH_CONTENT_SCAN_CAP = 500


def _search_snippet(content, query, before=45, after=65):
    """Short window of ``content`` around the first case-insensitive match of
    ``query``, whitespace-collapsed, with ellipses marking truncation."""
    idx = content.lower().find(query.lower())
    if idx == -1:
        idx = 0
    start = max(0, idx - before)
    end = min(len(content), idx + len(query) + after)
    snippet = " ".join(content[start:end].split())
    if start > 0:
        snippet = "…" + snippet
    if end < len(content):
        snippet = snippet + "…"
    return snippet


@login_required
@require_http_methods(["GET"])
def search_threads(request):
    """JSON API for the sidebar chat search.

    Returns one merged list: threads whose title matches first, then threads
    with a matching user/assistant message (deduped, with a snippet of the
    most recent matching message). Archived threads are included and flagged.
    """
    from chat.models import ChatMessage

    query = request.GET.get("q", "").strip()
    if not query:
        return JsonResponse({"results": []})

    results = []

    title_threads = list(
        ChatThread.objects.filter(created_by=request.user, title__icontains=query)
        .order_by("-updated_at")[:SEARCH_TITLE_LIMIT]
    )
    for t in title_threads:
        results.append({
            "id": str(t.id),
            "title": str(t),
            "emoji": t.emoji,
            "is_archived": t.is_archived,
            "snippet": None,
        })

    # Content matches: skip very short queries (they match everything) and
    # threads already found by title. Hidden messages aren't shown in the UI,
    # so they shouldn't be searchable either.
    if len(query) >= SEARCH_CONTENT_MIN_QUERY:
        title_ids = {t.id for t in title_threads}
        matched = {}  # thread_id -> snippet of most recent matching message
        message_rows = (
            ChatMessage.objects.filter(
                thread__created_by=request.user,
                role__in=[ChatMessage.Role.USER, ChatMessage.Role.ASSISTANT],
                is_hidden_from_user=False,
                content__icontains=query,
            )
            .exclude(thread_id__in=title_ids)
            .order_by("-created_at")
            .values_list("thread_id", "content")[:SEARCH_CONTENT_SCAN_CAP]
        )
        for thread_id, content in message_rows:
            if thread_id in matched:
                continue
            matched[thread_id] = _search_snippet(content, query)
            if len(matched) >= SEARCH_CONTENT_LIMIT:
                break

        if matched:
            content_threads = ChatThread.objects.filter(id__in=matched)
            threads_by_id = {t.id: t for t in content_threads}
            # Preserve message-recency order from the scan above.
            for thread_id, snippet in matched.items():
                t = threads_by_id.get(thread_id)
                if t is None:
                    continue
                results.append({
                    "id": str(t.id),
                    "title": str(t),
                    "emoji": t.emoji,
                    "is_archived": t.is_archived,
                    "snippet": snippet,
                })

    return JsonResponse({"results": results})


# ---------------------------------------------------------------------------
# Loops
# ---------------------------------------------------------------------------

# Loop payload validation, resource linking, and create/edit/pause/restart
# orchestration live in ``chat/loop_service.py`` (shared with the agent tools in
# ``chat/tool_loops.py``). The views below are thin request wrappers around them.


@login_required
@require_http_methods(["GET"])
def loops_list(request):
    """Loops page: active + paused loops with unread indicators and a create modal."""
    import json as _json

    from django.conf import settings as django_settings
    from django.db.models import F

    from chat.loop_defaults import DEFAULT_LOOP_MAX_RUNS
    from chat.loop_service import _loop_form_json
    from chat.models import Loop
    from core.preferences import get_preferences
    from llm.display import get_display_name

    prefs = get_preferences(request.user)

    base = Loop.objects.filter(created_by=request.user).select_related("thread")
    order = [F("last_result_at").desc(nulls_last=True), "-created_at"]
    active_loops = list(base.filter(status=Loop.Status.ACTIVE).order_by(*order))
    paused_loops = list(base.filter(status=Loop.Status.PAUSED).order_by(*order))

    data_rooms = _get_accessible_data_rooms(request.user)
    for r in data_rooms:
        r["uuid"] = str(r["uuid"])
    skills = [
        {
            "id": str(s["id"]),
            "name": s["name"],
            "emoji": s.get("emoji", ""),
            "approved": s.get("approved", True),
            "scan_state": s.get("scan_state", ""),
            "kind": s.get("kind", "playbook"),
            "requires_unmet": s.get("requires_unmet", []),
        }
        for s in prefs.allowed_skills
    ]
    model_choices = [{"id": m, "display": get_display_name(m)} for m in prefs.allowed_models]
    preferred_chat_model = prefs.feature_models.get("chat", prefs.top_model)
    loops_json = {
        str(loop.id): _loop_form_json(loop, prefs)
        for loop in (active_loops + paused_loops)
    }

    return render(request, "chat/loops_list.html", {
        "active_loops": active_loops,
        "paused_loops": paused_loops,
        "data_rooms": data_rooms,
        "skills": skills,
        # Raw objects, not json.dumps strings: the template embeds them with the
        # {{ …|json_script }} tag, which escapes </script> / < / > (json.dumps does
        # not) — an assistant-authored loop prompt can otherwise break out of the
        # inline <script>.
        "data_rooms_json": [{"id": r["pk"], "name": r["name"]} for r in data_rooms],
        "skills_json": skills,
        "model_choices_json": model_choices,
        "preferred_chat_model": preferred_chat_model,
        "preferred_chat_model_display": get_display_name(preferred_chat_model),
        "default_loop_max_runs": DEFAULT_LOOP_MAX_RUNS,
        "loops_json": loops_json,
        "assistant_name": django_settings.ASSISTANT_NAME,
        # /loop prefill / deep-links
        "open_create": request.GET.get("new") == "1",
        "open_edit_id": request.GET.get("edit", "") if request.GET.get("edit") in loops_json else "",
        "prefill_prompt": request.GET.get("prompt", ""),
        "prefill_interval": request.GET.get("interval", ""),
    })


@login_required
@require_POST
def loop_create(request):
    """Create a loop (and its backing thread) from the modal payload."""
    from django.utils import timezone

    from chat.loop_service import create_loop

    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({"error": "Invalid JSON"}, status=400)

    loop, errors = create_loop(
        user=request.user, body=body,
        now=timezone.now(), tz_name=timezone.get_current_timezone_name(),
    )
    if errors:
        return JsonResponse({"error": " ".join(errors)}, status=400)

    return JsonResponse({
        "ok": True,
        "loop_id": str(loop.id),
        "thread_id": str(loop.thread_id),
        "max_runs": loop.max_runs,
    })


@login_required
@require_POST
def loop_edit(request, loop_id):
    """Edit an existing loop. Recomputes next_run going forward."""
    from django.utils import timezone

    from chat.loop_service import update_loop
    from chat.models import Loop

    loop = get_object_or_404(Loop.objects.select_related("thread"), id=loop_id, created_by=request.user)
    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({"error": "Invalid JSON"}, status=400)

    loop, errors = update_loop(
        loop=loop, user=request.user, body=body,
        now=timezone.now(), tz_name=timezone.get_current_timezone_name(),
    )
    if errors:
        return JsonResponse({"error": " ".join(errors)}, status=400)

    return JsonResponse({
        "ok": True,
        "loop_id": str(loop.id),
        "max_runs": loop.max_runs,
    })


@login_required
@require_POST
def loop_pause(request, loop_id):
    from chat.loop_service import pause_loop
    from chat.models import Loop

    loop = get_object_or_404(Loop, id=loop_id, created_by=request.user)
    pause_loop(loop)
    return JsonResponse({"ok": True})


@login_required
@require_POST
def loop_restart(request, loop_id):
    """Restart a paused loop: reset the run count and fire on the next tick.

    This is the user-facing revive action. (The agent's "resume where it left
    off" path lives in the loop tools, not here.)
    """
    from django.utils import timezone

    from chat.loop_service import restart_loop
    from chat.models import Loop

    loop = get_object_or_404(Loop, id=loop_id, created_by=request.user)
    restart_loop(loop, timezone.now())
    return JsonResponse({"ok": True})


@login_required
@require_http_methods(["GET"])
async def slides_export_pptx(request, thread_id, deck_id):
    """Export a slide deck as a .pptx file.

    Pure python-pptx generation (no LibreOffice). Like ``canvas_export``, the
    DB/storage reads (image bytes, theme logo, fonts) run on the request thread,
    then the build runs off it inside an export render slot. Only *rendering*
    to PDF/PNG needs the worker.
    """
    from asgiref.sync import sync_to_async
    from django.conf import settings

    from chat.models import ChatThread, SlideSet
    from chat.slides.pptx_build import prepare_pptx_build

    if not getattr(settings, "SLIDES_ENABLED", True):
        raise Http404("Slide decks are not enabled.")

    thread = await sync_to_async(get_object_or_404)(ChatThread, id=thread_id, created_by=request.user)
    deck = await sync_to_async(get_object_or_404)(
        SlideSet.objects.select_related("thread__created_by"),
        pk=deck_id, thread=thread, deleted_at__isnull=True,
    )
    try:
        build_kwargs = await sync_to_async(prepare_pptx_build)(deck)
        pptx_bytes, _warnings = await sync_to_async(_build_pptx_in_slot, thread_sensitive=False)(build_kwargs)
    except ExportBusy:
        return _export_busy_response()
    except Exception:
        logger.exception("PPTX export failed for deck %s", deck_id)
        return JsonResponse({"error": "Couldn't build the presentation."}, status=500)

    return FileResponse(
        io.BytesIO(pptx_bytes),
        as_attachment=True,
        filename=f"{_safe_doc_title(deck.title)}.pptx",
        content_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
    )


@login_required
@require_http_methods(["GET"])
async def slides_pdf_download(request, thread_id, deck_id, run_id):
    """Stream the rendered PDF for a completed pdf_export render run."""
    from asgiref.sync import sync_to_async

    from chat.assets import image_asset_source
    from chat.models import Asset, ChatThread, SlideRenderRun, SlideSet

    thread = await sync_to_async(get_object_or_404)(ChatThread, id=thread_id, created_by=request.user)
    deck = await sync_to_async(get_object_or_404)(SlideSet, pk=deck_id, thread=thread)
    run = await sync_to_async(get_object_or_404)(SlideRenderRun, pk=run_id, slide_set=deck)
    pdf_asset_id = (run.result or {}).get("pdf_asset_id")
    if not pdf_asset_id:
        raise Http404("No PDF for this render.")
    asset = await sync_to_async(get_object_or_404)(Asset, pk=pdf_asset_id, slide_set=deck)
    source, _ct = await sync_to_async(image_asset_source)(asset)
    if source is None:
        raise Http404
    return FileResponse(
        source.open("rb"),
        as_attachment=True,
        filename=f"{_safe_doc_title(deck.title)}.pdf",
        content_type="application/pdf",
    )
