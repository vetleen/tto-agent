"""Completion label + error flag for a finished tool call.

Shared by the live pipeline (``tool_end`` events) and the chat history view, so a
reloaded thread shows exactly the labels the user saw while it streamed.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Optional

from llm.tools.interfaces import ContextAwareTool

logger = logging.getLogger(__name__)

FALLBACK_END_LABEL = "Done"


def parse_tool_result(result_str) -> dict | None:
    """Best-effort parse of a tool result into a dict.

    Returns None for non-JSON or non-dict results (e.g. tools that return
    markdown), in which case labels fall back to the tool's static ``end_label``.
    """
    try:
        value = json.loads(result_str)
    except (ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def tool_end_display(tool: Optional[ContextAwareTool], result_str) -> tuple[str, bool]:
    """Return ``(display_label, is_error)`` for a finished call of ``tool``.

    ``tool`` may be None (unknown or retired tool) → the generic "Done" label.
    Tools report failure as ``{"status": "error", ...}``.
    """
    parsed = parse_tool_result(result_str)
    label = FALLBACK_END_LABEL
    if tool:
        dynamic = tool.end_label_for_result(parsed) if parsed is not None else None
        label = dynamic or tool.end_label
    is_error = bool(parsed) and parsed.get("status") == "error"
    return label, is_error


# A row shows at most this many thumbnails.
MAX_RESULT_IMAGES = 4

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)


def tool_result_image_ids(tool: Optional[ContextAwareTool], result_str) -> list[str]:
    """Asset ids of the images a finished call produced, for thumbnails on its
    timeline row (``ContextAwareTool.result_image_ids``).

    Well-formed UUIDs only (lower-cased), deduplicated, at most
    ``MAX_RESULT_IMAGES``. ``[]`` for an unknown tool or a non-dict result.
    Access is not checked here: the asset URL re-checks it on every fetch.
    """
    if tool is None:
        return []
    parsed = parse_tool_result(result_str)
    if parsed is None:
        return []
    try:
        raw = tool.result_image_ids(parsed) or []
    except Exception:
        # A thumbnail is never worth failing the stream or the history view.
        logger.exception("result_image_ids failed for tool %s", getattr(tool, "name", "?"))
        return []
    ids: list[str] = []
    for value in raw:
        value = str(value).strip().lower()
        if _UUID_RE.match(value) and value not in ids:
            ids.append(value)
        if len(ids) >= MAX_RESULT_IMAGES:
            break
    return ids
