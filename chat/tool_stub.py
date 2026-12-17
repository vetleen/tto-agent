"""Tool-result stubbing — collapse old, reproducible tool results to a short,
actionable placeholder so they stop consuming context.

Tool results are *reproducible*: the model can always call the tool again. Once a
result is beyond the recency window (between turns) or the request would overflow
the model window (mid-turn), we replace its body with a stub that names the tool
and its arguments, so the model knows exactly how to get the data back. The
matching assistant ``tool_calls`` entry and the result's ``tool_call_id`` are
preserved — only the *body* shrinks — so provider tool-call/result pairing stays
intact (and the orphan-strip in ``_load_history`` keeps the message).

The exception is a tool with ``reproducible = False`` (a random draw): calling it
again gives a different result, so its stub keeps a short result and says not to
call again.

Findings the model wants to keep across pruning belong in the scratchpad
(``scratchpad_append``), which is injected every turn and never stubbed.
"""

from __future__ import annotations

import json

# How much of each argument value to keep in the stub's arg summary. Keeps the
# stub tiny (a stub must never itself be a context cost) while staying precise
# enough to re-issue the call.
_ARG_VALUE_MAXLEN = 80
_ARGS_MAXLEN = 240
# Every stub starts with this (llm.pipelines.edit_points.is_stub checks it).
_STUB_PREFIX = "[Earlier result of "
# A one-off result (a tool with ``reproducible = False``) up to this many
# characters stays in its stub; a longer one is left out.
_ONE_OFF_RESULT_MAXLEN = 300


def _summarise_args(arguments) -> str:
    """A compact, single-line rendering of tool arguments for the stub.

    Never emits base64/native payloads or huge values — each value is truncated,
    and the whole thing is capped. ``reason`` (the ubiquitous ReasonBaseModel
    field) is dropped as noise.
    """
    if not isinstance(arguments, dict):
        return ""
    parts: list[str] = []
    for key, value in arguments.items():
        if key == "reason":
            continue
        try:
            if isinstance(value, str):
                rendered = value
            else:
                rendered = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            rendered = str(value)
        if len(rendered) > _ARG_VALUE_MAXLEN:
            rendered = rendered[: _ARG_VALUE_MAXLEN - 1] + "…"
        parts.append(f"{key}={rendered}")
    summary = ", ".join(parts)
    if len(summary) > _ARGS_MAXLEN:
        summary = summary[: _ARGS_MAXLEN - 1] + "…"
    return summary


def _is_reproducible(tool_name: str) -> bool:
    """False only for a registered tool that says its result is a one-off."""
    if not tool_name:
        return True
    try:
        from llm.tools.registry import get_tool_registry

        tool = get_tool_registry().get_tool(tool_name)
    except Exception:  # pragma: no cover - a stub must never fail
        return True
    return getattr(tool, "reproducible", True) is not False


def build_tool_result_stub(tool_name: str, arguments=None, result=None) -> str:
    """A short placeholder that replaces an evicted tool result.

    ``arguments`` is the tool call's stored argument dict (from the assistant
    message's ``tool_calls`` metadata); it may be ``None`` when unavailable.
    ``result`` is the body being replaced. It is only used for a tool with
    ``reproducible = False``: a short result stays in the stub.
    """
    name = tool_name or "a tool"
    args = _summarise_args(arguments)
    call = f"{name}({args})" if args else name
    if not _is_reproducible(tool_name):
        if isinstance(result, str) and result.startswith(_STUB_PREFIX):
            return result  # already a one-off stub: keep the result it carries
        kept = ""
        if isinstance(result, str) and 0 < len(result) <= _ONE_OFF_RESULT_MAXLEN:
            kept = f"It returned: {result} "
        return (
            f"{_STUB_PREFIX}{call} was cleared to save context. {kept}"
            "This was a one-off result: do not call the tool again to recover it.]"
        )
    return (
        f"[Earlier result of {call} was cleared to save context. "
        "Call the tool again if you still need it.]"
    )
