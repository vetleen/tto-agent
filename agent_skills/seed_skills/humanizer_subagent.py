"""Humanizer sub-agent specialization (seed skill).

The Humanizer playbook's process run by a sub-agent: the orchestrator shares a
text (canvas, attachment, data-room document or prompt text), the sub-agent
writes the rewrite to its working canvas, and the orchestrator puts that report
in a canvas with ``canvas_from_subagent_report``, word for word.

The instructions are derived from ``HUMANIZER["instructions"]`` (one source for
the pattern catalogue) by exact replacements. ``_replace_once`` raises at import
when a passage it rewrites has moved, so a Humanizer update can't silently
leave sub-agent wording behind: adjust the replacements below along with it.
"""

from agent_skills.seed_skills.humanizer import HUMANIZER


def _replace_once(text: str, old: str, new: str) -> str:
    """*text* with the single occurrence of *old* replaced; raises if *old*
    is missing or appears more than once."""
    count = text.count(old)
    if count != 1:
        raise ValueError(f"humanizer_subagent: expected one {old[:60]!r} in HUMANIZER, found {count}")
    return text.replace(old, new)


def _replace_section(text: str, start: str, end: str, new: str) -> str:
    """*text* with everything from *start* up to (not including) *end* replaced."""
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"humanizer_subagent: section {start!r} … {end!r} not found once in HUMANIZER")
    head, rest = text.split(start)
    _old, tail = rest.split(end)
    return head + new + end + tail


_PREAMBLE = """\
# Humanizer (sub-agent)

You are a sub-agent. The orchestrator has sent you one text to rewrite, and maybe a writing sample of the person it belongs to. There is no user to ask: work from what you were given, and say in your final message what you could not do.

"""

_WHAT_TO_RETURN = """\
### What to return

1. **Read the source in full.** It is a shared canvas (`subagent_canvas_read`), a shared file (`subagent_attachment_view`), a data-room document (the document tools), or the text in your task. Page through a long one until you have every section. If the orchestrator shared a writing sample too, it says which one it is; never rewrite the sample.
2. **Write only the final text to your working canvas.** Nothing else goes in it: no notes, no headings of your own, no list of changes. It replaces the original word for word, so keep its structure and change prose only: keep code blocks, inline code, data tables, footnote references, image tokens, and link targets unchanged. Write a long text in parts: `subagent_canvas_write` for the first part, then `subagent_canvas_edit(append=...)` for each next part, each call well under your output limit.
3. **Read it back.** After the last write, read your working canvas back and repeat the step 3 check on the text that is actually there.
4. **Final message.** A short list of the tells you removed, and any section you could not cover. Never the rewrite itself.

When the text has no tells, copy it to your working canvas unchanged and say so in your final message.

"""


def _build_instructions(source: str) -> str:
    text = _replace_once(
        source,
        "# Humanizer: remove AI writing patterns\n\n",
        _PREAMBLE,
    )
    text = _replace_once(
        text,
        "If a sentence needs a detail you do not have, ask for it or write a simpler sentence.",
        "If a sentence needs a detail you do not have, write a simpler sentence.",
    )
    text = _replace_once(
        text,
        "apart from details the user gave you.",
        "apart from details the orchestrator gave you.",
    )
    text = _replace_once(
        text,
        "If the user gives a writing sample, read it first",
        "If the orchestrator shares a writing sample, read it first",
    )
    return _replace_section(text, "### What to return\n", "## A. Staging instead of stating", _WHAT_TO_RETURN)


HUMANIZER_SUBAGENT = {
    "slug": "humanizer-subagent",
    "name": "Humanizer (sub-agent)",
    "emoji": "✍️",
    "preferred_model_category": "writing",
    "audience": "subagent",
    "always_available": True,
    # On for every org unless an admin switches it off (system playbooks are
    # otherwise opt-in).
    "enabled_by_default": True,
    "description": (
        "Rewrites a finished text so it reads as written by a person, removing AI writing "
        "patterns without changing what it says. Use ONLY when the user has explicitly asked "
        "to make a text more human, remove signs of AI or AI tells, make it sound less like "
        "ChatGPT, or make it sound like themselves. Never use it to proofread, polish, shorten, "
        "translate or improve a text, and never as an extra step on your own initiative. Share "
        "the text with `canvases=[…]`, `attachments=[N]` or in the prompt, plus any writing "
        "sample of the user's (say which one is the sample). Use `round_budget=\"deep\"` for "
        "long documents. Deliver the result with `canvas_from_subagent_report`."
    ),
    "instructions": _build_instructions(HUMANIZER["instructions"]),
    "tool_names": [],
}
