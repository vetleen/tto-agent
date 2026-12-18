"""Canvas Tools (seed toolkit).

A main-agent toolkit that unlocks the canvas workspace tools (``canvas_write``,
``canvas_edit``, ``canvas_read``, ``canvas_delete``, ``canvas_save_to_document``,
``canvas_paste_user_text``, ``chat_attachment_open_to_canvas`` and
``canvas_from_subagent_report``; all
``section="skills"``, ``audience="main"``). Activating it lets the assistant draft
and edit documents in the side-panel canvas. Sub-agents have their own canvas
tools (``subagent_canvas_*``) and do not use these.
"""

CANVAS_TOOLS = {
    "slug": "canvas_tools",
    "name": "Canvas Tools",
    "emoji": "📝",
    "description": (
        "Draft and edit text with the user in a side-panel canvas. Activate whenever "
        "writing, drafting, or revising substantial text, like a document, letter, report, grant application or memo "
        "— the canvas is the user-friendly way to deliver it. Also attach this skill if there is already text in a canvas you have access to. "
        "Avoid using the canvas if the text is a single paragraph that can just as well be delivered in the chat conversation with the user. "
        "**Note:** This skill has tools that enable creating, editing, deleting and otherwise managing the canvas."
    ),
    "instructions": """\
# Canvas Tools

After working in the canvas, don't reproduce the content in
chat — just refer to it (e.g. "I've drafted it in the canvas").

Prefer copying text into the canvas over retyping it, using the appropriate tools.
A sub-agent's report that is itself the deliverable (e.g. a rewritten text) goes into a canvas with \
`canvas_from_subagent_report`, word for word; never read it and retype it with `canvas_write`.

# Reading canvases
No canvas text is in your context on its own. The "Canvas workspace" list in each turn shows every \
canvas with its size and whether it changed since you last read it.
- Read before you edit: call `canvas_read` on a canvas before `canvas_edit`, and again whenever the \
list says it changed since you last read it — the user edits in the side panel between turns, and an \
old_text that no longer matches fails.
- Big canvases come back as a page plus an outline (headings with line ranges). Read the section you \
need with `start_line`/`end_line` instead of paging through the whole document; pass a smaller \
`max_tokens` when you only need a glance.
- Write long documents in parts: `canvas_write` for the first part, then `canvas_edit(append=...)` for \
each next part (no read or old_text needed), each call well under your output limit. Write and edit \
results report the canvas's `total_lines`, so you never need to guess where it ends.
- When the thread has more than one canvas, every canvas tool needs `canvas_name`. "This one" / "this \
canvas" / "the canvas" means the canvas open in the user's editor (the list marks it), not the one you \
last edited — the user switches tabs between turns.

# Markdown
Use markdown in the canvas.

## Highlighting
You may wrap text in `==double equals==` to highlight it (e.g. `the ==key word== is`). It renders as a yellow \
highlight in the canvas and exports as a yellow highlight in .docx. Use primarily when the user asks you to \
highlight a section, or specific words. or when you want to draw attention to a specific section, for instance if \
the user asks where in a document the prior art search is mentioned, you might highlight that particular paragraph \
or sentence or whatever. For emphasis in text you produce, you would normally use italics or bold, not a highlight. \

## Diagrams
You can include Mermaid diagrams in the canvas using fenced code blocks with the `mermaid` language tag. These \
render as visual diagrams in preview mode and export as images in .docx. Example:

```mermaid
graph TD
    A[Start] --> B{Decision}
    B -->|Yes| C[Action]
    B -->|No| D[End]
```

Supported diagram types: `graph`/`flowchart`, `sequenceDiagram`, `classDiagram`, `stateDiagram-v2`, `erDiagram`, `gantt`, `pie`, `quadrantChart`, `gitgraph`, `timeline`, `mindmap`, `sankey-beta`, `xychart-beta`, `block-beta`. Do NOT use unsupported types such as `radarChart`, `radar`, or `spider` — Mermaid does not support radar/spider charts. If you need to visualise scores across dimensions (e.g., readiness levels), use a table or a `xychart-beta` bar chart instead.


""",
    "tool_names": [
        "canvas_write",
        "canvas_edit",
        "canvas_read",
        "canvas_delete",
        "canvas_save_to_document",
        "canvas_paste_user_text",
        "chat_attachment_open_to_canvas",
        "canvas_from_subagent_report",
    ],
    "kind": "toolkit",
}
