"""``chat_ask_user_question`` — the agent asks the user a few multiple-choice questions.

For a decision or fact only the user can supply. The page shows the questions in a
modal (options may carry images from the thread's own ``[[image:…]]`` tokens). The
call ends the turn (``ContextAwareTool.ends_turn``): the loop makes no further model
call, and the user's answer arrives as their next, ordinary message.

``normalize_questions`` is the one reading of the call's arguments: the tool
validates with it, the consumer sends it to the page (``question.asked``) and
``pending_question`` restores it on reload (``thread.loaded``).
"""

from __future__ import annotations

import json
import logging
import re

from pydantic import BaseModel, Field

from llm.tools.interfaces import ContextAwareTool, ReasonBaseModel

logger = logging.getLogger(__name__)

TOOL_NAME = "chat_ask_user_question"

MAX_QUESTIONS = 4
MIN_OPTIONS = 2
# The hard limit. The descriptions ask for no more than PREFERRED_MAX_OPTIONS:
# a longer list is harder to choose from, but some questions really have one.
MAX_OPTIONS = 8
PREFERRED_MAX_OPTIONS = 4
# A tab label: a longer one is clipped, never refused (a refusal costs a round).
MAX_HEADER_CHARS = 20
MAX_QUESTION_IMAGES = 4
MAX_IMAGES_TOTAL = 8
MAX_QUESTION_CHARS = 1000
MAX_LABEL_CHARS = 120
MAX_DESCRIPTION_CHARS = 400

_TOKEN_RE = re.compile(
    r"\[\[image:([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
    r"(?:\|([^\]]*))?\]\]"
)
_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")

_RESULT_NOTE = (
    "The questions are shown to the user. Your turn ends here; their answer "
    "arrives as their next message."
)


class QuestionOption(BaseModel):
    label: str = Field(description="The option's short name (1-5 words), unique within its question.")
    description: str = Field(
        default="",
        description="What choosing this option means, or its trade-off. One sentence.",
    )
    image: str | None = Field(
        default=None,
        description=(
            "Optional: one [[image:<uuid>|…]] token of an image from this conversation "
            "(one you generated, a web image you viewed, an upload) shown with the option."
        ),
    )
    recommended: bool = Field(
        default=False,
        description="True for the option you recommend (at most one per question; list it first).",
    )


class Question(BaseModel):
    question: str = Field(description="The complete question, ending with a question mark.")
    header: str = Field(
        default="",
        description="A very short label for the question (1-2 words), shown on its tab.",
    )
    options: list[QuestionOption] = Field(
        description=(
            f"{MIN_OPTIONS}-{MAX_OPTIONS} distinct choices; try to offer no more than "
            f"{PREFERRED_MAX_OPTIONS}. Never add an 'Other' option: the user always gets one."
        ),
    )
    multi_select: bool = Field(
        default=False,
        description="True when the user may pick more than one option.",
    )
    images: list[str] = Field(
        default_factory=list,
        description=(
            f"Optional: up to {MAX_QUESTION_IMAGES} [[image:<uuid>|…]] tokens of images from "
            "this conversation shown with the question itself."
        ),
    )


class AskUserQuestionInput(ReasonBaseModel):
    questions: list[Question] = Field(
        description=f"1-{MAX_QUESTIONS} questions, asked together.",
    )


def _image_ref(token) -> dict | None:
    """``{asset_id, description}`` for an ``[[image:…]]`` token or bare uuid."""
    if not isinstance(token, str):
        return None
    m = _TOKEN_RE.search(token)
    if m:
        return {"asset_id": m.group(1).lower(), "description": (m.group(2) or "").strip()}
    m = _UUID_RE.search(token)
    if m:
        return {"asset_id": m.group(0).lower(), "description": ""}
    return None


def normalize_questions(args) -> list[dict]:
    """The call's questions in the page's shape. Pure (no DB, no validation):
    unreadable parts are skipped, never raised on."""
    if not isinstance(args, dict):
        return []
    out = []
    for q in args.get("questions") or []:
        if not isinstance(q, dict):
            continue
        options = []
        for o in q.get("options") or []:
            if not isinstance(o, dict):
                continue
            options.append({
                "label": str(o.get("label") or "").strip(),
                "description": str(o.get("description") or "").strip(),
                "recommended": bool(o.get("recommended")),
                "image": _image_ref(o.get("image")) if o.get("image") else None,
            })
        images = [ref for ref in (_image_ref(t) for t in (q.get("images") or [])) if ref]
        header = str(q.get("header") or "").strip()
        if len(header) > MAX_HEADER_CHARS:
            header = header[: MAX_HEADER_CHARS - 1].rstrip() + "…"
        out.append({
            "question": str(q.get("question") or "").strip(),
            "header": header,
            "multi_select": bool(q.get("multi_select")),
            "images": images,
            "options": options,
        })
    return out


def _error(message: str) -> str:
    return json.dumps({"status": "error", "message": message})


def _structure_errors(questions: list[dict]) -> list[str]:
    """What is wrong with the normalized questions' shape (images aside)."""
    errors: list[str] = []
    if not 1 <= len(questions) <= MAX_QUESTIONS:
        return [f"Ask 1-{MAX_QUESTIONS} questions (got {len(questions)})."]
    total_images = 0
    for n, q in enumerate(questions, 1):
        where = f"Question {n}"
        if not q["question"]:
            errors.append(f"{where}: the question text is empty.")
        elif len(q["question"]) > MAX_QUESTION_CHARS:
            errors.append(f"{where}: keep the question under {MAX_QUESTION_CHARS} characters.")
        opts = q["options"]
        if not MIN_OPTIONS <= len(opts) <= MAX_OPTIONS:
            errors.append(f"{where}: give {MIN_OPTIONS}-{MAX_OPTIONS} options (got {len(opts)}).")
        labels = [o["label"] for o in opts]
        if any(not label for label in labels):
            errors.append(f"{where}: every option needs a label.")
        if any(len(label) > MAX_LABEL_CHARS for label in labels):
            errors.append(f"{where}: keep option labels under {MAX_LABEL_CHARS} characters.")
        if len({label.casefold() for label in labels if label}) != len([lb for lb in labels if lb]):
            errors.append(f"{where}: option labels must be unique.")
        if any(label.casefold() == "other" for label in labels):
            errors.append(f"{where}: remove the 'Other' option; the user always gets one.")
        if any(len(o["description"]) > MAX_DESCRIPTION_CHARS for o in opts):
            errors.append(f"{where}: keep option descriptions under {MAX_DESCRIPTION_CHARS} characters.")
        if sum(1 for o in opts if o["recommended"]) > 1:
            errors.append(f"{where}: at most one option may be recommended.")
        if len(q["images"]) > MAX_QUESTION_IMAGES:
            errors.append(f"{where}: at most {MAX_QUESTION_IMAGES} question images.")
        total_images += len(q["images"]) + sum(1 for o in opts if o["image"])
    if total_images > MAX_IMAGES_TOTAL:
        errors.append(f"At most {MAX_IMAGES_TOTAL} images in all (got {total_images}).")
    return errors


def _unreadable_image_tokens(args: dict) -> list[str]:
    """Image values the model passed that are not an image token at all."""
    bad = []
    for q in args.get("questions") or []:
        if not isinstance(q, dict):
            continue
        for t in q.get("images") or []:
            if _image_ref(t) is None:
                bad.append(str(t))
        for o in q.get("options") or []:
            if isinstance(o, dict) and o.get("image") and _image_ref(o.get("image")) is None:
                bad.append(str(o.get("image")))
    return bad


class AskUserQuestionTool(ContextAwareTool):
    """Ask the user multiple-choice questions; the turn ends until they answer."""

    name: str = TOOL_NAME
    section: str = "chat"  # always on
    audience: str = "main"  # a sub-agent has no user to ask
    ends_turn: bool = True
    start_label: str = "Asking you a question..."
    end_label: str = "Asked you a question"
    description: str = (
        "Ask the user 1-4 multiple-choice questions, shown in a pop-up. Use it ONLY "
        "for questions that only the user can answer: a decision or a fact that is "
        "theirs to give, and whose answer changes what you do next. Never use it to "
        "ask whether to continue, proceed or start, to approve a plan, or to confirm "
        "something you can find out yourself or settle with a sensible default: in "
        "those cases just act, and say what you assumed.\n"
        "Each question has 2-8 short options with a one-sentence description each. "
        "Try to offer no more than four: a short list is easier to choose from, so "
        "go past four only when the real choices are that many. If you recommend one, list it first and set recommended=true. The user can "
        "always answer 'Other' in their own words, so never add an 'Other' option. "
        "An option (or the question itself) can show an image from this conversation: "
        "pass its [[image:<uuid>|…]] token.\n"
        "Calling this ends your turn: the user's answer arrives as their next message. "
        "Call it at most once per turn, with every question in that one call, and "
        "don't also write the questions in your reply. Make each question stand on its "
        "own: the pop-up shows only the questions and options."
    )
    args_schema: type[BaseModel] = AskUserQuestionInput

    def end_label_for_result(self, result: dict) -> str | None:
        if isinstance(result, dict) and result.get("status") == "error":
            return "Couldn't ask the question"
        return None

    def _run(self, questions=None, **kwargs) -> str:
        args = {"questions": [
            q.model_dump() if isinstance(q, BaseModel) else q for q in (questions or [])
        ]}
        normalized = normalize_questions(args)
        errors = _structure_errors(normalized)
        bad_tokens = _unreadable_image_tokens(args)
        if bad_tokens:
            errors.append(
                "Not an image token: " + ", ".join(bad_tokens[:4])
                + ". Pass [[image:<uuid>|…]] tokens from this conversation."
            )
        if errors:
            return _error(" ".join(errors) + " The questions were NOT shown; fix them and call again.")

        refused = self._refused_images(normalized)
        if refused:
            return _error(
                "These images can't be shown: "
                + "; ".join(f"{asset_id} ({reason})" for asset_id, reason in refused)
                + ". Only this conversation's own images can go into a question. "
                "The questions were NOT shown; fix them and call again."
            )
        return json.dumps({"status": "ok", "note": _RESULT_NOTE})

    def _refused_images(self, normalized: list[dict]) -> list[tuple[str, str]]:
        """``(asset_id, reason)`` for each image that is not one of this
        conversation's own pictures (``chat.assets.thread_image_asset``)."""
        refs = []
        for q in normalized:
            refs.extend(img["asset_id"] for img in q["images"])
            refs.extend(o["image"]["asset_id"] for o in q["options"] if o["image"])
        refs = list(dict.fromkeys(refs))
        if not refs:
            return []
        from chat.assets import thread_image_asset
        from chat.tools import _get_user_ctx

        context = self.context
        thread_id = context.conversation_id if context else None
        if not thread_id:
            return [(r, "no conversation") for r in refs]
        user = _get_user_ctx(context)
        refused = []
        for ref in refs:
            asset, reason = thread_image_asset(ref, user, thread_id)
            if asset is None:
                refused.append((ref, reason))
        return refused


def pending_question(thread_id) -> dict | None:
    """The question the user has not answered yet, for the page on reload:
    ``{"tool_call_id", "questions"}`` of the latest successful call, or None.

    A question is pending while it is the last thing in the visible conversation:
    any visible message after it (the user's answer or typed reply, a later
    assistant reply) means the conversation moved on. Hidden rows (tool-loop
    rows, sub-agent notices) don't count.
    """
    from chat.models import ChatMessage

    rows = ChatMessage.objects.filter(thread_id=thread_id)
    last_visible = (
        rows.filter(is_hidden_from_user=False).order_by("-created_at")
        .values_list("created_at", flat=True).first()
    )
    candidates = rows.filter(role="assistant", is_hidden_from_user=True)
    if last_visible is not None:
        candidates = candidates.filter(created_at__gt=last_visible)
    for row in candidates.order_by("-created_at").only("metadata")[:20]:
        calls = [
            tc for tc in (row.metadata or {}).get("tool_calls") or []
            if isinstance(tc, dict) and tc.get("name") == TOOL_NAME and tc.get("id")
        ]
        for tc in reversed(calls):
            result = (
                rows.filter(role="tool", tool_call_id=tc["id"])
                .values_list("content", flat=True).first()
            )
            try:
                ok = json.loads(result or "").get("status") == "ok"
            except (ValueError, AttributeError):
                ok = False
            if ok:
                return {
                    "tool_call_id": tc["id"],
                    "questions": normalize_questions(tc.get("arguments") or {}),
                }
    return None


try:
    from llm.tools.registry import get_tool_registry

    get_tool_registry().register_tool(AskUserQuestionTool())
except Exception:  # pragma: no cover - registry import failure is logged elsewhere
    logger.exception("Failed to register %s", TOOL_NAME)
