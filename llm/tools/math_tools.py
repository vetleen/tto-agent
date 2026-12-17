"""Math tools: a random draw the model cannot make itself.

Always on, for the main assistant and sub-agents. Pure computation: no database,
no network.
"""

from __future__ import annotations

import json
import logging
import secrets
from typing import Literal

from pydantic import BaseModel, Field

from llm.tools.interfaces import ContextAwareTool, ReasonBaseModel

logger = logging.getLogger(__name__)

RANDOM_MAX_COUNT = 1000
RANDOM_MAX_ITEMS = 1000
RANDOM_MAX_DECIMALS = 12
# Integers beyond this are no use as a draw and would only bloat the result.
RANDOM_MAX_ABS = 10**18

_DRAW_NOTE = "One-off draw. Report these values; a new call is a new draw."


def _error(message: str) -> str:
    return json.dumps({"status": "error", "message": message})


class RandomPickInput(ReasonBaseModel):
    kind: Literal["integer", "decimal", "choice", "shuffle"] = Field(
        description=(
            "integer: whole numbers from minimum to maximum, both included. "
            "decimal: numbers from minimum up to maximum. "
            "choice: pick from items. shuffle: items in a random order."
        ),
    )
    minimum: float | None = Field(default=None, description="Lowest value (integer and decimal).")
    maximum: float | None = Field(default=None, description="Highest value (integer and decimal).")
    items: list[str] | None = Field(default=None, description="The options (choice and shuffle).")
    count: int = Field(default=1, description=f"How many to draw (1-{RANDOM_MAX_COUNT}). Ignored for shuffle.")
    unique: bool = Field(
        default=False,
        description="True = no value is drawn twice (integer and choice).",
    )
    decimals: int = Field(default=4, description="Decimal places for kind=decimal (0-12).")


class RandomPickTool(ContextAwareTool):
    """Draw random numbers, or pick from / shuffle a list."""

    name: str = "random_pick"
    section: str = "chat"  # always on
    reproducible: bool = False  # a new call is a new draw (see chat.tool_stub)
    timeout_seconds: float | None = 10
    start_label: str = "Drawing at random..."
    end_label: str = "Drew at random"
    description: str = (
        "Draw at random: whole numbers or decimals in a range, one or more picks "
        "from a list, or a list in random order. Use this whenever the user wants "
        "something random (a number, a winner, an order, a sample, a coin flip or "
        "dice roll). Never pick a 'random' value yourself: you are not random. "
        "State the drawn values in your reply. A draw is final: never draw again "
        "to get a different result unless the user asks for a new draw."
    )
    args_schema: type[BaseModel] = RandomPickInput

    def end_label_for_result(self, result: dict) -> str | None:
        values = result.get("values") if isinstance(result, dict) else None
        if result.get("status") != "ok" or not isinstance(values, list) or not values:
            return None
        if len(values) <= 3:
            shown = ", ".join(str(v) for v in values)
            if len(shown) <= 40:
                return f"Drew {shown}"
        return f"Drew {len(values)} value{'' if len(values) == 1 else 's'}"

    def _run(
        self,
        kind: str,
        minimum: float | None = None,
        maximum: float | None = None,
        items: list[str] | None = None,
        count: int = 1,
        unique: bool = False,
        decimals: int = 4,
        **kwargs,
    ) -> str:
        rng = secrets.SystemRandom()
        if kind in ("integer", "decimal"):
            if minimum is None or maximum is None:
                return _error(f"kind={kind} needs minimum and maximum.")
            if minimum > maximum:
                return _error("minimum is greater than maximum.")
            if abs(minimum) > RANDOM_MAX_ABS or abs(maximum) > RANDOM_MAX_ABS:
                return _error(f"minimum and maximum must be within ±{RANDOM_MAX_ABS}.")
        else:
            items = list(items or [])
            if not items:
                return _error(f"kind={kind} needs a non-empty items list.")
            if len(items) > RANDOM_MAX_ITEMS:
                return _error(f"At most {RANDOM_MAX_ITEMS} items.")
        if kind != "shuffle" and not 1 <= count <= RANDOM_MAX_COUNT:
            return _error(f"count must be between 1 and {RANDOM_MAX_COUNT}.")

        if kind == "integer":
            if minimum != int(minimum) or maximum != int(maximum):
                return _error("kind=integer needs whole-number minimum and maximum.")
            low, high = int(minimum), int(maximum)
            if unique:
                if count > high - low + 1:
                    return _error(
                        f"Cannot draw {count} unique values from {high - low + 1} possible."
                    )
                values = rng.sample(range(low, high + 1), count)
            else:
                values = [rng.randint(low, high) for _ in range(count)]
        elif kind == "decimal":
            if not 0 <= decimals <= RANDOM_MAX_DECIMALS:
                return _error(f"decimals must be between 0 and {RANDOM_MAX_DECIMALS}.")
            values = [round(rng.uniform(minimum, maximum), decimals) for _ in range(count)]
        elif kind == "choice":
            if unique:
                if count > len(items):
                    return _error(f"Cannot pick {count} unique items from {len(items)}.")
                values = rng.sample(items, count)
            else:
                values = [rng.choice(items) for _ in range(count)]
        else:  # shuffle
            values = list(items)
            rng.shuffle(values)

        logger.info("random_pick kind=%s count=%d", kind, len(values))
        return json.dumps(
            {"status": "ok", "kind": kind, "values": values, "note": _DRAW_NOTE},
            ensure_ascii=False,
        )


__all__ = ["RandomPickTool"]
