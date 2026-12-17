"""Tests for the math tools (llm/tools/math_tools.py)."""

from __future__ import annotations

import json
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase

from chat.tool_stub import build_tool_result_stub
from core.preferences import get_preferences
from llm.tools.display import tool_end_display
from llm.tools.math_tools import RANDOM_MAX_COUNT, RANDOM_MAX_ITEMS, CalculateTool, RandomPickTool
from llm.tools.registry import get_tool_registry

User = get_user_model()


def _draw(**args) -> dict:
    return json.loads(RandomPickTool().invoke(args))


class _FixedRandom:
    """Stands in for secrets.SystemRandom with predictable draws."""

    def randint(self, low, high):
        return high

    def uniform(self, low, high):
        return low + (high - low) / 3

    def choice(self, items):
        return items[-1]

    def sample(self, population, count):
        return list(population)[:count]

    def shuffle(self, values):
        values.reverse()


class RandomPickValueTests(SimpleTestCase):
    def setUp(self):
        patcher = patch("llm.tools.math_tools.secrets.SystemRandom", return_value=_FixedRandom())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_integer(self):
        result = _draw(kind="integer", minimum=1, maximum=100, count=2)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["values"], [100, 100])
        self.assertIn("One-off draw", result["note"])

    def test_unique_integers(self):
        self.assertEqual(_draw(kind="integer", minimum=5, maximum=9, count=3, unique=True)["values"], [5, 6, 7])

    def test_decimal_is_rounded(self):
        self.assertEqual(_draw(kind="decimal", minimum=0, maximum=1, decimals=3)["values"], [0.333])

    def test_choice_and_shuffle(self):
        items = ["Ada", "Bo", "Cy"]
        self.assertEqual(_draw(kind="choice", items=items)["values"], ["Cy"])
        self.assertEqual(_draw(kind="choice", items=items, count=2, unique=True)["values"], ["Ada", "Bo"])
        self.assertEqual(_draw(kind="shuffle", items=items)["values"], ["Cy", "Bo", "Ada"])


class RandomPickRealDrawTests(SimpleTestCase):
    def test_integers_stay_in_range(self):
        values = _draw(kind="integer", minimum=-3, maximum=3, count=RANDOM_MAX_COUNT)["values"]
        self.assertEqual(len(values), RANDOM_MAX_COUNT)
        self.assertTrue(all(isinstance(v, int) and -3 <= v <= 3 for v in values))
        self.assertEqual(set(values), set(range(-3, 4)))  # 1000 draws over 7 values

    def test_unique_draw_of_the_whole_range_is_a_permutation(self):
        values = _draw(kind="integer", minimum=1, maximum=50, count=50, unique=True)["values"]
        self.assertEqual(sorted(values), list(range(1, 51)))

    def test_decimals_stay_in_range(self):
        values = _draw(kind="decimal", minimum=2, maximum=3, count=200)["values"]
        self.assertTrue(all(2 <= v <= 3 for v in values))

    def test_shuffle_keeps_every_item(self):
        items = [str(i) for i in range(30)]
        self.assertEqual(sorted(_draw(kind="shuffle", items=items)["values"]), sorted(items))

    def test_two_identical_calls_are_two_draws(self):
        args = {"kind": "integer", "minimum": 1, "maximum": 10**12, "count": 5}
        self.assertNotEqual(_draw(**args)["values"], _draw(**args)["values"])


class RandomPickErrorTests(SimpleTestCase):
    def _assert_error(self, fragment, **args):
        result = _draw(**args)
        self.assertEqual(result["status"], "error", result)
        self.assertIn(fragment, result["message"])

    def test_errors(self):
        self._assert_error("needs minimum and maximum", kind="integer", minimum=1)
        self._assert_error("greater than maximum", kind="integer", minimum=5, maximum=1)
        self._assert_error("whole-number", kind="integer", minimum=1.5, maximum=3)
        self._assert_error("must be within", kind="integer", minimum=0, maximum=10**19)
        self._assert_error("unique values from 3 possible", kind="integer", minimum=1, maximum=3,
                           count=4, unique=True)
        self._assert_error("count must be", kind="integer", minimum=1, maximum=3, count=0)
        self._assert_error("count must be", kind="integer", minimum=1, maximum=3, count=RANDOM_MAX_COUNT + 1)
        self._assert_error("decimals must be", kind="decimal", minimum=0, maximum=1, decimals=13)
        self._assert_error("non-empty items", kind="choice")
        self._assert_error("non-empty items", kind="shuffle", items=[])
        self._assert_error("unique items from 2", kind="choice", items=["a", "b"], count=3, unique=True)
        self._assert_error("At most", kind="choice", items=["x"] * (RANDOM_MAX_ITEMS + 1))

    def test_an_unknown_kind_is_a_validation_message_not_an_exception(self):
        self.assertIn("NOT run", RandomPickTool().invoke({"kind": "dice"}))


class RandomPickDisplayTests(SimpleTestCase):
    def _label(self, payload):
        return tool_end_display(RandomPickTool(), json.dumps(payload))

    def test_labels(self):
        self.assertEqual(self._label({"status": "ok", "values": [17]}), ("Drew 17", False))
        self.assertEqual(self._label({"status": "ok", "values": [1, 2, 3]}), ("Drew 1, 2, 3", False))
        self.assertEqual(self._label({"status": "ok", "values": [1, 2, 3, 4]}), ("Drew 4 values", False))
        self.assertEqual(self._label({"status": "ok", "values": ["x" * 50]}), ("Drew 1 value", False))
        self.assertEqual(self._label({"status": "error", "message": "no"}), ("Drew at random", True))


class RandomPickRegistrationTests(TestCase):
    def test_registered_shared_and_always_on(self):
        tool = get_tool_registry().get_tool("chat_random_pick")
        self.assertIsInstance(tool, RandomPickTool)
        self.assertEqual(tool.audience, "shared")
        self.assertEqual(tool.section, "chat")
        user = User.objects.create_user(email="math@example.com", password="pass")
        prefs = get_preferences(user)
        self.assertIn("chat_random_pick", prefs.allowed_tools)
        self.assertIn("chat_random_pick", prefs.allowed_subagent_tools)

    def test_its_stub_keeps_the_draw(self):
        result = RandomPickTool().invoke({"kind": "integer", "minimum": 1, "maximum": 6})
        stub = build_tool_result_stub("chat_random_pick", {"kind": "integer", "minimum": 1, "maximum": 6}, result=result)
        self.assertIn(f"It returned: {result} ", stub)
        self.assertIn("do not call the tool again", stub)


def _calc(*steps) -> dict:
    return json.loads(CalculateTool().invoke({"steps": list(steps)}))


class CalculateToolTests(TestCase):
    def test_ok_envelope(self):
        out = _calc("net = 1250000 * 0.035", "round(net / 3, 2)")
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["results"][0], {"name": "net", "expression": "net = 1250000 * 0.035", "value": "43750"})
        self.assertEqual(out["results"][1]["value"], "14583.33")
        self.assertNotIn("notes", out)

    def test_error_envelope_keeps_the_steps_before_it(self):
        out = _calc("a = 4", "a / 0", "a + 1")
        self.assertEqual(out["status"], "error")
        self.assertEqual(out["failed_step"], 2)
        self.assertEqual(out["message"], "Division by zero.")
        self.assertEqual([r["value"] for r in out["results"]], ["4"])

    def test_notes_and_today(self):
        self.assertIn("t=0", _calc("npv(0.1, [-100, 120])")["notes"][0])
        with patch("llm.tools.math_tools.timezone.localdate", return_value=__import__("datetime").date(2026, 12, 17)):
            self.assertEqual(_calc("add_months(today(), 30)")["results"][0]["value"], "2029-06-17")

    def test_bad_arguments_are_a_validation_message(self):
        self.assertIn("NOT run", CalculateTool().invoke({"steps": "1 + 1"}))

    def test_labels(self):
        def label(payload):
            return tool_end_display(CalculateTool(), json.dumps(payload))

        self.assertEqual(label({"status": "ok", "results": [{"value": "1"}, {"value": "1234567.5"}]}),
                         ("Calculated: 1,234,567.5", False))
        self.assertEqual(label({"status": "ok", "results": [{"value": "-43750"}]}), ("Calculated: -43,750", False))
        self.assertEqual(label({"status": "ok", "results": [{"value": "2028-09-14"}]}),
                         ("Calculated: 2028-09-14", False))
        self.assertEqual(label({"status": "ok", "results": [{"value": ["1", "2"], "count": 2}]}),
                         ("Calculated", False))
        self.assertEqual(label({"status": "ok", "results": [{"value": "9" * 30}]}), ("Calculated", False))
        self.assertEqual(label({"status": "error", "message": "no", "results": []}), ("Calculated", True))

    def test_registered_shared_always_on_and_reproducible(self):
        tool = get_tool_registry().get_tool("chat_calculate")
        self.assertIsInstance(tool, CalculateTool)
        self.assertEqual((tool.audience, tool.section, tool.reproducible), ("shared", "chat", True))
        user = User.objects.create_user(email="calc@example.com", password="pass")
        prefs = get_preferences(user)
        self.assertIn("chat_calculate", prefs.allowed_tools)
        self.assertIn("chat_calculate", prefs.allowed_subagent_tools)

    def test_the_description_lists_every_function(self):
        from llm.tools.safe_math import FUNCTIONS

        missing = [name for name in FUNCTIONS if name not in CalculateTool().description]
        self.assertEqual(missing, [])
