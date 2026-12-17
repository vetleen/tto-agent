"""Tests for the calculator engine (llm/tools/safe_math.py)."""

from __future__ import annotations

import datetime as dt
import time

from django.test import SimpleTestCase

from llm.tools import safe_math
from llm.tools.safe_math import IRR_NOTE, NPV_NOTE, ROUND_NOTE, evaluate_steps

TODAY = dt.date(2026, 12, 17)


def run(*steps):
    return evaluate_steps(list(steps), today=TODAY)


class _Base(SimpleTestCase):
    def value(self, *steps):
        out = run(*steps)
        self.assertIsNone(out["error"], out["error"])
        return out["results"][-1]["value"]

    def result(self, *steps):
        out = run(*steps)
        self.assertIsNone(out["error"], out["error"])
        return out["results"][-1]

    def error(self, *steps):
        out = run(*steps)
        self.assertIsNotNone(out["error"], out["results"])
        return out["error"]["message"]

    def close(self, text, expected, places=6):
        self.assertAlmostEqual(float(text), expected, places=places)


class ExactArithmeticTests(_Base):
    def test_decimals_are_exact(self):
        self.assertEqual(self.value("0.1 + 0.2"), "0.3")
        self.assertEqual(self.value("0.1 + 0.2 == 0.3"), "true")
        self.assertEqual(self.value("1/3*3"), "1")
        self.assertEqual(self.value("1_000.50 * 2"), "2001")
        self.assertEqual(self.value(".5 + 1."), "1.5")
        self.assertEqual(self.value("1e3"), "1000")
        self.assertEqual(self.value("12345678901234567890.123456789 * 1"), "12345678901234567890.123456789")

    def test_operators(self):
        self.assertEqual(self.value("2**10"), "1024")
        self.assertEqual(self.value("2**-2"), "0.25")
        self.assertEqual(self.value("10 % 3"), "1")
        self.assertEqual(self.value("7 // 2"), "3")
        self.assertEqual(self.value("-7 // 2"), "-4")
        self.assertEqual(self.value("-(2 + 3) * 4"), "-20")
        self.assertEqual(self.value("1 < 2 < 3"), "true")
        self.assertEqual(self.value("1 if 2 > 3 else 0"), "0")
        self.assertEqual(self.value("not 0"), "true")
        self.assertEqual(self.value("True and 3"), "3")
        self.assertEqual(self.value("0 or 7"), "7")

    def test_a_repeating_fraction_shows_its_exact_form(self):
        self.assertEqual(self.result("1/3"), {"expression": "1/3", "value": "0.333333333333", "exact": "1/3"})

    def test_float_results_are_marked_approximate(self):
        result = self.result("2**0.5")
        self.assertTrue(result["approximate"])
        self.close(result["value"], 1.41421356)
        self.assertNotIn("approximate", self.result("sqrt(16)"))
        self.assertEqual(self.value("sqrt(16)"), "4")
        self.assertEqual(self.value("sqrt(9/4)"), "1.5")
        self.assertTrue(self.result("sqrt(2)")["approximate"])

    def test_a_fraction_too_big_to_carry_goes_on_approximately(self):
        result = self.result("xs = [1/(i+1) for i in range(2000)]", "sum(xs)")
        self.assertTrue(result["approximate"])
        self.close(result["value"], 8.178368, places=5)
        big = self.result("1.05**3000")
        self.assertTrue(big["approximate"])
        self.assertTrue(big["value"].startswith("3.6974"))

    def test_big_integers(self):
        self.assertEqual(self.value("10**30"), "1" + "0" * 30)
        self.assertEqual(self.result("10**70"), {"expression": "10**70", "value": "1e+70", "digits": 71,
                                                  "approximate": True})
        self.assertEqual(self.value("factorial(20)"), "2432902008176640000")


class StepTests(_Base):
    def test_named_steps_chain(self):
        out = run("net = 1250000 * 0.035", "share = net / 3", "round(share, 2)")
        self.assertIsNone(out["error"])
        self.assertEqual([r.get("name") for r in out["results"]], ["net", "share", None])
        self.assertEqual([r["value"] for r in out["results"]], ["43750", "14583.333333333333", "14583.33"])
        self.assertEqual(out["results"][1]["exact"], "43750/3")

    def test_the_failing_step_is_reported_with_the_results_before_it(self):
        out = run("a = 2", "b = a / 0", "a + 1")
        self.assertEqual(out["error"], {"step": 2, "message": "Division by zero."})
        self.assertEqual([r["value"] for r in out["results"]], ["2"])

    def test_step_shape_errors(self):
        self.assertIn("one expression", self.error("a = 1; b = 2"))
        self.assertIn("name = name + value", self.error("x = 1", "x += 1"))
        self.assertIn("built-in name", self.error("sqrt = 3"))
        self.assertIn("built-in name", self.error("pi = 3"))
        self.assertIn("underscore", self.error("_x = 3"))
        self.assertIn("one plain name", self.error("a, b = 1, 2"))
        self.assertIn("empty", self.error("   "))
        self.assertIn("Syntax error", self.error("2 +* 3"))
        self.assertIn("Unknown name 'x'", self.error("x + 1"))
        self.assertIn("is a function", self.error("sqrt + 1"))
        self.assertIn("Only expressions", self.error("import os"))
        self.assertIn("Only expressions", self.error("def f(): pass"))

    def test_no_steps_and_too_many(self):
        self.assertIn("at least one", run()["error"]["message"])
        self.assertIn("At most", evaluate_steps(["1"] * (safe_math.MAX_STEPS + 1), today=TODAY)["error"]["message"])

    def test_a_loop_name_does_not_leak_or_overwrite(self):
        self.assertEqual(self.value("x = 5", "[x for x in range(3)]", "x"), "5")
        self.assertIn("Unknown name 'i'", self.error("[i for i in range(3)]", "i"))


class RejectedConstructTests(_Base):
    def test_nothing_outside_the_whitelist_runs(self):
        cases = {
            "__import__('os')": "Unknown function '__import__'",
            "eval('1')": "Unknown function 'eval'",
            "open('x')": "Unknown function 'open'",
            "(1).real": "Attribute access",
            "date('2026-01-01').year": "Attribute access",
            "sqrt.__class__": "Attribute access",
            "(lambda: 1)()": "by name",
            "lambda: 1": "lambda",
            "f\"{1}\"": "f-strings",
            "{1: 2}": "Dictionaries",
            "{1, 2}": "Sets",
            "{x for x in [1]}": "list comprehensions",
            "(y := 3)": ":=",
            "sum(*[[1, 2]])": "unpacking",
            "round(**{})": "unpacking",
            "2 ^ 3": "Use ** for powers",
            "5 & 3": "'&' is not available",
            "1 << 3": "'<<' is not available",
            "~1": "'~' is not available",
            "1 in [1]": "comparisons are available",
            "'a' + 'b'": "Expected a number",
            "'ab'[0]": "Only lists can be indexed",
            "[1] * 3": "Expected a number",
            "1j": "not available",
            "None": "not available",
            "b'x'": "not available",
            "[x for x in [1] for y in [2]]": "one 'for'",
            "[a for a, b in [[1, 2]]]": "one plain name",
            "[sqrt for sqrt in [1]]": "built-in name",
        }
        for source, fragment in cases.items():
            with self.subTest(source=source):
                self.assertIn(fragment, self.error(source))

    def test_wrong_arguments_name_the_usage(self):
        self.assertIn("Usage: npv(rate, cashflows)", self.error("npv(0.1)"))
        self.assertIn("Usage: sqrt(x)", self.error("sqrt(1, 2)"))
        self.assertIn("Usage: round(x, decimals=0)", self.error("round(1, places=2)"))
        self.assertIn("Usage: today()", self.error("today(ev=1)"))


class LimitTests(_Base):
    def test_every_limit_is_a_fast_clean_error(self):
        cases = {
            "9**9**9": "too large",
            "2**100000": "too large",
            "10.0**400 * 10.0**400 * 10**3000": "too large",
            "1e9999999999": "too large",
            "factorial(1001)": "from 0 to 1000",
            "factorial(-1)": "from 0 to 1000",
            "factorial(2.5)": "whole number",
            "comb(2001, 5)": "from 0 to 2000",
            "range(1000000)": "at most 10000",
            "range(10**12)": "at most 10000",
            "[sum(range(10000)) for i in range(100)]": "too long",
            "[[j for j in range(1000)] for i in range(1000)]": "too long",
            "-" * 100 + "1": "nested too deeply",
            "+".join(["1"] * 400): "too long",
            "1 + " * 900 + "1": "at most 2000 characters",
            "round(1, 31)": "within ±30",
        }
        start = time.perf_counter()
        for source, fragment in cases.items():
            with self.subTest(source=source[:40]):
                self.assertIn(fragment, self.error(source))
        self.assertLess(time.perf_counter() - start, 5)

    def test_heavy_but_allowed_work_stays_fast(self):
        start = time.perf_counter()
        self.assertEqual(run("big = comb(2000, 1000)", "[big % (i + 7) for i in range(10000)]")["error"], None)
        self.assertEqual(run("[sqrt(i) for i in range(10000)]", "sum(range(10000))")["error"], None)
        self.assertLess(time.perf_counter() - start, 5)

    def test_arithmetic_errors(self):
        self.assertEqual(self.error("1/0"), "Division by zero.")
        self.assertEqual(self.error("1 % 0"), "Division by zero.")
        self.assertEqual(self.error("1 // 0"), "Division by zero.")
        self.assertEqual(self.error("0**-1"), "Division by zero.")
        self.assertIn("not a real number", self.error("(-8)**(1/3)"))
        self.assertIn("negative", self.error("sqrt(-1)"))
        self.assertIn("not defined", self.error("ln(0)"))
        self.assertIn("not defined", self.error("log(-1, 10)"))
        self.assertIn("not defined", self.error("asin(2)"))
        self.assertIn("outside the list", self.error("[1, 2][5]"))
        self.assertIn("Cannot compare", self.error("date('2026-01-01') < 3"))


class FunctionTests(_Base):
    def test_rounding(self):
        self.assertEqual(self.value("round(2.5)"), "3")
        self.assertEqual(self.value("round(-2.5)"), "-3")
        self.assertEqual(self.value("round(2.675, 2)"), "2.68")
        self.assertEqual(self.value("round(float(2.675), 2)"), "2.68")
        self.assertEqual(self.value("round(1234.5, -2)"), "1200")
        self.assertEqual(self.value("round(1/3, 4)"), "0.3333")
        self.assertEqual(self.value("round_even(2.5)"), "2")
        self.assertEqual(self.value("round_even(3.5)"), "4")
        self.assertEqual(self.value("floor(-2.5)"), "-3")
        self.assertEqual(self.value("ceil(2.1)"), "3")
        self.assertEqual(self.value("trunc(-2.7)"), "-2")
        self.assertEqual(self.value("abs(-3.2)"), "3.2")

    def test_the_rounding_note_only_appears_for_an_exact_half(self):
        self.assertEqual(run("round(2.5)")["notes"], [ROUND_NOTE])
        self.assertEqual(run("round(2.4)", "round(14583.333, 2)")["notes"], [])

    def test_general(self):
        self.assertEqual(self.value("min(3, 1, 2)"), "1")
        self.assertEqual(self.value("max([3, 1, 2])"), "3")
        self.assertEqual(self.value("sum([1, 2, 3.5])"), "6.5")
        self.assertEqual(self.value("sum(x**2 for x in [3, 4, 1] if x > 2)"), "25")
        self.assertEqual(self.value("len([1, 2, 3])"), "3")
        self.assertEqual(self.value("sorted([3, 1, 2], reverse=True)"), ["3", "2", "1"])
        self.assertEqual(self.value("[1, 2, 3, 4][-2:]"), ["3", "4"])
        self.assertEqual(self.value("[1, 2] + [3]"), ["1", "2", "3"])
        self.assertEqual(self.value("range(2, 8, 2)"), ["2", "4", "6"])
        self.assertEqual(self.value("comb(52, 5)"), "2598960")
        self.assertEqual(self.value("perm(5, 2)"), "20")
        self.assertEqual(self.value("gcd(12, 18)"), "6")
        self.assertEqual(self.value("lcm(4, 6)"), "12")
        self.close(self.value("log(100, 10)"), 2)
        self.close(self.value("ln(e)"), 1)
        self.close(self.value("log10(1000)"), 3)
        self.close(self.value("exp(1)"), 2.718281828)
        self.close(self.value("sin(pi / 2)"), 1)
        self.close(self.value("degrees(pi)"), 180)

    def test_long_lists_are_cut_in_the_output(self):
        result = self.result("range(250)")
        self.assertEqual((len(result["value"]), result["count"], result["shown"]), (100, 250, 100))

    def test_statistics(self):
        xs = "xs = [3, 1, 4, 1, 5, 9, 2, 6]"
        self.assertEqual(self.value(xs, "mean(xs)"), "3.875")
        self.assertEqual(self.value(xs, "median(xs)"), "3.5")
        self.assertEqual(self.value("median(5, 1, 3)"), "3")
        self.assertEqual(self.value(xs, "percentile(xs, 90)"), "6.9")
        self.assertEqual(self.value(xs, "percentile(xs, 100)"), "9")
        self.assertEqual(self.value("variance([1, 2, 3, 4])"), "1.666666666667")
        self.assertEqual(self.value("pvariance([1, 2, 3, 4])"), "1.25")
        self.close(self.value(xs, "stdev(xs)"), 2.748376)
        self.close(self.value(xs, "pstdev(xs)"), 2.570870)
        self.assertEqual(self.value("pstdev([2, 4, 4, 4, 5, 5, 7, 9])"), "2")
        self.assertIn("at least 2", self.error("stdev([1])"))
        self.assertIn("between 0 and 100", self.error("percentile([1, 2], 101)"))

    def test_finance(self):
        self.close(self.value("npv(0.08, [-1000, 300, 400, 500])"), 17.629426)
        self.close(self.value("irr([-1000, 300, 400, 500])"), 0.0889634)
        self.close(self.value("irr([-100, 110])"), 0.10)
        self.close(self.value("pmt(0.05/12, 360, 200000)"), -1073.643246)
        self.close(self.value("pmt(0, 10, 1000)"), -100)
        self.close(self.value("fv(0.05, 10, -100)"), 1257.789254)
        self.close(self.value("pv(0.05, 10, -100)"), 772.173493)
        self.close(self.value("cagr(100, 200, 5)"), 0.148698355)
        self.assertEqual(self.value("compound(1000, 0.05, 2)"), "1102.5")
        self.assertIn("negative and one positive", self.error("irr([100, 200])"))
        self.assertIn("greater than -1", self.error("npv(-1, [1])"))
        self.assertIn("positive", self.error("pmt(0.05, 0, 100)"))

    def test_finance_notes(self):
        self.assertEqual(run("npv(0.1, [-1, 2])")["notes"], [NPV_NOTE])
        self.assertEqual(run("irr([-100, 230, -132])")["notes"], [IRR_NOTE])
        self.assertEqual(run("irr([-100, 110])")["notes"], [])


class DateTests(_Base):
    def test_dates(self):
        d = 'd = date("2026-03-14")'
        self.assertEqual(self.value(d), "2026-03-14")
        self.assertEqual(self.value("date(2026, 3, 14)"), "2026-03-14")
        self.assertEqual(self.value("today()"), "2026-12-17")
        self.assertEqual(self.value(d, "add_months(d, 30)"), "2028-09-14")
        self.assertEqual(self.value(d, "add_months(d, -3)"), "2025-12-14")
        self.assertEqual(self.value(d, "add_years(d, 20)"), "2046-03-14")
        self.assertEqual(self.value(d, "add_days(d, 20)"), "2026-04-03")
        self.assertEqual(self.value(d, "d + 10"), "2026-03-24")
        self.assertEqual(self.value(d, "d - 14"), "2026-02-28")
        self.assertEqual(self.value(d, "today() - d"), "278")
        self.assertEqual(self.value(d, "days_between(d, today())"), "278")
        self.assertEqual(self.value(d, "months_between(d, today())"), "9")
        self.assertEqual(self.value(d, "months_between(today(), d)"), "-9")
        self.assertEqual(self.value(d, "weekday(d)"), "Saturday")
        self.assertEqual(self.value(d, "[year(d), month(d), day(d)]"), ["2026", "3", "14"])
        self.assertEqual(self.value(d, "d < today()"), "true")
        self.assertEqual(self.value(d, "max(d, today())"), "2026-12-17")
        self.assertEqual(self.value('add_months("2026-03-14", 1)'), "2026-04-14")

    def test_month_ends_clamp(self):
        self.assertEqual(self.value('add_months(date("2026-01-31"), 1)'), "2026-02-28")
        self.assertEqual(self.value('add_months(date("2024-01-31"), 1)'), "2024-02-29")
        self.assertEqual(self.value('add_years(date("2024-02-29"), 1)'), "2025-02-28")
        self.assertEqual(self.value('add_months(date("2026-10-31"), 4)'), "2027-02-28")
        self.assertEqual(self.value('months_between(date("2026-01-31"), date("2026-02-28"))'), "1")
        self.assertEqual(self.value('months_between(date("2026-01-15"), date("2026-02-14"))'), "0")

    def test_date_errors(self):
        self.assertIn("YYYY-MM-DD", self.error('date("14.03.2026")'))
        self.assertIn("not a valid date", self.error("date(2026, 2, 30)"))
        self.assertIn("add or subtract days", self.error('date("2026-01-01") * 2'))
        self.assertIn("out of range", self.error('add_years(date("2026-01-01"), 9000)'))
        self.assertIn("out of range", self.error('date("2026-01-01") + 10**9'))
        self.assertIn("whole number", self.error('add_days(date("2026-01-01"), 1.5)'))
