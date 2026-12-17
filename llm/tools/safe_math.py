"""A safe calculator: evaluates arithmetic steps the model writes.

``evaluate_steps(["net = 1250000 * 0.035", "net / 3"], today=...)`` parses each
step with ``ast`` and walks a whitelist of node types. It never calls ``eval``,
``exec``, ``compile`` or ``getattr``: a construct that is not listed in
``_Evaluator`` is rejected by name, and the only callables are the entries of
``FUNCTIONS``. Pure Python, no Django imports.

Numbers are exact where they can be: literals become ``int`` / ``Fraction``
(``0.1 + 0.2 == 0.3``), and ``+ - * /`` keep them exact. Roots, logs, trig and
the finance functions work in ``float``, and so does a fraction that outgrows
``MAX_BITS``; a float result is reported as ``approximate``.

Every limit below ends in a ``CalcError`` with a plain message, never a hang.
"""

from __future__ import annotations

import ast
import calendar
import datetime as dt
import math
import re
from decimal import Decimal
from fractions import Fraction

MAX_STEPS = 50
MAX_STEP_CHARS = 2_000
MAX_STEP_NODES = 500
MAX_DEPTH = 60
# Evaluated nodes plus list items a function walks, per call.
MAX_OPS = 200_000
MAX_LIST = 10_000
# Integers and the two parts of a fraction (about 3,000 digits; Python refuses
# to print an int past 4,300).
MAX_BITS = 10_000
MAX_FACTORIAL = 1_000
MAX_COMB = 2_000
MAX_LITERAL_EXPONENT = 400
MAX_ROUND_DIGITS = 30
SHOWN_DECIMALS = 12
SHOWN_LIST_ITEMS = 100
SHOWN_INT_DIGITS = 60

NPV_NOTE = "npv: the first cash flow is at t=0 (Excel's NPV puts it at t=1)."
IRR_NOTE = "irr: the cash flows change sign more than once, so more than one rate may fit."
ROUND_NOTE = "round: halves round away from zero (round_even gives banker's rounding)."

_NUMBER = (int, Fraction, float)
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_LITERAL_RE = re.compile(r"(\d*\.?\d*)(?:[eE]([+-]?\d{1,4}))?")


class CalcError(Exception):
    """A step that cannot be evaluated; the message goes to the model."""


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------

def _kind(value) -> str:
    if isinstance(value, bool):
        return "true/false value"
    if isinstance(value, _NUMBER):
        return "number"
    if isinstance(value, dt.date):
        return "date"
    if isinstance(value, list):
        return "list"
    return "text"


def _check(value):
    """Normalise a value and enforce the size limits."""
    if isinstance(value, bool):
        return value
    if isinstance(value, Fraction):
        if value.denominator == 1:
            value = value.numerator
        elif value.numerator.bit_length() > MAX_BITS or value.denominator.bit_length() > MAX_BITS:
            # Too big to carry exactly: go on approximately.
            try:
                value = float(value)
            except OverflowError:
                raise CalcError("The number is too large.") from None
    if isinstance(value, int) and value.bit_length() > MAX_BITS:
        raise CalcError("The number is too large (over about 3,000 digits).")
    if isinstance(value, float) and not math.isfinite(value):
        raise CalcError("The result is not a finite number.")
    if isinstance(value, complex):
        raise CalcError("The result is not a real number.")
    if isinstance(value, list) and len(value) > MAX_LIST:
        raise CalcError(f"A list may hold at most {MAX_LIST} items.")
    return value


def _num(value, what: str = "value"):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, _NUMBER):
        return value
    raise CalcError(f"Expected a number for {what}, got a {_kind(value)}.")


def _int(value, what: str) -> int:
    value = _num(value, what)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int):
        raise CalcError(f"{what} must be a whole number.")
    return value


def _float(value, what: str = "value") -> float:
    try:
        return float(_num(value, what))
    except OverflowError:
        raise CalcError("The number is too large for approximate arithmetic.") from None


def _date(value, what: str = "value") -> dt.date:
    if isinstance(value, dt.date):
        return value
    if isinstance(value, str):
        try:
            return dt.date.fromisoformat(value.strip())
        except ValueError:
            raise CalcError(f"'{value}' is not a date. Write dates as YYYY-MM-DD.") from None
    raise CalcError(f"Expected a date for {what}, got a {_kind(value)}.")


def _is_square(n: int) -> bool:
    return n >= 0 and math.isqrt(n) ** 2 == n


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _float_text(x: float) -> str:
    if x == 0:
        return "0"
    text = format(x, ".15g")
    if "e" in text and 1e-9 <= abs(x) < 1e21:
        text = format(Decimal(text), "f")
    return text


def _scaled_text(value: Fraction, decimals: int) -> str:
    """``value`` rounded to ``decimals`` places as a plain decimal string."""
    scaled = round(value * 10**decimals)
    sign = "-" if scaled < 0 else ""
    digits = str(abs(scaled)).rjust(decimals + 1, "0")
    whole, frac = (digits[:-decimals], digits[-decimals:]) if decimals else (digits, "")
    frac = frac.rstrip("0")
    return f"{sign}{whole}.{frac}" if frac else f"{sign}{whole}"


def _terminating_decimals(denominator: int) -> int | None:
    """Decimal places an exact fraction needs, or None when it never ends."""
    twos = fives = 0
    while denominator % 2 == 0:
        denominator //= 2
        twos += 1
    while denominator % 5 == 0:
        denominator //= 5
        fives += 1
    return max(twos, fives) if denominator == 1 else None


def render(value) -> dict:
    """The JSON fields for one result: ``value`` plus ``exact`` / ``approximate``."""
    if isinstance(value, bool):
        return {"value": "true" if value else "false"}
    if isinstance(value, int):
        text = str(value)
        if len(text.lstrip("-")) > SHOWN_INT_DIGITS:
            digits = len(text.lstrip("-"))
            lead = text.lstrip("-")[:15]
            sign = "-" if value < 0 else ""
            mantissa = f"{lead[0]}.{lead[1:]}".rstrip("0").rstrip(".")
            return {"value": f"{sign}{mantissa}e+{digits - 1}", "digits": digits, "approximate": True}
        return {"value": text}
    if isinstance(value, Fraction):
        exact = f"{value.numerator}/{value.denominator}"
        places = _terminating_decimals(value.denominator)
        if places is not None and places <= 30:
            return {"value": _scaled_text(value, places)}
        out = {"value": _scaled_text(value, SHOWN_DECIMALS)}
        if abs(value) < Fraction(1, 10**9):
            out["value"] = _float_text(float(value))
        if len(exact) <= 80:
            out["exact"] = exact
        else:
            out["approximate"] = True
        return out
    if isinstance(value, float):
        return {"value": _float_text(value), "approximate": True}
    if isinstance(value, dt.date):
        return {"value": value.isoformat()}
    if isinstance(value, list):
        shown = [render(v) for v in value[:SHOWN_LIST_ITEMS]]
        out = {"value": [r["value"] for r in shown], "count": len(value)}
        if any(r.get("approximate") for r in shown) or any(isinstance(v, float) for v in value):
            out["approximate"] = True
        if len(value) > SHOWN_LIST_ITEMS:
            out["shown"] = SHOWN_LIST_ITEMS
        return out
    return {"value": str(value)}


# ---------------------------------------------------------------------------
# Functions (the only callables). Each takes the evaluator first.
# ---------------------------------------------------------------------------

def _items(ev, args, what: str) -> list:
    """Numbers given as one list or as separate arguments."""
    values = args[0] if len(args) == 1 and isinstance(args[0], list) else list(args)
    if not values:
        raise CalcError(f"{what} needs at least one number.")
    ev.charge(len(values))
    return [_num(v, what) for v in values]


def _exact_sum(values):
    total = 0
    for v in values:
        total = _check(total + v)
    return total


def _fn_abs(ev, x):
    return abs(_num(x, "abs"))


def _extreme(pick, name):
    def fn(ev, *args):
        values = args[0] if len(args) == 1 and isinstance(args[0], list) else list(args)
        if not values:
            raise CalcError(f"{name} needs at least one value.")
        ev.charge(len(values))
        if all(isinstance(v, dt.date) for v in values):
            return pick(values)
        return pick(_num(v, name) for v in values)
    return fn


def _fn_sum(ev, *args):
    return _exact_sum(_items(ev, args, "sum"))


def _round_half_away(value: Fraction, digits: int) -> Fraction:
    scale = Fraction(10) ** digits
    scaled = abs(value) * scale
    rounded = math.floor(scaled + Fraction(1, 2))
    return (rounded if value >= 0 else -rounded) / scale


def _round_digits(digits) -> int:
    digits = _int(digits, "The number of decimals")
    if abs(digits) > MAX_ROUND_DIGITS:
        raise CalcError(f"The number of decimals must be within ±{MAX_ROUND_DIGITS}.")
    return digits


def _fn_round(ev, x, digits=0):
    x, digits = _num(x, "round"), _round_digits(digits)
    # A float is taken as it prints (2.675, not 2.67499999...), so halves behave.
    exact = Fraction(repr(x)) if isinstance(x, float) else Fraction(x)
    if (exact * Fraction(10) ** digits * 2).denominator == 1 and (exact * Fraction(10) ** digits).denominator != 1:
        ev.notes.add(ROUND_NOTE)  # an exact half: say which way it went
    rounded = _round_half_away(exact, digits)
    return float(rounded) if isinstance(x, float) else rounded


def _fn_round_even(ev, x, digits=0):
    x, digits = _num(x, "round_even"), _round_digits(digits)
    if isinstance(x, float):
        return float(round(x, digits))
    return Fraction(round(Fraction(x), digits))


def _to_int(op, name):
    def fn(ev, x):
        return op(_num(x, name))
    return fn


def _fn_float(ev, x):
    return _float(x, "float")


def _fn_sqrt(ev, x):
    x = _num(x, "sqrt")
    if x < 0:
        raise CalcError("sqrt of a negative number is not a real number.")
    if not isinstance(x, float):
        frac = Fraction(x)
        if _is_square(frac.numerator) and _is_square(frac.denominator):
            return Fraction(math.isqrt(frac.numerator), math.isqrt(frac.denominator))
    return math.sqrt(_float(x))


def _float_fn(op, name):
    def fn(ev, x):
        try:
            return op(_float(x, name))
        except ValueError:
            raise CalcError(f"{name} is not defined for that value.") from None
    return fn


def _fn_log(ev, x, base=None):
    try:
        if base is None:
            return math.log(_float(x, "log"))
        return math.log(_float(x, "log"), _float(base, "the log base"))
    except (ValueError, ZeroDivisionError):
        raise CalcError("log is not defined for those values.") from None


def _fn_factorial(ev, n):
    n = _int(n, "factorial's argument")
    if not 0 <= n <= MAX_FACTORIAL:
        raise CalcError(f"factorial takes a whole number from 0 to {MAX_FACTORIAL}.")
    return math.factorial(n)


def _counting(op, name):
    def fn(ev, n, k):
        n, k = _int(n, f"{name}'s n"), _int(k, f"{name}'s k")
        if not 0 <= n <= MAX_COMB or k < 0:
            raise CalcError(f"{name}(n, k) takes n from 0 to {MAX_COMB} and k from 0.")
        return op(n, k)
    return fn


def _fn_gcd(ev, *args):
    return math.gcd(*[_int(a, "gcd's argument") for a in args])


def _fn_lcm(ev, *args):
    return math.lcm(*[_int(a, "lcm's argument") for a in args])


def _fn_range(ev, *args):
    if not 1 <= len(args) <= 3:
        raise TypeError("range")
    span = range(*[_int(a, "range's argument") for a in args])
    if len(span) > MAX_LIST:
        raise CalcError(f"range may produce at most {MAX_LIST} numbers.")
    ev.charge(len(span))
    return list(span)


def _fn_len(ev, xs):
    if not isinstance(xs, list):
        raise CalcError("len takes a list.")
    return len(xs)


def _fn_sorted(ev, xs, reverse=False):
    if not isinstance(xs, list):
        raise CalcError("sorted takes a list.")
    ev.charge(len(xs))
    if all(isinstance(v, dt.date) for v in xs):
        return sorted(xs, reverse=bool(reverse))
    return sorted((_num(v, "sorted") for v in xs), reverse=bool(reverse))


def _fn_mean(ev, *args):
    values = _items(ev, args, "mean")
    return _exact_sum(values) / Fraction(len(values)) if not any(
        isinstance(v, float) for v in values) else math.fsum(values) / len(values)


def _fn_median(ev, *args):
    values = sorted(_items(ev, args, "median"))
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    low, high = values[mid - 1], values[mid]
    if isinstance(low, float) or isinstance(high, float):
        return (low + high) / 2
    return Fraction(low + high, 2)


def _variance(ev, args, name: str, sample: bool):
    values = _items(ev, args, name)
    n = len(values)
    if n < (2 if sample else 1):
        raise CalcError(f"{name} needs at least {2 if sample else 1} numbers.")
    divisor = n - 1 if sample else n
    total = None if any(isinstance(v, float) for v in values) else _exact_sum(values)
    if total is not None and not isinstance(total, float):
        mean = Fraction(total, n)
        squares = _exact_sum((Fraction(v) - mean) ** 2 for v in values)
        if not isinstance(squares, float):
            return Fraction(squares) / divisor
    # A float among the values, or fractions too big to carry exactly.
    floats = [_float(v) for v in values]
    mean = math.fsum(floats) / n
    return math.fsum((v - mean) ** 2 for v in floats) / divisor


def _fn_variance(ev, *args):
    return _variance(ev, args, "variance", True)


def _fn_pvariance(ev, *args):
    return _variance(ev, args, "pvariance", False)


def _fn_stdev(ev, *args):
    return _fn_sqrt(ev, _check(_variance(ev, args, "stdev", True)))


def _fn_pstdev(ev, *args):
    return _fn_sqrt(ev, _check(_variance(ev, args, "pstdev", False)))


def _fn_percentile(ev, xs, p):
    if not isinstance(xs, list) or not xs:
        raise CalcError("percentile takes a non-empty list and a percentage.")
    ev.charge(len(xs))
    values = sorted(_num(v, "percentile") for v in xs)
    p = _num(p, "the percentage")
    if not 0 <= p <= 100:
        raise CalcError("The percentage must be between 0 and 100.")
    position = (len(values) - 1) * (Fraction(p) if not isinstance(p, float) else p) / 100
    low = math.floor(position)
    if low >= len(values) - 1:
        return values[-1]
    return values[low] + (values[low + 1] - values[low]) * (position - low)


# -- finance (float) --------------------------------------------------------

def _cashflows(ev, flows, name: str) -> list[float]:
    if not isinstance(flows, list) or not flows:
        raise CalcError(f"{name} takes a non-empty list of cash flows.")
    ev.charge(len(flows))
    return [_float(v, "a cash flow") for v in flows]


def _npv(rate: float, flows: list[float]) -> float:
    return math.fsum(cf / (1.0 + rate) ** t for t, cf in enumerate(flows))


def _fn_npv(ev, rate, cashflows):
    rate = _float(rate, "the rate")
    if rate <= -1:
        raise CalcError("The rate must be greater than -1 (-100%).")
    ev.notes.add(NPV_NOTE)
    return _npv(rate, _cashflows(ev, cashflows, "npv"))


def _fn_irr(ev, cashflows):
    flows = _cashflows(ev, cashflows, "irr")
    signs = [cf > 0 for cf in flows if cf != 0]
    changes = sum(1 for a, b in zip(signs, signs[1:]) if a != b)
    if changes == 0:
        raise CalcError("irr needs at least one negative and one positive cash flow.")
    if changes > 1:
        ev.notes.add(IRR_NOTE)
    ev.charge(20 * len(flows))
    low, high = -0.999999, 1.0
    f_low = _npv(low, flows)
    while _npv(high, flows) * f_low > 0:
        high *= 10
        if high > 1e7:
            raise CalcError("No internal rate of return was found.")
    for _ in range(80):
        mid = (low + high) / 2
        if _npv(mid, flows) * f_low > 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def _annuity(ev, rate, nper):
    rate, nper = _float(rate, "the rate"), _float(nper, "the number of periods")
    if rate <= -1:
        raise CalcError("The rate must be greater than -1 (-100%).")
    if nper <= 0:
        raise CalcError("The number of periods must be positive.")
    return rate, nper, (1.0 + rate) ** nper


def _fn_pmt(ev, rate, nper, pv, fv=0):
    rate, nper, growth = _annuity(ev, rate, nper)
    pv, fv = _float(pv, "pv"), _float(fv, "fv")
    if rate == 0:
        return -(pv + fv) / nper
    return -(pv * growth + fv) * rate / (growth - 1.0)


def _fn_fv(ev, rate, nper, pmt, pv=0):
    rate, nper, growth = _annuity(ev, rate, nper)
    pmt, pv = _float(pmt, "pmt"), _float(pv, "pv")
    if rate == 0:
        return -(pv + pmt * nper)
    return -(pv * growth + pmt * (growth - 1.0) / rate)


def _fn_pv(ev, rate, nper, pmt, fv=0):
    rate, nper, growth = _annuity(ev, rate, nper)
    pmt, fv = _float(pmt, "pmt"), _float(fv, "fv")
    if rate == 0:
        return -(fv + pmt * nper)
    return -(fv + pmt * (growth - 1.0) / rate) / growth


def _fn_cagr(ev, start, end, years):
    start, end, years = _float(start, "start"), _float(end, "end"), _float(years, "years")
    if start <= 0 or end < 0 or years <= 0:
        raise CalcError("cagr needs a positive start value, a non-negative end value and positive years.")
    return (end / start) ** (1.0 / years) - 1.0


def _fn_compound(ev, principal, rate, periods):
    growth = ev.power(_check(1 + _num(rate, "the rate")), _num(periods, "the number of periods"))
    return _num(principal, "the principal") * growth


# -- dates -------------------------------------------------------------------

def _fn_date(ev, *args):
    if len(args) == 1:
        return _date(args[0], "date")
    if len(args) == 3:
        try:
            return dt.date(*[_int(a, "a date part") for a in args])
        except ValueError:
            raise CalcError("That is not a valid date.") from None
    raise TypeError("date")


def _fn_today(ev):
    return ev.today


def _shift_months(day: dt.date, months: int) -> dt.date:
    index = day.year * 12 + (day.month - 1) + months
    year, month = divmod(index, 12)
    if not dt.MINYEAR <= year <= dt.MAXYEAR:
        raise CalcError("The date is out of range.")
    return dt.date(year, month + 1, min(day.day, calendar.monthrange(year, month + 1)[1]))


def _fn_add_days(ev, day, days):
    return _date(day, "add_days") + dt.timedelta(days=_int(days, "The number of days"))


def _fn_add_months(ev, day, months):
    return _shift_months(_date(day, "add_months"), _int(months, "The number of months"))


def _fn_add_years(ev, day, years):
    return _shift_months(_date(day, "add_years"), 12 * _int(years, "The number of years"))


def _fn_days_between(ev, start, end):
    return (_date(end, "days_between") - _date(start, "days_between")).days


def _fn_months_between(ev, start, end):
    start, end = _date(start, "months_between"), _date(end, "months_between")
    if end < start:
        return -_fn_months_between(ev, end, start)
    months = (end.year - start.year) * 12 + end.month - start.month
    return months - 1 if _shift_months(start, months) > end else months


def _date_part(part):
    def fn(ev, day):
        return part(_date(day, "the date"))
    return fn


# name -> (function, usage shown in an argument error)
FUNCTIONS: dict[str, tuple] = {
    "abs": (_fn_abs, "abs(x)"),
    "min": (_extreme(min, "min"), "min(a, b, ...) or min(list)"),
    "max": (_extreme(max, "max"), "max(a, b, ...) or max(list)"),
    "sum": (_fn_sum, "sum(list)"),
    "round": (_fn_round, "round(x, decimals=0)"),
    "round_even": (_fn_round_even, "round_even(x, decimals=0)"),
    "floor": (_to_int(math.floor, "floor"), "floor(x)"),
    "ceil": (_to_int(math.ceil, "ceil"), "ceil(x)"),
    "trunc": (_to_int(math.trunc, "trunc"), "trunc(x)"),
    "float": (_fn_float, "float(x)"),
    "sqrt": (_fn_sqrt, "sqrt(x)"),
    "exp": (_float_fn(math.exp, "exp"), "exp(x)"),
    "ln": (_float_fn(math.log, "ln"), "ln(x)"),
    "log": (_fn_log, "log(x) (natural) or log(x, base)"),
    "log10": (_float_fn(math.log10, "log10"), "log10(x)"),
    "log2": (_float_fn(math.log2, "log2"), "log2(x)"),
    "sin": (_float_fn(math.sin, "sin"), "sin(radians)"),
    "cos": (_float_fn(math.cos, "cos"), "cos(radians)"),
    "tan": (_float_fn(math.tan, "tan"), "tan(radians)"),
    "asin": (_float_fn(math.asin, "asin"), "asin(x)"),
    "acos": (_float_fn(math.acos, "acos"), "acos(x)"),
    "atan": (_float_fn(math.atan, "atan"), "atan(x)"),
    "degrees": (_float_fn(math.degrees, "degrees"), "degrees(radians)"),
    "radians": (_float_fn(math.radians, "radians"), "radians(degrees)"),
    "factorial": (_fn_factorial, "factorial(n)"),
    "comb": (_counting(math.comb, "comb"), "comb(n, k)"),
    "perm": (_counting(math.perm, "perm"), "perm(n, k)"),
    "gcd": (_fn_gcd, "gcd(a, b, ...)"),
    "lcm": (_fn_lcm, "lcm(a, b, ...)"),
    "range": (_fn_range, "range(stop) or range(start, stop, step)"),
    "len": (_fn_len, "len(list)"),
    "sorted": (_fn_sorted, "sorted(list, reverse=False)"),
    "mean": (_fn_mean, "mean(list)"),
    "median": (_fn_median, "median(list)"),
    "variance": (_fn_variance, "variance(list) (sample)"),
    "pvariance": (_fn_pvariance, "pvariance(list) (population)"),
    "stdev": (_fn_stdev, "stdev(list) (sample)"),
    "pstdev": (_fn_pstdev, "pstdev(list) (population)"),
    "percentile": (_fn_percentile, "percentile(list, p) with p from 0 to 100"),
    "npv": (_fn_npv, "npv(rate, cashflows), first cash flow at t=0"),
    "irr": (_fn_irr, "irr(cashflows)"),
    "pmt": (_fn_pmt, "pmt(rate, nper, pv, fv=0)"),
    "fv": (_fn_fv, "fv(rate, nper, pmt, pv=0)"),
    "pv": (_fn_pv, "pv(rate, nper, pmt, fv=0)"),
    "cagr": (_fn_cagr, "cagr(start, end, years)"),
    "compound": (_fn_compound, "compound(principal, rate, periods)"),
    "date": (_fn_date, 'date("YYYY-MM-DD") or date(year, month, day)'),
    "today": (_fn_today, "today()"),
    "add_days": (_fn_add_days, "add_days(date, days)"),
    "add_months": (_fn_add_months, "add_months(date, months)"),
    "add_years": (_fn_add_years, "add_years(date, years)"),
    "days_between": (_fn_days_between, "days_between(start, end)"),
    "months_between": (_fn_months_between, "months_between(start, end)"),
    "year": (_date_part(lambda d: d.year), "year(date)"),
    "month": (_date_part(lambda d: d.month), "month(date)"),
    "day": (_date_part(lambda d: d.day), "day(date)"),
    "weekday": (_date_part(lambda d: _WEEKDAYS[d.weekday()]), "weekday(date)"),
}

CONSTANTS = {"pi": math.pi, "e": math.e}

_REJECTED = {
    ast.Attribute: "Attribute access (a.b) is not available.",
    ast.Lambda: "lambda is not available.",
    ast.JoinedStr: "f-strings are not available.",
    ast.Dict: "Dictionaries are not available.",
    ast.Set: "Sets are not available.",
    ast.Starred: "The * unpacking operator is not available.",
    ast.NamedExpr: "The := operator is not available. Use a separate step: name = expression.",
    ast.Await: "await is not available.",
    ast.Yield: "yield is not available.",
    ast.DictComp: "Only list comprehensions are available.",
    ast.SetComp: "Only list comprehensions are available.",
}

_BIN_HINTS = {
    ast.BitXor: "'^' is not a power operator here. Use ** for powers.",
    ast.BitAnd: "'&' is not available. Use 'and'.",
    ast.BitOr: "'|' is not available. Use 'or'.",
    ast.LShift: "'<<' is not available.",
    ast.RShift: "'>>' is not available.",
    ast.MatMult: "'@' is not available.",
}


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class _Evaluator:
    def __init__(self, today: dt.date):
        self.today = today
        self.names: dict[str, object] = {}
        self.notes: set[str] = set()
        self.ops = 0
        self.depth = 0
        self.source = ""

    def charge(self, amount: int = 1) -> None:
        self.ops += amount
        if self.ops > MAX_OPS:
            raise CalcError("The calculation is too long. Split it up or use smaller lists.")

    # -- one step ------------------------------------------------------------

    def run_step(self, source: str) -> tuple[str | None, object]:
        """Evaluate ``name = expr`` or ``expr``; returns ``(name, value)``."""
        if not isinstance(source, str) or not source.strip():
            raise CalcError("The step is empty.")
        source = source.strip()
        if len(source) > MAX_STEP_CHARS:
            raise CalcError(f"A step may be at most {MAX_STEP_CHARS} characters.")
        try:
            tree = ast.parse(source, mode="exec")
        except SyntaxError as exc:
            raise CalcError(f"Syntax error: {exc.msg}.") from None
        except (ValueError, RecursionError, MemoryError):
            raise CalcError("The step could not be read.") from None
        if sum(1 for _ in ast.walk(tree)) > MAX_STEP_NODES:
            raise CalcError("The step is too long. Split it into several steps.")
        if len(tree.body) != 1:
            raise CalcError("Write one expression or one 'name = expression' per step.")
        statement = tree.body[0]
        name = None
        if isinstance(statement, ast.Assign):
            if len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
                raise CalcError("Assign to one plain name: name = expression.")
            name = statement.targets[0].id
            self._check_new_name(name)
            expression = statement.value
        elif isinstance(statement, ast.Expr):
            expression = statement.value
        elif isinstance(statement, ast.AugAssign):
            raise CalcError("'+=' and similar are not available. Write: name = name + value.")
        else:
            raise CalcError("Only expressions and 'name = expression' are available.")
        self.source, self.depth = source, 0
        value = self._eval(expression)
        if name is not None:
            self.names[name] = value
        return name, value

    @staticmethod
    def _check_new_name(name: str) -> None:
        if name in FUNCTIONS or name in CONSTANTS:
            raise CalcError(f"'{name}' is a built-in name. Pick another name.")
        if name.startswith("_"):
            raise CalcError("Names may not start with an underscore.")

    # -- nodes ---------------------------------------------------------------

    def _eval(self, node):
        self.charge()
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise CalcError("The expression is nested too deeply. Split it into steps.")
        try:
            handler = self._HANDLERS.get(type(node))
            if handler is None:
                raise CalcError(_REJECTED.get(type(node), f"{type(node).__name__} is not available."))
            return _check(handler(self, node))
        finally:
            self.depth -= 1

    def _constant(self, node: ast.Constant):
        value = node.value
        if isinstance(value, (bool, str)):
            return value
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            text = (ast.get_source_segment(self.source, node) or "").replace("_", "")
            match = _LITERAL_RE.fullmatch(text)
            if match and match.group(1) not in ("", ".") and abs(int(match.group(2) or 0)) <= MAX_LITERAL_EXPONENT:
                return Fraction(text)
            if not math.isfinite(value):
                raise CalcError("The number is too large.")
            return Fraction(repr(value))
        raise CalcError("That kind of value is not available.")

    def _name(self, node: ast.Name):
        if node.id in self.names:
            return self.names[node.id]
        if node.id in CONSTANTS:
            return CONSTANTS[node.id]
        if node.id in FUNCTIONS:
            raise CalcError(f"'{node.id}' is a function. Call it: {FUNCTIONS[node.id][1]}.")
        raise CalcError(f"Unknown name '{node.id}'. Define it in an earlier step.")

    def _unary(self, node: ast.UnaryOp):
        operand = self._eval(node.operand)
        if isinstance(node.op, ast.Not):
            return not operand
        if isinstance(node.op, ast.USub):
            return -_num(operand, "the operand of '-'")
        if isinstance(node.op, ast.UAdd):
            return _num(operand, "the operand of '+'")
        raise CalcError("'~' is not available.")

    def _binary(self, node: ast.BinOp):
        hint = _BIN_HINTS.get(type(node.op))
        if hint:
            raise CalcError(hint)
        left, right = self._eval(node.left), self._eval(node.right)
        op = type(node.op)
        if isinstance(left, dt.date) or isinstance(right, dt.date):
            return self._date_arithmetic(op, left, right)
        if op is ast.Add and isinstance(left, list) and isinstance(right, list):
            return left + right
        left, right = _num(left, "the left side"), _num(right, "the right side")
        if op is ast.Add:
            return left + right
        if op is ast.Sub:
            return left - right
        if op is ast.Mult:
            return left * right
        if op is ast.Pow:
            return self.power(left, right)
        if right == 0:
            raise CalcError("Division by zero.")
        if op is ast.Div:
            if isinstance(left, float) or isinstance(right, float):
                return left / right
            return Fraction(left) / Fraction(right)
        if op is ast.FloorDiv:
            return left // right
        if op is ast.Mod:
            return left % right
        raise CalcError("That operator is not available.")

    @staticmethod
    def _date_arithmetic(op, left, right):
        try:
            if op is ast.Sub and isinstance(left, dt.date) and isinstance(right, dt.date):
                return (left - right).days
            if op is ast.Add and isinstance(left, dt.date):
                return left + dt.timedelta(days=_int(right, "The number of days"))
            if op is ast.Add and isinstance(right, dt.date):
                return right + dt.timedelta(days=_int(left, "The number of days"))
            if op is ast.Sub and isinstance(left, dt.date):
                return left - dt.timedelta(days=_int(right, "The number of days"))
        except OverflowError:
            raise CalcError("The date is out of range.") from None
        raise CalcError("With dates you can add or subtract days, or subtract two dates.")

    def power(self, base, exponent):
        """``base ** exponent``: exact while it stays small, else a float."""
        if isinstance(exponent, Fraction) or isinstance(base, float) or isinstance(exponent, float):
            return self._float_power(base, exponent)
        if base == 0 and exponent < 0:
            raise CalcError("Division by zero.")
        frac = Fraction(base)
        size = max(frac.numerator.bit_length(), frac.denominator.bit_length())
        if size * abs(exponent) > MAX_BITS:
            return self._float_power(base, exponent)
        return frac ** exponent

    @staticmethod
    def _float_power(base, exponent):
        try:
            result = _float(base) ** _float(exponent)
        except ZeroDivisionError:
            raise CalcError("Division by zero.") from None
        except OverflowError:
            raise CalcError("The result is too large.") from None
        if isinstance(result, complex):
            raise CalcError("A negative number to a fractional power is not a real number.")
        return result

    def _compare(self, node: ast.Compare):
        left = self._eval(node.left)
        for op, comparator in zip(node.ops, node.comparators):
            right = self._eval(comparator)
            try:
                if isinstance(op, ast.Eq):
                    ok = left == right
                elif isinstance(op, ast.NotEq):
                    ok = left != right
                elif isinstance(op, ast.Lt):
                    ok = left < right
                elif isinstance(op, ast.LtE):
                    ok = left <= right
                elif isinstance(op, ast.Gt):
                    ok = left > right
                elif isinstance(op, ast.GtE):
                    ok = left >= right
                else:
                    raise CalcError("Only == != < <= > >= comparisons are available.")
            except TypeError:
                raise CalcError(f"Cannot compare a {_kind(left)} with a {_kind(right)}.") from None
            if not ok:
                return False
            left = right
        return True

    def _bool(self, node: ast.BoolOp):
        value = None
        for operand in node.values:
            value = self._eval(operand)
            if isinstance(node.op, ast.And) and not value:
                return value
            if isinstance(node.op, ast.Or) and value:
                return value
        return value

    def _if(self, node: ast.IfExp):
        return self._eval(node.body) if self._eval(node.test) else self._eval(node.orelse)

    def _call(self, node: ast.Call):
        if not isinstance(node.func, ast.Name):
            raise CalcError("Only the built-in functions can be called, by name.")
        entry = FUNCTIONS.get(node.func.id)
        if entry is None:
            raise CalcError(f"Unknown function '{node.func.id}'.")
        function, usage = entry
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            raise CalcError("The * and ** unpacking operators are not available.")
        args = [self._eval(a) for a in node.args]
        kwargs = {k.arg: self._eval(k.value) for k in node.keywords}
        try:
            return function(self, *args, **kwargs)
        except TypeError:
            raise CalcError(f"Wrong arguments for {node.func.id}. Usage: {usage}.") from None

    def _list(self, node):
        if len(node.elts) > MAX_LIST:
            raise CalcError(f"A list may hold at most {MAX_LIST} items.")
        return [self._eval(e) for e in node.elts]

    def _subscript(self, node: ast.Subscript):
        target = self._eval(node.value)
        if not isinstance(target, list):
            raise CalcError("Only lists can be indexed.")
        if isinstance(node.slice, ast.Slice):
            parts = [
                None if part is None else _int(self._eval(part), "A slice bound")
                for part in (node.slice.lower, node.slice.upper, node.slice.step)
            ]
            if parts[2] == 0:
                raise CalcError("A slice step cannot be zero.")
            return target[slice(*parts)]
        index = _int(self._eval(node.slice), "A list index")
        try:
            return target[index]
        except IndexError:
            raise CalcError(f"Index {index} is outside the list ({len(target)} items).") from None

    def _comprehension(self, node):
        if len(node.generators) != 1:
            raise CalcError("A comprehension may have one 'for'.")
        generator = node.generators[0]
        if generator.is_async or not isinstance(generator.target, ast.Name):
            raise CalcError("A comprehension loops over one plain name: [x * 2 for x in values].")
        variable = generator.target.id
        self._check_new_name(variable)
        items = self._eval(generator.iter)
        if not isinstance(items, list):
            raise CalcError("A comprehension loops over a list or range(...).")
        missing = object()
        previous = self.names.get(variable, missing)
        out = []
        try:
            for item in items:
                self.names[variable] = item
                if all(self._eval(test) for test in generator.ifs):
                    out.append(self._eval(node.elt))
        finally:
            if previous is missing:
                self.names.pop(variable, None)
            else:
                self.names[variable] = previous
        return out

    _HANDLERS = {
        ast.Constant: _constant,
        ast.Name: _name,
        ast.UnaryOp: _unary,
        ast.BinOp: _binary,
        ast.Compare: _compare,
        ast.BoolOp: _bool,
        ast.IfExp: _if,
        ast.Call: _call,
        ast.List: _list,
        ast.Tuple: _list,
        ast.Subscript: _subscript,
        ast.ListComp: _comprehension,
        ast.GeneratorExp: _comprehension,
    }


def evaluate_steps(steps: list[str], *, today: dt.date) -> dict:
    """Evaluate the steps in order; stop at the first one that fails.

    Returns ``{"results": [...], "error": None | {"step": n, "message": ...},
    "notes": [...]}``; ``step`` counts from 1. Each result is ``{"name"?,
    "expression", "value", "exact"?, "approximate"?}`` (see ``render``).
    """
    results: list[dict] = []
    if not isinstance(steps, list) or not steps:
        return {"results": results, "error": {"step": 1, "message": "Give at least one step."}, "notes": []}
    if len(steps) > MAX_STEPS:
        return {"results": results, "notes": [],
                "error": {"step": 1, "message": f"At most {MAX_STEPS} steps per call."}}
    evaluator = _Evaluator(today)
    error = None
    for number, source in enumerate(steps, start=1):
        try:
            name, value = evaluator.run_step(source)
            entry = {"expression": source.strip(), **render(value)}
        except CalcError as exc:
            error = {"step": number, "message": str(exc)}
        except ZeroDivisionError:
            error = {"step": number, "message": "Division by zero."}
        except (ArithmeticError, ValueError, TypeError, RecursionError, MemoryError):
            error = {"step": number, "message": "The step could not be calculated."}
        if error:
            break
        if name:
            entry = {"name": name, **entry}
        results.append(entry)
    return {"results": results, "error": error, "notes": sorted(evaluator.notes)}


__all__ = ["CalcError", "FUNCTIONS", "evaluate_steps", "render"]
