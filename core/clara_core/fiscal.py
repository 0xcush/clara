"""Public-debt dynamics in exact rational arithmetic.

The law of motion is the identity used for the IMF market-access debt
sustainability analysis (Staff Guidance Note for Public Debt Sustainability
Analysis in Market-Access Countries, 9 May 2013,
https://www.imf.org/external/np/pp/eng/2013/050913.pdf):

    d_t = d_{t-1} * (1 + i_t) / ((1 + pi_t) * (1 + g_t)) - pb_t + sfa_t

``d`` is the debt-to-GDP ratio, ``i`` the nominal effective interest rate,
``pi`` GDP-deflator inflation, ``g`` real GDP growth, ``pb`` the primary
balance over GDP and ``sfa`` the stock-flow adjustment over GDP. The
debt-stabilising primary balance in a year is the ``pb`` that holds
``d_t = d_{t-1}`` given that year's ``i``, ``pi``, ``g`` and ``sfa``.

The scenario table is the baseline plus four shocks: lower growth, a higher
interest rate, a lower primary balance, and the three together. The sizes
are inputs (the usual calibration is one standard deviation of growth, 200
basis points of interest and one percentage point of the primary balance)
and are added to every projection year. The initial debt stock is not shocked.

The change in ``d`` splits into five contributions that sum to it with no
remainder. With ``den = (1 + pi) * (1 + g)``:

    interest        =  d_{t-1} * i / den
    growth          = -d_{t-1} * g / (1 + g)
    inflation       = -d_{t-1} * pi / den
    primary_balance = -pb
    sfa             =  sfa

because ``i/den - g/(1+g) - pi/den = ((1+i)/den - 1)``, the exact factor in
the law of motion. The inflation-growth cross term ``pi*g`` sits in that
factor; dropping it would leave a remainder. ``verify_fiscal`` re-derives
every figure from the input and checks the five contributions against the
change. No solver is imported.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from clara_core import canonical

INPUT_SCHEMA_VERSION = "clara.core.fiscal/0"
RESULT_SCHEMA_VERSION = "clara.core.fiscal.result/0"
IDENTITY = "d_t = d_{t-1}*(1+i_t)/((1+pi_t)*(1+g_t)) - pb_t + sfa_t"
SHOCK_APPLICATION = "additive on every projection year"
_CONTRIBUTIONS = ("interest", "growth", "inflation", "primary_balance", "sfa")
# (scenario name, shock names applied). Baseline first, then the standard set.
_SCENARIOS = (
    ("baseline", ()),
    ("growth", ("growth",)),
    ("interest", ("interest",)),
    ("primary_balance", ("primary_balance",)),
    ("combined", ("growth", "interest", "primary_balance")),
)


class InputError(ValueError):
    pass


@dataclass(frozen=True)
class _Year:
    year: Fraction
    i: Fraction
    pi: Fraction
    g: Fraction
    pb: Fraction
    sfa: Fraction


@dataclass(frozen=True)
class _Shocks:
    growth: Fraction
    interest: Fraction
    primary_balance: Fraction


@dataclass(frozen=True)
class _Input:
    initial_year: Fraction
    initial_debt: Fraction
    years: tuple[_Year, ...]
    shocks: _Shocks
    sha256: str


def _keys(obj: Any, where: str, required: set[str], optional: set[str]) -> None:
    if not isinstance(obj, dict):
        raise InputError(f"{where}: expected an object")
    missing = required - obj.keys()
    extra = obj.keys() - required - optional
    if missing:
        raise InputError(f"{where}: missing {sorted(missing)}")
    if extra:
        raise InputError(f"{where}: unknown {sorted(extra)}")


def _num(obj: dict, key: str, where: str) -> Fraction:
    try:
        return canonical.parse_number(obj[key])
    except (TypeError, ValueError, ZeroDivisionError) as e:
        raise InputError(f"{where}.{key}: {e}") from None


def _year_num(obj: dict, key: str, where: str) -> Fraction:
    q = _num(obj, key, where)
    if q.denominator != 1:
        raise InputError(f"{where}.{key}: expected an integer year")
    return q


def parse_fiscal(doc: Any) -> _Input:
    if not isinstance(doc, dict):
        raise InputError("input: expected an object")
    if doc.get("schema_version") != INPUT_SCHEMA_VERSION:
        raise InputError(f"input.schema_version: expected {INPUT_SCHEMA_VERSION!r}")
    _keys(doc, "input", {"schema_version", "initial", "years", "shocks"}, {"comment"})
    if "comment" in doc:
        c = doc["comment"]
        if not (isinstance(c, str) or (isinstance(c, list) and all(isinstance(s, str) for s in c))):
            raise InputError("input.comment: expected a string or a list of strings")
    initial = doc["initial"]
    _keys(initial, "input.initial", {"year", "debt"}, set())
    initial_year = _year_num(initial, "year", "input.initial")
    initial_debt = _num(initial, "debt", "input.initial")

    raw_years = doc["years"]
    if not isinstance(raw_years, list) or not raw_years:
        raise InputError("input.years: expected a non-empty list")
    years = []
    prev = initial_year
    for k, row in enumerate(raw_years):
        where = f"input.years[{k}]"
        _keys(row, where, {"year", "interest", "inflation", "growth", "primary_balance", "sfa"}, set())
        year = _year_num(row, "year", where)
        if year != prev + 1:
            raise InputError(f"{where}.year: expected {prev + 1}, the next calendar year")
        years.append(_Year(
            year,
            _num(row, "interest", where),
            _num(row, "inflation", where),
            _num(row, "growth", where),
            _num(row, "primary_balance", where),
            _num(row, "sfa", where),
        ))
        prev = year

    shocks = doc["shocks"]
    _keys(shocks, "input.shocks", {"growth", "interest", "primary_balance"}, set())
    return _Input(
        initial_year,
        initial_debt,
        tuple(years),
        _Shocks(
            _num(shocks, "growth", "input.shocks"),
            _num(shocks, "interest", "input.shocks"),
            _num(shocks, "primary_balance", "input.shocks"),
        ),
        canonical.sha256(doc),
    )


def _shocked(year: _Year, names: tuple[str, ...], shocks: _Shocks):
    i = year.i + (shocks.interest if "interest" in names else 0)
    g = year.g + (shocks.growth if "growth" in names else 0)
    pb = year.pb + (shocks.primary_balance if "primary_balance" in names else 0)
    return i, year.pi, g, pb, year.sfa


def _applied(names: tuple[str, ...], shocks: _Shocks) -> dict[str, Fraction]:
    return {
        "growth": shocks.growth if "growth" in names else Fraction(0),
        "interest": shocks.interest if "interest" in names else Fraction(0),
        "primary_balance": shocks.primary_balance if "primary_balance" in names else Fraction(0),
    }


def _step(where: str, year: Fraction, d_prev: Fraction, i: Fraction, pi: Fraction, g: Fraction,
          pb: Fraction, sfa: Fraction) -> dict[str, Any]:
    den_pi = 1 + pi
    den_g = 1 + g
    if den_pi == 0 or den_g == 0:
        raise InputError(f"{where}: 1+inflation and 1+growth must be nonzero")
    den = den_pi * den_g
    interest = d_prev * i / den
    growth = -d_prev * g / den_g
    inflation = -d_prev * pi / den
    debt = d_prev * (1 + i) / den - pb + sfa
    return {
        "year": year,
        "debt_previous": d_prev,
        "debt": debt,
        "change": debt - d_prev,
        "stabilising_primary_balance": d_prev * (1 + i) / den + sfa - d_prev,
        "contributions": {
            "interest": interest,
            "growth": growth,
            "inflation": inflation,
            "primary_balance": -pb,
            "sfa": sfa,
        },
    }


def _peak(path: list[dict[str, Any]]) -> dict[str, Any]:
    """Earliest year at which debt attains its maximum. A later tie does not move it."""
    best = path[0]
    for point in path[1:]:
        if point["debt"] > best["debt"]:
            best = point
    return {"year": best["year"], "debt": best["debt"]}


def _run(inp: _Input, name: str, names: tuple[str, ...]):
    debt = inp.initial_debt
    rows = []
    path = [{"year": inp.initial_year, "debt": debt}]
    for year in inp.years:
        i, pi, g, pb, sfa = _shocked(year, names, inp.shocks)
        row = _step(f"scenario {name} year {year.year}", year.year, debt, i, pi, g, pb, sfa)
        rows.append(row)
        path.append({"year": year.year, "debt": row["debt"]})
        debt = row["debt"]
    return rows, path, _peak(path)


def _scenario(inp: _Input, name: str, names: tuple[str, ...]):
    rows, path, peak = _run(inp, name, names)
    table = {"name": name, "shocks": _applied(names, inp.shocks), "path": path, "peak": peak}
    return rows, peak, table


def _document(inp: _Input) -> dict[str, Any]:
    # The detailed path is the baseline. The table repeats it, then the four shocks.
    rows, peak, baseline = _scenario(inp, *_SCENARIOS[0])
    scenarios = [baseline]
    for name, names in _SCENARIOS[1:]:
        scenarios.append(_scenario(inp, name, names)[2])
    return canonical.with_hashes({
        "schema_version": RESULT_SCHEMA_VERSION,
        "problem_class": "fiscal",
        "input_sha256": inp.sha256,
        "initial": {"year": inp.initial_year, "debt": inp.initial_debt},
        "years": rows,
        "peak": peak,
        "scenarios": scenarios,
        "certificate": {
            "method": "exact",
            "verified": True,
            "reason": None,
            "identity": IDENTITY,
            "shock_application": SHOCK_APPLICATION,
        },
    })


def fiscal(doc: Any) -> dict[str, Any]:
    """Project debt and the standard shock table from a fiscal input document."""
    return _document(parse_fiscal(doc))


def _as_fraction(v: Any) -> Fraction | None:
    if isinstance(v, Fraction):
        return v
    try:
        return canonical.parse_number(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _decomposition_defects(out: dict) -> list[str]:
    """The five contributions and the reported change, checked on the submitted result."""
    initial = out.get("initial")
    years = out.get("years")
    if not isinstance(initial, dict) or not isinstance(years, list) or not years:
        return ["years"]
    defects = []
    previous = _as_fraction(initial.get("debt"))
    if previous is None:
        return ["initial.debt"]
    for k, row in enumerate(years):
        where = f"years[{k}]"
        if not isinstance(row, dict):
            defects.append(where)
            continue
        contrib = row.get("contributions")
        if not isinstance(contrib, dict) or set(contrib) != set(_CONTRIBUTIONS):
            defects.append(f"{where}.contributions")
            continue
        parts = {name: _as_fraction(contrib.get(name)) for name in _CONTRIBUTIONS}
        debt_prev = _as_fraction(row.get("debt_previous"))
        debt = _as_fraction(row.get("debt"))
        change = _as_fraction(row.get("change"))
        if debt_prev is None or debt is None or change is None or any(v is None for v in parts.values()):
            defects.append(f"{where}: malformed number")
            continue
        if debt_prev != previous:
            defects.append(f"{where}.debt_previous")
        got = sum(parts.values(), start=Fraction(0))
        if got != change:
            defects.append(f"{where}: contributions sum to {got}, change is {change}")
        if change != debt - debt_prev:
            defects.append(f"{where}: change is not debt minus debt_previous")
        previous = debt
    return defects


def verify_fiscal(doc: Any, out: Any) -> dict[str, Any]:
    """Re-derive every figure from the input. Contribution sums are checked on the submitted result."""
    inp = parse_fiscal(doc)
    if not isinstance(out, dict):
        raise InputError("result: expected an object")
    defects = _decomposition_defects(out)
    rebuilt = _document(inp)
    mismatch = sorted(
        k for k in set(rebuilt) | set(out) if canonical.dumps(rebuilt.get(k)) != canonical.dumps(out.get(k))
    )
    verified = bool(rebuilt["certificate"]["verified"]) and not mismatch and not defects
    reason = rebuilt["certificate"]["reason"]
    if defects:
        reason = "; ".join(defects)
    elif mismatch:
        reason = "mismatch: " + ", ".join(mismatch)
    return {
        "verified": verified,
        "status": "verified" if verified else "rejected",
        "mismatch": mismatch,
        "decomposition_defects": defects,
        "reason": reason,
        "input_sha256": inp.sha256,
    }
