"""Public investment appraisal in exact rational arithmetic.

NPV, the benefit-cost ratio, simple and discounted payback, and the IRR are
re-derived by ``verify_appraisal`` with no solver import. A budgeted selection
is the NPV-maximising subset of projects whose year-0 costs fit the budget: a
binary program per project, solved by the certified MILP and checked from that
MILP's recorded reports, the same way ``cli.verify_documents`` checks a budget.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from clara_core import canonical
from clara_core.lp.schema import InputError
from clara_core.milp.schema import build_milp_result, checker_inputs_from_json, milp_report_from_json

INPUT_SCHEMA_VERSION = "clara.core.appraisal/0"
RESULT_SCHEMA_VERSION = "clara.core.appraisal.result/0"
# A certified IRR bracket is at most this wide. Recorded on the result: it is the knob that
# decides where an irrational root's endpoints fall.
IRR_WIDTH = Fraction(1, 10**9)
# Trial division for the rational-root theorem. Larger coefficients fall through to isolation
# plus an exact zero test of the simplest fraction in the bracket.
_RRT_CAP = 10**12
_POINTS = (Fraction(1, 100), Fraction(2, 100))  # ±1 and ±2 percentage points
_SHIFTS = (Fraction(1, 10), Fraction(1, 5))  # ±10% and ±20%
_MULTIPLE = "multiple or none"


@dataclass(frozen=True)
class _Project:
    id: str
    benefits: tuple[Fraction, ...]
    costs: tuple[Fraction, ...]

    @property
    def nets(self) -> tuple[Fraction, ...]:
        return tuple(b - c for b, c in zip(self.benefits, self.costs))


@dataclass(frozen=True)
class _Input:
    rate: Fraction
    projects: tuple[_Project, ...]
    select: bool
    budget: Fraction | None
    points: tuple[Fraction, ...]
    benefit_shifts: tuple[Fraction, ...]
    cost_shifts: tuple[Fraction, ...]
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


def _ident(v: Any, where: str) -> str:
    if not isinstance(v, str) or not v:
        raise InputError(f"{where}: expected a non-empty string")
    return v


def _series(obj: dict, key: str, where: str) -> tuple[Fraction, ...]:
    raw = obj.get(key)
    if not isinstance(raw, list) or not raw:
        raise InputError(f"{where}.{key}: expected a non-empty list")
    out = []
    for i, v in enumerate(raw):
        try:
            out.append(canonical.parse_number(v))
        except (TypeError, ValueError, ZeroDivisionError) as e:
            raise InputError(f"{where}.{key}[{i}]: {e}") from None
    return tuple(out)


def _positives(raw: Any, where: str, default: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    if raw is None:
        return default
    if not isinstance(raw, list) or not raw:
        raise InputError(f"{where}: expected a non-empty list")
    out = []
    for i, v in enumerate(raw):
        try:
            q = canonical.parse_number(v)
        except (TypeError, ValueError, ZeroDivisionError) as e:
            raise InputError(f"{where}[{i}]: {e}") from None
        if q <= 0:
            raise InputError(f"{where}[{i}]: must be > 0")
        out.append(q)
    if len(set(out)) != len(out):
        raise InputError(f"{where}: duplicate")
    return tuple(sorted(out))


def parse_appraisal(doc: Any) -> _Input:
    if not isinstance(doc, dict):
        raise InputError("input: expected an object")
    if doc.get("schema_version") != INPUT_SCHEMA_VERSION:
        raise InputError(f"input.schema_version: expected {INPUT_SCHEMA_VERSION!r}")
    _keys(doc, "input", {"schema_version", "discount_rate", "projects"},
          {"budget", "select", "sensitivity", "comment"})
    if "comment" in doc:
        c = doc["comment"]
        if not (isinstance(c, str) or (isinstance(c, list) and all(isinstance(s, str) for s in c))):
            raise InputError("input.comment: expected a string or a list of strings")
    rate = _num(doc, "discount_rate", "input")
    if rate <= -1:
        raise InputError("input.discount_rate: must be > -1")
    select = doc.get("select", False)
    if not isinstance(select, bool):
        raise InputError("input.select: expected a boolean")
    budget = _num(doc, "budget", "input") if "budget" in doc else None
    if select and budget is None:
        raise InputError("input: select requires budget")
    if budget is not None and not select:
        raise InputError("input.budget: requires select")
    if not isinstance(doc["projects"], list) or not doc["projects"]:
        raise InputError("input.projects: expected a non-empty list")
    projects = []
    seen: set[str] = set()
    for k, p in enumerate(doc["projects"]):
        where = f"input.projects[{k}]"
        _keys(p, where, {"id", "benefits", "costs"}, set())
        pid = _ident(p["id"], f"{where}.id")
        if pid in seen:
            raise InputError(f"{where}.id: duplicate {pid!r}")
        seen.add(pid)
        benefits, costs = _series(p, "benefits", where), _series(p, "costs", where)
        if len(benefits) != len(costs):
            raise InputError(f"{where}: benefits and costs differ in length")
        if select and costs[0] < 0:
            raise InputError(f"{where}.costs[0]: year-0 cost must be >= 0 to select")
        projects.append(_Project(pid, benefits, costs))
    sens = doc.get("sensitivity", {})
    if sens is None:
        sens = {}
    if not isinstance(sens, dict):
        raise InputError("input.sensitivity: expected an object")
    _keys(sens, "input.sensitivity", set(), {"rate_points", "benefit_shifts", "cost_shifts"})
    points = _positives(sens.get("rate_points"), "input.sensitivity.rate_points", _POINTS)
    b_shifts = _positives(sens.get("benefit_shifts"), "input.sensitivity.benefit_shifts", _SHIFTS)
    c_shifts = _positives(sens.get("cost_shifts"), "input.sensitivity.cost_shifts", _SHIFTS)
    return _Input(rate, tuple(projects), select, budget, points, b_shifts, c_shifts, canonical.sha256(doc))


def _pv(flows: tuple[Fraction, ...] | list[Fraction], rate: Fraction) -> Fraction | None:
    """Present value at ``rate``. ``None`` when ``1 + rate <= 0`` (the discount factor is undefined)."""
    if rate <= -1:
        return None
    step = 1 / (1 + rate)
    disc = Fraction(1)
    acc = Fraction(0)
    for v in flows:
        acc += v * disc
        disc *= step
    return acc


def _payback(flows: list[Fraction]) -> int | None:
    """Earliest year index at which the cumulative flow is >= 0, or ``None`` if it never is."""
    cum = Fraction(0)
    for t, v in enumerate(flows):
        cum += v
        if cum >= 0:
            return t
    return None


def _sign_changes(nets: tuple[Fraction, ...]) -> int:
    """Descartes: sign changes of the net-flow sequence, zeros skipped."""
    last = 0
    changes = 0
    for v in nets:
        s = (v > 0) - (v < 0)
        if s == 0:
            continue
        if last and s != last:
            changes += 1
        last = s
    return changes


def _poly(nets: tuple[Fraction, ...]) -> list[Fraction]:
    """``P(x) = sum_t net_t x^{T-t}``. ``NPV(r) = P(1+r) / (1+r)^T`` for ``1+r > 0``, so the signs agree."""
    degree = len(nets) - 1
    return [nets[degree - k] for k in range(degree + 1)]


def _eval(coeffs: list[Fraction], x: Fraction) -> Fraction:
    acc = Fraction(0)
    for a in reversed(coeffs):
        acc = acc * x + a
    return acc


def _divisors(n: int) -> list[int]:
    n = abs(n)
    out = []
    i = 1
    while i * i <= n:
        if n % i == 0:
            out.append(i)
            if i * i != n:
                out.append(n // i)
        i += 1
    return out


def _rational_positive_root(coeffs: list[Fraction]) -> Fraction | None:
    """The positive rational root, if the rational-root theorem can list the candidates.

    ``None`` means not found: either there is no positive rational root, or a coefficient
    is past ``_RRT_CAP`` and the caller must test the isolated bracket instead.
    """
    m = next(i for i, a in enumerate(coeffs) if a)
    reduced = coeffs[m:]
    den = 1
    for c in reduced:
        den = math.lcm(den, c.denominator)
    ints = [c.numerator * (den // c.denominator) for c in reduced]
    g = 0
    for a in ints:
        g = math.gcd(g, abs(a))
    ints = [a // g for a in ints]
    const, lead = ints[0], ints[-1]
    if const == 0 or abs(const) > _RRT_CAP or abs(lead) > _RRT_CAP:
        return None
    for p in _divisors(const):
        for q in _divisors(lead):
            if math.gcd(p, q) != 1:
                continue
            x = Fraction(p, q)
            if _eval(coeffs, x) == 0:
                return x
    return None


def _cauchy(coeffs: list[Fraction]) -> Fraction:
    d = max(i for i, a in enumerate(coeffs) if a)
    lead = abs(coeffs[d])
    return max(Fraction(1), sum((abs(coeffs[k]) for k in range(d)), Fraction(0)) / lead)


def _lower(coeffs: list[Fraction]) -> Fraction:
    """A positive point at which the lowest term still dominates, so ``P`` has its limiting sign."""
    m = next(i for i, a in enumerate(coeffs) if a)
    rest = sum((abs(coeffs[k]) for k in range(m + 1, len(coeffs))), Fraction(0))
    return min(Fraction(1), abs(coeffs[m]) / (2 * rest))


def _simplest(lo: Fraction, hi: Fraction) -> Fraction | None:
    """Fraction of least positive denominator in the open interval, or ``None`` if the walk does not land."""
    if lo < 0 < hi:
        return Fraction(0)
    left_n, left_d, right_n, right_d = 0, 1, 1, 0
    for _ in range(4096):
        mid = Fraction(left_n + right_n, left_d + right_d)
        if mid <= lo:
            left_n, left_d = mid.numerator, mid.denominator
        elif mid >= hi:
            right_n, right_d = mid.numerator, mid.denominator
        else:
            return mid
    return None


def _isolate(coeffs: list[Fraction]) -> tuple[Fraction, None] | tuple[None, tuple[Fraction, Fraction]]:
    """Unique positive root of ``P`` as ``(x, None)`` when it is rational, else ``(None, (lo, hi))``."""
    found = _rational_positive_root(coeffs)
    if found is not None:
        return found, None
    lo, hi = _lower(coeffs), _cauchy(coeffs)
    if lo >= hi:
        hi = lo + 1
    plo, phi = _eval(coeffs, lo), _eval(coeffs, hi)
    if plo == 0:
        return lo, None
    if phi == 0:
        return hi, None
    for _ in range(64):
        if plo * phi < 0:
            break
        hi *= 2
        phi = _eval(coeffs, hi)
        if phi == 0:
            return hi, None
    else:
        raise InputError("irr: no sign-changing bracket for a single sign change")
    for _ in range(256):
        if hi - lo <= IRR_WIDTH:
            break
        mid = (lo + hi) / 2
        pm = _eval(coeffs, mid)
        if pm == 0:
            return mid, None
        if plo * pm < 0:
            hi, phi = mid, pm
        else:
            lo, plo = mid, pm
    else:
        raise InputError("irr: bracket did not converge")
    simple = _simplest(lo, hi)
    if simple is not None and _eval(coeffs, simple) == 0:
        return simple, None
    return None, (lo, hi)


def _irr(nets: tuple[Fraction, ...]) -> dict[str, Any]:
    changes = _sign_changes(nets)
    if changes != 1 or all(v == 0 for v in nets):
        return {"sign_changes": changes, "irr_unique": False, "irr": None, "irr_bracket": None,
                "irr_verdict": _MULTIPLE}
    coeffs = _poly(nets)
    if all(a == 0 for a in coeffs):
        return {"sign_changes": changes, "irr_unique": False, "irr": None, "irr_bracket": None,
                "irr_verdict": _MULTIPLE}
    exact, bracket = _isolate(coeffs)
    if exact is not None:
        return {"sign_changes": changes, "irr_unique": True, "irr": exact - 1, "irr_bracket": None,
                "irr_verdict": "unique"}
    assert bracket is not None
    lo, hi = bracket
    return {"sign_changes": changes, "irr_unique": True, "irr": None,
            "irr_bracket": {"lo": lo - 1, "hi": hi - 1}, "irr_verdict": "unique"}


def _npv_parts(p: _Project, rate: Fraction) -> tuple[Fraction | None, Fraction | None, Fraction | None]:
    pv_b = _pv(p.benefits, rate)
    pv_c = _pv(p.costs, rate)
    if pv_b is None or pv_c is None:
        return None, None, None
    return pv_b - pv_c, pv_b, pv_c


def _project_result(p: _Project, rate: Fraction) -> dict[str, Any]:
    npv, pv_b, pv_c = _npv_parts(p, rate)
    assert npv is not None and pv_b is not None and pv_c is not None
    disc_flows = []
    disc = Fraction(1)
    step = 1 / (1 + rate)
    for net in p.nets:
        disc_flows.append(net * disc)
        disc *= step
    irr = _irr(p.nets)
    return {
        "id": p.id,
        "npv": npv,
        "pv_benefits": pv_b,
        "pv_costs": pv_c,
        "bcr": None if pv_c == 0 else pv_b / pv_c,
        "simple_payback": _payback(list(p.nets)),
        "discounted_payback": _payback(disc_flows),
        **irr,
    }


def _scaled(p: _Project, benefit: Fraction | None, cost: Fraction | None) -> _Project:
    b = p.benefits if benefit is None else tuple(v * benefit for v in p.benefits)
    c = p.costs if cost is None else tuple(v * cost for v in p.costs)
    return _Project(p.id, b, c)


def _sensitivity(inp: _Input) -> list[dict[str, Any]]:
    rows = []
    for p in inp.projects:
        rate_rows = []
        for point in inp.points:
            for delta in (-point, point):
                r = inp.rate + delta
                value, _, _ = _npv_parts(p, r)
                rate_rows.append({"delta": delta, "rate": r, "npv": value})
        rate_rows.sort(key=lambda row: row["delta"])
        benefit_rows = []
        for shift in inp.benefit_shifts:
            for scale in (1 - shift, 1 + shift):
                value, _, _ = _npv_parts(_scaled(p, scale, None), inp.rate)
                benefit_rows.append({"scale": scale, "npv": value})
        benefit_rows.sort(key=lambda row: row["scale"])
        cost_rows = []
        for shift in inp.cost_shifts:
            for scale in (1 - shift, 1 + shift):
                value, _, _ = _npv_parts(_scaled(p, None, scale), inp.rate)
                cost_rows.append({"scale": scale, "npv": value})
        cost_rows.sort(key=lambda row: row["scale"])
        rows.append({"id": p.id, "rate": rate_rows, "benefits": benefit_rows, "costs": cost_rows})
    return rows


def _selection_budget(inp: _Input, projects: list[dict[str, Any]]) -> dict[str, Any]:
    assert inp.budget is not None
    return {
        "schema_version": "clara.core.lp.budget/1",
        "budget": canonical.fraction_str(inp.budget),
        "programs": [
            {"id": p.id, "kind": "binary", "benefit": canonical.fraction_str(row["npv"]),
             "cost": canonical.fraction_str(p.costs[0])}
            for p, row in zip(inp.projects, projects)
        ],
    }


def _selection_from_milp(inp: _Input, milp: dict[str, Any]) -> dict[str, Any]:
    xs = milp.get("x_exact")
    ids = [p.id for p in inp.projects]
    binary = isinstance(xs, list) and len(xs) == len(ids) and all(x == 0 or x == 1 for x in xs)
    selected = [pid for pid, x in zip(ids, xs) if x == 1] if binary else []
    spent = sum((p.costs[0] for p, x in zip(inp.projects, xs) if x == 1), Fraction(0)) if binary else None
    proven = milp.get("status") == "proven_optimal" and bool((milp.get("certificate") or {}).get("verified")) and binary
    return {
        "budget": inp.budget,
        "selected": selected,
        "objective": milp.get("incumbent_value") if binary else None,
        "spent": spent,
        "status": milp.get("status"),
        "proven": proven,
        "milp": milp,
    }


def _certificate(selection: dict[str, Any] | None) -> dict[str, Any]:
    if selection is None:
        return {"method": "exact", "verified": True, "reason": None, "irr_width_max": IRR_WIDTH}
    if selection["proven"]:
        return {"method": "exact", "verified": True, "reason": None, "irr_width_max": IRR_WIDTH}
    return {"method": "exact", "verified": False,
            "reason": f"selection {selection['status']}", "irr_width_max": IRR_WIDTH}


def _document(inp: _Input, projects: list[dict[str, Any]], sensitivity: list[dict[str, Any]],
              selection: dict[str, Any] | None) -> dict[str, Any]:
    cert = _certificate(selection)
    body: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "problem_class": "appraisal",
        "input_sha256": inp.sha256,
        "discount_rate": inp.rate,
        "projects": projects,
        "sensitivity": sensitivity,
        "selection": None if selection is None else {k: v for k, v in selection.items() if k != "proven"},
        "certificate": cert,
    }
    return canonical.with_hashes(body)


def _solve_selection(budget_doc: dict[str, Any]) -> dict[str, Any]:
    # Imported here so verify_appraisal, which never calls this, does not load the solver.
    from clara_core.lp.solve import solve_document

    return solve_document(budget_doc)


def appraise(doc: Any) -> dict[str, Any]:
    inp = parse_appraisal(doc)
    projects = [_project_result(p, inp.rate) for p in inp.projects]
    sensitivity = _sensitivity(inp)
    selection = None
    if inp.select:
        milp = _solve_selection(_selection_budget(inp, projects))
        selection = _selection_from_milp(inp, milp)
    return _document(inp, projects, sensitivity, selection)


def _irr_defect(p: _Project, row: Any) -> str | None:
    """Opposite-sign and exact-root checks on the submitted IRR, independent of the rebuild."""
    if not isinstance(row, dict):
        return "project row malformed"
    try:
        changes = _sign_changes(p.nets)
        if bool(row.get("irr_unique")) != (changes == 1) or (changes != 1 and row.get("irr_verdict") != _MULTIPLE):
            return f"{p.id}: irr verdict"
        bracket = row.get("irr_bracket")
        exact = row.get("irr")
        if changes != 1:
            if bracket is not None or exact is not None:
                return f"{p.id}: irr reported without a single sign change"
            return None
        if exact is not None:
            rate = canonical.parse_number(exact) if isinstance(exact, str) else Fraction(exact)
            value = _pv(p.nets, rate)
            if value != 0:
                return f"{p.id}: irr is not a root"
            return None
        if not isinstance(bracket, dict):
            return f"{p.id}: irr bracket missing"
        lo = canonical.parse_number(bracket["lo"]) if isinstance(bracket["lo"], str) else Fraction(bracket["lo"])
        hi = canonical.parse_number(bracket["hi"]) if isinstance(bracket["hi"], str) else Fraction(bracket["hi"])
    except (TypeError, ValueError, KeyError, ZeroDivisionError):
        return f"{p.id}: irr malformed"
    if not (hi > lo and hi - lo <= IRR_WIDTH):
        return f"{p.id}: irr bracket width"
    lo_v, hi_v = _pv(p.nets, lo), _pv(p.nets, hi)
    if lo_v is None or hi_v is None or lo_v == 0 or hi_v == 0 or (lo_v > 0) == (hi_v > 0):
        return f"{p.id}: irr bracket signs"
    return None


def _rebuild_milp(inp: _Input, projects: list[dict[str, Any]], submitted: Any) -> dict[str, Any]:
    if not isinstance(submitted, dict):
        raise InputError("result.selection.milp: malformed")
    from clara_core.lp.schema import parse_budget

    budget = parse_budget(_selection_budget(inp, projects))
    bb, trees = checker_inputs_from_json(submitted)
    report, sweep = milp_report_from_json(submitted)
    return build_milp_result(budget, report, sweep, bb=bb, trees=trees).to_json()


def verify_appraisal(doc: Any, out: Any) -> dict[str, Any]:
    """Re-derive every figure. The IRR bracket must change sign and be at most ``IRR_WIDTH`` wide.

    A selection is re-certified from the MILP reports stored on the result. No solver is imported.
    """
    inp = parse_appraisal(doc)
    if not isinstance(out, dict):
        raise InputError("result: expected an object")
    projects = [_project_result(p, inp.rate) for p in inp.projects]
    defects = [d for p, row in zip(inp.projects, out.get("projects") or []) if (d := _irr_defect(p, row))]
    if len(out.get("projects") or []) != len(inp.projects):
        defects.append("project count")
    selection = None
    if inp.select:
        block = out.get("selection")
        milp = block.get("milp") if isinstance(block, dict) else None
        try:
            selection = _selection_from_milp(inp, _rebuild_milp(inp, projects, milp))
        except (InputError, ValueError, KeyError, TypeError) as e:
            defects.append(f"selection: {e}")
            selection = {"budget": inp.budget, "selected": [], "objective": None, "spent": None,
                         "status": None, "proven": False, "milp": milp}
    rebuilt = _document(inp, projects, _sensitivity(inp), selection)
    mismatch = sorted(k for k in set(rebuilt) | set(out) if canonical.dumps(rebuilt.get(k)) != canonical.dumps(out.get(k)))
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
        "irr_defects": defects,
        "reason": reason,
        "input_sha256": inp.sha256,
    }
