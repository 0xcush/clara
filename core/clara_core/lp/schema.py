"""Budget-allocation input, its lowering to the general LP form, and the LP result record.

JSON documents are described by ``core/schemas/budget_input.schema.json``,
``core/schemas/lp_result.schema.json`` and ``core/schemas/milp_result.schema.json``.
Every number is a string. Inputs with integer or binary programs are MILPs and
produce a MILP result (``clara_core.milp.schema``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any

from clara_core import canonical, tradeoff
from clara_core.lp.certify import BASIS_STATUSES, DEFAULT_EXACT_LIMIT, DEFAULT_TOL, Problem, Solution, certify
from clara_core.lp.sensitivity import RANGING_KEYS, lp_sensitivity

INPUT_SCHEMA_VERSION = "clara.core.lp.budget/1"
INPUT_SCHEMA_VERSIONS = ("clara.core.lp.budget/0", INPUT_SCHEMA_VERSION)
RESULT_SCHEMA_VERSION = "clara.core.lp.result/2"

STATUSES = ("optimal", "infeasible", "error")
KINDS = ("continuous", "integer", "binary")


class InputError(ValueError):
    pass


@dataclass(frozen=True)
class Program:
    id: str
    benefit: Fraction
    cost: Fraction
    lo: Fraction
    hi: Fraction | None  # None is unbounded
    kind: str = "continuous"


@dataclass(frozen=True)
class Group:
    id: str
    programs: tuple[str, ...]
    cap: Fraction | None
    floor: Fraction | None


@dataclass(frozen=True)
class BudgetInput:
    budget: Fraction
    programs: tuple[Program, ...]
    groups: tuple[Group, ...]
    sha256: str
    budget_sweep: tuple[Fraction, ...] | None = None

    @property
    def integer(self) -> tuple[bool, ...]:
        return tuple(p.kind != "continuous" for p in self.programs)

    @property
    def is_milp(self) -> bool:
        return any(self.integer)

    def with_budget(self, budget: Fraction) -> "BudgetInput":
        return replace(self, budget=budget, budget_sweep=None)

    def lower(self) -> tuple[Problem, tuple[str, ...]]:
        """General form ``min -benefit^T x``; rows: budget, then each group's cap and floor in input order."""
        n = len(self.programs)
        idx = {p.id: j for j, p in enumerate(self.programs)}
        cost = [p.cost for p in self.programs]
        zero = Fraction(0)
        rows: list[tuple[Fraction, ...]] = [tuple(cost)]
        rhs = [self.budget]
        labels = ["budget"]
        for g in self.groups:
            members = {idx[pid] for pid in g.programs}
            coeffs = tuple(cost[j] if j in members else zero for j in range(n))
            if g.cap is not None:
                rows.append(coeffs)
                rhs.append(g.cap)
                labels.append(f"cap:{g.id}")
            if g.floor is not None:
                rows.append(tuple(-v for v in coeffs))
                rhs.append(-g.floor)
                labels.append(f"floor:{g.id}")
        problem = Problem(
            c=tuple(-p.benefit for p in self.programs),
            a_ub=tuple(rows),
            b_ub=tuple(rhs),
            a_eq=(),
            b_eq=(),
            lower=tuple(p.lo for p in self.programs),
            upper=tuple(p.hi for p in self.programs),
        )
        return problem, tuple(labels)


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


def parse_budget(doc: Any) -> BudgetInput:
    """Version 0 documents are accepted unchanged; version 1 adds program ``kind`` and ``budget_sweep``."""
    if not isinstance(doc, dict):
        raise InputError("input: expected an object")
    version = doc.get("schema_version")
    if version not in INPUT_SCHEMA_VERSIONS:
        raise InputError(f"input.schema_version: expected one of {list(INPUT_SCHEMA_VERSIONS)}")
    v1 = version == INPUT_SCHEMA_VERSION
    _keys(doc, "input", {"schema_version", "budget", "programs"},
          {"groups", "comment"} | ({"budget_sweep"} if v1 else set()))
    if "comment" in doc:
        c = doc["comment"]
        if not (isinstance(c, str) or (isinstance(c, list) and all(isinstance(s, str) for s in c))):
            raise InputError("input.comment: expected a string or a list of strings")
    budget = _num(doc, "budget", "input")

    if not isinstance(doc["programs"], list) or not doc["programs"]:
        raise InputError("input.programs: expected a non-empty list")
    programs = []
    seen: set[str] = set()
    for k, p in enumerate(doc["programs"]):
        where = f"input.programs[{k}]"
        _keys(p, where, {"id", "benefit", "cost"}, {"lo", "hi"} | ({"kind"} if v1 else set()))
        pid = _ident(p["id"], f"{where}.id")
        if pid in seen:
            raise InputError(f"{where}.id: duplicate {pid!r}")
        seen.add(pid)
        kind = p.get("kind", "continuous")
        if kind not in KINDS:
            raise InputError(f"{where}.kind: expected one of {list(KINDS)}")
        lo = _num(p, "lo", where) if "lo" in p else Fraction(0)
        hi = None if p.get("hi") is None else _num(p, "hi", where)
        if kind == "binary":
            # Go/no-go: the whole project at its fixed cost, or nothing.
            if ("lo" in p and lo != 0) or ("hi" in p and hi != 1):
                raise InputError(f"{where}: a binary program has lo 0 and hi 1")
            lo, hi = Fraction(0), Fraction(1)
        if kind == "integer" and (lo.denominator != 1 or (hi is not None and hi.denominator != 1)):
            raise InputError(f"{where}: an integer program needs integral lo and hi")
        cost = _num(p, "cost", where)
        if cost < 0:
            raise InputError(f"{where}.cost: must be >= 0")
        if hi is not None and hi < lo:
            raise InputError(f"{where}: hi < lo")
        programs.append(Program(pid, _num(p, "benefit", where), cost, lo, hi, kind))

    groups = []
    gseen: set[str] = set()
    for k, g in enumerate(doc.get("groups", [])):
        where = f"input.groups[{k}]"
        _keys(g, where, {"id", "programs"}, {"cap", "floor"})
        gid = _ident(g["id"], f"{where}.id")
        if gid in gseen:
            raise InputError(f"{where}.id: duplicate {gid!r}")
        gseen.add(gid)
        if not isinstance(g["programs"], list) or not g["programs"]:
            raise InputError(f"{where}.programs: expected a non-empty list")
        members = tuple(_ident(v, f"{where}.programs") for v in g["programs"])
        if len(set(members)) != len(members) or not set(members) <= seen:
            raise InputError(f"{where}.programs: duplicate or unknown program id")
        cap = None if g.get("cap") is None else _num(g, "cap", where)
        floor = None if g.get("floor") is None else _num(g, "floor", where)
        if cap is None and floor is None:
            raise InputError(f"{where}: needs a cap, a floor or both")
        groups.append(Group(gid, members, cap, floor))

    sweep = None
    if "budget_sweep" in doc:
        raw = doc["budget_sweep"]
        if not isinstance(raw, list) or not raw:
            raise InputError("input.budget_sweep: expected a non-empty list")
        values = []
        for k, v in enumerate(raw):
            try:
                values.append(canonical.parse_number(v))
            except (TypeError, ValueError, ZeroDivisionError) as e:
                raise InputError(f"input.budget_sweep[{k}]: {e}") from None
        if len(set(values)) != len(values):
            raise InputError("input.budget_sweep: duplicate budget")
        sweep = tuple(sorted(values))

    return BudgetInput(budget, tuple(programs), tuple(groups), canonical.sha256(doc), sweep)


@dataclass(frozen=True)
class SolverReport:
    """Everything in a result that comes from the solver; the rest is derived from it and the input."""

    name: str
    version: str
    options: dict[str, str]
    model_status: str
    solution: Solution
    ranging: dict[str, list[float | None]] | None = None


@dataclass(frozen=True)
class Result:
    input_sha256: str
    solver: dict[str, Any]
    status: str
    model_status: str
    programs: tuple[str, ...]
    rows: tuple[str, ...]
    x: tuple[str, ...] | None
    objective: str | None
    objective_exact: Fraction | None
    row_duals: tuple[str, ...] | None
    reduced_costs: tuple[str, ...] | None
    col_basis: tuple[str, ...] | None
    row_basis: tuple[str, ...] | None
    farkas_ray: tuple[str, ...] | None
    certificate: dict[str, Any]
    sensitivity: dict[str, Any] | None
    solver_ranging: dict[str, Any] | None
    tradeoff: dict[str, Any] | None
    schema_version: str = field(default=RESULT_SCHEMA_VERSION)
    sense: str = field(default="max")

    def to_json(self) -> dict[str, Any]:
        return canonical.with_hashes({
            "schema_version": self.schema_version,
            "problem_class": "lp",
            "input_sha256": self.input_sha256,
            "solver": self.solver,
            "status": self.status,
            "model_status": self.model_status,
            "sense": self.sense,
            "programs": list(self.programs),
            "rows": list(self.rows),
            "x": _list(self.x),
            "objective": self.objective,
            "objective_exact": self.objective_exact,
            "row_duals": _list(self.row_duals),
            "reduced_costs": _list(self.reduced_costs),
            "col_basis": _list(self.col_basis),
            "row_basis": _list(self.row_basis),
            "farkas_ray": _list(self.farkas_ray),
            "certificate": self.certificate,
            "sensitivity": self.sensitivity,
            "solver_ranging": self.solver_ranging,
            "tradeoff": self.tradeoff,
        })


def _list(v):
    return None if v is None else list(v)


def _floats(v) -> tuple[str, ...] | None:
    return None if v is None else tuple(canonical.float_str(f) for f in v)


def ranging_to_json(ranging: dict | None) -> dict | None:
    if ranging is None:
        return None
    return {k: [None if v is None else canonical.float_str(v) for v in ranging[k]] for k in RANGING_KEYS}


def ranging_from_json(obj: Any) -> dict | None:
    if obj is None:
        return None
    if not isinstance(obj, dict) or set(obj) != set(RANGING_KEYS):
        raise InputError("result.solver_ranging: malformed")
    try:
        return {k: [None if v is None else canonical.parse_float(v) for v in obj[k]] for k in RANGING_KEYS}
    except (TypeError, ValueError) as e:
        raise InputError(f"result.solver_ranging: {e}") from None


def solution_to_json(sol: Solution, model_status: str | None = None) -> dict[str, Any]:
    """A nested solver report. ``outcome`` avoids the word the MILP result reserves for proven optimality."""
    out = {
        "outcome": {"optimal": "solved"}.get(sol.status, sol.status),
        "x": _list(_floats(sol.x)),
        "row_duals": _list(_floats(sol.row_duals)),
        "reduced_costs": _list(_floats(sol.reduced_costs)),
        "col_basis": _list(sol.col_basis),
        "row_basis": _list(sol.row_basis),
        "farkas_ray": _list(_floats(sol.farkas_ray)),
    }
    if model_status is not None:
        out["model_status"] = model_status
    return out


def solution_from_json(obj: Any, where: str) -> Solution:
    if not isinstance(obj, dict) or obj.get("outcome") not in ("solved", "infeasible", "error"):
        raise InputError(f"{where}: malformed")
    return Solution(
        status={"solved": "optimal"}.get(obj["outcome"], obj["outcome"]),
        x=_parse_floats(obj, "x", where),
        row_duals=_parse_floats(obj, "row_duals", where),
        reduced_costs=_parse_floats(obj, "reduced_costs", where),
        col_basis=_parse_statuses(obj, "col_basis", where),
        row_basis=_parse_statuses(obj, "row_basis", where),
        farkas_ray=_parse_floats(obj, "farkas_ray", where),
    )


def _parse_floats(obj: dict, key: str, where: str):
    v = obj.get(key)
    if v is None:
        return None
    if not isinstance(v, list):
        raise InputError(f"{where}.{key}: expected a list")
    try:
        return tuple(canonical.parse_float(s) for s in v)
    except ValueError as e:
        raise InputError(f"{where}.{key}: {e}") from None


def _parse_statuses(obj: dict, key: str, where: str):
    v = obj.get(key)
    if v is None:
        return None
    if not isinstance(v, list) or not all(s in BASIS_STATUSES for s in v):
        raise InputError(f"{where}.{key}: malformed")
    return tuple(v)


def build_result(
    inp: BudgetInput,
    report: SolverReport,
    sweep: tuple[SolverReport, ...] | None = None,
    *,
    tol: Fraction = DEFAULT_TOL,
    exact_limit: int = DEFAULT_EXACT_LIMIT,
) -> Result:
    """``sweep`` holds one report per ``inp.budget_sweep`` value, in ascending budget order."""
    problem, labels = inp.lower()
    sol = report.solution
    cert = certify(problem, sol, tol=tol, exact_limit=exact_limit)
    objective = None
    if sol.x is not None:
        # Benefit at the reported x, in exact arithmetic, then rounded once; re-derivable by a verifier.
        value = sum((p.benefit * Fraction(float(v)) for p, v in zip(inp.programs, sol.x)), Fraction(0))
        objective = canonical.float_str(float(value))
    objective_exact = None
    if cert["mode"] == "exact" and cert["exact"] is not None and cert["exact"]["passed"]:
        objective_exact = -cert["exact"]["primal_objective"]
    return Result(
        input_sha256=inp.sha256,
        solver={"name": report.name, "version": report.version, "options": dict(report.options)},
        status=sol.status,
        model_status=report.model_status,
        programs=tuple(p.id for p in inp.programs),
        rows=labels,
        x=_floats(sol.x),
        objective=objective,
        objective_exact=objective_exact,
        row_duals=_floats(sol.row_duals),
        reduced_costs=_floats(sol.reduced_costs),
        col_basis=None if sol.col_basis is None else tuple(sol.col_basis),
        row_basis=None if sol.row_basis is None else tuple(sol.row_basis),
        farkas_ray=_floats(sol.farkas_ray),
        certificate=cert,
        sensitivity=lp_sensitivity(problem, labels, sol, cert, report.ranging, tol=tol),
        solver_ranging=ranging_to_json(report.ranging),
        tradeoff=_lp_tradeoff(inp, problem, sol, cert, sweep, tol=tol, exact_limit=exact_limit),
    )


def _lp_tradeoff(inp, problem, sol, cert, sweep, *, tol, exact_limit):
    if inp.budget_sweep is None:
        return None
    if sweep is None or len(sweep) != len(inp.budget_sweep):
        raise InputError("budget sweep: one solver report per budget is required")
    points, anchors = [], [(inp.budget, problem, sol, cert)]
    for b, rep in zip(inp.budget_sweep, sweep):
        p_b, _ = inp.with_budget(b).lower()
        c_b = certify(p_b, rep.solution, tol=tol, exact_limit=exact_limit)
        points.append(tradeoff.lp_point(b, rep.solution, c_b, solution_to_json(rep.solution, rep.model_status)))
        anchors.append((b, p_b, rep.solution, c_b))
    lo = min(inp.budget_sweep[0], inp.budget)
    hi = max(inp.budget_sweep[-1], inp.budget)
    return {"points": points, "breakpoints": tradeoff.lp_breakpoints(anchors, lo, hi)}


def report_from_json(out: Any) -> tuple[SolverReport, tuple[SolverReport, ...] | None]:
    """The solver-reported part of a result document, as the solver produced it, and its sweep reports."""
    if not isinstance(out, dict):
        raise InputError("result: expected an object")
    if out.get("schema_version") != RESULT_SCHEMA_VERSION:
        raise InputError(f"result.schema_version: expected {RESULT_SCHEMA_VERSION!r}")
    if out.get("status") not in STATUSES:
        raise InputError("result.status: unknown")
    solver = _solver_block(out)
    sol = Solution(
        status=out["status"],
        x=_parse_floats(out, "x", "result"),
        row_duals=_parse_floats(out, "row_duals", "result"),
        reduced_costs=_parse_floats(out, "reduced_costs", "result"),
        col_basis=_parse_statuses(out, "col_basis", "result"),
        row_basis=_parse_statuses(out, "row_basis", "result"),
        farkas_ray=_parse_floats(out, "farkas_ray", "result"),
    )
    report = SolverReport(
        name=str(solver.get("name")),
        version=str(solver.get("version")),
        options={str(k): str(v) for k, v in solver["options"].items()},
        model_status=str(out.get("model_status")),
        solution=sol,
        ranging=ranging_from_json(out.get("solver_ranging")),
    )
    sweep = None
    tr = out.get("tradeoff")
    if tr is not None:
        if not isinstance(tr, dict) or not isinstance(tr.get("points"), list):
            raise InputError("result.tradeoff: malformed")
        sweep = []
        for k, pt in enumerate(tr["points"]):
            rep = pt.get("report") if isinstance(pt, dict) else None
            where = f"result.tradeoff.points[{k}].report"
            sweep.append(replace(report, solution=solution_from_json(rep, where),
                                 model_status=str(rep.get("model_status")), ranging=None))
        sweep = tuple(sweep)
    return report, sweep


def _solver_block(out: dict) -> dict:
    solver = out.get("solver")
    if not isinstance(solver, dict) or not isinstance(solver.get("options"), dict):
        raise InputError("result.solver: malformed")
    return solver
