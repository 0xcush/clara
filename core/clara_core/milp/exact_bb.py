"""Exact branch-and-bound over the integer columns, and an independent check of its tree.

Checker-side: imports fractions, the standard library and other checker modules
only (enforced by a test). The search solves node LPs with ``lp/simplex.py``; the
tree check re-derives every node from ``lp/basis.py`` and ``certify.farkas_check``
and never calls the simplex.

Everything is in the checker's minimisation form ``min c^T x``. The search starts
from the verified incumbent's objective (or none) and visits nodes depth first,
down child first. At each node, in this order:

- node LP infeasible: ``pruned_infeasible``, with an exact Farkas ray;
- LP bound ``>=`` the best objective so far: ``pruned_bound`` (no strictly
  better point below);
- LP vertex integral on every integer column: ``integral``; it becomes the best
  point if strictly better;
- otherwise ``branched`` on the lowest-index integer column ``j`` with a
  fractional value ``v``: the down child gets ``x_j <= floor(v)``, the up child
  ``x_j >= floor(v) + 1``.

The two children partition the integer points of the parent, so when the tree
verifies, no integer point beats the final best objective: each leaf is empty
(Farkas), bounded below by a value no smaller than a best objective that only
decreases, or attains its own LP optimum at an integer point.

Tree (``TREE_FORMAT``; ``schemas/bb_tree.schema.json``): ``nodes`` in visit order,
each with the fields of ``NODE_FIELDS``. A solved node carries its LP's optimal
basis in the extended form of ``lp/basis.py``; the check rebuilds the node's
bounds from the path, factorises that basis exactly, requires it to be primal
and dual feasible, and recomputes the bound, the vertex and the decision above.
Any node whose recorded fields differ from the recomputed ones rejects the tree.

Limits: at most ``max_integer_columns`` integer columns, ``n + m <= exact_limit``,
``node_cap`` nodes and ``node_pivot_cap`` simplex iterations per node LP (the last
is recorded in the tree's ``rules``). ``completed`` means proven in exact
arithmetic within those limits. A search that hits one is ``skipped`` with the
reason: the answer is then HiGHS's plus the LP certificates, and no
branch-and-bound proof is claimed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Sequence

from clara_core import canonical
from clara_core.lp import simplex
from clara_core.lp.basis import BasisError, ExactBasis
from clara_core.lp.certify import Problem, farkas_check

TREE_FORMAT = "clara.core.milp.bb_tree/1"
RULES = {
    "order": "depth_first_down_first",
    "branching": "lowest_index_fractional",
    "prune": "bound_ge_best",
}
# The tree's ``rules`` are RULES plus the per-node pivot cap the search ran under (``rules_for``).
TREE_FIELDS = ("format", "rules", "start_objective", "nodes")
NODE_FIELDS = ("id", "parent", "side", "lp", "bound", "basis", "farkas", "outcome", "branch_column", "branch_value",
               "x")
SIDES = ("root", "down", "up")
LP_OUTCOMES = ("solved", "infeasible")
OUTCOMES = ("branched", "pruned_infeasible", "pruned_bound", "integral")
EXTENDED_STATUSES = ("basic", "lower", "upper", "zero")

DEFAULT_NODE_CAP = 20_000
DEFAULT_MAX_INTEGER_COLUMNS = 30
DEFAULT_NODE_PIVOT_CAP = 10_000


@dataclass(frozen=True)
class Settings:
    enabled: bool = True
    node_cap: int = DEFAULT_NODE_CAP
    max_integer_columns: int = DEFAULT_MAX_INTEGER_COLUMNS
    node_pivot_cap: int = DEFAULT_NODE_PIVOT_CAP  # simplex iterations per node LP

    def to_json(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "node_cap": self.node_cap, "max_integer_columns": self.max_integer_columns,
                "node_pivot_cap": self.node_pivot_cap}

    @classmethod
    def from_json(cls, obj: Any) -> "Settings":
        if not isinstance(obj, dict) or not isinstance(obj.get("enabled"), bool):
            raise ValueError("exact_bb settings: malformed")
        try:
            cap = int(canonical.parse_number(obj["node_cap"]))
            cols = int(canonical.parse_number(obj["max_integer_columns"]))
            pivots = int(canonical.parse_number(obj["node_pivot_cap"]))
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"exact_bb settings: {e}") from None
        if cap < 1 or cols < 0 or pivots < 1:
            raise ValueError("exact_bb settings: out of range")
        return cls(obj["enabled"], cap, cols, pivots)


def rules_for(pivot_cap: int) -> dict[str, str]:
    return {**RULES, "node_pivot_cap": str(pivot_cap)}


class _Stop(Exception):
    pass


def _q(v: Fraction) -> str:
    return canonical.fraction_str(Fraction(v))


def _node_problem(p: Problem, lo: Sequence[Fraction | None], up: Sequence[Fraction | None]) -> Problem:
    return replace(p, lower=tuple(lo), upper=tuple(up))


def _first_fractional(x: Sequence[Fraction], integer: Sequence[bool]) -> int | None:
    return next((j for j, (v, is_int) in enumerate(zip(x, integer)) if is_int and v.denominator != 1), None)


def _floor(v: Fraction) -> Fraction:
    return Fraction(v.numerator // v.denominator)


def _children(lo, up, j: int, v: Fraction):
    """Pushed so that the down child is popped first."""
    k = _floor(v)
    down_up = list(up)
    down_up[j] = k
    up_lo = list(lo)
    up_lo[j] = k + 1
    return [("up", up_lo, list(up)), ("down", list(lo), down_up)]


def _blank(pos: int, parent: int | None, side: str) -> dict[str, Any]:
    node = dict.fromkeys(NODE_FIELDS)
    node.update({"id": str(pos), "parent": None if parent is None else str(parent), "side": side})
    return node


def search(p: Problem, integer: Sequence[bool], start: Fraction | None, node_cap: int,
           pivot_cap: int = DEFAULT_NODE_PIVOT_CAP) -> dict[str, Any]:
    """The tree; raises ``_Stop`` with a reason when a cap is reached or a node LP fails or is unbounded.

    ``start`` prunes: callers pass only the objective of an incumbent checked exactly feasible and integral.
    """
    nodes: list[dict[str, Any]] = []
    best = start
    stack: list[tuple[int | None, str, list, list]] = [(None, "root", list(p.lower), list(p.upper))]
    while stack:
        parent, side, lo, up = stack.pop()
        if len(nodes) >= node_cap:
            raise _Stop(f"node cap {node_cap} reached")
        pos = len(nodes)
        node = _blank(pos, parent, side)
        nodes.append(node)
        try:
            lp = simplex.solve(_node_problem(p, lo, up), max_pivots=pivot_cap)
        except (simplex.SimplexError, ValueError) as e:
            raise _Stop(f"node {pos}: {e}") from None
        if lp.status == "unbounded":
            raise _Stop(f"node {pos}: LP relaxation is unbounded")
        if lp.status == "infeasible":
            node.update({"lp": "infeasible", "farkas": [_q(v) for v in lp.farkas], "outcome": "pruned_infeasible"})
            continue
        node.update({"lp": "solved", "bound": _q(lp.objective), "basis": list(lp.basis)})
        if best is not None and lp.objective >= best:
            node["outcome"] = "pruned_bound"
            continue
        j = _first_fractional(lp.x, integer)
        if j is None:
            node.update({"outcome": "integral", "x": [_q(v) for v in lp.x]})
            best = lp.objective
            continue
        node.update({"outcome": "branched", "branch_column": str(j), "branch_value": _q(lp.x[j])})
        stack.extend((pos, s, a, b) for s, a, b in _children(lo, up, j, lp.x[j]))
    return {"format": TREE_FORMAT, "rules": rules_for(pivot_cap), "start_objective": None if start is None else _q(start),
            "nodes": nodes}


def _num(v: Any, what: str) -> Fraction:
    try:
        return canonical.parse_number(v)
    except (TypeError, ValueError, ZeroDivisionError):
        raise _Reject(f"{what}: not a number") from None


def _nums(v: Any, length: int, what: str) -> list[Fraction]:
    if not isinstance(v, list) or len(v) != length:
        raise _Reject(f"{what}: expected {length} values")
    return [_num(s, what) for s in v]


class _Reject(Exception):
    pass


def _expect(cond: bool, reason: str) -> None:
    if not cond:
        raise _Reject(reason)


def verify_tree(p: Problem, integer: Sequence[bool], tree: Any, start: Fraction | None, node_cap: int,
                pivot_cap: int = DEFAULT_NODE_PIVOT_CAP) -> dict:
    """Replay the search rules over a recorded tree. ``passed`` only if every node checks.

    ``start`` must be the caller's own verified incumbent objective, never the tree's ``start_objective``.
    """
    try:
        best, best_x, count = _verify(p, integer, tree, start, node_cap, pivot_cap)
    except _Reject as e:
        return {"passed": False, "reason": str(e), "nodes": None, "best_objective": None, "best_x": None}
    return {"passed": True, "reason": None, "nodes": count, "best_objective": best, "best_x": best_x}


def _verify(p, integer, tree, start, node_cap, pivot_cap):
    _expect(isinstance(tree, dict) and tuple(sorted(tree)) == tuple(sorted(TREE_FIELDS)), "tree: wrong fields")
    _expect(tree["format"] == TREE_FORMAT, "tree: unknown format")
    _expect(tree["rules"] == rules_for(pivot_cap), "tree: rules differ from the checker's")
    recorded_start = None if tree["start_objective"] is None else _num(tree["start_objective"], "start_objective")
    _expect(recorded_start == start, "tree: start objective differs from the verified incumbent")
    nodes = tree["nodes"]
    _expect(isinstance(nodes, list), "tree: nodes is not a list")
    _expect(len(nodes) <= node_cap, f"tree: more than {node_cap} nodes")
    n, m = p.n, p.m
    best, best_x = start, None
    stack: list[tuple[int | None, str, list, list]] = [(None, "root", list(p.lower), list(p.upper))]
    pos = 0
    while stack:
        parent, side, lo, up = stack.pop()
        _expect(pos < len(nodes), f"tree: node {pos} missing")
        node = nodes[pos]
        where = f"node {pos}"
        _expect(isinstance(node, dict) and tuple(sorted(node)) == tuple(sorted(NODE_FIELDS)), f"{where}: wrong fields")
        _expect(node["id"] == str(pos), f"{where}: id")
        _expect(node["parent"] == (None if parent is None else str(parent)), f"{where}: parent")
        _expect(node["side"] == side, f"{where}: side")
        q = _node_problem(p, lo, up)
        if node["lp"] == "infeasible":
            y = _nums(node["farkas"], m, f"{where}.farkas")
            check = farkas_check(q, y)
            _expect(check["passed"], f"{where}: Farkas ray does not verify: {check['reason']}")
            _expect(node["outcome"] == "pruned_infeasible", f"{where}: outcome")
            _expect(all(node[k] is None for k in ("bound", "basis", "branch_column", "branch_value", "x")),
                    f"{where}: fields set on an infeasible node")
            pos += 1
            continue
        _expect(node["lp"] == "solved", f"{where}: lp")
        _expect(node["farkas"] is None, f"{where}: Farkas ray on a solved node")
        basis = node["basis"]
        _expect(isinstance(basis, list) and len(basis) == n + m and all(s in EXTENDED_STATUSES for s in basis),
                f"{where}: basis malformed")
        try:
            eb = ExactBasis(q, list(basis))
            v = eb.values()
            optimal = eb.optimal()
        except BasisError as e:
            raise _Reject(f"{where}: basis: {e}") from None
        _expect(optimal, f"{where}: basis is not optimal for the node LP")
        x = v[:n]
        bound = sum((c * xj for c, xj in zip(q.c, x) if c), Fraction(0))
        _expect(_num(node["bound"], f"{where}.bound") == bound, f"{where}: bound differs from the basis objective")
        j = _first_fractional(x, integer)
        if best is not None and bound >= best:
            expected = "pruned_bound"
        elif j is None:
            expected = "integral"
        else:
            expected = "branched"
        _expect(node["outcome"] == expected, f"{where}: outcome {node['outcome']!r}, rules give {expected!r}")
        if expected == "integral":
            _expect(_nums(node["x"], n, f"{where}.x") == x, f"{where}: leaf solution differs from the basis vertex")
            best, best_x = bound, x
        else:
            _expect(node["x"] is None, f"{where}: x on a non-integral node")
        if expected == "branched":
            _expect(node["branch_column"] == str(j), f"{where}: branch column")
            _expect(_num(node["branch_value"], f"{where}.branch_value") == x[j], f"{where}: branch value")
            stack.extend((pos, s, a, b) for s, a, b in _children(lo, up, j, x[j]))
        else:
            _expect(node["branch_column"] is None and node["branch_value"] is None, f"{where}: branch on a leaf")
        pos += 1
    _expect(pos == len(nodes), f"tree: {len(nodes) - pos} node(s) beyond the search")
    return best, best_x, pos


def run(p: Problem, integer: Sequence[bool], start: Fraction | None, settings: Settings, *, exact_limit: int,
        tree: Any = None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The ``exact_bb`` record and the tree. A given ``tree`` is checked instead of searching anew."""
    record: dict[str, Any] = {**settings.to_json(), "status": "skipped", "reason": None, "nodes": None,
                              "tree_sha256": None, "best_objective": None, "best_x": None}
    k = sum(1 for v in integer if v)
    if k > settings.max_integer_columns:
        record["reason"] = f"{k} integer columns exceed the limit {settings.max_integer_columns}"
        return record, None
    if p.n + p.m > exact_limit:
        record["reason"] = f"n + m = {p.n + p.m} exceeds exact_limit {exact_limit}"
        return record, None
    if tree is None:
        try:
            tree = search(p, integer, start, settings.node_cap, settings.node_pivot_cap)
        except _Stop as e:
            record["reason"] = str(e)
            return record, None
    check = verify_tree(p, integer, tree, start, settings.node_cap, settings.node_pivot_cap)
    if not check["passed"]:
        record.update({"status": "rejected", "reason": f"tree check failed: {check['reason']}"})
        return record, tree
    record.update({"status": "completed", "nodes": check["nodes"], "tree_sha256": canonical.sha256(tree),
                   "best_objective": check["best_objective"], "best_x": check["best_x"]})
    return record, tree


def not_run(settings: Settings, reason: str) -> dict[str, Any]:
    return {**settings.to_json(), "status": "off" if not settings.enabled else "not_run", "reason": reason,
            "nodes": None, "tree_sha256": None, "best_objective": None, "best_x": None}
