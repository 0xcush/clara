"""Export a VIPR 1.1 certificate from a completed exact branch-and-bound tree.

Producer-side relative to ``vipr_check``: builds the file from the problem, the
integer mask and a tree that ``exact_bb.verify_tree`` has already accepted.
Imports only fractions, the standard library and other checker modules
(enforced by the independence test). Every value is a ``Fraction``; no floats.

Layout: ``VAR``, ``INT``, ``OBJ min``, ``CON`` (finite bounds first, then rows),
``RTP``, ``SOL``, ``DER``. Each branching bound is an ``asm``; each node's LP
bound or Farkas ray becomes a ``lin``; each branching disjunction is closed with
``uns``. The last derived constraint has an empty assumption set and matches
``RTP``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Sequence

from clara_core import canonical
from clara_core.lp.basis import ExactBasis
from clara_core.lp.certify import Problem, farkas_check

ZERO = Fraction(0)
ONE = Fraction(1)


def _q(v: Fraction) -> str:
    """VIPR spelling: always ``p/q`` or an integer. Decimals confuse ``viprchk``/GMP."""
    q = Fraction(v)
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def _floor(v: Fraction) -> Fraction:
    return Fraction(v.numerator // v.denominator)


def _sparse(coeffs: dict[int, Fraction]) -> str:
    items = [(j, a) for j, a in sorted(coeffs.items()) if a]
    parts = [str(len(items))]
    for j, a in items:
        parts.append(str(j))
        parts.append(_q(a))
    return " ".join(parts)


def _con_line(name: str, sense: str, rhs: Fraction, coeffs: dict[int, Fraction] | None, *,
              use_obj: bool = False) -> str:
    if use_obj:
        return f"{name} {sense} {_q(rhs)} OBJ"
    assert coeffs is not None
    return f"{name} {sense} {_q(rhs)} {_sparse(coeffs)}"


@dataclass
class _Con:
    name: str
    sense: str
    rhs: Fraction
    coeffs: dict[int, Fraction]
    index: int


@dataclass
class _Export:
    p: Problem
    integer: tuple[bool, ...]
    names: tuple[str, ...]
    target: Fraction | None  # min-form lower bound to prove; None means RTP infeas
    cons: list[_Con] = field(default_factory=list)
    lower_con: dict[int, int] = field(default_factory=dict)  # j -> CON index
    upper_con: dict[int, int] = field(default_factory=dict)
    row_con: list[int] = field(default_factory=list)
    ders: list[str] = field(default_factory=list)
    # path maps for active branching asms: j -> der index
    # (stored per call via arguments)

    def add_con(self, name: str, sense: str, rhs: Fraction, coeffs: dict[int, Fraction]) -> int:
        idx = len(self.cons)
        self.cons.append(_Con(name, sense, rhs, dict(coeffs), idx))
        return idx

    def add_der(self, name: str, sense: str, rhs: Fraction, coeffs: dict[int, Fraction] | None,
                reason: str, *, use_obj: bool = False, drop_after: int = -1) -> int:
        idx = len(self.cons) + len(self.ders)
        line = _con_line(name, sense, rhs, coeffs, use_obj=use_obj)
        self.ders.append(f"{line} {{ {reason} }} {drop_after}")
        return idx


def _build_cons(ex: _Export) -> None:
    p = ex.p
    for j in range(p.n):
        if p.lower[j] is not None:
            ex.lower_con[j] = ex.add_con(f"LB{j}", "G", p.lower[j], {j: ONE})
        if p.upper[j] is not None:
            ex.upper_con[j] = ex.add_con(f"UB{j}", "L", p.upper[j], {j: ONE})
    for i in range(p.m):
        sense = "L" if i < p.m_ub else "E"
        coeffs = {j: p.rows[i][j] for j in range(p.n) if p.rows[i][j]}
        ex.row_con.append(ex.add_con(f"R{i}", sense, p.b[i], coeffs))


def _node_problem(p: Problem, lo: Sequence[Fraction | None], up: Sequence[Fraction | None]) -> Problem:
    from dataclasses import replace
    return replace(p, lower=tuple(lo), upper=tuple(up))


def _bound_index(ex: _Export, j: int, side: str, value: Fraction,
                 asms_lower: dict[int, int], asms_upper: dict[int, int]) -> int:
    """CON or asm index for the active bound ``x_j >= value`` (side G) or ``x_j <= value`` (side L)."""
    if side == "G":
        if j in asms_lower:
            return asms_lower[j]
        if j not in ex.lower_con or ex.p.lower[j] != value:
            raise ValueError(f"no lower-bound constraint for column {j} at {_q(value)}")
        return ex.lower_con[j]
    if j in asms_upper:
        return asms_upper[j]
    if j not in ex.upper_con or ex.p.upper[j] != value:
        raise ValueError(f"no upper-bound constraint for column {j} at {_q(value)}")
    return ex.upper_con[j]


def _lin_multipliers(ex: _Export, y: Sequence[Fraction], r: Sequence[Fraction],
                     lo: Sequence[Fraction | None], up: Sequence[Fraction | None],
                     asms_lower: dict[int, int], asms_upper: dict[int, int]
                     ) -> list[tuple[int, Fraction]]:
    """Multipliers that produce ``OBJ >= dual_obj`` (all ``λ s(C)`` non-negative)."""
    mult: dict[int, Fraction] = {}
    for i, yi in enumerate(y):
        if yi:
            idx = ex.row_con[i]
            mult[idx] = mult.get(idx, ZERO) + yi
    for j, rj in enumerate(r):
        if rj > 0:
            if lo[j] is None:
                raise ValueError(f"column {j}: positive reduced cost with no lower bound")
            idx = _bound_index(ex, j, "G", lo[j], asms_lower, asms_upper)
            mult[idx] = mult.get(idx, ZERO) + rj
        elif rj < 0:
            if up[j] is None:
                raise ValueError(f"column {j}: negative reduced cost with no upper bound")
            idx = _bound_index(ex, j, "L", up[j], asms_lower, asms_upper)
            mult[idx] = mult.get(idx, ZERO) + rj
    return sorted((i, a) for i, a in mult.items() if a)


def _farkas_multipliers(ex: _Export, y: Sequence[Fraction],
                       lo: Sequence[Fraction | None], up: Sequence[Fraction | None],
                       asms_lower: dict[int, int], asms_upper: dict[int, int]
                       ) -> tuple[list[tuple[int, Fraction]], Fraction]:
    """Multipliers that produce the absurdity ``0 >= margin``; returns (mults, margin)."""
    p = ex.p
    check = farkas_check(_node_problem(p, lo, up), y)
    if not check["passed"]:
        raise ValueError(f"Farkas ray does not verify: {check['reason']}")
    a = [sum((p.rows[i][j] * y[i] for i in range(p.m) if p.rows[i][j] and y[i]), ZERO) for j in range(p.n)]
    mult: dict[int, Fraction] = {}
    for i, yi in enumerate(y):
        if yi:
            idx = ex.row_con[i]
            mult[idx] = mult.get(idx, ZERO) + yi
    for j, aj in enumerate(a):
        if aj > 0:
            if up[j] is None:
                raise ValueError(f"Farkas: column {j} needs a finite upper bound")
            idx = _bound_index(ex, j, "L", up[j], asms_lower, asms_upper)
            mult[idx] = mult.get(idx, ZERO) - aj
        elif aj < 0:
            if lo[j] is None:
                raise ValueError(f"Farkas: column {j} needs a finite lower bound")
            idx = _bound_index(ex, j, "G", lo[j], asms_lower, asms_upper)
            mult[idx] = mult.get(idx, ZERO) - aj
    return sorted((i, m) for i, m in mult.items() if m), check["margin"]


def _reason_lin(pairs: Sequence[tuple[int, Fraction]]) -> str:
    parts = [str(len(pairs))]
    for i, a in pairs:
        parts.append(str(i))
        parts.append(_q(a))
    return "lin " + " ".join(parts)


def _emit_obj_bound(ex: _Export, node: dict[str, Any], lo, up, asms_lower, asms_upper, name: str) -> int:
    """Derive ``OBJ >= target`` (or absurdity when ``target is None``) from a solved node."""
    basis = node["basis"]
    q = _node_problem(ex.p, lo, up)
    eb = ExactBasis(q, list(basis))
    if not eb.optimal():
        raise ValueError(f"{name}: basis is not optimal")
    y, r_ext = eb.duals()
    r = r_ext[: ex.p.n]
    bound = sum((c * xj for c, xj in zip(q.c, eb.values()[: ex.p.n]) if c), ZERO)
    recorded = canonical.parse_number(node["bound"])
    if bound != recorded:
        raise ValueError(f"{name}: dual objective {_q(bound)} != recorded bound {_q(recorded)}")
    pairs = _lin_multipliers(ex, y, r, lo, up, asms_lower, asms_upper)
    if ex.target is None:
        raise ValueError(f"{name}: solved node under RTP infeas")
    if bound < ex.target:
        raise ValueError(f"{name}: bound {_q(bound)} below target {_q(ex.target)}")
    return ex.add_der(name, "G", ex.target, None, _reason_lin(pairs), use_obj=True)


def _emit_farkas(ex: _Export, node: dict[str, Any], lo, up, asms_lower, asms_upper, name: str) -> int:
    y = [canonical.parse_number(v) for v in node["farkas"]]
    pairs, margin = _farkas_multipliers(ex, y, lo, up, asms_lower, asms_upper)
    if ex.target is None:
        return ex.add_der(name, "G", margin, {}, _reason_lin(pairs))
    # Absurdity dominates OBJ >= target; emit the target under the same reason.
    return ex.add_der(name, "G", ex.target, None, _reason_lin(pairs), use_obj=True)


def _children(nodes: list[dict], parent: int) -> tuple[int, int]:
    down = up = None
    for i, n in enumerate(nodes):
        if n["parent"] == str(parent):
            if n["side"] == "down":
                down = i
            elif n["side"] == "up":
                up = i
    if down is None or up is None:
        raise ValueError(f"node {parent}: missing children")
    return down, up


def _process(ex: _Export, nodes: list[dict], idx: int, lo: list, up: list,
             asms_lower: dict[int, int], asms_upper: dict[int, int]) -> int:
    node = nodes[idx]
    outcome = node["outcome"]
    tag = f"N{idx}"
    if outcome == "branched":
        j = int(node["branch_column"])
        v = canonical.parse_number(node["branch_value"])
        k = _floor(v)
        down_asm = ex.add_der(f"{tag}D", "L", k, {j: ONE}, "asm")
        up_asm = ex.add_der(f"{tag}U", "G", k + 1, {j: ONE}, "asm")
        down_i, up_i = _children(nodes, idx)
        down_lo, down_up = list(lo), list(up)
        down_up[j] = k
        up_lo, up_up = list(lo), list(up)
        up_lo[j] = k + 1
        down_al, down_au = dict(asms_lower), dict(asms_upper)
        down_au[j] = down_asm
        up_al, up_au = dict(asms_lower), dict(asms_upper)
        up_al[j] = up_asm
        d_der = _process(ex, nodes, down_i, down_lo, down_up, down_al, down_au)
        u_der = _process(ex, nodes, up_i, up_lo, up_up, up_al, up_au)
        if ex.target is None:
            return ex.add_der(f"{tag}X", "G", ONE, {}, f"uns {d_der} {down_asm} {u_der} {up_asm}")
        return ex.add_der(f"{tag}X", "G", ex.target, None,
                          f"uns {d_der} {down_asm} {u_der} {up_asm}", use_obj=True)
    if outcome in ("pruned_bound", "integral"):
        return _emit_obj_bound(ex, node, lo, up, asms_lower, asms_upper, tag)
    if outcome == "pruned_infeasible":
        return _emit_farkas(ex, node, lo, up, asms_lower, asms_upper, tag)
    raise ValueError(f"node {idx}: unknown outcome {outcome!r}")


def export_vipr(
    p: Problem,
    integer: Sequence[bool],
    names: Sequence[str],
    tree: dict[str, Any],
    *,
    incumbent: Sequence[Fraction] | None = None,
) -> str:
    """VIPR 1.1 text for a completed, already-verified exact B&B tree.

    ``incumbent`` is the verified integer point in minimisation form (``None`` for
    an infeasibility proof). ``names`` are the ``VAR`` labels, one per column.
    """
    if len(names) != p.n or len(integer) != p.n:
        raise ValueError("names/integer length must equal n")
    integer_t = tuple(bool(v) for v in integer)
    if incumbent is None:
        target = None
    else:
        if len(incumbent) != p.n:
            raise ValueError("incumbent length must equal n")
        target = sum((c * x for c, x in zip(p.c, incumbent) if c), ZERO)
    ex = _Export(p, integer_t, tuple(names), target)
    _build_cons(ex)
    nodes = tree["nodes"]
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("tree has no nodes")
    _process(ex, nodes, 0, list(p.lower), list(p.upper), {}, {})

    lines = [
        "% clara_core exact branch-and-bound → VIPR 1.1",
        "VER 1.1",
        f"VAR {p.n}",
        " ".join(names),
        f"INT {sum(1 for v in integer_t if v)}",
    ]
    int_idx = [str(j) for j, v in enumerate(integer_t) if v]
    lines.append(" ".join(int_idx) if int_idx else "")
    obj_terms = [(j, p.c[j]) for j in range(p.n) if p.c[j]]
    lines.append("OBJ min")
    lines.append(f"{len(obj_terms)} " + " ".join(f"{j} {_q(a)}" for j, a in obj_terms))
    n_bounds = sum(1 for j in range(p.n) if p.lower[j] is not None) + sum(
        1 for j in range(p.n) if p.upper[j] is not None)
    lines.append(f"CON {len(ex.cons)} {n_bounds}")
    for c in ex.cons:
        lines.append(_con_line(c.name, c.sense, c.rhs, c.coeffs))
    if target is None:
        lines.append("RTP infeas")
        lines.append("SOL 0")
    else:
        lines.append(f"RTP range {_q(target)} {_q(target)}")
        sparse = [(j, incumbent[j]) for j in range(p.n) if incumbent[j]]
        sol = f"incumbent {len(sparse)}"
        for j, v in sparse:
            sol += f" {j} {_q(v)}"
        lines.append("SOL 1")
        lines.append(sol)
    lines.append(f"DER {len(ex.ders)}")
    lines.extend(ex.ders)
    return "\n".join(lines) + "\n"


def sha256_bytes(text: str | bytes) -> str:
    data = text.encode("utf-8") if isinstance(text, str) else text
    return hashlib.sha256(data).hexdigest()
