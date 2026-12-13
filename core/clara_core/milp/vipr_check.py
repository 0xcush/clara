"""Independent VIPR 1.1 checker in exact rational arithmetic.

Imports only fractions and the standard library (and ``clara_core.canonical`` for
number spelling). It does not import the VIPR producer, the exact B&B search, the
LP solver, or HiGHS. The independence test enforces this.

Reasons checked: ``asm``, ``lin``, ``rnd``, ``uns``. ``sol``, ``lin weak`` and
``lin incomplete`` are rejected. Final ``RTP`` and every ``SOL`` point are
checked exactly.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

from clara_core import canonical

ZERO = Fraction(0)
ONE = Fraction(1)

# Default output directory of core/tools/build_viprchk.sh (never committed); VIPRCHK overrides the binary.
_DEFAULT_VIPRCHK = Path.home() / ".cache" / "clara" / "vipr" / "viprchk"


class ViprError(Exception):
    """Certificate rejected; ``str(self)`` is the reason."""


def _parse_value(tok: str) -> Fraction:
    if tok in ("inf", "+inf"):
        raise ViprError(f"unexpected infinity token {tok!r}")
    if tok == "-inf":
        raise ViprError(f"unexpected infinity token {tok!r}")
    try:
        return canonical.parse_number(tok) if "/" in tok or re.fullmatch(r"-?\d+(\.\d+)?", tok) \
            else Fraction(tok)
    except (TypeError, ValueError, ZeroDivisionError) as e:
        raise ViprError(f"bad number {tok!r}: {e}") from None


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    for raw in text.splitlines():
        line = raw.split("%", 1)[0].strip()
        if line:
            out.extend(line.split())
    return out


@dataclass
class _Constraint:
    name: str
    sense: str  # E | L | G
    rhs: Fraction
    coeffs: dict[int, Fraction]
    reason: str | None = None
    assumptions: frozenset[int] = field(default_factory=frozenset)
    free_after: int = -1


def _s(sense: str) -> int:
    return {"G": 1, "E": 0, "L": -1}[sense]


def _dominates(a: _Constraint, b: _Constraint) -> bool:
    """Whether constraint ``a`` dominates ``b`` under the VIPR 1.1 definition."""
    if not a.coeffs:
        if a.sense == "G" and a.rhs > 0:
            return True
        if a.sense == "L" and a.rhs < 0:
            return True
        if a.sense == "E" and a.rhs != 0:
            return True
        # fall through: may still dominate an equal empty constraint
    if a.coeffs != b.coeffs:
        return False
    if a.sense == "E":
        if b.sense == "E":
            return a.rhs == b.rhs
        if b.sense == "G":
            return a.rhs >= b.rhs
        if b.sense == "L":
            return a.rhs <= b.rhs
        return False
    if a.sense == "G" and b.sense == "G":
        return a.rhs >= b.rhs
    if a.sense == "L" and b.sense == "L":
        return a.rhs <= b.rhs
    return False


def _is_absurdity(c: _Constraint) -> bool:
    return not c.coeffs and (
        (c.sense == "G" and c.rhs > 0) or (c.sense == "L" and c.rhs < 0) or (c.sense == "E" and c.rhs != 0)
    )


@dataclass
class _State:
    n: int = 0
    names: list[str] = field(default_factory=list)
    integer: set[int] = field(default_factory=set)
    obj_sense: str = "min"
    obj: dict[int, Fraction] = field(default_factory=dict)
    cons: list[_Constraint] = field(default_factory=list)
    n_bounds: int = 0
    rtp: str = ""
    rtp_lb: Fraction | None = None
    rtp_ub: Fraction | None = None
    solutions: list[tuple[str, dict[int, Fraction]]] = field(default_factory=list)


def _read_constraint(it: Iterator[str], obj: dict[int, Fraction], where: str) -> _Constraint:
    try:
        name = next(it)
        sense = next(it)
        rhs = _parse_value(next(it))
    except StopIteration as e:
        raise ViprError(f"{where}: truncated constraint") from e
    if sense not in ("E", "L", "G"):
        raise ViprError(f"{where}: bad sense {sense!r}")
    try:
        mark = next(it)
    except StopIteration as e:
        raise ViprError(f"{where}: truncated constraint body") from e
    if mark == "OBJ":
        coeffs = dict(obj)
    else:
        try:
            p = int(mark)
        except ValueError as e:
            raise ViprError(f"{where}: bad sparsity count {mark!r}") from e
        coeffs = {}
        for _ in range(p):
            try:
                j = int(next(it))
                a = _parse_value(next(it))
            except StopIteration as e:
                raise ViprError(f"{where}: truncated sparse body") from e
            if j in coeffs:
                raise ViprError(f"{where}: duplicate index {j}")
            coeffs[j] = a
    return _Constraint(name, sense, rhs, {j: a for j, a in coeffs.items() if a})


def _parse(text: str) -> _State:
    toks = _tokens(text)
    it = iter(toks)
    st = _State()
    try:
        if next(it) != "VER" or next(it) not in ("1.0", "1.1"):
            raise ViprError("missing or unsupported VER")
        if next(it) != "VAR":
            raise ViprError("expected VAR")
        st.n = int(next(it))
        st.names = [next(it) for _ in range(st.n)]
        if next(it) != "INT":
            raise ViprError("expected INT")
        n_int = int(next(it))
        st.integer = {int(next(it)) for _ in range(n_int)}
        if next(it) != "OBJ":
            raise ViprError("expected OBJ")
        st.obj_sense = next(it)
        if st.obj_sense not in ("min", "max"):
            raise ViprError(f"bad OBJ sense {st.obj_sense!r}")
        k = int(next(it))
        for _ in range(k):
            j = int(next(it))
            st.obj[j] = _parse_value(next(it))
        if next(it) != "CON":
            raise ViprError("expected CON")
        m = int(next(it))
        st.n_bounds = int(next(it))
        for i in range(m):
            st.cons.append(_read_constraint(it, st.obj, f"CON[{i}]"))
        if next(it) != "RTP":
            raise ViprError("expected RTP")
        kind = next(it)
        if kind == "infeas":
            st.rtp = "infeas"
        elif kind == "range":
            st.rtp = "range"
            lb_t, ub_t = next(it), next(it)
            st.rtp_lb = None if lb_t == "-inf" else _parse_value(lb_t)
            st.rtp_ub = None if ub_t in ("inf", "+inf") else _parse_value(ub_t)
        else:
            raise ViprError(f"bad RTP {kind!r}")
        if next(it) != "SOL":
            raise ViprError("expected SOL")
        n_sol = int(next(it))
        for _ in range(n_sol):
            name = next(it)
            p = int(next(it))
            x: dict[int, Fraction] = {}
            for _ in range(p):
                j = int(next(it))
                x[j] = _parse_value(next(it))
            st.solutions.append((name, x))
        if next(it) != "DER":
            raise ViprError("expected DER")
        n_der = int(next(it))
    except StopIteration as e:
        raise ViprError("truncated certificate before DER") from e

    # DER: each entry is constraint tokens, then "{", reason tokens, "}", index.
    # Re-tokenising with braces kept as their own tokens.
    rest = []
    try:
        while True:
            rest.append(next(it))
    except StopIteration:
        pass
    # Re-join and split so "{" / "}" are separate tokens even if glued.
    joined = " ".join(rest)
    joined = joined.replace("{", " { ").replace("}", " } ")
    der_toks = joined.split()
    di = 0
    for d in range(n_der):
        where = f"DER[{d}]"
        if di >= len(der_toks):
            raise ViprError(f"{where}: truncated")
        # Parse constraint from der_toks[di:] until "{"
        sub = []
        while di < len(der_toks) and der_toks[di] != "{":
            sub.append(der_toks[di])
            di += 1
        if di >= len(der_toks) or der_toks[di] != "{":
            raise ViprError(f"{where}: missing reason")
        di += 1
        reason_toks = []
        while di < len(der_toks) and der_toks[di] != "}":
            reason_toks.append(der_toks[di])
            di += 1
        if di >= len(der_toks) or der_toks[di] != "}":
            raise ViprError(f"{where}: unclosed reason")
        di += 1
        if di >= len(der_toks):
            raise ViprError(f"{where}: missing free-after index")
        free_after = int(der_toks[di])
        di += 1
        c = _read_constraint(iter(sub), st.obj, where)
        c.reason = " ".join(reason_toks)
        c.free_after = free_after
        idx = len(st.cons)
        c.assumptions = _check_reason(st, c, idx)
        st.cons.append(c)
    if di != len(der_toks):
        raise ViprError(f"trailing tokens after DER: {der_toks[di:di + 5]}")
    return st


def _combine(st: _State, pairs: list[tuple[int, Fraction]], where: str) -> _Constraint:
    if not pairs:
        raise ViprError(f"{where}: empty linear combination")
    seen = set()
    lhs: dict[int, Fraction] = {}
    rhs = ZERO
    signs: list[Fraction] = []
    for i, lam in pairs:
        if i in seen:
            raise ViprError(f"{where}: duplicate multiplier index {i}")
        seen.add(i)
        if i < 0 or i >= len(st.cons):
            raise ViprError(f"{where}: multiplier index {i} out of range")
        c = st.cons[i]
        signs.append(lam * _s(c.sense))
        for j, a in c.coeffs.items():
            lhs[j] = lhs.get(j, ZERO) + lam * a
        rhs += lam * c.rhs
    lhs = {j: a for j, a in lhs.items() if a}
    nonzero = [s for s in signs if s]
    if nonzero and not (all(s > 0 for s in nonzero) or all(s < 0 for s in nonzero)):
        raise ViprError(f"{where}: multipliers are not a suitable linear combination")
    if not nonzero:
        sense = "E"
    elif all(s > 0 for s in nonzero):
        sense = "G"
    else:
        sense = "L"
    return _Constraint("~", sense, rhs, lhs)


def _round_rhs(sense: str, rhs: Fraction) -> Fraction:
    if sense == "L":
        return Fraction(math.floor(rhs))
    if sense == "G":
        # Fraction.__ceil__ is exact; floor division on a negative numerator is not a ceiling.
        return Fraction(math.ceil(rhs))
    raise ViprError("rnd on an equality")


def _check_reason(st: _State, derived: _Constraint, idx: int) -> frozenset[int]:
    assert derived.reason is not None
    parts = derived.reason.split()
    where = f"constraint {idx} ({derived.name})"
    if not parts:
        raise ViprError(f"{where}: empty reason")
    kind = parts[0]
    if kind == "asm":
        if len(parts) != 1:
            raise ViprError(f"{where}: asm takes no arguments")
        return frozenset({idx})
    if kind in ("lin", "rnd"):
        if kind == "lin" and len(parts) >= 2 and parts[1] in ("weak", "incomplete"):
            raise ViprError(f"{where}: incomplete reason {parts[1]!r} rejected")
        try:
            p = int(parts[1])
        except (IndexError, ValueError) as e:
            raise ViprError(f"{where}: bad {kind} count") from e
        if len(parts) != 2 + 2 * p:
            raise ViprError(f"{where}: {kind} token count")
        pairs = []
        for t in range(p):
            i = int(parts[2 + 2 * t])
            if i >= idx:
                raise ViprError(f"{where}: {kind} refers to {i} >= current")
            pairs.append((i, _parse_value(parts[3 + 2 * t])))
        comb = _combine(st, pairs, where)
        if kind == "rnd":
            if comb.sense == "E":
                raise ViprError(f"{where}: rnd on an equality combination")
            for j, a in comb.coeffs.items():
                if a.denominator != 1:
                    raise ViprError(f"{where}: rnd coefficient not integer")
                if j not in st.integer and a != 0:
                    raise ViprError(f"{where}: rnd on a continuous variable")
            comb = _Constraint(comb.name, comb.sense, _round_rhs(comb.sense, comb.rhs), comb.coeffs)
        if not _dominates(comb, derived):
            raise ViprError(f"{where}: {kind} combination does not dominate the derived constraint")
        asms: set[int] = set()
        for i, _ in pairs:
            asms |= st.cons[i].assumptions
        return frozenset(asms)
    if kind == "uns":
        if len(parts) != 5:
            raise ViprError(f"{where}: uns needs four indices")
        i1, l1, i2, l2 = map(int, parts[1:])
        for ref in (i1, l1, i2, l2):
            if ref < 0 or ref >= idx:
                raise ViprError(f"{where}: uns index {ref} out of range")
        if not _dominates(st.cons[i1], derived) or not _dominates(st.cons[i2], derived):
            raise ViprError(f"{where}: uns parents do not dominate the derived constraint")
        a, b = st.cons[l1], st.cons[l2]
        # After possible swap: a is <= β, b is >= β+1.
        if a.sense == "G" and b.sense == "L":
            a, b = b, a
        if not (a.sense == "L" and b.sense == "G"):
            raise ViprError(f"{where}: uns bounds have wrong senses")
        if a.coeffs != b.coeffs:
            raise ViprError(f"{where}: uns bounds have different left-hand sides")
        beta = a.rhs
        if b.rhs != beta + 1:
            raise ViprError(f"{where}: uns bounds are not a split of an integer")
        if beta.denominator != 1:
            raise ViprError(f"{where}: uns split point is not an integer")
        for j, coef in a.coeffs.items():
            if coef.denominator != 1:
                raise ViprError(f"{where}: uns coefficient not integer")
            if j not in st.integer:
                raise ViprError(f"{where}: uns on a continuous variable")
        asms = (st.cons[i1].assumptions - {l1}) | (st.cons[i2].assumptions - {l2})
        return frozenset(asms)
    if kind == "sol":
        raise ViprError(f"{where}: reason sol is undefined and rejected")
    raise ViprError(f"{where}: unknown reason {kind!r}")


def _eval_obj(st: _State, x: dict[int, Fraction]) -> Fraction:
    return sum((st.obj.get(j, ZERO) * x.get(j, ZERO) for j in set(st.obj) | set(x)), ZERO)


def _feasible(st: _State, x: dict[int, Fraction], where: str) -> None:
    for j in st.integer:
        v = x.get(j, ZERO)
        if v.denominator != 1:
            raise ViprError(f"{where}: variable {j} is not integral")
    for i, c in enumerate(st.cons[: _con_count(st)]):
        lhs = sum((a * x.get(j, ZERO) for j, a in c.coeffs.items()), ZERO)
        if c.sense == "E" and lhs != c.rhs:
            raise ViprError(f"{where}: violates CON[{i}] equality")
        if c.sense == "L" and lhs > c.rhs:
            raise ViprError(f"{where}: violates CON[{i}] <=")
        if c.sense == "G" and lhs < c.rhs:
            raise ViprError(f"{where}: violates CON[{i}] >=")


def _con_count(st: _State) -> int:
    """Number of original CON constraints (before DER)."""
    return next(i for i, c in enumerate(st.cons) if c.reason is not None) if any(
        c.reason is not None for c in st.cons) else len(st.cons)


def check(text: str) -> dict[str, Any]:
    """Check a VIPR certificate. Returns a record with ``passed`` and ``reason``."""
    try:
        st = _parse(text)
        m = next((i for i, c in enumerate(st.cons) if c.reason is not None), len(st.cons))
        if not any(c.reason is not None for c in st.cons):
            raise ViprError("no derived constraints")
        last = st.cons[-1]
        if last.assumptions:
            raise ViprError(f"last derivation still assumes {sorted(last.assumptions)}")
        if st.rtp == "infeas":
            if not _is_absurdity(last):
                raise ViprError("RTP infeas: last derivation is not an absurdity")
        else:
            assert st.rtp == "range"
            if st.obj_sense == "min":
                if st.rtp_lb is not None:
                    need = _Constraint("OBJ", "G", st.rtp_lb, dict(st.obj))
                    if not _dominates(last, need):
                        raise ViprError("RTP range: last derivation does not prove the lower bound")
            else:
                if st.rtp_ub is not None:
                    need = _Constraint("OBJ", "L", st.rtp_ub, dict(st.obj))
                    if not _dominates(last, need):
                        raise ViprError("RTP range: last derivation does not prove the upper bound")
            if not st.solutions:
                if (st.obj_sense == "min" and st.rtp_ub is not None) or (
                        st.obj_sense == "max" and st.rtp_lb is not None):
                    raise ViprError("RTP range: no solution for the finite upper/lower side")
            best = None
            for name, x in st.solutions:
                _feasible(st, x, f"SOL {name}")
                val = _eval_obj(st, x)
                best = val if best is None else (min(best, val) if st.obj_sense == "min" else max(best, val))
            if st.solutions:
                if st.obj_sense == "min" and st.rtp_ub is not None and best > st.rtp_ub:
                    raise ViprError("no SOL point has objective <= RTP upper bound")
                if st.obj_sense == "max" and st.rtp_lb is not None and best < st.rtp_lb:
                    raise ViprError("no SOL point has objective >= RTP lower bound")
        return {
            "passed": True,
            "reason": None,
            "rtp": st.rtp,
            "lines_checked": len(st.cons) - m,
            "checker": "clara_core.milp.vipr_check",
            "lb": st.rtp_lb,
            "ub": st.rtp_ub,
        }
    except ViprError as e:
        return {"passed": False, "reason": str(e), "rtp": None, "lines_checked": None,
                "checker": "clara_core.milp.vipr_check", "lb": None, "ub": None}


def viprchk_path() -> Path | None:
    env = os.environ.get("VIPRCHK")
    if env:
        p = Path(env)
        return p if p.is_file() and os.access(p, os.X_OK) else None
    p = _DEFAULT_VIPRCHK
    return p if p.is_file() and os.access(p, os.X_OK) else None


def viprchk_commit() -> str | None:
    """Upstream commit the build script wrote next to the binary."""
    path = viprchk_path()
    commit_file = None if path is None else path.parent / "COMMIT"
    if commit_file is not None and commit_file.is_file():
        return commit_file.read_text().strip() or None
    return None


def check_with_viprchk(text: str, *, timeout: float = 60.0) -> dict[str, Any]:
    """Run the upstream ``viprchk`` binary if present; else ``not run``."""
    path = viprchk_path()
    if path is None:
        return {"passed": None, "reason": "viprchk binary not found", "checker": None,
                "status": "not run: viprchk binary not found"}
    commit = viprchk_commit()
    identity = f"viprchk@{commit}" if commit else f"viprchk@{path}"
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".vipr", delete=False) as f:
        f.write(text)
        f.flush()
        tmp = f.name
    try:
        proc = subprocess.run([str(path), tmp], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"passed": False, "reason": str(e), "checker": identity,
                "status": f"failed: {e}"}
    finally:
        Path(tmp).unlink(missing_ok=True)
    out = (proc.stdout or "") + (proc.stderr or "")
    # main() returns 0 only when every section passed; processDER prints "Successfully verified" on that path.
    if proc.returncode == 0 and "Successfully verified" in out:
        return {"passed": True, "reason": None, "checker": identity, "status": "passed", "output": out[-500:]}
    reason = "viprchk rejected the certificate"
    for line in out.splitlines():
        if re.search(r"fail|error|terminat", line, re.I):
            reason = line.strip()
            break
    return {"passed": False, "reason": reason, "checker": identity, "status": f"failed: {reason}",
            "output": out[-1000:], "returncode": proc.returncode}


def check_both(text: str) -> dict[str, Any]:
    """Run our checker and, when available, ``viprchk``; require agreement when both run."""
    ours = check(text)
    upstream = check_with_viprchk(text)
    if upstream["passed"] is None:
        status = "passed" if ours["passed"] else f"failed: {ours['reason']}"
        return {
            "passed": ours["passed"],
            "reason": ours["reason"],
            "vipr_check": status if ours["passed"] else f"failed: {ours['reason']}",
            "checker": ours["checker"],
            "upstream": upstream,
            "ours": ours,
        }
    if ours["passed"] and upstream["passed"]:
        return {
            "passed": True,
            "reason": None,
            "vipr_check": "passed",
            "checker": f"{ours['checker']}; {upstream['checker']}",
            "upstream": upstream,
            "ours": ours,
        }
    if ours["passed"] != upstream["passed"]:
        reason = (f"checkers disagree: ours={'passed' if ours['passed'] else ours['reason']}; "
                  f"viprchk={'passed' if upstream['passed'] else upstream['reason']}")
        return {
            "passed": False,
            "reason": reason,
            "vipr_check": f"failed: {reason}",
            "checker": f"{ours['checker']}; {upstream['checker']}",
            "upstream": upstream,
            "ours": ours,
        }
    reason = ours["reason"] or upstream["reason"]
    return {
        "passed": False,
        "reason": reason,
        "vipr_check": f"failed: {reason}",
        "checker": f"{ours['checker']}; {upstream['checker']}",
        "upstream": upstream,
        "ours": ours,
    }
