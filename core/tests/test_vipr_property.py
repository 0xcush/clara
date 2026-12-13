"""Seeded property test: random bounded MILPs, exact B&B, VIPR export, both checkers accept; one mutation each,
both reject.

Instances have 2 to 6 integer or binary programs and finite bounds. Most are integer-feasible by construction
(a drawn integral point satisfies every constraint); every sixth is integer-infeasible by construction (a group
pins ``c * x0`` to ``c * x0 + 1`` with integer cost ``c >= 2``), which exports ``RTP infeas``.

Each mutation is built so the certificate states something false, so rejection is required, not hoped for:

- multiplier: one ``lin`` multiplier on a constraint with a non-empty left-hand side moves by one, so the
  combination's coefficients no longer equal the derived constraint's;
- bound: a ``CON`` variable bound is tightened past the incumbent (``SOL`` becomes infeasible), or a branching
  ``asm`` moves by one so its ``uns`` is no longer a split on an integer;
- rhs: a ``CON`` row's right-hand side is tightened past the incumbent;
- rtp: ``RTP range z z`` becomes ``z+1 z+1`` (lower side unproved) or ``z-1 z-1`` (no ``SOL`` that good), and
  ``RTP infeas`` becomes ``range 0 0`` (no ``SOL`` for a finite upper side);
- sol: one ``SOL`` value becomes fractional on an integer variable or exceeds its upper bound.

Infeasible certificates have no ``SOL``, so they draw from multiplier, branching bound and rtp only.
"""

from __future__ import annotations

import random
from collections import Counter
from fractions import Fraction
from functools import lru_cache

import pytest
from helpers import VIPR_SUMMARY, num, require_viprchk

from clara_core.lp.schema import INPUT_SCHEMA_VERSION, parse_budget
from clara_core.milp import exact_bb, vipr, vipr_check

SEED = 20261031
CASES = 240
F = Fraction


def _instance(rng: random.Random, infeasible: bool) -> dict:
    n = rng.randint(2, 6)
    progs, x0 = [], []
    for j in range(n):
        cost = F(rng.randint(1, 9))
        benefit = num(F(rng.randint(0, 60), rng.choice([1, 2, 3, 4, 5])))
        if rng.random() < 0.3:
            x0.append(F(rng.randint(0, 1)))
            progs.append({"id": f"p{j}", "kind": "binary", "benefit": benefit, "cost": num(cost)})
            continue
        lo = rng.randint(0, 2)
        hi = lo + rng.randint(1, 6)
        x0.append(F(rng.randint(lo, hi)))
        progs.append({"id": f"p{j}", "kind": "integer", "benefit": benefit, "cost": num(cost), "lo": num(lo),
                      "hi": num(hi)})
    spend = [F(p["cost"]) * x for p, x in zip(progs, x0)]
    groups = []
    for g in range(rng.randint(0, 2)):
        members = sorted(rng.sample(range(n), rng.randint(1, n)))
        used = sum(spend[j] for j in members)
        grp = {"id": f"g{g}", "programs": [f"p{j}" for j in members]}
        kind = rng.choice(["cap", "floor", "both"])
        if kind in ("cap", "both"):
            grp["cap"] = num(used + rng.randint(0, 10))
        if kind in ("floor", "both"):
            grp["floor"] = num(max(used - rng.randint(0, 10), F(0)))
        groups.append(grp)
    if infeasible:
        progs[0] = {"id": "p0", "kind": "integer", "benefit": progs[0]["benefit"], "cost": num(rng.randint(2, 9)),
                    "lo": "0", "hi": num(x0[0] + 2)}
        target = F(progs[0]["cost"]) * x0[0] + 1
        groups = [g for g in groups if "p0" not in g["programs"]]
        groups.append({"id": "pin", "programs": ["p0"], "cap": num(target), "floor": num(target)})
        spend[0] = target
    budget = sum(spend) + rng.randint(0, 20)
    return {"schema_version": INPUT_SCHEMA_VERSION, "budget": num(budget), "programs": progs, "groups": groups}


@lru_cache(maxsize=1)
def _cases() -> tuple[tuple[str, tuple | None, int], ...]:
    """(VIPR text, incumbent or None, B&B node count) per case, in seed order."""
    rng = random.Random(SEED)
    out = []
    for k in range(CASES):
        doc = _instance(rng, infeasible=k % 6 == 5)
        inp = parse_budget(doc)
        p, _ = inp.lower()
        tree = exact_bb.search(p, inp.integer, None, exact_bb.DEFAULT_NODE_CAP)
        check = exact_bb.verify_tree(p, inp.integer, tree, None, exact_bb.DEFAULT_NODE_CAP)
        assert check["passed"], (k, check["reason"])
        assert (check["best_x"] is None) == (k % 6 == 5), k
        inc = None if check["best_x"] is None else tuple(check["best_x"])
        text = vipr.export_vipr(p, inp.integer, [pr.id for pr in inp.programs], tree, incumbent=inc)
        out.append((text, inc, len(tree["nodes"])))
    return tuple(out)


# Line-level view of an exported certificate (the producer writes one item per line).

def _body(line: str) -> list[str]:
    """Tokens of ``name sense rhs (k i a ... | OBJ)`` before any reason."""
    return line.split("{", 1)[0].split()


def _coeff_count(line: str) -> int:
    toks = _body(line)
    return -1 if toks[3] == "OBJ" else int(toks[3])


def _layout(lines: list[str]) -> dict:
    con = next(i for i, l in enumerate(lines) if l.startswith("CON "))
    _, m, nb = lines[con].split()
    rtp = next(i for i, l in enumerate(lines) if l.startswith("RTP "))
    der = next(i for i, l in enumerate(lines) if l.startswith("DER "))
    return {"con": con + 1, "m": int(m), "nb": int(nb), "rtp": rtp, "der": der + 1}


def _set_rhs(line: str, rhs: Fraction) -> str:
    toks = line.split(" ")
    toks[2] = vipr._q(rhs)
    return " ".join(toks)


def _row_value(line: str, x: tuple) -> Fraction:
    toks = _body(line)
    k = int(toks[3])
    return sum((F(toks[5 + 2 * t]) * x[int(toks[4 + 2 * t])] for t in range(k)), F(0))


def _tighten_past(line: str, x: tuple) -> str:
    sense, value = _body(line)[1], _row_value(line, x)
    return _set_rhs(line, {"L": value - 1, "G": value + 1, "E": F(_body(line)[2]) + 1}[sense])


def _reason(line: str) -> list[str]:
    return line.split("{", 1)[1].split("}", 1)[0].split()


def _reach(lines: list[str], lay: dict) -> tuple[int, set[int]]:
    """DER position of the first derivation with no assumptions, and the asm positions discharged up to it.

    viprchk stops at the first assumption-free derivation that proves RTP; in our exports that is the first
    assumption-free one (every derivation is ``OBJ >= z`` or an absurdity). We check every line, so a mutation
    after that point is caught by us alone (``test_vipr_property_dead_tail_known_difference``).
    """
    m = lay["m"]
    assumed: dict[int, frozenset[int]] = {i: frozenset() for i in range(m)}
    discharged: set[int] = set()
    for d, line in enumerate(lines[lay["der"]:]):
        idx, r = m + d, _reason(line)
        if r[0] == "asm":
            assumed[idx] = frozenset({idx})
        elif r[0] == "lin":
            assumed[idx] = frozenset().union(*(assumed[int(r[2 + 2 * t])] for t in range(int(r[1]))))
        else:
            i1, l1, i2, l2 = map(int, r[1:])
            assumed[idx] = (assumed[i1] - {l1}) | (assumed[i2] - {l2})
            discharged |= {l1 - m, l2 - m}
        if not assumed[idx]:
            return d, discharged
    raise AssertionError("no assumption-free derivation")


def _mutate(text: str, inc: tuple | None, rng: random.Random) -> tuple[str, str]:
    lines = text.rstrip("\n").split("\n")
    lay = _layout(lines)
    cons = lines[lay["con"]: lay["con"] + lay["m"]] + lines[lay["der"]:]
    stop, discharged = _reach(lines, lay)
    asms = [lay["der"] + d for d in sorted(discharged)]
    bounds = list(range(lay["con"], lay["con"] + lay["nb"])) if inc is not None else []
    kinds = ["multiplier", "rtp"] + (["bound"] if asms or bounds else []) + (["rhs", "sol"] if inc else [])
    kind = rng.choice(kinds)
    if kind == "multiplier":
        sites = []
        for d, line in enumerate(lines[lay["der"]: lay["der"] + stop + 1]):
            reason = _reason(line)
            if reason[0] == "lin":
                sites += [(d, t) for t in range(int(reason[1])) if _coeff_count(cons[int(reason[2 + 2 * t])]) != 0]
        d, t = rng.choice(sites)
        at = lay["der"] + d
        head, rest = lines[at].split("{", 1)
        reason, tail = rest.split("}", 1)
        toks = reason.split()
        toks[3 + 2 * t] = vipr._q(F(toks[3 + 2 * t]) + 1)
        lines[at] = f"{head}{{ {' '.join(toks)} }}{tail}"
    elif kind == "bound":
        at = rng.choice(asms + bounds)
        if at in asms:
            sense, rhs = _body(lines[at])[1], F(_body(lines[at])[2])
            lines[at] = _set_rhs(lines[at], rhs - 1 if sense == "L" else rhs + 1)
        else:
            lines[at] = _tighten_past(lines[at], inc)
        kind = "bound(asm)" if at in asms else "bound(CON)"
    elif kind == "rhs":
        at = rng.choice(range(lay["con"] + lay["nb"], lay["con"] + lay["m"]))
        lines[at] = _tighten_past(lines[at], inc)
    elif kind == "rtp":
        if inc is None:
            lines[lay["rtp"]] = "RTP range 0 0"
        else:
            z = F(lines[lay["rtp"]].split()[2])
            z = z + 1 if rng.random() < 0.5 else z - 1
            lines[lay["rtp"]] = f"RTP range {vipr._q(z)} {vipr._q(z)}"
    else:
        sol = lay["rtp"] + 2
        name = lines[sol].split()[0]
        x = dict(enumerate(inc))
        j = rng.randrange(len(inc))
        ub = next((F(_body(l)[2]) for l in lines[lay["con"]: lay["con"] + lay["nb"]]
                   if _body(l)[1] == "L" and _body(l)[4] == str(j)), None)
        x[j] = ub + 1 if ub is not None and rng.random() < 0.5 else x[j] + F(1, 2)
        nz = [(i, v) for i, v in x.items() if v]
        lines[sol] = f"{name} {len(nz)} " + " ".join(f"{i} {vipr._q(v)}" for i, v in nz)
    out = "\n".join(lines) + "\n"
    assert out != text, kind
    return out, kind


def test_vipr_property_exports_both_accept():
    require_viprchk()
    nodes = Counter()
    for k, (text, inc, n_nodes) in enumerate(_cases()):
        ours = vipr_check.check(text)
        assert ours["passed"], (k, ours["reason"])
        upstream = vipr_check.check_with_viprchk(text)
        assert upstream["passed"] is True, (k, upstream)
        lines = text.rstrip("\n").split("\n")
        stop, _ = _reach(lines, _layout(lines))
        if inc is not None:
            # The reach model that picks mutation sites must match where viprchk itself stopped.
            assert f"Terminated after {stop} derivations." in upstream["output"], (k, stop, upstream["output"])
        nodes["infeasible" if inc is None else "range"] += 1
        nodes["branched" if n_nodes > 1 else "root_only"] += 1
        nodes["dead_tail"] += stop < len(lines) - _layout(lines)["der"] - 1
    VIPR_SUMMARY.append(f"vipr property accept: seed={SEED} cases={CASES} both_accept={CASES} "
                        + " ".join(f"{k}={nodes[k]}" for k in sorted(nodes)))


def test_vipr_property_mutations_both_reject():
    require_viprchk()
    rng = random.Random(SEED + 1)
    kinds = Counter()
    for k, (text, inc, _) in enumerate(_cases()):
        bad, kind = _mutate(text, inc, rng)
        kinds[kind] += 1
        ours = vipr_check.check(bad)
        upstream = vipr_check.check_with_viprchk(bad)
        assert not ours["passed"], (k, kind, bad)
        assert upstream["passed"] is False, (k, kind, upstream)
    VIPR_SUMMARY.append(f"vipr property mutations: seed={SEED + 1} cases={CASES} both_reject={CASES} "
                        + " ".join(f"{k}={kinds[k]}" for k in sorted(kinds)))


def test_vipr_property_ours_alone():
    """Runs without viprchk: our checker accepts every export and rejects every mutation."""
    rng = random.Random(SEED + 1)
    for k, (text, inc, _) in enumerate(_cases()):
        assert vipr_check.check(text)["passed"], k
        bad, kind = _mutate(text, inc, rng)
        assert not vipr_check.check(bad)["passed"], (k, kind)


@pytest.mark.parametrize("rhs, want", [("-1/2", "0"), ("-3/2", "-1"), ("1/3", "1"), ("-2", "-2")])
def test_vipr_property_rnd_ceiling_on_negative_rhs(rhs, want):
    """``rnd`` of ``x >= rhs`` gives ``x >= ceil(rhs)``; the floor of a negative fraction is not its ceiling."""
    text = (f"VER 1.1\nVAR 1\nx\nINT 1\n0\nOBJ min\n1 0 1\nCON 1 0\nC0 G {rhs} 1 0 1\nRTP range {want} {want}\n"
            f"SOL 1\ns 1 0 {want}\nDER 1\nC1 G {want} OBJ {{ rnd 1 0 1 }} -1\n")
    assert vipr_check.check(text)["passed"]
    assert not vipr_check.check(text.replace(f"C1 G {want}", f"C1 G {F(want) + 1}"))["passed"]


def test_vipr_property_dead_tail_known_difference():
    """Derivations after the first assumption-free proof of RTP: viprchk never reads them, we check them.

    Documented in docs/vipr-plan.md. Seen when a node's LP dual does not use its branching bound.
    """
    require_viprchk()
    seen = 0
    for text, inc, _ in _cases():
        lines = text.rstrip("\n").split("\n")
        lay = _layout(lines)
        stop, _ = _reach(lines, lay)
        tail = [lay["der"] + d for d in range(stop + 1, len(lines) - lay["der"])
                if _reason(lines[lay["der"] + d])[0] == "lin"]
        if not tail:
            continue
        at = tail[0]
        head, rest = lines[at].split("{", 1)
        toks = _reason(lines[at])
        toks[3] = vipr._q(F(toks[3]) + 1)
        lines[at] = f"{head}{{ {' '.join(toks)} }}{rest.split('}', 1)[1]}"
        bad = "\n".join(lines) + "\n"
        assert not vipr_check.check(bad)["passed"]
        assert vipr_check.check_with_viprchk(bad)["passed"] is True
        seen += 1
    assert seen
    VIPR_SUMMARY.append(f"vipr property dead tail: {seen} of {CASES} exports have derivations after the proof; "
                        "a mutation there is rejected by ours, accepted by viprchk (stops early)")
