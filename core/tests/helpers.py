from __future__ import annotations

import os
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest
from hypothesis import strategies as st

from clara_core import canonical
from clara_core.lp.schema import INPUT_SCHEMA_VERSION
from clara_core.milp import vipr_check

FIXTURES = Path(__file__).parent / "fixtures"

# Certificate modes seen by the property tests; printed in the terminal summary.
MODE_COUNTS: Counter[str] = Counter()
# Lines the VIPR agreement tests want in every run's output (seed, case counts, per-example verdicts).
VIPR_SUMMARY: list[str] = []


def require_viprchk() -> Path:
    """The upstream checker. Agreement tests fail without it under CI=true and skip, with the reason, locally."""
    path = vipr_check.viprchk_path()
    if path is None:
        why = ("viprchk not found: run core/tools/build_viprchk.sh DIR and set VIPRCHK=DIR/viprchk "
               "(default ~/.cache/clara/vipr/viprchk)")
        if os.environ.get("CI") == "true":
            pytest.fail(why)
        pytest.skip(why)
    return path


def load_fixture(name: str) -> dict:
    return canonical.loads((FIXTURES / f"{name}.json").read_bytes())


def num(q) -> str:
    return canonical.fraction_str(Fraction(q))


_small_rational = st.one_of(
    st.integers(0, 30).map(Fraction),
    st.builds(Fraction, st.integers(0, 60), st.sampled_from([2, 3, 4, 5])),
)


@st.composite
def budget_instances(draw, max_n: int = 6, max_groups: int = 3) -> dict:
    """Feasible and bounded by construction: a drawn point x0 satisfies every constraint and all hi are finite."""
    n = draw(st.integers(1, max_n))
    progs, x0 = [], []
    for j in range(n):
        lo = Fraction(draw(st.integers(0, 2)))
        hi = lo + draw(st.integers(0, 8))
        cost = Fraction(draw(st.integers(1, 9)))
        x0.append(lo + (hi - lo) * Fraction(draw(st.integers(0, 4)), 4))
        progs.append({"id": f"p{j}", "benefit": num(draw(_small_rational)), "cost": num(cost), "lo": num(lo),
                      "hi": num(hi)})
    spend = [Fraction(p["cost"]) * x for p, x in zip(progs, x0)]
    groups = []
    for g in range(draw(st.integers(0, max_groups))):
        members = draw(st.lists(st.integers(0, n - 1), min_size=1, max_size=n, unique=True))
        used = sum(spend[j] for j in members)
        kind = draw(st.sampled_from(["cap", "floor", "both"]))
        grp = {"id": f"g{g}", "programs": [f"p{j}" for j in sorted(members)]}
        if kind in ("cap", "both"):
            grp["cap"] = num(used + draw(st.integers(0, 10)))
        if kind in ("floor", "both"):
            grp["floor"] = num(used - draw(st.integers(0, 10)))
        groups.append(grp)
    budget = sum(spend) + draw(st.integers(0, 20))
    return {"schema_version": INPUT_SCHEMA_VERSION, "budget": num(budget), "programs": progs, "groups": groups}


def roundtrip(doc: dict) -> dict:
    """Through canonical bytes, exactly as the CLI sees it."""
    return canonical.loads(canonical.dumps(doc))



@st.composite
def milp_instances(draw, max_n: int = 5, max_groups: int = 2) -> dict:
    """Integer-feasible by construction: the drawn point x0 is integral on integer and binary programs."""
    n = draw(st.integers(1, max_n))
    progs, x0 = [], []
    for j in range(n):
        kind = draw(st.sampled_from(["continuous", "integer", "binary"]))
        cost = Fraction(draw(st.integers(1, 9)))
        benefit = num(draw(_small_rational))
        if kind == "binary":
            x0.append(Fraction(draw(st.integers(0, 1))))
            progs.append({"id": f"p{j}", "kind": kind, "benefit": benefit, "cost": num(cost)})
            continue
        lo = Fraction(draw(st.integers(0, 2)))
        hi = lo + draw(st.integers(0, 6))
        step = draw(st.integers(0, int(hi - lo))) if kind == "integer" else (hi - lo) * Fraction(draw(st.integers(0, 4)), 4)
        x0.append(lo + step)
        progs.append({"id": f"p{j}", "kind": kind, "benefit": benefit, "cost": num(cost), "lo": num(lo), "hi": num(hi)})
    spend = [Fraction(p["cost"]) * x for p, x in zip(progs, x0)]
    groups = []
    for g in range(draw(st.integers(0, max_groups))):
        members = draw(st.lists(st.integers(0, n - 1), min_size=1, max_size=n, unique=True))
        used = sum(spend[j] for j in members)
        kind = draw(st.sampled_from(["cap", "floor"]))
        grp = {"id": f"g{g}", "programs": [f"p{j}" for j in sorted(members)]}
        grp[kind] = num(used + draw(st.integers(0, 10)) if kind == "cap" else used - draw(st.integers(0, 10)))
        groups.append(grp)
    budget = sum(spend) + draw(st.integers(0, 20))
    if not any(p.get("kind", "continuous") != "continuous" for p in progs):
        progs[0] = dict(progs[0], kind="integer", lo="0", hi="3")
        x0[0] = Fraction(0)
        # Re-derive the group limits that involve program 0 would be needed if its spend changed; force it unused.
        groups = [g for g in groups if "p0" not in g["programs"]]
        budget = sum(Fraction(p["cost"]) * x for p, x in zip(progs, x0)) + draw(st.integers(0, 20))
    return {"schema_version": INPUT_SCHEMA_VERSION, "budget": num(budget), "programs": progs, "groups": groups}


def with_sweep(doc: dict, budgets) -> dict:
    return dict(doc, budget_sweep=[num(b) for b in sorted(set(budgets))])
