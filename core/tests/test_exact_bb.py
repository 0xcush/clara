"""Exact branch-and-bound: hand-worked fixtures, statuses, the tree check under tampering, and properties."""

import copy
import json
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest
from helpers import MODE_COUNTS, budget_instances, load_fixture, num, roundtrip
from hypothesis import given, settings
from hypothesis import strategies as st

from clara_core import canonical
from clara_core.cli import verify_documents
from clara_core.lp import simplex
from clara_core.lp.basis import ExactBasis
from clara_core.lp.certify import certify, farkas_check, residuals
from clara_core.lp.schema import INPUT_SCHEMA_VERSION, parse_budget
from clara_core.lp.solve import solve_document, solve_problem
from clara_core.milp import exact_bb
from clara_core.milp.certify import certify_milp
from clara_core.milp.schema import build_milp_result
from clara_core.milp.solve import solve_milp_report

F = Fraction
OFF = exact_bb.Settings(enabled=False)
SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "schemas" / "bb_tree.schema.json").read_text())
TREE_FIXTURES = ["milp_bb_knapsack", "milp_bb_group", "milp_int_infeasible"]


# Hand values: (incumbent benefit, x, relaxation bound, relaxation gap, nodes); arithmetic in each fixture's comment.
PROVED = {
    "milp_bb_knapsack": (14, [0, 1, 1, 0], F(81, 5), F(11, 5), 9),
    "milp_bb_group": (16, [1, 0, 0, 0, 1], F(81, 5), F(1, 5), 5),
}


@pytest.mark.parametrize("name", sorted(PROVED))
def test_exact_bb_proves_knapsack_with_relaxation_gap(name):
    value, x, bound, gap, nodes = PROVED[name]
    doc = load_fixture(name)
    off = solve_document(doc, bb=OFF)
    assert off["status"] == "measured_gap" and off["proof"] is None
    assert off["incumbent_value"] == value and off["relaxation_bound"] == bound and off["certified_gap"] == gap
    assert off["certificate"]["exact_bb"]["status"] == "off" and off["bb_tree"] is None

    out = solve_document(doc)
    assert out["status"] == "proven_optimal" and out["proof"] == "exact_bb"
    assert out["certificate"]["proof"] == "exact_bb" and out["certificate"]["verified"]
    assert out["incumbent_value"] == value and out["x_exact"] == x
    assert out["relaxation_bound"] == bound and out["certified_gap"] == 0
    bb = out["certificate"]["exact_bb"]
    assert bb["status"] == "completed" and bb["nodes"] == nodes and bb["best_x"] is None
    assert bb["best_objective"] == -value
    assert out["bb_tree_sha256"] == bb["tree_sha256"] == canonical.sha256(out["bb_tree"])
    root = out["bb_tree"]["nodes"][0]
    # Root LP: a = 1, b = 3/5 (see the fixture comment); branch on b.
    assert canonical.parse_number(root["bound"]) == -bound
    assert (root["branch_column"], canonical.parse_number(root["branch_value"])) == ("1", F(3, 5))
    assert b'"proof":"exact_bb"' in canonical.dumps(out)
    assert verify_documents(doc, roundtrip(out))["verified"]


def test_worse_incumbent_is_rejected_as_not_optimal():
    """Fake solver output: incumbent {a, d} (benefit 13, cost 9), feasible but not the optimum {b, c} (14)."""
    doc = load_fixture("milp_bb_knapsack")
    inp = parse_budget(doc)
    fake = replace(solve_milp_report(inp), incumbent=(1.0, 0.0, 0.0, 1.0), fixed=None)
    out = build_milp_result(inp, fake).to_json()
    assert out["incumbent_value"] == 13 and out["certificate"]["incumbent"]["passed"]
    assert out["status"] == "incumbent_not_optimal" and out["proof"] is None
    assert not out["certificate"]["verified"] and out["certified_gap"] is None
    bb = out["certificate"]["exact_bb"]
    assert bb["status"] == "completed" and bb["best_x"] == [0, 1, 1, 0] and bb["best_objective"] == -14
    summary = verify_documents(doc, roundtrip(out))
    assert summary["status"] == "incumbent_not_optimal" and summary["mismatch"] == [] and not summary["verified"]


def test_infeasible_with_feasible_relaxation_stays_unverified():
    """2a = 1, a binary: the relaxation (a = 1/2) cannot witness infeasibility. Do not 'fix' this status."""
    doc = load_fixture("milp_int_infeasible")
    out = solve_document(doc, bb=OFF)
    assert out["solver_termination"] == "infeasible"
    assert out["relaxation_report"]["outcome"] == "solved"
    assert out["certificate"]["relaxation"]["verified"]
    assert out["status"] == "infeasible_unverified" and out["proof"] is None
    assert not out["certificate"]["verified"] and out["bb_tree"] is None
    assert verify_documents(doc, roundtrip(out))["status"] == "infeasible_unverified"


def test_integer_infeasibility_certified_by_exact_bb():
    doc = load_fixture("milp_int_infeasible")
    out = solve_document(doc)
    assert out["status"] == "infeasible_certified" and out["proof"] == "exact_bb"
    assert out["certificate"]["verified"] and out["certificate"]["exact_bb"]["nodes"] == 3
    nodes = out["bb_tree"]["nodes"]
    assert [(n["side"], n["outcome"]) for n in nodes] == [
        ("root", "branched"), ("down", "pruned_infeasible"), ("up", "pruned_infeasible")]
    # Rows: budget, cap:g, floor:g. Down (a = 0) fails the floor, up (a = 1) the cap.
    assert nodes[1]["farkas"] == ["0", "0", "-1"] and nodes[2]["farkas"] == ["0", "-1", "0"]
    assert verify_documents(doc, roundtrip(out))["verified"]


def test_exact_bb_skips_above_limits():
    doc = load_fixture("milp_bb_knapsack")
    out = solve_document(doc, bb=exact_bb.Settings(max_integer_columns=3))
    bb = out["certificate"]["exact_bb"]
    assert out["status"] == "measured_gap" and bb["status"] == "skipped" and out["bb_tree"] is None
    assert bb["reason"] == "4 integer columns exceed the limit 3"
    out = solve_document(doc, bb=exact_bb.Settings(node_cap=4))
    bb = out["certificate"]["exact_bb"]
    assert out["status"] == "measured_gap" and bb["status"] == "skipped" and bb["reason"] == "node cap 4 reached"
    assert verify_documents(doc, roundtrip(out))["verified"]


# Tampering ---------------------------------------------------------------------------------------------------------

def _q(v) -> str:
    return canonical.fraction_str(F(v))


def _enum(name):
    values = SCHEMA["$defs"][name]["enum"]
    return lambda v: [w for w in values if w != v]


def _rationals(v):
    if v is None:
        return [["0"]]
    return [[_q(canonical.parse_number(v[0]) + 1)] + v[1:], v[:-1], None]


# One entry per value type in schemas/bb_tree.schema.json: value -> tampered values, none equal to the input.
MUTATORS = {
    "format": lambda v: [v + "x"],
    "rules": lambda v: [dict(v, **{k: v[k] + "x"}) for k in v],
    "index": lambda v: [str(int(v) + 1)],
    "nullable_index": lambda v: ["0"] if v is None else [str(int(v) + 1), None],
    "nullable_rational": lambda v: ["0"] if v is None else [_q(canonical.parse_number(v) + 1), None],
    "nullable_rationals": _rationals,
    "farkas": lambda v: [["0"]] if v is None else [[_q(-canonical.parse_number(s)) for s in v], ["0"] * len(v), None],
    "basis": lambda v: [["basic"]] if v is None else [
        [("lower" if s == "basic" and k == v.index("basic") else s) for k, s in enumerate(v)], v[:-1], None],
    "side": _enum("side"),
    "lp": _enum("lp"),
    "outcome": _enum("outcome"),
}


def _type(prop: dict) -> str:
    return prop["$ref"].rsplit("/", 1)[-1]


def _tree_case(name):
    doc = load_fixture(name)
    out = roundtrip(solve_document(doc))
    inp = parse_budget(doc)
    problem, _ = inp.lower()
    start = None if out["bb_tree"]["start_objective"] is None else canonical.parse_number(
        out["bb_tree"]["start_objective"])
    return doc, out, problem, inp.integer, start


def _mutations(tree):
    """(label, tampered tree) for every field of every node and of the tree, plus dropped and added nodes."""
    node_props = SCHEMA["$defs"]["node"]["properties"]
    tree_props = {k: v for k, v in SCHEMA["properties"].items() if k != "nodes"}
    for k, prop in tree_props.items():
        for bad in MUTATORS[_type(prop)](tree[k]):
            yield f"tree.{k}={bad!r}", dict(copy.deepcopy(tree), **{k: bad})
    for i, node in enumerate(tree["nodes"]):
        for k, prop in node_props.items():
            for bad in MUTATORS[_type(prop)](node[k]):
                t = copy.deepcopy(tree)
                t["nodes"][i][k] = bad
                yield f"node {i}.{k}={bad!r}", t
        t = copy.deepcopy(tree)
        del t["nodes"][i]
        yield f"drop node {i}", t
        t = copy.deepcopy(tree)
        t["nodes"].insert(i + 1, dict(copy.deepcopy(node), id=str(i + 1)))
        yield f"duplicate node {i}", t
    t = copy.deepcopy(tree)
    t["nodes"].append(dict(copy.deepcopy(tree["nodes"][-1]), id=str(len(tree["nodes"])), parent="0", side="up"))
    yield "append node", t


def test_tamper_schema_covers_every_emitted_field():
    """A field emitted but missing from the schema, or a schema type without a mutator, fails here first."""
    node_props = SCHEMA["$defs"]["node"]["properties"]
    assert set(SCHEMA["$defs"]["node"]["required"]) == set(node_props) == set(exact_bb.NODE_FIELDS)
    assert set(SCHEMA["required"]) == set(SCHEMA["properties"]) == set(exact_bb.TREE_FIELDS)
    types = {_type(p) for p in node_props.values()} | {_type(p) for k, p in SCHEMA["properties"].items() if k != "nodes"}
    assert types <= set(MUTATORS), types - set(MUTATORS)
    rules = SCHEMA["$defs"]["rules"]
    assert set(rules["required"]) == set(rules["properties"]) == set(exact_bb.rules_for(1))
    assert {k: v for k, v in rules["properties"].items() if k in exact_bb.RULES} == {
        k: {"const": v} for k, v in exact_bb.RULES.items()}
    for name in TREE_FIXTURES:
        tree = _tree_case(name)[1]["bb_tree"]
        assert set(tree) == set(SCHEMA["properties"])
        for node in tree["nodes"]:
            assert set(node) == set(node_props)


@pytest.mark.parametrize("name", TREE_FIXTURES)
def test_tamper_every_tree_field_is_rejected(name):
    doc, out, problem, integer, start = _tree_case(name)
    tree = out["bb_tree"]
    assert exact_bb.verify_tree(problem, integer, tree, start, exact_bb.DEFAULT_NODE_CAP)["passed"]
    ran = 0
    for label, bad in _mutations(tree):
        assert bad != tree, label
        check = exact_bb.verify_tree(problem, integer, roundtrip(bad), start, exact_bb.DEFAULT_NODE_CAP)
        assert not check["passed"], label
        ran += 1
    MODE_COUNTS["tamper_mutations"] += ran
    assert ran > 10 * len(tree["nodes"])


@pytest.mark.parametrize("name", TREE_FIXTURES)
def test_tamper_tree_in_result_fails_verify(name):
    doc, out, *_ = _tree_case(name)
    for label, bad in list(_mutations(out["bb_tree"]))[::7]:
        summary = verify_documents(doc, roundtrip(dict(out, bb_tree=bad)))
        assert not summary["verified"], label
    for field in ("bb_tree_sha256", "proof"):
        assert not verify_documents(doc, roundtrip(dict(out, **{field: None})))["verified"]


def test_tamper_tree_from_another_incumbent_is_rejected():
    _, _, problem, integer, start = _tree_case("milp_bb_knapsack")
    tree = exact_bb.search(problem, integer, start, exact_bb.DEFAULT_NODE_CAP)
    check = exact_bb.verify_tree(problem, integer, tree, start - 1, exact_bb.DEFAULT_NODE_CAP)
    assert not check["passed"] and "start objective" in check["reason"]


# Properties ---------------------------------------------------------------------------------------------------------

_benefit = st.one_of(st.integers(0, 30).map(F), st.builds(F, st.integers(0, 60), st.sampled_from([2, 3, 7])))


@st.composite
def knapsacks(draw):
    n = draw(st.integers(1, 12))
    costs = [draw(st.integers(1, 20)) for _ in range(n)]
    progs = [{"id": f"p{j}", "kind": "binary", "benefit": num(draw(_benefit)), "cost": str(c)}
             for j, c in enumerate(costs)]
    return {"schema_version": INPUT_SCHEMA_VERSION, "budget": str(draw(st.integers(0, sum(costs)))),
            "programs": progs}


def _brute_force(inp) -> Fraction:
    """Best benefit over all 0/1 points within the budget, in Fraction arithmetic."""
    best = F(0)
    for x in product((0, 1), repeat=len(inp.programs)):
        if sum((p.cost * v for p, v in zip(inp.programs, x)), F(0)) <= inp.budget:
            best = max(best, sum((p.benefit * v for p, v in zip(inp.programs, x)), F(0)))
    return best


@settings(max_examples=120)
@given(knapsacks())
def test_exact_bb_agrees_with_brute_force(doc):
    inp = parse_budget(doc)
    problem, _ = inp.lower()
    tree = exact_bb.search(problem, inp.integer, None, exact_bb.DEFAULT_NODE_CAP)
    check = exact_bb.verify_tree(problem, inp.integer, roundtrip(tree), None, exact_bb.DEFAULT_NODE_CAP)
    assert check["passed"], check["reason"]
    assert -check["best_objective"] == _brute_force(inp)
    x = check["best_x"]
    assert sum((p.benefit * v for p, v in zip(inp.programs, x)), F(0)) == -check["best_objective"]


@settings(max_examples=120)
@given(knapsacks(), st.data())
def test_exact_bb_never_proves_a_beaten_incumbent(doc, data):
    inp = parse_budget(doc)
    problem, _ = inp.lower()
    pick = data.draw(st.lists(st.booleans(), min_size=len(inp.programs), max_size=len(inp.programs)))
    x, spent = [], F(0)
    for p, take in zip(inp.programs, pick):
        take = take and spent + p.cost <= inp.budget
        spent += p.cost if take else 0
        x.append(1.0 if take else 0.0)
    value = sum((p.benefit * F(v) for p, v in zip(inp.programs, x)), F(0))
    relaxation = solve_problem(problem).solution
    cert, _ = certify_milp(problem, inp.integer, "incumbent", tuple(x), relaxation, None)
    best = _brute_force(inp)
    MODE_COUNTS[f"bb_incumbent={cert['status']}"] += 1
    if value < best:
        assert cert["status"] == "incumbent_not_optimal" and not cert["verified"]
        assert -cert["exact_bb"]["best_objective"] == best
    else:
        assert cert["status"] == "proven_optimal" and cert["proof"] in ("relaxation", "exact_bb")


@settings(max_examples=150)
@given(budget_instances(max_n=6, max_groups=3), st.integers(0, 12))
def test_exact_simplex_agrees_with_certified_highs(doc, squeeze):
    """Node LP solver: same optimum as HiGHS's exactly certified one; its basis passes lp/basis.py.

    ``squeeze`` raises every floor, so some instances need phase 1 and some are infeasible.
    """
    for g in doc["groups"]:
        if "floor" in g:
            g["floor"] = num(canonical.parse_number(g["floor"]) + squeeze)
            if "cap" in g and canonical.parse_number(g["cap"]) < canonical.parse_number(g["floor"]):
                g["cap"] = g["floor"]
    problem, _ = parse_budget(roundtrip(doc)).lower()
    lp = simplex.solve(problem)
    sol = solve_problem(problem).solution
    cert = certify(problem, sol)
    MODE_COUNTS[f"simplex={lp.status}"] += 1
    if lp.status == "infeasible":
        assert farkas_check(problem, lp.farkas)["passed"]
        assert sol.status == "infeasible"
        return
    assert lp.status == "solved" and cert["mode"] == "exact" and cert["verified"]
    assert lp.objective == cert["exact"]["primal_objective"]
    eb = ExactBasis(problem, list(lp.basis))
    assert eb.optimal() and eb.values()[: problem.n] == list(lp.x)


# Pivot cap and solver failures --------------------------------------------------------------------------------------

def test_exact_bb_pivot_cap_skips_with_reason():
    """Root LP of the knapsack: a flips to its upper bound (iteration 1), b would enter next: the cap stops it."""
    doc = load_fixture("milp_bb_knapsack")
    out = solve_document(doc, bb=exact_bb.Settings(node_pivot_cap=1))
    bb = out["certificate"]["exact_bb"]
    assert out["status"] == "measured_gap" and out["proof"] is None and out["bb_tree"] is None
    assert bb["status"] == "skipped" and bb["reason"] == "node 0: pivot cap 1 reached"
    assert bb["node_pivot_cap"] == 1
    assert verify_documents(doc, roundtrip(out))["verified"]
    out = solve_document(load_fixture("milp_int_infeasible"), bb=exact_bb.Settings(node_pivot_cap=1))
    assert out["status"] == "infeasible_unverified"
    assert out["certificate"]["exact_bb"]["reason"] == "node 0: pivot cap 1 reached"


def test_exact_bb_pivot_cap_is_in_tree_rules():
    out = roundtrip(solve_document(load_fixture("milp_bb_knapsack"), bb=exact_bb.Settings(node_pivot_cap=50)))
    assert out["bb_tree"]["rules"]["node_pivot_cap"] == "50"
    assert out["certificate"]["exact_bb"]["node_pivot_cap"] == "50"
    _, _, problem, integer, start = _tree_case("milp_bb_knapsack")
    check = exact_bb.verify_tree(problem, integer, out["bb_tree"], start, exact_bb.DEFAULT_NODE_CAP)
    assert not check["passed"] and check["reason"] == "tree: rules differ from the checker's"


@pytest.mark.parametrize("error", [
    simplex.SimplexError("artificial cannot leave the basis: [A | -I] is rank deficient"),
    simplex.SimplexError("pivot cap 7 reached"),
    ValueError("a column has lower bound above upper bound"),
])
def test_exact_bb_simplex_failure_is_skipped_not_raised(monkeypatch, error):
    def fail(p, *, max_pivots=None):
        raise error

    monkeypatch.setattr(simplex, "solve", fail)
    out = solve_document(load_fixture("milp_bb_knapsack"))
    bb = out["certificate"]["exact_bb"]
    assert out["status"] == "measured_gap" and bb["status"] == "skipped"
    assert bb["reason"] == f"node 0: {error}"


# Incumbent provenance -----------------------------------------------------------------------------------------------

def _record_starts(monkeypatch):
    calls = []
    real = exact_bb.run

    def spy(p, integer, start, settings, **kw):
        calls.append(start)
        return real(p, integer, start, settings, **kw)

    monkeypatch.setattr(exact_bb, "run", spy)
    return calls


def _assert_start_is_checked_incumbent(problem, integer, cert, calls):
    """A non-None start is the objective of an incumbent checked exactly feasible and integral."""
    for start in calls:
        if start is None:
            assert cert["incumbent"] is None
            continue
        inc = cert["incumbent"]
        assert inc is not None and inc["passed"]
        x = inc["x"]
        assert all(v.denominator == 1 for v, k in zip(x, integer) if k)
        res = residuals(problem, x, [F(0)] * problem.m, [F(0)] * problem.n)
        assert res["primal_violation"] == 0
        assert start == inc["objective"] == sum((c * v for c, v in zip(problem.c, x)), F(0))


@settings(max_examples=120)
@given(st.lists(st.sampled_from([0.0, 1.0, 0.5, 1.0 - 1e-12, 1e-12, 2.0, -1.0]), min_size=4, max_size=4))
def test_exact_bb_start_is_only_a_checked_incumbent(x):
    """Every candidate the solver could hand over (feasible, infeasible, fractional, snapped, out of bounds)."""
    inp = parse_budget(load_fixture("milp_bb_knapsack"))
    problem, _ = inp.lower()
    relaxation = solve_problem(problem).solution
    with pytest.MonkeyPatch.context() as mp:
        calls = _record_starts(mp)
        cert, _ = certify_milp(problem, inp.integer, "incumbent", tuple(x), relaxation, None)
    MODE_COUNTS[f"start_calls={len(calls)}"] += 1
    if not cert["incumbent"]["passed"]:
        assert calls == []
    _assert_start_is_checked_incumbent(problem, inp.integer, cert, calls)


@pytest.mark.parametrize("name", ["milp_gap", "milp_bb_knapsack", "milp_bb_group", "milp_int_infeasible"])
def test_exact_bb_start_from_solver_reports(monkeypatch, name):
    inp = parse_budget(load_fixture(name))
    problem, _ = inp.lower()
    rep = solve_milp_report(inp)
    calls = _record_starts(monkeypatch)
    cert, _ = certify_milp(problem, inp.integer, rep.termination, rep.incumbent, rep.relaxation, rep.fixed)
    assert len(calls) == 1
    _assert_start_is_checked_incumbent(problem, inp.integer, cert, calls)


def test_forged_start_objective_is_rejected():
    """Solver incumbent {a, d} = 13. A tree searched from a forged start of 14 prunes the true optimum {b, c} = 14
    (its node bound -14 >= -14) and would 'prove' 13. It is valid against its own start; the checker uses its own."""
    inp = parse_budget(load_fixture("milp_bb_knapsack"))
    problem, _ = inp.lower()
    fake = (1.0, 0.0, 0.0, 1.0)
    relaxation = solve_problem(problem).solution
    forged = exact_bb.search(problem, inp.integer, F(-14), exact_bb.DEFAULT_NODE_CAP)
    own = exact_bb.verify_tree(problem, inp.integer, forged, F(-14), exact_bb.DEFAULT_NODE_CAP)
    assert own["passed"] and own["best_x"] is None

    cert, _ = certify_milp(problem, inp.integer, "incumbent", fake, relaxation, None, bb_tree=forged)
    assert cert["incumbent"]["objective"] == -13
    assert cert["status"] == "unverified" and not cert["verified"]
    assert cert["exact_bb"]["status"] == "rejected"
    assert "start objective differs from the verified incumbent" in cert["exact_bb"]["reason"]

    # Relabelled with the true start, the forged pruning no longer follows the rules.
    relabelled = dict(forged, start_objective="-13")
    check = exact_bb.verify_tree(problem, inp.integer, relabelled, F(-13), exact_bb.DEFAULT_NODE_CAP)
    assert not check["passed"] and "rules give" in check["reason"]

    # Untampered, the checker's own search finds {b, c}.
    cert, _ = certify_milp(problem, inp.integer, "incumbent", fake, relaxation, None)
    assert cert["status"] == "incumbent_not_optimal" and cert["exact_bb"]["best_x"] == [0, 1, 1, 0]


# One test per attack, each with its own reason --------------------------------------------------------------------

def _knapsack_tree():
    _, out, problem, integer, start = _tree_case("milp_bb_knapsack")
    return out["bb_tree"], problem, integer, start


def _attack(name):
    if name == "farkas_sign_flipped":
        _, out, problem, integer, start = _tree_case("milp_int_infeasible")
        tree = copy.deepcopy(out["bb_tree"])
        assert tree["nodes"][1]["farkas"] == ["0", "0", "-1"]
        tree["nodes"][1]["farkas"] = ["0", "0", "1"]
        return tree, problem, integer, start
    tree, problem, integer, start = _knapsack_tree()
    tree = copy.deepcopy(tree)
    nodes = tree["nodes"]
    if name == "outcome_flipped":
        nodes[0]["outcome"] = "integral"
    elif name == "branch_column_wrong":
        nodes[0]["branch_column"] = "2"
    elif name == "child_dropped":
        assert nodes[-1]["parent"] == "6" and nodes[-1]["side"] == "up"
        del nodes[-1]
    elif name == "trailing_node_added":
        nodes.append(dict(copy.deepcopy(nodes[-1]), id=str(len(nodes))))
    elif name == "basis_not_dual_optimal":
        # All programs at 0, budget slack basic: primal feasible, but every benefit is unused.
        nodes[0]["basis"] = ["lower"] * problem.n + ["basic"] * problem.m
        eb = ExactBasis(problem, nodes[0]["basis"])
        # Primal feasible; y = 0, so a's reduced cost is its cost -12 < 0 at its lower bound: not dual optimal.
        assert eb.check()["primal_violation"] <= 0 and eb.duals()[1][0] == -12
    return tree, problem, integer, start


ATTACKS = {
    "outcome_flipped": "node 0: outcome 'integral', rules give 'branched'",
    "branch_column_wrong": "node 0: branch column",
    "child_dropped": "tree: node 8 missing",
    "trailing_node_added": "tree: 1 node(s) beyond the search",
    "basis_not_dual_optimal": "node 0: basis is not optimal for the node LP",
    "farkas_sign_flipped": "node 1: Farkas ray does not verify: ray has a positive multiplier on an inequality row",
}


@pytest.mark.parametrize("attack", sorted(ATTACKS))
def test_tamper_attack_rejected_with_its_reason(attack):
    tree, problem, integer, start = _attack(attack)
    check = exact_bb.verify_tree(problem, integer, roundtrip(tree), start, exact_bb.DEFAULT_NODE_CAP)
    assert not check["passed"] and check["reason"] == ATTACKS[attack]


def test_tamper_attack_reasons_are_distinct():
    assert len(set(ATTACKS.values())) == len(ATTACKS)


# Determinism of the tree ------------------------------------------------------------------------------------------

def test_tree_identical_across_runs(tmp_path):
    script = Path(__file__).resolve().parent / "check_tree_identical.py"
    runs = []
    for k in range(2):
        dump = tmp_path / f"tree{k}.json"
        proc = subprocess.run([sys.executable, str(script), "--dump", str(dump)], capture_output=True, check=True)
        runs.append((proc.stdout, dump.read_bytes()))
    assert runs[0] == runs[1]
    sha = runs[0][0].decode().strip()
    assert sha == canonical.sha256(canonical.loads(runs[0][1]))
    assert sha == solve_document(load_fixture("milp_bb_knapsack"))["bb_tree_sha256"]
