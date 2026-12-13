from dataclasses import replace
from fractions import Fraction

from helpers import MODE_COUNTS, budget_instances, num, roundtrip
from hypothesis import given, settings
from hypothesis import strategies as st

from clara_core import canonical
from clara_core.cli import verify_documents
from clara_core.lp.certify import certify
from clara_core.lp.schema import build_result, parse_budget
from clara_core.lp.solve import solve_document, solve_problem


def _solve(doc):
    out = solve_document(roundtrip(doc))
    MODE_COUNTS[out["certificate"]["mode"]] += 1
    assert out["status"] == "optimal", out["model_status"]
    assert out["certificate"]["verified"], out["certificate"]["reason"]
    return out


@settings(max_examples=300)
@given(budget_instances())
def test_random_instances_verify_exact_and_tolerance(doc):
    inp = parse_budget(roundtrip(doc))
    problem, _ = inp.lower()
    report = solve_problem(problem)
    for limit in (200, 0):
        cert = build_result(inp, report, exact_limit=limit).certificate
        MODE_COUNTS[cert["mode"]] += 1
        assert cert["mode"] == ("exact" if limit else "tolerance")
        assert cert["verified"], cert["reason"]


@settings(max_examples=100)
@given(budget_instances(), st.integers(2, 7))
def test_objective_scales_with_benefit(doc, k):
    base = _solve(doc)["objective_exact"]
    scaled = dict(doc, programs=[dict(p, benefit=num(Fraction(p["benefit"]) * k)) for p in doc["programs"]])
    assert _solve(scaled)["objective_exact"] == k * base


@settings(max_examples=100)
@given(budget_instances(), st.builds(Fraction, st.integers(0, 40), st.sampled_from([1, 2, 3])))
def test_raising_budget_never_lowers_optimum(doc, delta):
    base = _solve(doc)["objective_exact"]
    more = dict(doc, budget=num(Fraction(doc["budget"]) + delta))
    assert _solve(more)["objective_exact"] >= base


def _dual_nondegenerate(out) -> bool:
    """Every nonbasic column and row has a nonzero exact dual: then the primal optimum is unique."""
    ex = out["certificate"]["exact"]
    cols = all(r != 0 for r, s in zip(ex["reduced_costs"], out["col_basis"]) if s != "basic")
    rows = all(y != 0 for y, s in zip(ex["row_duals"], out["row_basis"]) if s != "basic")
    return cols and rows


@settings(max_examples=100)
@given(budget_instances(), st.data())
def test_permuting_programs_permutes_x(doc, data):
    perm = data.draw(st.permutations(range(len(doc["programs"]))))
    base = _solve(doc)
    permuted = _solve(dict(doc, programs=[doc["programs"][j] for j in perm]))
    assert permuted["objective_exact"] == base["objective_exact"]
    if _dual_nondegenerate(base):
        x = base["certificate"]["exact"]["x"]
        assert permuted["certificate"]["exact"]["x"] == [x[j] for j in perm]


@settings(max_examples=100)
@given(budget_instances(), st.data())
def test_tampered_certificate_fails(doc, data):
    doc = roundtrip(doc)
    problem, _ = parse_budget(doc).lower()
    sol = solve_problem(problem).solution
    field = data.draw(st.sampled_from(["x", "row_duals"]))
    values = list(getattr(sol, field))
    i = data.draw(st.integers(0, len(values) - 1))
    values[i] += max(1e-6, abs(values[i]) * 1e-6) * data.draw(st.sampled_from([1, -1]))

    cert = certify(problem, replace(sol, **{field: tuple(values)}))
    MODE_COUNTS[cert["mode"]] += 1
    assert cert["mode"] == "exact" and not cert["verified"]

    out = solve_document(doc)
    out[field][i] = canonical.float_str(values[i])
    assert not verify_documents(doc, out)["verified"]
