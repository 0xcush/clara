import json
from pathlib import Path

import pytest
from helpers import FIXTURES, load_fixture, with_sweep

from clara_core.lp.schema import InputError, parse_budget
from clara_core.lp.solve import solve_document
from clara_core.milp.certify import MILP_STATUSES
from clara_core.milp.schema import SOLVER_CLAIM_LABELS

SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"


def _schema(name):
    return json.loads((SCHEMAS / name).read_text())


def _keys_match(schema_obj, record):
    assert set(schema_obj["required"]) == set(record) == set(schema_obj["properties"])


def test_result_schema_lists_every_field():
    schema = _schema("lp_result.schema.json")
    defs = schema["$defs"]
    out = solve_document(load_fixture("lp_ranging"))
    _keys_match(schema, out)
    assert set(defs["certificate"]["required"]) == set(out["certificate"])
    _keys_match(defs["sensitivity"], out["sensitivity"])
    assert set(defs["sensitivity"]["properties"]["comparison"]["oneOf"][0]["required"]) == set(
        out["sensitivity"]["comparison"])
    _keys_match(defs["tradeoff"], out["tradeoff"])
    _keys_match(defs["tradeoff"]["properties"]["points"]["items"], out["tradeoff"]["points"][0])
    _keys_match(defs["breakpoints"], out["tradeoff"]["breakpoints"])
    _keys_match(defs["breakpoints"]["properties"]["segments"]["items"], out["tradeoff"]["breakpoints"]["segments"][0])
    assert set(defs["report"]["required"]) <= set(out["tradeoff"]["points"][0]["report"])


def test_milp_result_schema_lists_every_field():
    schema = _schema("milp_result.schema.json")
    defs = schema["$defs"]
    out = solve_document(with_sweep(load_fixture("milp_zero_gap"), [5, 10]))
    _keys_match(schema, out)
    _keys_match(defs["certificate"], out["certificate"])
    _keys_match(defs["certificate"]["properties"]["incumbent"]["oneOf"][0], out["certificate"]["incumbent"])
    _keys_match(schema["properties"]["solver_claims"], out["solver_claims"])
    _keys_match(schema["properties"]["sensitivity"]["oneOf"][0], out["sensitivity"])
    point = schema["properties"]["tradeoff"]["oneOf"][0]["properties"]["points"]["items"]
    _keys_match(point, out["tradeoff"]["points"][0])
    _keys_match(point["properties"]["report"], out["tradeoff"]["points"][0]["report"])
    assert out["status"] in defs["status"]["enum"]
    assert out["proof"] in defs["proof"]["enum"]
    _keys_match(defs["exact_bb"], out["certificate"]["exact_bb"])
    assert out["certificate"]["exact_bb"]["status"] in defs["exact_bb"]["properties"]["status"]["enum"]
    assert set(defs["status"]["enum"]) == set(MILP_STATUSES)
    assert set(schema["properties"]["solver_claims"]["properties"]["label"]["enum"]) == set(SOLVER_CLAIM_LABELS)


def test_bb_tree_schema_lists_every_field():
    schema = _schema("bb_tree.schema.json")
    defs = schema["$defs"]
    out = solve_document(with_sweep(load_fixture("milp_bb_group"), [9, 10]))
    trees = [out["bb_tree"]] + [p["bb_tree"] for p in out["tradeoff"]["points"]]
    assert all(t is not None for t in trees)
    for tree in trees:
        _keys_match(schema, tree)
        assert tree["format"] == defs["format"]["const"] == schema["$id"]
        for node in tree["nodes"]:
            _keys_match(defs["node"], node)
            for key in ("side", "lp", "outcome"):
                assert node[key] in defs[key]["enum"]
            if node["basis"] is not None:
                assert set(node["basis"]) <= set(defs["basis"]["oneOf"][0]["items"]["enum"])


def test_input_schema_covers_fixtures():
    schema = _schema("budget_input.schema.json")
    prog = schema["properties"]["programs"]["items"]["properties"]
    for path in sorted(FIXTURES.glob("*.json")):
        if path.stem.startswith("appraisal_"):
            continue  # not a budget document; covered by test_appraisal.py
        doc = load_fixture(path.stem)
        assert doc["schema_version"] in schema["properties"]["schema_version"]["enum"]
        assert set(doc) <= set(schema["properties"])
        for p in doc["programs"]:
            assert set(p) <= set(prog)


@pytest.mark.parametrize("patch, message", [
    ({"budget_sweep": ["1", "x"]}, "budget_sweep[1]"),
    ({"budget_sweep": ["1", "1.0"]}, "duplicate budget"),
    ({"budget_sweep": []}, "non-empty"),
    ({"programs": [{"id": "a", "kind": "binary", "benefit": "1", "cost": "1", "hi": "2"}]}, "lo 0 and hi 1"),
    ({"programs": [{"id": "a", "kind": "integer", "benefit": "1", "cost": "1", "hi": "2.5"}]}, "integral"),
    ({"programs": [{"id": "a", "kind": "lumpy", "benefit": "1", "cost": "1"}]}, "kind"),
])
def test_input_v1_validation(patch, message):
    with pytest.raises(InputError, match=message.replace("[", r"\[").replace("]", r"\]")):
        parse_budget(dict(load_fixture("lp_ranging"), **patch))


def test_input_v0_rejects_v1_fields():
    with pytest.raises(InputError, match="budget_sweep"):
        parse_budget(dict(load_fixture("budget_small"), budget_sweep=["1"]))
