"""Debt dynamics: a hand-worked path, exact contribution sums, shocks and tamper rejection.

The three-year arithmetic (ratios, not percents):

    d_2023 = 2/5
    2024: i 1/5, pi 0, g 0, pb 0, sfa 0
        d = (2/5)*(6/5) = 12/25
        change = interest = 2/25
    2025: i 1/10, pi 0, g 0, pb 0, sfa 1/50
        d = (12/25)*(11/10) + 1/50 = 66/125 + 1/50 = 137/250
        change = 17/250, interest = 6/125, sfa = 1/50
    2026: i 0, pi 0, g 1/4, pb 1/5, sfa 0
        d = (137/250)*(4/5) - 1/5 = 548/1250 - 250/1250 = 149/625
        change = growth = -137/1250, primary balance = -1/5, together -387/1250
    peak is 2025 at 137/250 (above 12/25 and 2/5; 149/625 is lower).

A one-year path with every contribution nonzero is checked separately:
d = 1/2, i = pi = 1/5, g = 1/4, pb = 1/10, sfa = 1/50 gives d' = 8/25.
"""

import ast
import json
import re
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import pytest

from clara_core import canonical
from clara_core.fiscal import InputError, fiscal, verify_fiscal

SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"
_NUMBER = re.compile(r"^-?\d+(\.\d+)?$|^-?\d+/\d+$")

# Opening stock 2/5 in 2023. Shocks are the usual sizes: -1 pp of growth, +200 bp, -1 pp of pb.
THREE_YEAR = {
    "schema_version": "clara.core.fiscal/0",
    "comment": "Hand-worked three-year path; the arithmetic is in the module test.",
    "initial": {"year": "2023", "debt": "0.4"},
    "years": [
        {"year": "2024", "interest": "0.2", "inflation": "0", "growth": "0", "primary_balance": "0", "sfa": "0"},
        {"year": "2025", "interest": "0.1", "inflation": "0", "growth": "0", "primary_balance": "0", "sfa": "0.02"},
        {"year": "2026", "interest": "0", "inflation": "0", "growth": "0.25", "primary_balance": "0.2", "sfa": "0"},
    ],
    "shocks": {"growth": "-0.01", "interest": "0.02", "primary_balance": "-0.01"},
}

# debt, change, stabilising pb, interest, growth, inflation, primary_balance, sfa
_HAND = {
    "2024": ("12/25", "2/25", "2/25", "2/25", "0", "0", "0", "0"),
    "2025": ("137/250", "17/250", "17/250", "6/125", "0", "0", "0", "1/50"),
    "2026": ("149/625", "-387/1250", "-137/1250", "0", "-137/1250", "0", "-1/5", "0"),
}


def _schema(name):
    return json.loads((SCHEMAS / name).read_text())


def _keys_match(schema_obj, record):
    assert set(schema_obj["required"]) == set(record) == set(schema_obj["properties"])


def _fracs(row):
    c = row["contributions"]
    return [Fraction(v) for v in (
        row["debt"], row["change"], row["stabilising_primary_balance"],
        c["interest"], c["growth"], c["inflation"], c["primary_balance"], c["sfa"],
    )]


def test_hand_three_year():
    out = fiscal(THREE_YEAR)
    assert out["initial"] == {"year": Fraction(2023), "debt": Fraction(2, 5)}
    assert [row["year"] for row in out["years"]] == [Fraction(y) for y in (2024, 2025, 2026)]
    for row in out["years"]:
        assert _fracs(row) == [Fraction(v) for v in _HAND[str(row["year"])]]
    assert out["peak"] == {"year": Fraction(2025), "debt": Fraction(137, 250)}
    by_name = {s["name"]: s for s in out["scenarios"]}
    assert list(by_name) == ["baseline", "growth", "interest", "primary_balance", "combined"]
    assert [p["debt"] for p in by_name["baseline"]["path"]] == [
        Fraction(2, 5), Fraction(12, 25), Fraction(137, 250), Fraction(149, 625)]
    # Combined, 2024: i = 1/5+1/50, g = pb = -1/100. d = (2/5)*(122/99) + 1/100 = 4979/9900.
    assert by_name["combined"]["path"][1]["debt"] == Fraction(4979, 9900)
    assert verify_fiscal(THREE_YEAR, out)["verified"]
    loaded = canonical.loads(canonical.dumps(out))
    assert verify_fiscal(THREE_YEAR, loaded)["verified"]
    assert canonical.dumps(out) == canonical.dumps(loaded)


def test_decomposition_sums_exactly():
    out = fiscal(THREE_YEAR)
    previous = out["initial"]["debt"]
    for row in out["years"]:
        parts = row["contributions"]
        assert sum(parts.values(), start=Fraction(0)) == row["change"] == row["debt"] - row["debt_previous"]
        assert row["debt_previous"] == previous
        previous = row["debt"]


def test_all_five_contributions_nonzero():
    """d = 1/2, i = pi = 1/5, g = 1/4, pb = 1/10, sfa = 1/50.

    den = (6/5)*(5/4) = 3/2. interest = inflation magnitude = (1/2)*(1/5)/(3/2) = 1/15.
    growth = primary balance = -1/10. sfa = 1/50. d' = (1/2)*(4/5) - 1/10 + 1/50 = 8/25.
    """
    doc = {
        "schema_version": "clara.core.fiscal/0",
        "initial": {"year": "1", "debt": "1/2"},
        "years": [{"year": "2", "interest": "1/5", "inflation": "1/5", "growth": "1/4",
                   "primary_balance": "1/10", "sfa": "1/50"}],
        "shocks": {"growth": "0", "interest": "0", "primary_balance": "0"},
    }
    row = fiscal(doc)["years"][0]
    # pb* = (1/2)*(4/5) + 1/50 - 1/2 = -2/25.
    assert _fracs(row) == [Fraction(v) for v in (
        "8/25", "-9/50", "-2/25", "1/15", "-1/10", "-1/15", "-1/10", "1/50")]
    assert sum(row["contributions"].values(), start=Fraction(0)) == row["change"]


def test_zero_shock_scenario_equals_baseline():
    shocked = fiscal(THREE_YEAR)
    base = {s["name"]: s for s in shocked["scenarios"]}
    assert base["growth"]["path"] != base["baseline"]["path"]
    zeros = deepcopy(THREE_YEAR)
    zeros["shocks"] = {"growth": "0", "interest": "0", "primary_balance": "0"}
    out = fiscal(zeros)
    paths = [s["path"] for s in out["scenarios"]]
    assert all(p == paths[0] for p in paths)
    assert paths[0] == base["baseline"]["path"]
    assert out["years"] == shocked["years"]
    assert out["peak"] == shocked["peak"]


def test_stabilising_primary_balance_holds_debt():
    out = fiscal(THREE_YEAR)
    for row, spec in zip(out["years"], THREE_YEAR["years"]):
        d_prev = row["debt_previous"]
        i = Fraction(spec["interest"])
        pi = Fraction(spec["inflation"])
        g = Fraction(spec["growth"])
        sfa = Fraction(spec["sfa"])
        pb = row["stabilising_primary_balance"]
        held = d_prev * (1 + i) / ((1 + pi) * (1 + g)) - pb + sfa
        assert held == d_prev


def test_peak_is_the_earliest_maximum():
    # Debt falls, so the opening stock is the peak.
    falling = {
        "schema_version": "clara.core.fiscal/0",
        "initial": {"year": "2020", "debt": "1/2"},
        "years": [{"year": "2021", "interest": "0", "inflation": "0", "growth": "0",
                   "primary_balance": "1/10", "sfa": "0"}],
        "shocks": {"growth": "0", "interest": "0", "primary_balance": "0"},
    }
    assert fiscal(falling)["peak"] == {"year": Fraction(2020), "debt": Fraction(1, 2)}
    # Rises to 1/2 and stays there: the first year at 1/2 wins, not the later tie.
    tied = {
        "schema_version": "clara.core.fiscal/0",
        "initial": {"year": "1", "debt": "1/5"},
        "years": [
            {"year": "2", "interest": "0", "inflation": "0", "growth": "0", "primary_balance": "-3/10", "sfa": "0"},
            {"year": "3", "interest": "0", "inflation": "0", "growth": "0", "primary_balance": "0", "sfa": "0"},
        ],
        "shocks": {"growth": "0", "interest": "0", "primary_balance": "0"},
    }
    out = fiscal(tied)
    assert [row["debt"] for row in out["years"]] == [Fraction(1, 2), Fraction(1, 2)]
    assert out["peak"] == {"year": Fraction(2), "debt": Fraction(1, 2)}


def _number_paths(obj, prefix=""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from _number_paths(value, f"{prefix}.{key}")
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from _number_paths(value, f"{prefix}[{i}]")
    elif isinstance(obj, str) and _NUMBER.match(obj):
        yield prefix, obj


def _put(obj, path, value):
    cur = obj
    parts = [p for p in path.replace("]", "").split("[") if p]
    steps = []
    for part in parts:
        for piece in part.split("."):
            if piece:
                steps.append(int(piece) if piece.isdigit() else piece)
    for step in steps[:-1]:
        cur = cur[step]
    cur[steps[-1]] = value


def test_verify_rejects_any_altered_number():
    loaded = canonical.loads(canonical.dumps(fiscal(THREE_YEAR)))
    assert verify_fiscal(THREE_YEAR, loaded)["verified"]
    seen = list(_number_paths(loaded))
    assert len(seen) > 20
    for path, text in seen:
        tampered = deepcopy(loaded)
        shifted = canonical.fraction_str(canonical.parse_number(text) + 1)
        assert shifted != text
        _put(tampered, path, shifted)
        verdict = verify_fiscal(THREE_YEAR, tampered)
        assert verdict["verified"] is False, path
        assert verdict["mismatch"] or verdict["decomposition_defects"]
    # A contribution moved onto another still sums, and is still rejected.
    compensated = deepcopy(loaded)
    row = compensated["years"][0]["contributions"]
    row["interest"] = canonical.fraction_str(Fraction(row["interest"]) + Fraction(1, 100))
    row["sfa"] = canonical.fraction_str(Fraction(row["sfa"]) - Fraction(1, 100))
    verdict = verify_fiscal(THREE_YEAR, compensated)
    assert verdict["verified"] is False
    assert verdict["decomposition_defects"] == []
    assert "years" in verdict["mismatch"]
    # The hash alone is enough.
    hashed = deepcopy(loaded)
    hashed["output_sha256"] = "0" * 64
    verdict = verify_fiscal(THREE_YEAR, hashed)
    assert verdict["verified"] is False and verdict["mismatch"] == ["output_sha256"]
    assert verdict["decomposition_defects"] == []


def test_determinism():
    first = canonical.dumps(fiscal(THREE_YEAR))
    second = canonical.dumps(fiscal(json.loads(json.dumps(THREE_YEAR))))
    reversed_keys = {k: THREE_YEAR[k] for k in reversed(tuple(THREE_YEAR))}
    third = canonical.dumps(fiscal(reversed_keys))
    assert first == second == third


def test_result_schema_lists_every_field():
    schema = _schema("fiscal_result.schema.json")
    defs = schema["$defs"]
    out = canonical.loads(canonical.dumps(fiscal(THREE_YEAR)))
    _keys_match(schema, out)
    _keys_match(defs["year"], out["years"][0])
    _keys_match(defs["contributions"], out["years"][0]["contributions"])
    _keys_match(defs["point"], out["peak"])
    _keys_match(defs["scenario"], out["scenarios"][0])
    _keys_match(defs["scenario"]["properties"]["shocks"], out["scenarios"][0]["shocks"])
    _keys_match(defs["certificate"], out["certificate"])
    assert [s["name"] for s in out["scenarios"]] == defs["scenario"]["properties"]["name"]["enum"]


def test_input_schema_covers_the_example():
    schema = _schema("fiscal_input.schema.json")
    assert set(THREE_YEAR) <= set(schema["properties"])
    assert set(schema["required"]) <= set(THREE_YEAR)
    assert THREE_YEAR["schema_version"] == schema["properties"]["schema_version"]["const"]


@pytest.mark.parametrize("patch, message", [
    ({"years": []}, "non-empty"),
    ({"years": [{"year": "2024", "interest": "0", "inflation": "0", "growth": "0",
                 "primary_balance": "0", "sfa": "0"},
                {"year": "2026", "interest": "0", "inflation": "0", "growth": "0",
                 "primary_balance": "0", "sfa": "0"}]}, "next calendar year"),
    ({"years": [{"year": "2024.5", "interest": "0", "inflation": "0", "growth": "0",
                 "primary_balance": "0", "sfa": "0"}]}, "integer year"),
    ({"extra": "1"}, "unknown"),
    ({"shocks": {"growth": "0", "interest": "0"}}, "missing"),
])
def test_input_validation(patch, message):
    doc = deepcopy(THREE_YEAR)
    doc.update(patch)
    with pytest.raises(InputError, match=message):
        fiscal(doc)


def test_singular_denominator_rejected():
    doc = deepcopy(THREE_YEAR)
    doc["years"][0]["growth"] = "-1"
    with pytest.raises(InputError, match="nonzero"):
        fiscal(doc)
    doc = deepcopy(THREE_YEAR)
    doc["shocks"]["growth"] = "-1"
    with pytest.raises(InputError, match="scenario growth"):
        fiscal(doc)


def test_module_imports_no_solver():
    tree = ast.parse(Path(__file__).resolve().parents[1].joinpath("clara_core", "fiscal.py").read_text())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    assert not mods & {"highspy", "scipy", "clara_core.lp.solve", "clara_core.milp.solve"}
