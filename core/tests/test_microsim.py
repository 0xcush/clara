"""Static tax-transfer microsimulation: a hand-worked sample, and a second path that must agree.

The twenty-household sample (tests/fixtures/microsim_child_vat/households.json) omits population_unit, so the
default person weighting applies. Weight 1, two members, one child, market income 2k for the pair k = 1..10.
The analysis weight is weight * members = 2. Household mode, which reproduces the earlier unscaled figures, is
checked separately.

Baseline. Allowance 0, tax 0 below 100, VAT 0, no transfer. Disposable income equals market income.
Per-capita disposable income is k for each pair. Poverty line 5. W = 40.

    Poor: k = 1..4, eight households, analysis weight 16. FGT0 = 16/40 = 2/5
    gaps 4/5, 3/5, 2/5, 1/5, twice each, each household weight 2: weighted sum 8
    FGT1 = 8/40 = 1/5
    Q = 2 * 2 * (1+...+10) = 220
    pair k contributes 2*k*(8k-6) + 2*k*(8k-2) = 32k^2 - 16k
    sum = 32*385 - 16*55 = 11440
    G = 11440/(40*220) - 1 = 3/10
    fiscal cost = 0, on the sampling weight

Reform. The same tax, which is still zero. VAT 1/5 on a consumption share of 1/2. A transfer of 2 per
child, and every household has one child and per-capita market income at most 10, so each is paid 2.
Pre-VAT resources Y+2, VAT (Y+2)/10, disposable 9(Y+2)/10. Per-capita disposable income (9/10)(k+1).

    VAT revenue = (1/10) * sum(Y+2) = 260/10 = 26, transfers = 40, fiscal cost = -14
    Q = 2 * 2 * (9/10) * (2+...+11) = 234
    pair k contributes (72/5)*(k+1)*(2k-1); sum of (k+1)*(2k-1) = 815; numerator = (72/5)*815 = 11736
    G = 11736/(40*234) - 1 = 33/130
    poor while (9/10)(k+1) < 5, so k = 1..4, analysis weight 16, FGT0 = 2/5
    gaps 16/25, 23/50, 7/25, 1/10, twice each, weight 2: weighted sum 148/25
    FGT1 = (148/25)/40 = 37/250

Difference, reform minus baseline: fiscal cost -14, Gini 33/130 - 3/10 = -3/65, FGT0 0,
FGT1 37/250 - 1/5 = -13/250.

Poorest decile, h01 and h02, analysis weight 2 each. Reform disposable 18/5, gain 8/5, decile sum 32/5.
Population net transfer 28. Mean gain 8/5, share (32/5)/28 = 8/35.
Richest decile, Y = 20. Gain -1/5, decile sum -4/5, share -1/35.
"""

import ast
import json
import re
import subprocess
import sys
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from clara_core import canonical
from clara_core.microsim import InputError, microsim, verify_microsim

CORE = Path(__file__).resolve().parents[1]
SCHEMAS = CORE / "schemas"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "microsim_child_vat" / "households.json"
_NUMBER = re.compile(r"^-?\d+(\.\d+)?$|^-?\d+/\d+$")
PRODUCER = {
    "_tax_from_brackets", "_entitlement", "_account", "_stat_weight", "_gini_sorted", "_fgt",
    "_decile_table", "_policy_block", "_difference_block", "_document", "microsim",
}
VERIFIER = {
    "_v_tax", "_v_entitlement", "_v_account", "_v_stat_weight", "_v_gini", "_v_fgt", "_v_decile_table",
    "_v_policy", "_v_difference", "_recompute", "verify_microsim",
}


def _load():
    return canonical.loads(FIXTURE.read_bytes())


def _schema(name):
    return json.loads((SCHEMAS / name).read_text())


def _keys_match(schema_obj, record):
    assert set(schema_obj["required"]) == set(record) == set(schema_obj["properties"])


def _policy(vat="0", transfers=None, brackets=None, allowance="0"):
    return {
        "allowance": allowance,
        "brackets": brackets or [{"up_to": None, "rate": "0"}],
        "vat_rate": vat,
        "transfers": [] if transfers is None else transfers,
    }


def _hh(hid, income, **kw):
    row = {
        "id": hid, "weight": "1", "members": "1", "adults": "1",
        "market_income": str(income), "income_unit": "household", "vat_consumption_share": "0",
    }
    row.update(kw)
    return row


def _doc(households, baseline=None, reform=None, line="5"):
    base = baseline if baseline is not None else _policy()
    return {
        "schema_version": "clara.core.microsim/0",
        "poverty_line": line,
        "households": households,
        "baseline": base,
        "reform": base if reform is None else reform,
    }


def _by_id(block):
    return {row["id"]: row for row in block["households"]}


def test_hand_child_vat_sample():
    out = microsim(_load())
    assert out["population_unit"] == "person"
    base, reform, diff = out["baseline"], out["reform"], out["difference"]
    assert base["fiscal_cost"] == 0
    assert base["gini"] == Fraction(3, 10)
    assert base["fgt0"] == Fraction(2, 5)
    assert base["fgt1"] == Fraction(1, 5)
    assert reform["fiscal_cost"] == -14
    assert reform["gini"] == Fraction(33, 130)
    assert reform["fgt0"] == Fraction(2, 5)
    assert reform["fgt1"] == Fraction(37, 250)
    assert diff["fiscal_cost"] == -14
    assert diff["gini"] == Fraction(-3, 65)
    assert diff["fgt0"] == 0
    assert diff["fgt1"] == Fraction(-13, 250)
    assert [row["income_tax"] for row in base["households"]] == [0] * 20
    assert [row["transfer_total"] for row in base["households"]] == [0] * 20
    assert [row["transfer_total"] for row in reform["households"]] == [2] * 20
    b01, r01 = _by_id(base)["h01"], _by_id(reform)["h01"]
    assert (b01["disposable"], b01["per_capita"]) == (Fraction(2), Fraction(1))
    assert r01["vat"] == Fraction(2, 5)
    assert (r01["disposable"], r01["per_capita"]) == (Fraction(18, 5), Fraction(9, 5))
    r20 = _by_id(reform)["h20"]
    assert (r20["disposable"], r20["per_capita"]) == (Fraction(99, 5), Fraction(99, 10))
    for block in (base, reform):
        for row in block["households"]:
            assert row["disposable"] == row["market_income"] - row["income_tax"] - row["vat"] + row["transfer_total"]
            assert row["per_capita"] == row["disposable"] / row["members"]
        for decile in block["deciles"]:
            assert decile["mean_gain"] * decile["weight"] == decile["net_transfer"]
    assert sum(row["share"] for row in reform["deciles"]) == 1
    poor, rich = reform["deciles"][0], reform["deciles"][9]
    assert poor["households"] == ["h01", "h02"]
    assert poor["weight"] == 4
    assert poor["mean_gain"] == Fraction(8, 5)
    assert poor["net_transfer"] == Fraction(32, 5)
    assert poor["share"] == Fraction(8, 35)
    assert rich["households"] == ["h19", "h20"]
    assert rich["mean_gain"] == Fraction(-1, 5)
    assert rich["net_transfer"] == Fraction(-4, 5)
    assert rich["share"] == Fraction(-1, 35)
    assert diff["deciles"][0]["weight"] == 4
    assert diff["deciles"][0]["mean_gain"] == Fraction(8, 5)
    assert diff["deciles"][0]["net_transfer"] == Fraction(32, 5)
    assert diff["deciles"][0]["share"] == Fraction(8, 35)
    for row, change in zip(base["households"], diff["households"]):
        assert change["disposable"] == _by_id(reform)[row["id"]]["disposable"] - row["disposable"]
    assert verify_microsim(_load(), out)["problems"] == []
    loaded = canonical.loads(canonical.dumps(out))
    assert verify_microsim(_load(), loaded)["problems"] == []
    assert canonical.dumps(out) == canonical.dumps(loaded)


def test_household_unit_reproduces_the_earlier_figures():
    """population_unit household is the weighting this sample used before the person default.

    W = 20, Q = 110, numerator 2860, G = 2860/2200 - 1 = 3/10, FGT0 = 8/20 = 2/5, FGT1 = 4/20 = 1/5.
    Reform Q = 117, numerator 2934, G = 2934/2340 - 1 = 33/130, FGT1 = (74/25)/20 = 37/250.
    Poorest decile sum 16/5, population net transfer 14, share (16/5)/14 = 8/35. Richest decile sum -2/5.
    Fiscal cost is the same sum over households as under person weighting.
    """
    doc = _load()
    doc["population_unit"] = "household"
    out = microsim(doc)
    assert out["population_unit"] == "household"
    base, reform, diff = out["baseline"], out["reform"], out["difference"]
    assert base["fiscal_cost"] == 0
    assert base["gini"] == Fraction(3, 10)
    assert base["fgt0"] == Fraction(2, 5)
    assert base["fgt1"] == Fraction(1, 5)
    assert reform["fiscal_cost"] == -14
    assert reform["gini"] == Fraction(33, 130)
    assert reform["fgt0"] == Fraction(2, 5)
    assert reform["fgt1"] == Fraction(37, 250)
    assert diff["fiscal_cost"] == -14
    assert diff["gini"] == Fraction(-3, 65)
    assert diff["fgt0"] == 0
    assert diff["fgt1"] == Fraction(-13, 250)
    poor, rich = reform["deciles"][0], reform["deciles"][9]
    assert poor["households"] == ["h01", "h02"]
    assert poor["weight"] == 2
    assert poor["mean_gain"] == Fraction(8, 5)
    assert poor["net_transfer"] == Fraction(16, 5)
    assert poor["share"] == Fraction(8, 35)
    assert rich["net_transfer"] == Fraction(-2, 5)
    assert rich["share"] == Fraction(-1, 35)
    person = microsim(_load())
    assert person["baseline"]["fiscal_cost"] == base["fiscal_cost"]
    assert person["reform"]["fiscal_cost"] == reform["fiscal_cost"]
    assert person["baseline"]["households"] == base["households"]
    assert person["reform"]["households"] == reform["households"]
    assert verify_microsim(doc, out)["verified"]


def test_person_fgt0_counts_a_household_once_per_member():
    # Line 10. Sampling weights are 1. A five-person household at per-capita 1 is poor; a one-person
    # household at per-capita 20 is not. Person FGT0 = 5/6. Household FGT0 = 1/2.
    # Swapping who is poor gives person FGT0 = 1/6, and 5/6 = 5 * 1/6.
    large_poor = _hh("large", 5, members="5", adults="5")
    small_rich = _hh("small", 20, members="1", adults="1")
    person = _doc([large_poor, small_rich], line="10")
    explicit = deepcopy(person)
    explicit["population_unit"] = "person"
    omitted_out, explicit_out = microsim(person), microsim(explicit)
    assert omitted_out["population_unit"] == explicit_out["population_unit"] == "person"
    for side in ("baseline", "reform", "difference"):
        assert omitted_out[side] == explicit_out[side]
    assert omitted_out["baseline"]["fgt0"] == Fraction(5, 6)
    household = deepcopy(person)
    household["population_unit"] = "household"
    assert microsim(household)["baseline"]["fgt0"] == Fraction(1, 2)
    only_small = _doc([
        _hh("large", 100, members="5", adults="5"),
        _hh("small", 1, members="1", adults="1"),
    ], line="10")
    assert microsim(only_small)["baseline"]["fgt0"] == Fraction(1, 6)
    assert microsim(person)["baseline"]["fgt0"] == 5 * microsim(only_small)["baseline"]["fgt0"]
    assert verify_microsim(person, microsim(person))["verified"]
    assert verify_microsim(household, microsim(household))["verified"]


def test_person_gini_weights_by_members():
    # w = 1, members 1, y = 1 and w = 1, members 3, y = 3.
    # Person: weights 1 and 3. Numerator 1*1*1 + 3*3*5 = 46, W Q = 40, G = 46/40 - 1 = 3/20.
    # Household: weights 1 and 1. Numerator 10, W Q = 8, G = 10/8 - 1 = 1/4.
    rows = [
        _hh("a", 1, members="1", adults="1"),
        _hh("b", 9, members="3", adults="3"),
    ]
    person = microsim(_doc(rows))["baseline"]
    household = microsim(_doc(rows) | {"population_unit": "household"})["baseline"]
    assert person["gini"] == Fraction(3, 20)
    assert household["gini"] == Fraction(1, 4)
    assert person["gini"] != household["gini"]


def test_decile_rank_and_mean_use_person_weights():
    # Baseline per-capita order filler, a, b, rich at 1, 10, 20, 100.
    # Person weights 2, 1, 2, 15, W = 20, width 2. Midpoints 1, 2.5, 4, 12.5, so a and b share decile 2.
    # Reform pays 3 per member. Gains 6, 3, 6, 3. Decile mean (1*3 + 2*6) / 3 = 5, net 15.
    grant = _policy(transfers=[{
        "id": "g", "amount": "3", "unit": "member", "threshold_per_capita": "1000",
    }])
    doc = _doc([
        _hh("filler", 2, members="2", adults="2"),
        _hh("a", 10, members="1", adults="1"),
        _hh("b", 40, members="2", adults="2"),
        _hh("rich", 100, weight="15", members="1", adults="1"),
    ], reform=grant)
    decile = microsim(doc)["reform"]["deciles"][1]
    assert decile["households"] == ["a", "b"]
    assert decile["weight"] == 3
    assert decile["mean_gain"] == 5
    assert decile["net_transfer"] == 15
    assert verify_microsim(doc, microsim(doc))["verified"]


def test_population_unit_tamper_is_refused():
    doc = _load()
    out = canonical.loads(canonical.dumps(microsim(doc)))
    flipped = deepcopy(out)
    flipped["population_unit"] = "household"
    assert verify_microsim(doc, flipped)["verified"] is False
    as_household = deepcopy(doc)
    as_household["population_unit"] = "household"
    verdict = verify_microsim(as_household, out)
    assert verdict["verified"] is False
    assert "population_unit" in verdict["mismatch"]


def test_hand_schedule_allowance_taper_and_vat():
    """Two adults, allowance 10. Tax 1/10 to 50 and 1/5 above. Child transfer tapered at 1/2.

    Household a, Y = 100, four members, two children. Taxable 80, tax 5 + 6 = 11.
    Per-capita market income 25 is above 20, so the transfer 6 per child falls by (1/2)*20 from 12 to 2.
    Resources 91, VAT (1/5)*(1/2)*91 = 91/10, disposable 819/10.
    Household b, Y = 15, two adults and no child. The allowance wipes the tax and the categorical
    test pays nothing. VAT 3/2, disposable 27/2.
    """
    transfer = {
        "id": "child", "amount": "6", "unit": "child", "threshold_per_capita": "20",
        "taper": "1/2", "children_at_least": "1",
    }
    policy = _policy(
        vat="1/5", allowance="10", transfers=[transfer],
        brackets=[{"up_to": "50", "rate": "1/10"}, {"up_to": None, "rate": "1/5"}],
    )
    doc = _doc([
        _hh("a", 100, members="4", adults="2", vat_consumption_share="1/2"),
        _hh("b", 15, members="2", adults="2", vat_consumption_share="1/2"),
    ], baseline=policy, reform=policy, line="10")
    out = microsim(doc)
    a, b = out["baseline"]["households"]
    assert (a["taxable_income"], a["income_tax"]) == (Fraction(80), Fraction(11))
    assert a["transfers"] == [{"id": "child", "amount": Fraction(2)}]
    assert a["vat"] == Fraction(91, 10)
    assert a["disposable"] == Fraction(819, 10)
    assert a["per_capita"] == Fraction(819, 40)
    assert (b["taxable_income"], b["income_tax"], b["transfer_total"]) == (0, 0, 0)
    assert b["vat"] == Fraction(3, 2)
    assert b["disposable"] == Fraction(27, 2)
    assert verify_microsim(doc, out)["verified"]


def test_cliff_differs_from_a_zero_taper():
    # Y = 100, two members, threshold 40: per-capita income 50 is over the line by 20 of household income.
    household = [_hh("a", 100, members="2", adults="1", vat_consumption_share="0")]
    common = {"id": "grant", "amount": "10", "unit": "household", "threshold_per_capita": "40"}
    cliff = _policy(transfers=[{**common}])
    flat = _policy(transfers=[{**common, "taper": "0"}])
    tapered = _policy(transfers=[{**common, "taper": "1/4"}])
    assert microsim(_doc(household, baseline=cliff))["baseline"]["households"][0]["transfer_total"] == 0
    assert microsim(_doc(household, baseline=flat))["baseline"]["households"][0]["transfer_total"] == 10
    assert microsim(_doc(household, baseline=tapered))["baseline"]["households"][0]["transfer_total"] == 5


def test_vat_base_is_floored_at_zero():
    # Rate 2 on income 4 taxes 8. Resources are -4, so VAT is 0 rather than a refund, and disposable stays -4.
    policy = _policy(vat="1/5", brackets=[{"up_to": None, "rate": "2"}])
    doc = _doc([_hh("a", 4, vat_consumption_share="1")], baseline=policy, reform=policy)
    row = microsim(doc)["baseline"]["households"][0]
    assert row["income_tax"] == 8
    assert row["vat"] == 0
    assert row["disposable"] == -4


def test_member_income_is_scaled_by_household_size():
    doc = _doc([_hh("a", 10, members="3", adults="2", income_unit="member")])
    row = microsim(doc)["baseline"]["households"][0]
    assert row["market_income"] == 30
    assert row["per_capita"] == 10


def test_gini_edges_and_a_household_on_the_poverty_line():
    # w = 1, y = 1 and w = 3, y = 5. G = 76/(4*16) - 1 = 3/16, and the same from the double sum 24/128.
    # Line 4: only the first is poor. FGT0 = 1/4, FGT1 = (3/4)/4 = 3/16.
    uneven = _doc([
        _hh("poor", 1, weight="1"),
        _hh("rich", 5, weight="3"),
    ], line="4")
    out = microsim(uneven)["baseline"]
    assert out["gini"] == Fraction(3, 16)
    assert out["fgt0"] == Fraction(1, 4)
    assert out["fgt1"] == Fraction(3, 16)
    # On the line the gap is zero and the headcount does not include the household.
    on_line = microsim(_doc([_hh("a", 5)], line="5"))["baseline"]
    assert on_line["fgt0"] == 0 and on_line["fgt1"] == 0
    assert microsim(_doc([_hh("a", 0), _hh("b", 0)]))["baseline"]["gini"] == 0
    # Tax of 3 above 6: incomes 10 and 2 become disposable -2 and 2. Q = 0, so the Gini is undefined.
    taxed = _policy(brackets=[{"up_to": "6", "rate": "0"}, {"up_to": None, "rate": "3"}])
    crossed = _doc([_hh("a", 10), _hh("b", 2)], baseline=taxed, reform=_policy())
    both = microsim(crossed)
    assert both["baseline"]["gini"] is None
    assert both["reform"]["gini"] is not None
    assert both["difference"]["gini"] is None
    assert verify_microsim(crossed, both)["verified"]


def test_deciles_use_the_baseline_ranking_and_the_weight_midpoint():
    # Weights 1 and 9, W = 10. Midpoints 0.5 and 5.5 land in deciles 1 and 6.
    wide = microsim(_doc([
        _hh("poor", 1, weight="1"),
        _hh("rich", 5, weight="9"),
    ]))["baseline"]["deciles"]
    assert wide[0]["households"] == ["poor"]
    assert wide[5]["households"] == ["rich"]
    assert all(row["households"] == [] for i, row in enumerate(wide) if i not in (0, 5))
    # The transfer reverses disposable income, and the deciles stay on the baseline order.
    # W = 2. Midpoints 0.5 and 1.5 land in deciles 3 and 8.
    grant = _policy(transfers=[{"id": "g", "amount": "100", "unit": "household", "threshold_per_capita": "15"}])
    doc = _doc([_hh("low", 10), _hh("high", 20)], reform=grant)
    out = microsim(doc)
    assert out["reform"]["households"][0]["disposable"] == 110
    for side in ("baseline", "reform", "difference"):
        rows = out[side]["deciles"]
        assert rows[2]["households"] == ["low"]
        assert rows[7]["households"] == ["high"]
    assert out["reform"]["deciles"][2]["mean_gain"] == 100
    assert out["reform"]["deciles"][2]["share"] == 1
    assert out["reform"]["deciles"][7]["mean_gain"] == 0
    assert verify_microsim(doc, out)["verified"]


def _leaves(obj, prefix=()):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from _leaves(value, prefix + (("k", key),))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from _leaves(value, prefix + (("i", i),))
    else:
        yield prefix, obj


def _dicts(obj, prefix=()):
    if isinstance(obj, dict):
        yield prefix, obj
        for key, value in obj.items():
            yield from _dicts(value, prefix + (("k", key),))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from _dicts(value, prefix + (("i", i),))


def _set(obj, path, value):
    cur = obj
    for _, step in path[:-1]:
        cur = cur[step]
    cur[path[-1][1]] = value


def _tamper(value):
    if isinstance(value, str) and _NUMBER.match(value):
        return canonical.fraction_str(canonical.parse_number(value) + 1)
    if isinstance(value, str):
        return value + "~"
    if isinstance(value, bool):
        return not value
    if value is None:
        return "0"
    raise AssertionError(type(value))


def test_verify_rejects_every_changed_field():
    doc = _load()
    loaded = canonical.loads(canonical.dumps(microsim(doc)))
    assert verify_microsim(doc, loaded)["problems"] == []
    leaves = list(_leaves(loaded))
    assert len(leaves) > 100
    for path, value in leaves:
        tampered = deepcopy(loaded)
        changed = _tamper(value)
        assert changed != value
        _set(tampered, path, changed)
        verdict = verify_microsim(doc, tampered)
        assert verdict["verified"] is False, path
        assert verdict["problems"]
    for path, mapping in _dicts(loaded):
        for key in list(mapping):
            tampered = deepcopy(loaded)
            target = tampered
            for _, step in path:
                target = target[step]
            target.pop(key)
            assert verify_microsim(doc, tampered)["verified"] is False
    hashed = deepcopy(loaded)
    hashed["output_sha256"] = "0" * 64
    verdict = verify_microsim(doc, hashed)
    assert verdict["verified"] is False
    assert verdict["mismatch"] == ["output_sha256"]
    assert verdict["problems"] == ["mismatch: output_sha256"]


def test_determinism():
    doc = _load()
    first = canonical.dumps(microsim(doc))
    second = canonical.dumps(microsim(json.loads(json.dumps(doc))))
    third = canonical.dumps(microsim({k: doc[k] for k in reversed(tuple(doc))}))
    assert first == second == third


def test_weights_scaled_by_k_leave_gini_and_fgt_unchanged():
    doc = _load()
    base = microsim(doc)
    for k in (Fraction(7), Fraction(1, 2)):
        scaled = deepcopy(doc)
        for household in scaled["households"]:
            household["weight"] = canonical.fraction_str(Fraction(household["weight"]) * k)
        out = microsim(scaled)
        for side in ("baseline", "reform"):
            assert out[side]["gini"] == base[side]["gini"]
            assert out[side]["fgt0"] == base[side]["fgt0"]
            assert out[side]["fgt1"] == base[side]["fgt1"]
            assert out[side]["fiscal_cost"] == base[side]["fiscal_cost"] * k
            assert [row["households"] for row in out[side]["deciles"]] == \
                [row["households"] for row in base[side]["deciles"]]
        assert verify_microsim(scaled, out)["verified"]


def test_zero_reform_gives_zero_difference():
    doc = _load()
    doc["reform"] = deepcopy(doc["baseline"])
    diff = microsim(doc)["difference"]
    assert diff["fiscal_cost"] == diff["gini"] == diff["fgt0"] == diff["fgt1"] == 0
    assert all(row["disposable"] == 0 and row["per_capita"] == 0 for row in diff["households"])
    for row in diff["deciles"]:
        assert row["mean_gain"] == 0
        assert row["net_transfer"] == 0
        assert row["share"] == 0


@settings(max_examples=20)
@given(st.lists(st.integers(0, 40), min_size=1, max_size=6), st.integers(1, 8))
def test_scaling_and_zero_reform_properties(incomes, k):
    transfer = [{"id": "g", "amount": "3", "unit": "household", "threshold_per_capita": "15"}]
    reform = _policy(vat="1/10", transfers=transfer, brackets=[
        {"up_to": "10", "rate": "0"}, {"up_to": None, "rate": "1/5"},
    ])
    doc = _doc([_hh(f"p{i}", y, vat_consumption_share="1/2") for i, y in enumerate(incomes)],
               reform=reform, line="8")
    out = microsim(doc)
    assert verify_microsim(doc, out)["problems"] == []
    scaled = deepcopy(doc)
    for household in scaled["households"]:
        household["weight"] = canonical.fraction_str(Fraction(household["weight"]) * k)
    got = microsim(scaled)
    for side in ("baseline", "reform"):
        assert got[side]["gini"] == out[side]["gini"]
        assert got[side]["fgt0"] == out[side]["fgt0"]
        assert got[side]["fgt1"] == out[side]["fgt1"]
        assert got[side]["fiscal_cost"] == out[side]["fiscal_cost"] * k
    zero = deepcopy(doc)
    zero["reform"] = deepcopy(zero["baseline"])
    diff = microsim(zero)["difference"]
    assert diff["fiscal_cost"] == diff["gini"] == diff["fgt0"] == diff["fgt1"] == 0
    for row in diff["deciles"]:
        assert row["net_transfer"] == 0 and row["share"] == 0
        assert row["mean_gain"] == (None if row["weight"] == 0 else 0)


def test_result_schema_lists_every_field():
    schema = _schema("microsim_result.schema.json")
    defs = schema["$defs"]
    out = canonical.loads(canonical.dumps(microsim(_load())))
    _keys_match(schema, out)
    _keys_match(defs["policy"], out["baseline"])
    _keys_match(defs["policy"], out["reform"])
    _keys_match(defs["account"], out["reform"]["households"][0])
    _keys_match(defs["transfer"], out["reform"]["households"][0]["transfers"][0])
    _keys_match(defs["decile"], out["baseline"]["deciles"][0])
    _keys_match(defs["difference"], out["difference"])
    _keys_match(defs["change"], out["difference"]["households"][0])
    _keys_match(defs["certificate"], out["certificate"])
    for key, spec in defs["certificate"]["properties"].items():
        if "const" in spec:
            assert out["certificate"][key] == spec["const"]
    assert out["schema_version"] == schema["properties"]["schema_version"]["const"]
    assert out["population_unit"] == "person"
    assert schema["properties"]["population_unit"]["enum"] == ["person", "household"]
    assert out["problem_class"] == "microsim"
    assert len(out["baseline"]["deciles"]) == 10


def test_input_schema_covers_the_sample():
    schema = _schema("microsim_input.schema.json")
    doc = _load()
    assert set(schema["required"]) <= set(doc) <= set(schema["properties"])
    assert "population_unit" not in schema["required"]
    assert schema["properties"]["population_unit"]["enum"] == ["person", "household"]
    assert doc["schema_version"] == schema["properties"]["schema_version"]["const"]
    household = schema["$defs"]["household"]
    policy = schema["$defs"]["policy"]
    transfer = schema["$defs"]["transfer"]
    _keys_match(household, doc["households"][0])
    _keys_match(policy, doc["baseline"])
    assert set(schema["$defs"]["bracket"]["required"]) == set(doc["baseline"]["brackets"][0])
    assert set(transfer["required"]) <= set(doc["reform"]["transfers"][0]) <= set(transfer["properties"])


def test_input_validation():
    good = _doc([_hh("a", 1), _hh("b", 2)])
    cases = [
        ({"households": []}, "non-empty"),
        ({"poverty_line": "0"}, "must be > 0"),
        ({"poverty_line": "-1"}, "must be > 0"),
        ({"schema_version": "clara.core.microsim/1"}, "schema_version"),
        ({"extra": "1"}, "unknown"),
        ({"comment": 1}, "comment"),
        ({"households": [_hh("a", 1), _hh("a", 2)]}, "duplicate"),
        ({"households": [_hh("a", 1, weight="0")]}, "must be > 0"),
        ({"households": [_hh("a", 1, members="0")]}, "must be >= 1"),
        ({"households": [_hh("a", 1, members="1.5")]}, "expected an integer"),
        ({"households": [_hh("a", 1, adults="2")]}, "exceeds members"),
        ({"households": [_hh("a", 1, adults="-1")]}, "must be >= 0"),
        ({"households": [_hh("a", -1)]}, "must be >= 0"),
        ({"households": [_hh("a", 1, income_unit="person")]}, "household or member"),
        ({"population_unit": "family"}, "person or household"),
        ({"households": [_hh("a", 1, vat_consumption_share="2")]}, "must be <= 1"),
        ({"households": ["nope"]}, "expected an object"),
        ({"baseline": {**good["baseline"], "brackets": []}}, "non-empty"),
        ({"baseline": {**good["baseline"], "brackets": [{"up_to": "1", "rate": "0"}]}}, "last bracket must be open"),
        ({"baseline": {**good["baseline"], "brackets": [
            {"up_to": None, "rate": "0"}, {"up_to": None, "rate": "1"}]}}, "only the last bracket is open"),
        ({"baseline": {**good["baseline"], "brackets": [
            {"up_to": "5", "rate": "0"}, {"up_to": "5", "rate": "0"}, {"up_to": None, "rate": "1"}]}}, "must exceed"),
        ({"baseline": {**good["baseline"], "allowance": "-1"}}, "must be >= 0"),
        ({"reform": {**good["reform"], "transfers": [
            {"id": "t", "amount": "1", "unit": "dog", "threshold_per_capita": "1"}]}}, "one of household"),
        ({"reform": {**good["reform"], "transfers": [
            {"id": "t", "amount": "1", "unit": "child", "threshold_per_capita": "1", "children_at_least": "0"}]}},
         "must be >= 1"),
        ({"reform": {**good["reform"], "transfers": [
            {"id": "t", "amount": "1", "unit": "household", "threshold_per_capita": "1", "taper": "-1"}]}},
         "must be >= 0"),
        ({"reform": {**good["reform"], "transfers": [
            {"id": "t", "amount": "1", "unit": "household", "threshold_per_capita": "1"},
            {"id": "t", "amount": "1", "unit": "household", "threshold_per_capita": "1"}]}}, "duplicate"),
    ]
    for patch, message in cases:
        doc = deepcopy(good)
        doc.update(patch)
        with pytest.raises(InputError, match=message):
            microsim(doc)
    with pytest.raises(InputError, match="missing"):
        broken = deepcopy(good)
        del broken["households"][0]["weight"]
        microsim(broken)
    with pytest.raises(InputError, match="expected an object"):
        verify_microsim(good, [])


def _calls(funcs, name):
    seen = set()
    stack = [name]
    while stack:
        current = stack.pop()
        if current in seen or current not in funcs:
            continue
        seen.add(current)
        for node in ast.walk(funcs[current]):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name):
                stack.append(func.id)
            elif isinstance(func, ast.Attribute):
                stack.append(func.attr)
    return seen


def test_verifier_does_not_call_the_producer():
    tree = ast.parse((CORE / "clara_core" / "microsim.py").read_text())
    funcs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert not _calls(funcs, "verify_microsim") & PRODUCER
    assert not _calls(funcs, "microsim") & VERIFIER


def test_module_imports_no_solver():
    tree = ast.parse((CORE / "clara_core" / "microsim.py").read_text())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    assert mods <= {"__future__", "dataclasses", "fractions", "typing", "clara_core"}
    assert not mods & {"highspy", "scipy", "numpy", "clara_core.lp.solve", "clara_core.milp.solve"}


def test_cli_microsim_and_verify(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "clara_core.cli", "microsim", str(FIXTURE)],
        cwd=CORE, capture_output=True, check=True,
    )
    out = tmp_path / "out.json"
    written = subprocess.run(
        [sys.executable, "-m", "clara_core.cli", "microsim", str(FIXTURE), "-o", str(out)],
        cwd=CORE, capture_output=True, check=True,
    )
    assert out.read_bytes() == proc.stdout == written.stdout
    verified = subprocess.run(
        [sys.executable, "-m", "clara_core.cli", "verify-microsim", str(FIXTURE), str(out)],
        cwd=CORE, capture_output=True,
    )
    assert verified.returncode == 0, verified.stdout + verified.stderr
    assert b'"verified":true' in verified.stdout
    tampered = canonical.loads(out.read_bytes())
    tampered["baseline"]["fiscal_cost"] = "1"
    bad = tmp_path / "bad.json"
    bad.write_bytes(canonical.dumps(tampered))
    rejected = subprocess.run(
        [sys.executable, "-m", "clara_core.cli", "verify-microsim", str(FIXTURE), str(bad)],
        cwd=CORE, capture_output=True,
    )
    assert rejected.returncode == 2
    broken = tmp_path / "broken.json"
    broken.write_text("{}\n")
    failed = subprocess.run(
        [sys.executable, "-m", "clara_core.cli", "microsim", str(broken)],
        cwd=CORE, capture_output=True,
    )
    assert failed.returncode == 1
