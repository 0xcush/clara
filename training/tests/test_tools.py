from fractions import Fraction

import pytest

from clara_train.cells import cell_id
from clara_train.cells import parse_cell as parse_cell_id
from clara_train.numerals import check_answer, display, fmt, round_half_away, segments
from clara_train.tools import ToolError, _iroot, cagr_percent, change, compare, get_indicator, validate


def test_rounding_is_half_away_from_zero_and_exact():
    assert str(round_half_away(Fraction(5, 2), 0)) == "3"
    assert str(round_half_away(Fraction(-5, 2), 0)) == "-3"
    assert fmt("0.125", 2) == "0.13" and fmt("-0.125", 2) == "-0.13"
    assert fmt("-0.001", 2) == "0.00"
    assert display(Fraction(8402, 3)) == "2800.666667" and display(Fraction(2470)) == "2470"


def test_integer_root_and_cagr_are_exact():
    for n in (0, 1, 2, 8, 9, 10 ** 30 + 7):
        for k in (1, 2, 3, 7):
            r = _iroot(n, k)
            assert r ** k <= n < (r + 1) ** k
    assert cagr_percent(Fraction(100), Fraction(121), 2) == 10
    assert cagr_percent(Fraction(-1), Fraction(2), 2) is None


def test_get_indicator_ok_missing_and_out_of_range(snap):
    cid = next(c for c in snap.present_cells() if c.startswith("wb:"))
    s, c, y = parse_cell_id(cid)
    ok = get_indicator(snap, c, s, y)
    assert ok["status"] == "ok" and ok["cite"][0]["id"] == cid and ok["cite"][0]["leaf_hash"]
    assert get_indicator(snap, c, s, snap.years[1] + 1)["status"] == "out_of_range"


def test_masked_and_natural_gaps_look_the_same(snap):
    masked = sorted(snap.mask_set)[0]
    natural = next(c for c in snap.missing_cells() if c not in snap.mask_set)
    a = get_indicator(snap, *(lambda s, c, y: (c, s, y))(*parse_cell_id(masked)))
    b = get_indicator(snap, *(lambda s, c, y: (c, s, y))(*parse_cell_id(natural)))
    assert a["status"] == b["status"] == "missing"
    assert set(a) == set(b) and "cite" not in a


def test_compare_ranks_highest_first(snap):
    s, y = "NY.GDP.PCAP.CD", 2019
    r = compare(snap, s, y, list(snap.countries[:4]))
    vals = [Fraction(row["value"]) for row in r["rows"]]
    assert vals == sorted(vals, reverse=True)
    assert [row["rank"] for row in r["rows"]] == list(range(1, len(vals) + 1))


def test_change_is_exact(snap):
    s, c = "SP.POP.TOTL", "CHL"
    r = change(snap, c, s, 2015, 2019)
    v1, v2 = (Fraction(str(snap.value(s, c, y))) for y in (2015, 2019))
    assert Fraction(r["absolute"]) == v2 - v1
    assert r["percent"] == display((v2 - v1) / v1 * 100)
    assert [x["id"] for x in r["cite"]] == [cell_id(s, c, 2015), cell_id(s, c, 2019)]
    assert change(snap, c, s, 2019, 2015)["status"] == "invalid_arguments"


def test_schemas_reject_out_of_scope_codes(tool_schemas):
    with pytest.raises(ToolError):
        validate(tool_schemas, "get_indicator", {"country": "ESP", "series": "SP.POP.TOTL", "year": 2019})
    with pytest.raises(ToolError):
        validate(tool_schemas, "get_indicator", {"country": "CHL", "series": "VC.IHR.PSRC.P5", "year": 2019})
    with pytest.raises(ToolError):
        validate(tool_schemas, "nope", {})
    validate(tool_schemas, "get_indicator", {"country": "CHL", "series": "SP.POP.TOTL", "year": 2030})


def test_segments_keep_saint_abbreviations_together():
    assert segments("In St. Lucia it was 5.2 [wb:wdi:X:LCA:2019]. Next.") == \
        ["In St. Lucia it was 5.2 [wb:wdi:X:LCA:2019].", "Next."]


def test_figure_needs_the_citation_of_its_own_record(snap):
    a, b = [c for c in snap.present_cells() if c.startswith("wb:")][:2]
    ra = get_indicator(snap, *(lambda s, c, y: (c, s, y))(*parse_cell_id(a)))
    rb = get_indicator(snap, *(lambda s, c, y: (c, s, y))(*parse_cell_id(b)))
    va = ra["value"]
    if Fraction(va) == Fraction(rb["value"]):
        pytest.skip("equal values")
    good = check_answer(f"It was {va} [{a}].", "?", [ra, rb])
    wrong = check_answer(f"It was {va} [{b}].", "?", [ra, rb])
    assert good["uncited"] == [] and good["figures_cited"] == 1
    assert wrong["uncited"] == [va]


def test_schemas_declare_the_fiscal_form_asked_for(snap):
    from clara_train.tools import VERTICALS, schemas

    def fiscal(**kw):
        return next(t for t in schemas(snap.countries, snap.series, VERTICALS, **kw) if t["name"] == "fiscal_scenarios")

    units = {"schema_version": "clara.core.fiscal/0", "initial": {"year": "2019", "debt_pct_gdp": "54.2"},
             "years": [{"year": "2020", "interest_pct": "6", "inflation_pct": "3.5", "growth_pct": "2.5",
                        "primary_balance_pct_gdp": "-1.5", "sfa_pct_gdp": "0"}],
             "shocks": {"growth_pct": "-1.5", "interest_pct": "2", "primary_balance_pct_gdp": "-1"}}
    assert fiscal() == fiscal(fiscal_form="core")
    validate([fiscal(fiscal_form="units")], "fiscal_scenarios", {"document": units})
    with pytest.raises(ToolError):
        validate([fiscal()], "fiscal_scenarios", {"document": units})
    with pytest.raises(ValueError):
        schemas(snap.countries, snap.series, VERTICALS, fiscal_form="percent")
