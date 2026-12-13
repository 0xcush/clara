"""The tools in Futuros's vocabulary on the fixture snapshot: resolve_metric, compute, compare_countries,
get_data_health."""

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from clara_train import registry as reg
from clara_train.cells import cell_id, parse_cell
from clara_train.numerals import check_answer, display
from clara_train.series import GOOD_DIRECTION
from clara_train.tools import ToolError, cagr_percent, compare_countries, compute, execute, get_data_health, \
    resolve_metric, schemas, validate


class Override:
    """The fixture snapshot with some cell values replaced (or removed), for ties and gaps the data lacks."""

    def __init__(self, snap, values: dict, drop_series=()):
        self._s, self._v, self._drop = snap, values, set(drop_series)

    def __getattr__(self, k):
        return getattr(self._s, k)

    def cell(self, cid):
        return self._v[cid] if cid in self._v else self._s.cell(cid)

    def series_cells(self, series, country):
        if (series, country) in self._drop:
            return []
        return [(y, self.cell(cell_id(series, country, y))) for y, _ in self._s.series_cells(series, country)]


def test_resolve_metric_unique_ambiguous_and_not_tracked(snap):
    r = resolve_metric(snap, "esperanza de vida", "es")
    assert r["status"] == "ok" and not r["ambiguous"] and [m["id"] for m in r["matches"]] == ["SP.DYN.LE00.IN"]
    assert r["matches"][0]["label"] == "esperanza de vida al nacer (años)"
    amb = resolve_metric(snap, "corrupción", "es")
    assert amb["ambiguous"] and {m["id"] for m in amb["matches"]} == {"GOV_WGI_CC.EST", "v2x_corr"}
    assert resolve_metric(snap, "control de la corrupción")["matches"][0]["id"] == "GOV_WGI_CC.EST"
    nt = resolve_metric(snap, "seguridad", "es")
    assert nt["status"] == "not_tracked" and nt["matches"] == []
    assert resolve_metric(snap, "Chile")["status"] == "not_tracked"


def test_resolve_metric_without_vdem_is_not_ambiguous(snap_wb):
    r = resolve_metric(snap_wb, "corrupción", "es")
    assert [m["id"] for m in r["matches"]] == ["GOV_WGI_CC.EST"]
    assert resolve_metric(snap_wb, "democracia")["status"] == "not_tracked"


def test_registry_extract_matches_its_evidence_and_directions_agree():
    doc = reg.load_extract()
    assert set(doc["matches"]) == set(reg.FUTUROS_MATCH)
    for s, m in doc["matches"].items():
        fid, field = reg.FUTUROS_MATCH[s]
        assert m["id"] == fid and m["matched_by"] == field
        if field == "wb_code":
            assert m["wb_code"] == s.replace("GOV_WGI_", "")
        assert m["good_direction"] == GOOD_DIRECTION[s], s
        assert set(m) <= set(reg.KEEP_FIELDS) | {"matched_by"}


def test_compute_change_and_cagr_cite_each_input(snap):
    s, c = "NY.GDP.PCAP.CD", "CHL"
    r = compute(snap, "change", s, country=c, from_year=2015, to_year=2019)
    v1, v2 = (Fraction(str(snap.value(s, c, y))) for y in (2015, 2019))
    assert r["status"] == "ok"
    assert r["result"]["abs_change"] == display(v2 - v1)
    assert r["result"]["pct_change"] == display((v2 - v1) / v1 * 100)
    assert [x["cite"][0]["id"] for x in r["inputs"]] == [cell_id(s, c, 2015), cell_id(s, c, 2019)]
    assert [x["id"] for x in r["result"]["cite"]] == [cell_id(s, c, 2015), cell_id(s, c, 2019)]
    g = compute(snap, "cagr", s, country=c, from_year=2015, to_year=2019)
    assert g["result"]["cagr_percent"] == display(cagr_percent(v1, v2, 4)) and g["result"]["years"] == 4
    ans = f"It moved by {g['result']['cagr_percent']}% [{cell_id(s, c, 2015)}]."
    assert check_answer(ans, "?", [g])["uncited"] == []
    assert compute(snap, "change", s, country=c, from_year=2019, to_year=2015)["status"] == "invalid_arguments"
    assert compute(snap, "cagr", s, country=c)["status"] == "invalid_arguments"


def test_compute_change_with_a_missing_year(snap):
    gap = next(c for c in snap.missing_cells() if c.startswith("wb:") and c not in snap.mask_set)
    s, c, y = parse_cell(gap)
    other = y - 1 if y > snap.years[0] else y + 1
    a, b = sorted((y, other))
    r = compute(snap, "change", s, country=c, from_year=a, to_year=b)
    assert r["status"] == "missing" and y in r["missing_years"] and "result" not in r
    out = compute(snap, "change", s, country=c, from_year=a, to_year=snap.years[1] + 2)
    assert out["status"] == "out_of_range"


def test_compute_rank_orders_and_defaults_to_the_latest_shared_year(snap):
    s, cs = "SP.POP.TOTL", ["ARG", "BRA", "CHL", "COL"]
    desc = compute(snap, "rank", s, countries=cs, year=2019)
    asc = compute(snap, "rank", s, countries=cs, year=2019, order="asc")
    assert [r["country"] for r in desc["rows"]] == [r["country"] for r in reversed(asc["rows"])]
    assert [r["rank"] for r in desc["rows"]] == [1, 2, 3, 4] and desc["year_rule"] == "given"
    latest = compute(snap, "rank", s, countries=cs)
    want = max(y for y in range(snap.years[0], snap.years[1] + 1)
               if sum(snap.value(s, c, y) is not None for c in cs) >= 2)
    assert latest["year"] == want and latest["year_rule"] == "latest"
    assert compute(snap, "rank", s, countries=["ARG"])["status"] == "invalid_arguments"


def test_compute_rank_ties_share_a_rank(snap):
    s, y = "SP.POP.TOTL", 2019
    v = snap.value(s, "ARG", y)
    tied = Override(snap, {cell_id(s, "CHL", y): v})
    r = compute(tied, "rank", s, countries=["ARG", "BRA", "CHL"], year=y)
    ranks = {row["country"]: row["rank"] for row in r["rows"]}
    assert ranks["ARG"] == ranks["CHL"]


def test_gap_to_frontier_direction_and_ties(snap):
    s, y = "GOV_WGI_GE.EST", 2019
    peers = ["ARG", "BRA", "COL"]
    r = compute(snap, "gap_to_frontier", s, country="CHL", countries=peers, year=y)
    vals = {c: Fraction(str(snap.value(s, c, y))) for c in peers + ["CHL"]}
    best = max(vals.values())
    assert r["frontier_direction"] == "max"
    assert Fraction(r["result"]["frontier_value"]) == best
    assert r["result"]["gap_abs"] == display(vals["CHL"] - best)
    assert {x["id"] for x in r["result"]["cite"]} >= {cell_id(s, "CHL", y)}
    low = compute(snap, "gap_to_frontier", "SI.POV.GINI", country="CHL", countries=["BRA", "COL"], year=2017)
    assert low["frontier_direction"] == "min"
    # Two peers tied at the frontier: both named and cited.
    hi = max(peers, key=lambda c: vals[c])
    other = next(c for c in peers if c != hi)
    tie = Override(snap, {cell_id(s, other, y): snap.value(s, hi, y)})
    t = compute(tie, "gap_to_frontier", s, country="CHL", countries=peers, year=y)
    if vals["CHL"] < vals[hi]:
        assert t["result"]["frontier_countries"] == sorted([hi, other])
        assert {x["id"] for x in t["result"]["cite"]} == {cell_id(s, c, y) for c in ("CHL", hi, other)}
        assert not t["result"]["at_frontier"]
    # The subject tied with the frontier: gap zero, at the frontier.
    at = compute(Override(snap, {cell_id(s, "CHL", y): snap.value(s, hi, y)}), "gap_to_frontier", s,
                 country="CHL", countries=peers, year=y)
    assert at["result"]["at_frontier"] and Fraction(at["result"]["gap_abs"]) == 0
    assert "CHL" in at["result"]["frontier_countries"]


def test_compare_countries_keeps_request_order_and_defaults_per_country(snap):
    s, cs = "SI.POV.GINI", ["COL", "ARG", "BRA"]
    r = compare_countries(snap, s, cs, 2018)
    got = [row["country"] for row in r["rows"]]
    assert got == [c for c in cs if c in got] and {m["country"] for m in r["missing"]} == set(cs) - set(got)
    assert all(row["year"] == 2018 for row in r["rows"])
    latest = compare_countries(snap, s, cs)
    for row in latest["rows"]:
        have = [y for y, v in snap.series_cells(s, row["country"]) if v is not None]
        assert row["year"] == max(have)
        assert row["cite"][0]["id"] == cell_id(s, row["country"], max(have))
    assert latest["year"] is None
    with pytest.raises(ToolError):
        validate(schemas(snap.countries, snap.series), "compare_countries", {"series": s, "countries": ["COL"]})


def test_get_data_health_coverage_gaps_and_not_covered(snap):
    s, c = "SI.POV.GINI", "ARG"
    r = get_data_health(snap, s, c)
    have = [y for y, v in snap.series_cells(s, c) if v is not None]
    assert r["status"] == "ok" and r["years_with_data"] == len(have)
    assert r["first_year"] == min(have) and r["latest_year"] == max(have)
    assert r["gaps"] == [y for y in range(min(have), max(have)) if y not in have]
    assert r["latest"]["cite"][0]["id"] == cell_id(s, c, max(have))
    assert r["years_in_scope"] == snap.years[1] - snap.years[0] + 1
    # A gap made in the middle of the series is reported.
    mid = sorted(have)[len(have) // 2]
    holed = get_data_health(Override(snap, {cell_id(s, c, mid): None}), s, c)
    assert mid in holed["gaps"]
    assert get_data_health(Override(snap, {}, drop_series=[(s, c)]), s, c)["status"] == "not_covered"
    summary = get_data_health(snap, s)
    assert {row["country"] for row in summary["countries"]} == set(snap.countries)


def test_vdem_results_carry_their_interval_as_a_cited_figure(snap):
    s, c, y = "v2x_polyarchy", "CHL", 2018
    r = execute(snap, "get_indicator", {"country": c, "series": s, "year": y})
    lo, hi = snap.interval(cell_id(s, c, y))
    assert r["interval"] == {"low": lo, "high": hi}
    assert Decimal(lo) <= Decimal(r["value"]) <= Decimal(hi)
    cid = cell_id(s, c, y)
    good = check_answer(f"It was {r['value']} (V-Dem interval {lo} to {hi}) [{cid}].", "?", [r])
    assert good["ungrounded"] == [] and good["uncited"] == [] and good["figures"] == 3
    bad_lo = str(Decimal(lo) + Decimal("0.1"))
    assert check_answer(f"It was {r['value']} (V-Dem interval {bad_lo} to {hi}) [{cid}].", "?",
                        [r])["ungrounded"] == [bad_lo]
    uncited = check_answer(f"It was {r['value']}. Interval {lo} to {hi}.", "?", [r])
    assert set(uncited["uncited"]) == {r["value"], lo, hi}
    ch = execute(snap, "compute", {"op": "change", "series": s, "country": c, "from_year": 2015, "to_year": 2019})
    assert isinstance(ch["result"]["intervals_overlap"], bool)
    assert all("interval" in p for p in ch["inputs"])


def test_new_tools_are_deterministic(snap):
    calls = [("resolve_metric", {"query": "democracia", "lang": "es"}),
             ("compute", {"op": "gap_to_frontier", "series": "v2x_libdem", "country": "BRA",
                          "countries": ["ARG", "CHL"]}),
             ("compare_countries", {"series": "GC.DOD.TOTL.GD.ZS", "countries": ["ARG", "BRA"]}),
             ("get_data_health", {"series": "GC.XPN.TOTL.GD.ZS", "country": "COL"})]
    for name, args in calls:
        a, b = execute(snap, name, args), execute(snap, name, json.loads(json.dumps(args)))
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), name
