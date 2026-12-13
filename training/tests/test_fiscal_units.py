"""`fiscal_scenarios` in the unit-named form (FISCAL.md): expanded by the tool layer to the core's unchanged document,
refused field by field when it is neither form, and gov-sft-v4 as gov-sft-v3 with only the fiscal calls rewritten."""

import json
import random
from pathlib import Path

import jsonschema
import pytest

from clara_core.fiscal import fiscal, verify_fiscal
from clara_train import fiscal_items as FI
from clara_train import gemma4 as g4
from clara_train import qwen35 as q35
from clara_train import reform as R
from clara_train import tools as tl
from clara_train.build import SPLITS, build
from clara_train.tools import VERTICALS, ToolError, expand_fiscal

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST, VDEM_MANIFEST = FIXTURES / "manifest.json", FIXTURES / "vdem" / "manifest.json"
GEMMA, QWEN = FIXTURES / "gemma4-it", FIXTURES / "qwen35"
SEED, N_TRAIN, N_DEV, N_HELD = 7, 120, 20, 40
FORMATS = ("json-tools/1", g4.FORMAT, q35.FORMAT)
RENDER = dict(templates_dir=GEMMA, qwen_templates_dir=QWEN)
SCHEMA = FI.SCHEMA


def _units_row(year, i, pi, g, pb, sfa="0"):
    return {"interest_pct": i, "inflation_pct": pi, "growth_pct": g, "primary_balance_pct_gdp": pb,
            "sfa_pct_gdp": sfa, "year": year}


def _core_row(year, i, pi, g, pb, sfa="0"):
    return {"interest": i, "inflation": pi, "growth": g, "primary_balance": pb, "sfa": sfa, "year": year}


# (unit-named document, the core document written by hand). Rates in the core form are fractions; balances stay
# percent of GDP.
HAND = [
    ({"schema_version": SCHEMA, "initial": {"year": "2019", "debt_pct_gdp": "54.2"},
      "years": [_units_row("2020", "6", "3.5", "2.5", "-1.5"), _units_row("2021", "6", "3.5", "2.5", "-1.5")],
      "shocks": {"growth_pct": "-1.5", "interest_pct": "2", "primary_balance_pct_gdp": "-1"}},
     {"schema_version": SCHEMA, "initial": {"year": "2019", "debt": "54.2"},
      "years": [_core_row("2020", "0.06", "0.035", "0.025", "-1.5"),
                _core_row("2021", "0.06", "0.035", "0.025", "-1.5")],
      "shocks": {"growth": "-0.015", "interest": "0.02", "primary_balance": "-1"}}),
    ({"schema_version": SCHEMA, "initial": {"year": "2017", "debt_pct_gdp": "71.38"},
      "years": [_units_row("2018", "4", "2.1734", "1", "2", "0.4"), _units_row("2019", "9", "2.1734", "4", "0.5"),
                _units_row("2020", "5", "1/3", "-2", "0")],
      "shocks": {"growth_pct": "-2", "interest_pct": "3", "primary_balance_pct_gdp": "-0.5"}},
     {"schema_version": SCHEMA, "initial": {"year": "2017", "debt": "71.38"},
      "years": [_core_row("2018", "0.04", "0.021734", "0.01", "2", "0.4"),
                _core_row("2019", "0.09", "0.021734", "0.04", "0.5"),
                _core_row("2020", "0.05", "1/300", "-0.02", "0")],
      "shocks": {"growth": "-0.02", "interest": "0.03", "primary_balance": "-0.5"}}),
    # no shock at all is still a shocks object, in either form
    ({"schema_version": SCHEMA, "comment": "flat", "initial": {"year": "2020", "debt_pct_gdp": "30"},
      "years": [_units_row("2021", "0", "0", "0", "0")],
      "shocks": {"growth_pct": "0", "interest_pct": "0", "primary_balance_pct_gdp": "0"}},
     {"schema_version": SCHEMA, "comment": "flat", "initial": {"year": "2020", "debt": "30"},
      "years": [_core_row("2021", "0", "0", "0", "0")],
      "shocks": {"growth": "0", "interest": "0", "primary_balance": "0"}}),
]


@pytest.mark.parametrize("units, core", HAND)
def test_expansion_is_the_hand_written_core_document(units, core):
    got = expand_fiscal(units)
    assert got == core
    assert json.dumps(got) == json.dumps(core), "key order is the unit document's, renamed in place"


@pytest.mark.parametrize("units, core", HAND)
def test_hashes_and_figures_are_the_same_in_either_form(units, core):
    a, b = tl.core_fiscal(units), tl.core_fiscal(core)
    assert a == b
    assert verify_fiscal(core, fiscal(core))["verified"]
    ra, rb = tl.fiscal_scenarios(None, units), tl.fiscal_scenarios(None, core)
    assert ra == rb and ra["verified"]
    for k in ("input_sha256", "output_sha256", "certificate_sha256"):
        assert ra[k] == rb[k] == a[k]


def test_a_core_document_passes_through_untouched():
    for _, core in HAND:
        assert expand_fiscal(core) is core


def test_the_builders_units_document_expands_to_its_core_document():
    rng, n = random.Random(20261125), 0
    while n < 300:
        y, h = rng.randint(2000, 2022), rng.choice(FI.HORIZONS)
        debt = FI._num1(FI.Fraction(rng.randint(100, 1500), 10))
        infl = rng.choice(("2.1734", "-0.3", "12.5", "4", "1/3"))
        a = FI.draw(rng)
        core = FI.document(y, h, debt, infl, a)
        assert expand_fiscal(FI.units_document(y, h, debt, infl, a)) == core
        assert R.to_units(core, "d") == FI.units_document(y, h, debt, infl, a)
        n += 1


def _base():
    return json.loads(json.dumps(HAND[0][0]))


def _edit(fn):
    d = _base()
    fn(d)
    return d


@pytest.mark.parametrize("doc, says", [
    (_edit(lambda d: d["years"][0].update(growth_rate="2")), r"years\[0\]\.growth_rate: unknown"),
    (_edit(lambda d: d["initial"].update(debt_pct="54.2")), r"initial\.debt_pct: unknown"),
    (_edit(lambda d: d["shocks"].update(inflation_pct="1")), r"shocks\.inflation_pct: unknown"),
    (_edit(lambda d: d["shocks"].update(year="2020")), r"shocks\.year: unknown"),
    (dict(HAND[0][1], years=[dict(HAND[0][1]["years"][0], growth_pct="2.5")]),
     r"years\[0\]\.growth: growth and growth_pct name one quantity"),
    (_edit(lambda d: d["years"][1].update(growth="0.025")), r"years\[1\]\.growth: growth and growth_pct"),
    (_edit(lambda d: d["years"][1].update(growth=d["years"][1].pop("growth_pct"))),
     r"years\[1\]\.growth: core-form name in a unit-named document \(initial\.debt_pct_gdp\); give growth_pct"),
    (_edit(lambda d: d["shocks"].update(growth=d["shocks"].pop("growth_pct"))),
     r"shocks\.growth: core-form name .*give growth_pct"),
    (_edit(lambda d: d["initial"].update(debt=d["initial"].pop("debt_pct_gdp"))),
     r"initial\.debt: core-form name in a unit-named document \(years\[0\]\.interest_pct\)"),
    (_edit(lambda d: d["years"][0].pop("sfa_pct_gdp")), r"years\[0\]: missing \['sfa_pct_gdp'\]"),
    (_edit(lambda d: d["shocks"].pop("interest_pct")), r"shocks: missing \['interest_pct'\]"),
    (_edit(lambda d: d["years"][0].update(growth_pct="1e3")), r"years\[0\]\.growth_pct: expected a decimal"),
    (_edit(lambda d: d["years"][0].update(growth_pct="2,5")), r"years\[0\]\.growth_pct: expected a decimal"),
    (_edit(lambda d: d["years"][0].update(growth_pct=2.5)), r"years\[0\]\.growth_pct: expected a decimal"),
    (_edit(lambda d: d["years"][0].update(growth_pct="2.5%")), r"years\[0\]\.growth_pct: expected a decimal"),
    (_edit(lambda d: d["shocks"].update(interest_pct="1/0")), r"shocks\.interest_pct: expected a decimal"),
    (_edit(lambda d: d["initial"].update(debt_pct_gdp=" 54")), r"initial\.debt_pct_gdp: expected a decimal"),
])
def test_refusals_name_the_field(doc, says):
    with pytest.raises(ToolError, match="^fiscal_scenarios: " + says):
        expand_fiscal(doc)
    with pytest.raises(ToolError, match=says):
        tl.fiscal_scenarios(None, doc)


def test_an_unknown_key_in_a_core_document_names_the_field_and_both_forms():
    doc = json.loads(json.dumps(HAND[0][1]))
    doc["years"][0]["growth_rate"] = "0.02"
    says = r"years\[0\]\.growth_rate: unknown; give year, interest_pct, .*\(or the core form's interest, "
    with pytest.raises(ToolError, match=says):
        expand_fiscal(doc)


def test_the_executor_runs_the_unit_named_form_through_execute(snap):
    units, core = HAND[1]
    assert tl.execute(snap, "fiscal_scenarios", {"document": units}) == \
        tl.execute(snap, "fiscal_scenarios", {"document": core})


# --- declaration ---------------------------------------------------------------------------------------------------


def _fiscal_tool(form):
    return next(t for t in tl.vertical_schemas(VERTICALS, "flows", form) if t["name"] == "fiscal_scenarios")


def test_the_units_declaration_states_the_unit_named_form_first_and_accepts_both():
    t = _fiscal_tool("units")
    desc = t["description"]
    assert desc.index("_pct_gdp") < desc.index("core form") and "also accepted" in desc
    row = t["parameters"]["properties"]["document"]["properties"]["years"]["items"]
    names = list(row["properties"])
    assert names[:6] == ["year", "interest_pct", "inflation_pct", "growth_pct", "primary_balance_pct_gdp",
                         "sfa_pct_gdp"]
    assert names[6:] == ["interest", "inflation", "growth", "primary_balance", "sfa"]
    for units, core in HAND:
        tl.validate([t], "fiscal_scenarios", {"document": units})
        tl.validate([t], "fiscal_scenarios", {"document": core})
    mixed = _edit(lambda d: d["years"][0].update(growth=d["years"][0].pop("growth_pct")))
    with pytest.raises(ToolError):
        tl.validate([t], "fiscal_scenarios", {"document": mixed})


def test_the_core_declaration_is_v3s_and_the_default():
    t = _fiscal_tool("core")
    assert t["parameters"]["properties"]["document"] == tl.core_vertical_schema("fiscal")
    assert t["description"] == ("Certified debt path, debt-stabilising primary balance, shock scenarios. debt, "
                                "primary_balance, sfa in % of GDP; interest, inflation, growth as fractions.")
    assert tl.vertical_schemas(VERTICALS) == tl.vertical_schemas(VERTICALS, "lists", "core")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(HAND[0][0], tl.fiscal_schema("core"))
    with pytest.raises(ValueError, match="fiscal form"):
        tl.fiscal_schema("percent")


def test_the_units_declaration_renders_for_gemma4():
    decl = g4.declaration(_fiscal_tool("units")["parameters"])
    row = decl["properties"]["document"]["properties"]["years"]["items"]
    assert "at least one of: interest_pct+inflation_pct+growth_pct+primary_balance_pct_gdp+sfa_pct_gdp" \
        in row["description"]


# --- gov-sft-v4 from gov-sft-v3 ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def v3(tmp_path_factory, guard):
    """A v3-shaped input: a lists build reformed to flows, as gov-sft-v3 was made from gov-sft-v2."""
    lists = tmp_path_factory.mktemp("v2")
    build(MANIFEST, lists, seed=SEED, n_train=N_TRAIN, n_dev=N_DEV, n_held=N_HELD, guard=guard,
          vdem_manifest=VDEM_MANIFEST, verticals=VERTICALS, appraisal_form="lists", formats=FORMATS, **RENDER)
    out = tmp_path_factory.mktemp("v3") / "v3"
    R.reform(lists, out, "flows", **RENDER)
    return out


@pytest.fixture(scope="module")
def v4(v3, tmp_path_factory):
    out = tmp_path_factory.mktemp("v4") / "v4"
    argv = ["--in", str(v3), "--out", str(out), "--fiscal-form", "units", "--templates", str(GEMMA),
            "--qwen-templates", str(QWEN)]
    assert R.main(argv) == 0
    return out


def _lines(d: Path, name: str) -> list[str]:
    return (d / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()


def _has_fiscal(it: dict) -> bool:
    return any(c["name"] == R.FISCAL_TOOL for c in it["plan"])


def test_the_fixture_input_has_fiscal_items(v3):
    assert sum(_has_fiscal(json.loads(x)) for n in SPLITS for x in _lines(v3, n)) >= 5


def test_non_fiscal_items_are_byte_identical(v3, v4):
    kept = 0
    for n in SPLITS:
        a, b = _lines(v3, n), _lines(v4, n)
        assert len(a) == len(b)
        for x, y in zip(a, b):
            if not _has_fiscal(json.loads(x)):
                assert x == y
                kept += 1
    assert kept > 100


def _calls_of(it, tool):
    return [c for c in it["plan"] + [c for m in it["messages"] for c in m.get("tool_calls") or []]
            if c["name"] == tool]


def test_fiscal_items_change_only_in_the_fiscal_call_documents(v3, v4):
    seen = 0
    for n in SPLITS:
        for x, y in zip(_lines(v3, n), _lines(v4, n)):
            a, b = json.loads(x), json.loads(y)
            if not _has_fiscal(a):
                continue
            seen += 1
            for ca, cb in zip(_calls_of(a, R.FISCAL_TOOL), _calls_of(b, R.FISCAL_TOOL)):
                da, db = ca["arguments"]["document"], cb["arguments"]["document"]
                assert "growth_pct" in db["years"][0] and "debt_pct_gdp" in db["initial"]
                assert expand_fiscal(db) == da
                assert tl.fiscal_scenarios(None, db) == tl.fiscal_scenarios(None, da)
                cb["arguments"]["document"] = da
            assert a == b, "questions, tool results, answers and params are v3's"
            user = next(m for m in b["messages"] if m["role"] == "user")["content"]
            assert user == next(m for m in a["messages"] if m["role"] == "user")["content"]
    assert seen >= 5


def test_the_units_document_carries_the_questions_own_numbers(v4):
    for n in SPLITS:
        for x in _lines(v4, n):
            it = json.loads(x)
            if not _has_fiscal(it):
                continue
            a, doc = it["params"]["assumptions"], _calls_of(it, R.FISCAL_TOOL)[0]["arguments"]["document"]
            row = doc["years"][0]
            assert (row["growth_pct"], row["interest_pct"], row["primary_balance_pct_gdp"]) == \
                (a["growth"], a["interest"], a["primary_balance"])
            assert doc["shocks"] == {"growth_pct": "-" + a["shock_growth"], "interest_pct": a["shock_interest"],
                                     "primary_balance_pct_gdp": "-" + a["shock_primary"]}


def test_tools_json_changes_only_in_the_fiscal_entry(v3, v4):
    a, b = (json.loads((d / "tools.json").read_text()) for d in (v3, v4))
    assert [t["name"] for t in a] == [t["name"] for t in b]
    for x, y in zip(a, b):
        if x["name"] == R.FISCAL_TOOL:
            assert y == _fiscal_tool("units") and x == _fiscal_tool("core")
        else:
            assert x == y


def test_the_v4_note_and_provenance(v3, v4):
    prov = json.loads((v4 / "train.qwen35-it.jsonl.provenance.json").read_text())
    assert prov["fiscal_form"] == "units" and prov["appraisal_form"] == "flows"
    note = prov["reform"]
    assert note["from_fiscal_form"] == "core" and note["fiscal_form"] == "units"
    assert note["appraisal_calls"] == 0, "the appraisal calls are not rewritten"
    assert note["fiscal_calls"] == sum(len([c for m in json.loads(x)["messages"] for c in m.get("tool_calls") or []
                                            if c["name"] == R.FISCAL_TOOL])
                                       for n in SPLITS for x in _lines(v3, n))
    assert note["input_reform"] == json.loads((v3 / "train.jsonl.provenance.json").read_text())["reform"]
    assert note["input_reform"]["appraisal_form"] == "flows"
    assert "--fiscal-form units" in note["command"]
    notes = [json.loads(p.read_text())["reform"] for p in v4.glob("*.provenance.json")]
    assert len(notes) == 4 * len(SPLITS) and all(x == note for x in notes)


def test_v4_back_to_core_is_v3(v3, v4, tmp_path):
    back = tmp_path / "back"
    R.reform(v4, back, fiscal_form="core", **RENDER)
    names = sorted(p.name for p in v3.iterdir())
    assert sorted(p.name for p in back.iterdir()) == names
    for n in names:
        a, b = (v3 / n).read_bytes(), (back / n).read_bytes()
        if n.endswith(".provenance.json"):
            pa, pb = json.loads(a), json.loads(b)
            pa.pop("reform"), pb.pop("reform")
            assert pa == pb, n
        else:
            assert a == b, n


def test_rendered_rows_of_non_fiscal_items_differ_only_in_the_declaration(v3, v4):
    for n in SPLITS:
        items = [json.loads(x) for x in _lines(v3, n)]
        a = (v3 / f"{n}.qwen35-it.jsonl").read_text().splitlines()
        b = (v4 / f"{n}.qwen35-it.jsonl").read_text().splitlines()
        for it, x, y in zip(items, a, b):
            ra, rb = json.loads(x), json.loads(y)
            assert ra["id"] == rb["id"] == it["id"]
            if _has_fiscal(it):
                continue
            ta, tb = ra["text"], rb["text"]
            # everything after the system turn (the declarations) is the same text
            cut = ta.index("<|im_end|>")
            assert ta[cut:] == tb[tb.index("<|im_end|>"):]


# --- one document --------------------------------------------------------------------------------------------------


def test_reform_fiscal_round_trips_and_refuses_what_does_not_expand_back():
    for units, core in HAND:
        assert R.reform_fiscal(core, "units", "d") == units
        assert R.reform_fiscal(units, "units", "d") == units
        assert R.reform_fiscal(units, "core", "d") == core
        assert R.reform_fiscal(core, "core", "d") == core
    odd = json.loads(json.dumps(HAND[0][1]))
    odd["years"][0]["growth"] = "0.0250"
    with pytest.raises(R.ReformError, match="expands to"):
        R.reform_fiscal(odd, "units", "item-x: plan[0]")
    with pytest.raises(R.ReformError, match="item-x: .*growth and growth_pct name one quantity"):
        R.reform_fiscal(dict(odd, years=[dict(odd["years"][0], growth_pct="2.5")]), "units", "item-x: plan[0]")
    with pytest.raises(R.ReformError, match="unknown fiscal form"):
        R.reform_fiscal(odd, "percent", "d")
