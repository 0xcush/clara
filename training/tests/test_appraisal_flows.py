"""`appraise_projects` in the flows form: expansion to the core's per-year lists, identical certified output,
validation, the declaration, and a build in each form."""

import hashlib
import json
from pathlib import Path

import pytest

from clara_train import build as B
from clara_train import tools as tl
from clara_train.build import SPLITS, build
from clara_train.render import tools_text
from clara_train.tools import ToolError, VERTICALS, execute, expand_appraisal, schemas, validate

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST, VDEM_MANIFEST = FIXTURES / "manifest.json", FIXTURES / "vdem" / "manifest.json"
BENCH_MANIFEST = Path(__file__).parent.parent.parent / "evals" / "tests" / "fixtures" / "manifest.json"
BENCH_ARGS = ["--per-cell", "2", "--per-fact", "2", "--skip-leak-gate"]
SEED, N_TRAIN, N_DEV, N_HELD = 7, 120, 20, 40
SCHEMA = "clara.core.appraisal/0"

# sha256 of this small vertical build (seed 7, 120 + 20, 40 per held-out split, V-Dem) written by origin/main at
# 540f252, before the flows form existed. `appraisal_form="lists"` must reproduce them: that is how gov-sft-v2 is
# rebuilt. A deliberate change to the vertical build updates them in the same PR.
LISTS_BEFORE = {
    "dev.jsonl": "6cc0d7084f276a5d0ce38583e29dfa71f02345d9fcb9599a6c24550790bb5eaa",
    "dev.rendered.jsonl": "b4314bf8898a844559dd18deee85a449b951b05802086fa67de89ef3e4d240e9",
    "registry.json": "1952c6ea3a08364b53e759f602d68b6de7a80c07da4e56cd78ad17c0370cf857",
    "test-country.jsonl": "f4e334e104013dc4b40bb94ed84a1b8557fa63d2af623ce7a50309ce3b8857b1",
    "test-country.rendered.jsonl": "b3d57a40b96f52f61556edcc18fa3704b5ef633480b75b07123b37e185ff5e47",
    "test-template.jsonl": "2d0e9812b7e376915cd1d3187599729c9f8013a01dfd8d4742465266167021a9",
    "test-template.rendered.jsonl": "9b29aab98b0728b796b4c7e1f2a70149af9f4fcce838bda28c1744479ed5c744",
    "test-year.jsonl": "64a1c9b1654090e99ac96bb27aae77ca5bad724d7b9048c7c18484328f5323f5",
    "test-year.rendered.jsonl": "85d6c903573514814ddb3577b47989d02514fd13872199532baa054cb1ba54c2",
    "tools.json": "309471feb7181738ce2facb3c2de5c02c05072656bb459d4185cdde2c8ba759f",
    "train.jsonl": "32d50c4eff479d323ee5d0eb5a39a1eab0d1ebca0a858229fb1974f69332f89a",
    "train.rendered.jsonl": "0a39b5aecf19b60c45c89bc9d3c39d56d2049ae0e692e46504c432fdc2c40fb2",
}
# sha256 of json.dumps(..., sort_keys=True) of the tool list origin/main at 540f252 declares for the fixture snapshot:
# schemas() for each verticals tuple, and its appraise_projects entry. A caller that names no form gets these.
V2_SCHEMAS = {("appraisal",): "b9483591096cce5c0482cc40d19ae834c5d74a553ec57dd995364d0d02613ddf",
              ("appraisal", "fiscal"): "77d8b4b81622f0e7449145cc5fd3fb787d55f468c82e78d89bab41c04630209b"}
V2_APPRAISE = "d48d9087004cfe1a5173da1938fdba36bb34c3daf611a8dec1777fc13e241257"


def _doc(*projects, **extra) -> dict:
    return dict({"schema_version": SCHEMA, "discount_rate": "0.08", "projects": list(projects)}, **extra)


def _flows(pid="water_treatment", capital=("100",), y1=1, y2=6, b="30", c="2") -> dict:
    return {"id": pid, "capital": list(capital), "annual": {"from": y1, "to": y2, "benefit": b, "cost": c}}


# --- expansion -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("project, benefits, costs", [
    # one year of capital, operation from year 1
    (_flows(capital=["100"], y1=1, y2=4, b="30", c="2"),
     ["0", "30", "30", "30", "30"], ["100", "2", "2", "2", "2"]),
    # two years of capital, operation from year 2
    (_flows(capital=["100", "40"], y1=2, y2=5, b="45.5", c="3.2"),
     ["0", "0", "45.5", "45.5", "45.5", "45.5"], ["100", "40", "3.2", "3.2", "3.2", "3.2"]),
    # one year of capital, operation from year 2: year 1 has neither
    (_flows(capital=["80"], y1=2, y2=4, b="25", c="1.5"),
     ["0", "0", "25", "25", "25"], ["80", "0", "1.5", "1.5", "1.5"]),
    # two years of capital, operation from year 1: year 1 carries both, summed
    (_flows(capital=["100", "40"], y1=1, y2=3, b="45", c="3.25"),
     ["0", "45", "45", "45"], ["100", "43.25", "3.25", "3.25"]),
    # operation from year 0 and a p/q cost
    (_flows(capital=["10"], y1=0, y2=2, b="4", c="1/3"),
     ["4", "4", "4"], ["31/3", "1/3", "1/3"]),
])
def test_flows_expand_to_the_per_year_lists(project, benefits, costs):
    got = expand_appraisal(_doc(project))
    assert got == _doc({"id": project["id"], "benefits": benefits, "costs": costs})


def test_a_lists_project_and_the_other_keys_pass_through():
    lists = {"id": "health_clinic", "benefits": ["0", "30", "30"], "costs": ["50", "2", "2"]}
    doc = _doc(lists, select=True, budget="200", sensitivity={"rate_points": ["0.01"]})
    assert expand_appraisal(doc) == doc
    mixed = _doc(lists, _flows())
    out = expand_appraisal(mixed)
    assert out["projects"][0] == lists and set(out["projects"][1]) == {"id", "benefits", "costs"}


# --- the same certified output ------------------------------------------------------------------------------------


@pytest.mark.parametrize("project, lists", [
    (_flows("solar_plant", ["120"], 1, 8, "21.7", "1.1"),
     {"id": "solar_plant", "benefits": ["0"] + ["21.7"] * 8, "costs": ["120"] + ["1.1"] * 8}),
    (_flows("district_hospital", ["259", "111"], 2, 6, "95.3", "7"),
     {"id": "district_hospital", "benefits": ["0", "0"] + ["95.3"] * 5, "costs": ["259", "111"] + ["7"] * 5}),
])
@pytest.mark.parametrize("extra", [{}, {"select": True, "budget": "300"},
                                   {"sensitivity": {"rate_points": ["0.02"], "benefit_shifts": ["0.1"],
                                                    "cost_shifts": ["0.1"]}}])
def test_both_forms_give_the_same_core_output(project, lists, extra):
    other = {"id": "rural_road_paving", "benefits": ["0", "12", "12", "12", "12"], "costs": ["30", "1", "1", "1", "1"]}
    f, l = _doc(project, other, **extra), _doc(lists, other, **extra)
    rf, rl = tl.core_appraise(f), tl.core_appraise(l)
    assert rf["output_sha256"] == rl["output_sha256"] and rf == rl
    sf, sl = execute(None, "appraise_projects", {"document": f}), execute(None, "appraise_projects", {"document": l})
    assert sf["verified"] and sf == sl
    assert sf["cite"] == [{"id": f"core:{rl['output_sha256']}", "output_sha256": rl["output_sha256"]}]


# --- validation -----------------------------------------------------------------------------------------------------


def _with(project: dict, **annual) -> dict:
    return dict(project, annual=dict(project["annual"], **annual))


BAD = [
    ({"id": "p", "capital": ["10"], "annual": _flows()["annual"], "benefits": ["0", "1"]}, "projects[0]", "not both"),
    ({"id": "p", "capital": ["10"], "annual": _flows()["annual"], "costs": ["0", "1"]}, "projects[0]", "not both"),
    ({"id": "p", "capital": ["10"]}, "projects[0]", "missing ['annual']"),
    ({"id": "p", "annual": _flows()["annual"]}, "projects[0]", "missing ['capital']"),
    ({"id": "p"}, "projects[0]", "give capital and annual, or benefits and costs"),
    (dict(_flows(), life=6), "projects[0]", "unknown ['life']"),
    (dict(_flows(), capital=[]), "projects[0].capital", "non-empty list"),
    (dict(_flows(), capital="10"), "projects[0].capital", "non-empty list"),
    (dict(_flows(), capital=["ten"]), "projects[0].capital[0]", "decimal or p/q"),
    (dict(_flows(), capital=[10]), "projects[0].capital[0]", "decimal or p/q"),
    (dict(_flows(), annual=["1", "6"]), "projects[0].annual", "expected an object"),
    (_with(_flows(), start=1), "projects[0].annual", "unknown ['start']"),
    ({"id": "p", "capital": ["10"], "annual": {"from": 1, "to": 6, "benefit": "3"}}, "projects[0].annual",
     "missing ['cost']"),
    (_with(_flows(), **{"from": "1"}), "projects[0].annual.from", "integer"),
    (_with(_flows(), **{"from": 1.0}), "projects[0].annual.from", "integer"),
    (_with(_flows(), **{"from": True}), "projects[0].annual.from", "integer"),
    (_with(_flows(), to=6.5), "projects[0].annual.to", "integer"),
    (_with(_flows(), **{"from": -1}), "projects[0].annual.from", ">= 0"),
    (_with(_flows(), **{"from": 4}, to=3), "projects[0].annual.to", ">= annual.from"),
    (dict(_flows(), capital=["10", "5", "5"], annual=dict(_flows()["annual"], to=1)), "projects[0].capital",
     "run past annual.to"),
    (_with(_flows(), benefit="lots"), "projects[0].annual.benefit", "decimal or p/q"),
    (_with(_flows(), cost=2), "projects[0].annual.cost", "decimal or p/q"),
    (_with(_flows(), cost="1e3"), "projects[0].annual.cost", "decimal or p/q"),
    (dict(_flows(), capital=[" 10"]), "projects[0].capital[0]", "decimal or p/q"),
    (dict(_flows(), capital=["10/0"]), "projects[0].capital[0]", "decimal or p/q"),
]


@pytest.mark.parametrize("project, field, words", BAD)
def test_every_bad_flows_project_names_its_field(project, field, words):
    ok = {"id": "health_clinic", "benefits": ["0", "30", "30"], "costs": ["50", "2", "2"]}
    with pytest.raises(ToolError) as e:
        execute(None, "appraise_projects", {"document": _doc(project)})
    assert str(e.value).startswith(f"appraise_projects: {field}: ") and words in str(e.value), str(e.value)
    # the index follows the project's position, after a valid one in the other form
    with pytest.raises(ToolError) as e:
        execute(None, "appraise_projects", {"document": _doc(ok, project)})
    assert f"{field.replace('projects[0]', 'projects[1]')}: " in str(e.value), str(e.value)


def test_capital_may_end_on_the_last_operating_year():
    doc = _doc(dict(_flows(), capital=["10", "1"], annual=dict(_flows()["annual"], **{"from": 1, "to": 1})))
    assert expand_appraisal(doc)["projects"][0] == {"id": "water_treatment", "benefits": ["0", "30"],
                                                    "costs": ["10", "3"]}


# --- the declaration -------------------------------------------------------------------------------------------------


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize("verticals", [("appraisal",), ("appraisal", "fiscal")])
def test_no_form_declares_the_gov_sft_v2_tools(snap, verticals):
    """evals/agent/env.py names no form; it must keep declaring what gov-sft-v2 was trained on."""
    sch = schemas(snap.countries, snap.series, verticals)
    assert _sha(sch) == V2_SCHEMAS[verticals]
    assert sch == schemas(snap.countries, snap.series, verticals, "lists")
    assert _sha(next(t for t in sch if t["name"] == "appraise_projects")) == V2_APPRAISE
    assert tl.vertical_schemas(verticals) == tl.vertical_schemas(verticals, "lists")
    assert tl.appraisal_schema() == tl.appraisal_schema("lists") == tl.core_vertical_schema("appraisal")


def test_flows_is_named_and_lists_is_v2s(snap):
    flows = {t["name"]: t for t in schemas(snap.countries, snap.series, VERTICALS, "flows")}["appraise_projects"]
    lists = {t["name"]: t for t in schemas(snap.countries, snap.series, VERTICALS, "lists")}["appraise_projects"]
    assert lists["parameters"]["properties"]["document"] == tl.core_vertical_schema("appraisal")
    assert lists["description"] == ("Certified NPV, BCR, IRR, payback per project; sensitivity rows if asked; with "
                                    "select, the NPV-best set within budget. USD million; rates as fractions.")
    assert flows["description"].startswith(lists["description"] + " Per project: capital[i]")
    assert "also accepted" in flows["description"]
    props = flows["parameters"]["properties"]["document"]["properties"]["projects"]["items"]["properties"]
    assert list(props) == ["id", "capital", "annual", "benefits", "costs"]
    with pytest.raises(ValueError):
        schemas(snap.countries, snap.series, VERTICALS, "years")


def test_the_flows_schema_validates_both_forms_and_mixes(snap):
    sch = schemas(snap.countries, snap.series, VERTICALS, "flows")
    lists = {"id": "health_clinic", "benefits": ["0", "30", "30"], "costs": ["50", "2", "2"]}
    for doc in (_doc(_flows()), _doc(lists), _doc(lists, _flows("solar_plant"))):
        validate(sch, "appraise_projects", {"document": doc})
    for bad in (_doc({"id": "p"}), _doc({"id": "p", "capital": ["1"]}), _doc(_with(_flows(), **{"from": "1"})),
                _doc(dict(_flows(), capital=[])), _doc(dict(_flows(), years=3))):
        with pytest.raises(ToolError):
            validate(sch, "appraise_projects", {"document": bad})
    v2 = schemas(snap.countries, snap.series, VERTICALS, "lists")
    validate(v2, "appraise_projects", {"document": _doc(lists)})
    with pytest.raises(ToolError):
        validate(v2, "appraise_projects", {"document": _doc(_flows())})


def test_the_signature_text_states_the_flows_form(snap):
    text = tools_text(schemas(snap.countries, snap.series, VERTICALS, "flows"))
    line = next(x for x in text.splitlines() if x.startswith("appraise_projects("))
    assert ("projects: [{id: str, capital?: num[], annual?: {from: int, to: int, benefit: num, cost: num}, "
            "benefits?: num[], costs?: num[]}]") in line
    old = tools_text(schemas(snap.countries, snap.series, VERTICALS, "lists"))
    assert "projects: [{id: str, benefits: num[], costs: num[]}]" in old and "capital" not in old


# --- a build in each form -----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def two_builds(tmp_path_factory, guard):
    out = {}
    for form in ("lists", "flows"):
        d = tmp_path_factory.mktemp(f"build-{form}")
        res = build(MANIFEST, d, seed=SEED, n_train=N_TRAIN, n_dev=N_DEV, n_held=N_HELD, guard=guard,
                    vdem_manifest=VDEM_MANIFEST, verticals=VERTICALS, appraisal_form=form)
        out[form] = (d, res)
    return out


def _items(d: Path, suffix: str = "") -> dict[str, list[dict]]:
    return {n: [json.loads(x) for x in (d / f"{n}{suffix}.jsonl").read_text(encoding="utf-8").splitlines()]
            for n in SPLITS}


def test_the_lists_form_rebuilds_v2_byte_for_byte(two_builds):
    d, res = two_builds["lists"]
    assert res["files"] == LISTS_BEFORE
    assert res["appraisal_form"] == "lists"
    prov = json.loads((d / "train.jsonl.provenance.json").read_text(encoding="utf-8"))
    assert "appraisal_form" not in prov


def _same_except_appraisal_calls(a: list[dict], b: list[dict]) -> int:
    """Calls pairwise equal except appraise_projects, whose flows arguments expand to the lists arguments."""
    assert len(a) == len(b)
    n = 0
    for x, y in zip(a, b):
        assert x["name"] == y["name"] and x.get("id") == y.get("id")
        if x["name"] == "appraise_projects":
            assert x["arguments"] != y["arguments"]
            assert expand_appraisal(y["arguments"]["document"]) == x["arguments"]["document"]
            assert all(set(p) == {"id", "capital", "annual"} for p in y["arguments"]["document"]["projects"])
            n += 1
        else:
            assert x == y
    return n


def test_the_flows_build_differs_only_in_appraisal_calls_and_the_declaration(two_builds):
    (dl, _), (df, res) = two_builds["lists"], two_builds["flows"]
    assert res["appraisal_form"] == "flows"
    assert json.loads((df / "train.jsonl.provenance.json").read_text(encoding="utf-8"))["appraisal_form"] == "flows"
    tl_, tf = (json.loads((d / "tools.json").read_text(encoding="utf-8")) for d in (dl, df))
    assert [t["name"] for t in tl_] == [t["name"] for t in tf]
    assert [t for t in tl_ if t["name"] != "appraise_projects"] == [t for t in tf if t["name"] != "appraise_projects"]
    assert next(t for t in tl_ if t["name"] == "appraise_projects") != \
        next(t for t in tf if t["name"] == "appraise_projects")
    assert (dl / "registry.json").read_bytes() == (df / "registry.json").read_bytes()
    il, if_ = _items(dl), _items(df)
    calls = 0
    for name in SPLITS:
        assert [it["id"] for it in il[name]] == [it["id"] for it in if_[name]], name
        for x, y in zip(il[name], if_[name]):
            assert {k: v for k, v in x.items() if k not in ("messages", "plan")} == \
                   {k: v for k, v in y.items() if k not in ("messages", "plan")}, x["id"]
            _same_except_appraisal_calls(x["plan"], y["plan"])
            assert len(x["messages"]) == len(y["messages"])
            for mx, my in zip(x["messages"], y["messages"]):
                if mx.get("tool_calls"):
                    assert {k: v for k, v in mx.items() if k != "tool_calls"} == \
                           {k: v for k, v in my.items() if k != "tool_calls"}
                    calls += _same_except_appraisal_calls(mx["tool_calls"], my["tool_calls"])
                else:
                    # questions, tool results (core hashes included) and final answers, byte for byte
                    assert mx == my, x["id"]
    assert calls >= 5


def test_rendered_rows_differ_only_in_the_declaration_and_the_appraisal_call_lines(two_builds):
    (dl, _), (df, _) = two_builds["lists"], two_builds["flows"]
    rl, rf = _items(dl, ".rendered"), _items(df, ".rendered")
    for name in SPLITS:
        for x, y in zip(rl[name], rf[name]):
            assert x["id"] == y["id"] and len(x["messages"]) == len(y["messages"])
            for mx, my in zip(x["messages"], y["messages"]):
                if mx["role"] == "system":
                    sx, sy = mx["content"].splitlines(), my["content"].splitlines()
                    assert [s for s in sx if not s.startswith("appraise_projects(")] == \
                           [s for s in sy if not s.startswith("appraise_projects(")]
                elif mx["role"] == "assistant" and mx["content"].startswith('{"tool_call"') \
                        and '"appraise_projects"' in mx["content"]:
                    assert mx["content"] != my["content"]
                else:
                    assert mx == my, x["id"]


# --- the command line ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("argv, form", [([], "flows"), (["--appraisal-form", "lists"], "lists"),
                                        (["--appraisal-form", "flows"], "flows")])
def test_the_command_line_defaults_to_flows(monkeypatch, tmp_path, argv, form):
    seen = {}

    def fake(*a, **k):
        seen.update(k)
        return {}

    monkeypatch.setattr(B, "build", fake)
    rc = B.main(["--manifest", str(MANIFEST), "--out", str(tmp_path), "--bench-manifest", str(BENCH_MANIFEST),
                 *[f"--bench-arg={x}" for x in BENCH_ARGS], *argv])
    assert rc == 0 and seen["appraisal_form"] == form


def test_an_unknown_form_is_refused(snap, guard):
    with pytest.raises(B.BuildError):
        B.Builder(snap, guard, SEED, VERTICALS, "years")
