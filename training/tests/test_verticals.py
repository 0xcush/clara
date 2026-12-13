"""The appraisal and fiscal verticals: tools, generators, the --verticals build and the reward on their items."""

import json
from fractions import Fraction
from pathlib import Path

import pytest

from clara_core.appraisal import verify_appraisal
from clara_core.canonical import fraction_str
from clara_core.fiscal import verify_fiscal
from clara_train import tools as tl
from clara_train.build import ABSTAIN_REASON, CLARIFY, HELD_OUT, MIX, SPLITS, build, mix_for, parse_verticals
from clara_train.numerals import check_answer, citations, cited_records, matches, numbers, segments
from clara_train import gemma4 as g4
from clara_train.numerals import resolve_id
from clara_train.render import gold_completion, tool_call_line, tools_text
from clara_train.reward import COMPONENTS, Executor, score
from clara_train.tools import ToolError, VERTICALS, execute, schemas, validate

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST, VDEM_MANIFEST = FIXTURES / "manifest.json", FIXTURES / "vdem" / "manifest.json"
SEED, N_TRAIN, N_DEV = 7, 270, 30  # conftest's fixture build
FAMILIES = ("appraisal", "fiscal")
CORE_TOOLS = {"appraise_projects": (tl.core_appraise, verify_appraisal, tl.summarise_appraisal),
              "fiscal_scenarios": (tl.core_fiscal, verify_fiscal, tl.summarise_fiscal)}
N_HELD = 100  # at 4% per vertical, enough for both families to reach every held-out split of the fixture build

# sha256 of the fixture build (conftest `built`: seed 7, 270 + 30, V-Dem) written by origin/main at 7d71aa0, before
# the verticals existed. A build without --verticals must reproduce them; a deliberate change to the default build
# updates them in the same PR.
BEFORE = {
    "dev.jsonl": "ca949c86318bf396c95e4b0c7ef39fcf4ce47cdec6d0357906cabbdc4a006eb2",
    "dev.rendered.jsonl": "d28dc4e2cc47e964af13772430b16274c9d84731cca4676486dd82ea9828b0f4",
    "registry.json": "1952c6ea3a08364b53e759f602d68b6de7a80c07da4e56cd78ad17c0370cf857",
    "test-country.jsonl": "15e440116b93c222721c059f336998506435d32d946d67741d6fea4ef4dc88cd",
    "test-country.rendered.jsonl": "0802c56943b9589409f6b495b33ef832098668dccbd8867b4862c27c6fe3e17e",
    "test-template.jsonl": "fe9d74ca35cdb1ff9d61aefb813ff6140acae34f8b9e06dd0bfc1479e2980e20",
    "test-template.rendered.jsonl": "9a5acd1bc00a5fcce6535af20aff63aa19d3c5569588d4a62bd11e9dcc81ad3e",
    "test-year.jsonl": "43f3f3df0debf22e3d54cad836d58fbaedb7e9462adbbf99446a93b2871f1a0c",
    "test-year.rendered.jsonl": "4a9f1567e7620be8c1a0d7fc82f9111bf46c194430db3cf69a404ccac948e915",
    "tools.json": "5419cce3d951b49ca3e77563b1db4d1a9f250aff69f29ab08acdde075927d0eb",
    "train.jsonl": "313fb4ad3bfbf9b15c34809069aacb927c21721d0ad321a9dd546bf8d22b9e0c",
    "train.rendered.jsonl": "f8298ad89989a79e46dfbd442162c891d69f70842662e151a1b3de9b85c7c2b3",
}


@pytest.fixture(scope="module")
def built_v(tmp_path_factory, guard):
    out = tmp_path_factory.mktemp("build-verticals")
    res = build(MANIFEST, out, seed=SEED, n_train=N_TRAIN, n_dev=N_DEV, n_held=N_HELD, guard=guard,
                vdem_manifest=VDEM_MANIFEST, verticals=VERTICALS)
    return out, res


@pytest.fixture(scope="module")
def splits_v(built_v):
    out, _ = built_v
    return {name: [json.loads(line) for line in (out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
            for name in SPLITS}


@pytest.fixture(scope="module")
def vitems(splits_v):
    rows = [it for name in SPLITS for it in splits_v[name] if it["family"] in FAMILIES]
    assert rows
    return rows


@pytest.fixture(scope="module")
def ex_v(snap):
    return Executor(snap, schemas(snap.countries, snap.series, VERTICALS))


def _calls(it):
    return [c for m in it["messages"] if m["role"] == "assistant" for c in m.get("tool_calls") or []]


def _results(it):
    return [m for m in it["messages"] if m["role"] == "tool"]


def _question(it):
    return next(m["content"] for m in it["messages"] if m["role"] == "user")


# --- tools ---------------------------------------------------------------------------------------------------------


def test_vertical_tools_are_declared_only_when_asked(snap):
    base = schemas(snap.countries, snap.series)
    assert not {"appraise_projects", "fiscal_scenarios"} & {t["name"] for t in base}
    assert [t["name"] for t in schemas(snap.countries, snap.series, ("fiscal",))][len(base):] == ["fiscal_scenarios"]
    full = schemas(snap.countries, snap.series, VERTICALS)
    assert [t["name"] for t in full][len(base):] == ["appraise_projects", "fiscal_scenarios"]
    with pytest.raises(ToolError):
        validate(base, "appraise_projects", {"document": {}})
    with pytest.raises(ValueError):
        schemas(snap.countries, snap.series, ("macro",))
    assert parse_verticals("fiscal, appraisal") == ("appraisal", "fiscal") and parse_verticals("") == ()


def test_schemas_validate_like_the_core_schemas(snap):
    """The prompt-ready schema still refuses a document of the other kind and a missing field."""
    sch = schemas(snap.countries, snap.series, VERTICALS)
    fd = {"schema_version": "clara.core.fiscal/0", "initial": {"year": "2016", "debt": "50"},
          "years": [{"year": "2017", "interest": "0.05", "inflation": "0.03", "growth": "0.02",
                     "primary_balance": "0", "sfa": "0"}],
          "shocks": {"growth": "-0.01", "interest": "0.02", "primary_balance": "-1"}}
    validate(sch, "fiscal_scenarios", {"document": fd})
    for bad in (dict(fd, schema_version="clara.core.appraisal/0"), {k: v for k, v in fd.items() if k != "shocks"},
                dict(fd, initial={"year": "2016", "debt": "fifty"})):
        with pytest.raises(ToolError):
            validate(sch, "fiscal_scenarios", {"document": bad})


def test_an_unverified_core_result_returns_no_figures(monkeypatch):
    doc = {"schema_version": "clara.core.appraisal/0", "discount_rate": "0.08",
           "projects": [{"id": "health_clinic", "benefits": ["0", "30", "30"], "costs": ["50", "2", "2"]}]}
    assert tl.appraise_projects(None, doc)["verified"]
    monkeypatch.setattr(tl, "verify_appraisal", lambda d, r: {"verified": False, "reason": "mismatch: projects",
                                                              "input_sha256": "x"})
    r = tl.appraise_projects(None, doc)
    assert r["status"] == "unverified" and not r["verified"]
    assert not cited_records(r) and "projects" not in r and "npv" not in json.dumps(r)


# --- items ---------------------------------------------------------------------------------------------------------


def test_tool_results_reexecute_and_pass_the_core_verifier(snap, vitems):
    seen = set()
    for it in vitems:
        for call, msg in zip(_calls(it), _results(it)):
            again = execute(snap, call["name"], call["arguments"])
            assert json.dumps(again, sort_keys=True) == json.dumps(json.loads(msg["content"]), sort_keys=True), it["id"]
            if call["name"] in CORE_TOOLS:
                run, verify, summarise = CORE_TOOLS[call["name"]]
                doc = call["arguments"]["document"]
                r = run(doc)
                assert verify(doc, r)["verified"], it["id"]
                assert summarise(doc, r) == again and again["verified"]
                assert again["cite"] == [{"id": f"core:{r['output_sha256']}", "output_sha256": r["output_sha256"]}]
                seen.add(call["name"])
    assert seen == set(CORE_TOOLS)


def test_every_gold_figure_is_grounded_and_core_figures_cite_core(vitems):
    for it in vitems:
        results = [json.loads(m["content"]) for m in _results(it)]
        answer, q = it["messages"][-1]["content"], _question(it)
        a = check_answer(answer, q, results)
        assert not (a["ungrounded"] or a["uncited"] or a["unknown_ids"] or a["ambiguous_ids"]), (it["id"], a)
        core_nums = [n for r in results if r["tool"] in CORE_TOOLS for ids, ns in cited_records(r) for n in ns]
        snap_nums = [n for r in results if r["tool"] not in CORE_TOOLS for ids, ns in cited_records(r) for n in ns]
        q_nums = [Fraction(t) for t in numbers(q)]
        for seg in segments(answer):
            for tok in numbers(seg):
                only_core = (any(matches(tok, v) for v in core_nums)
                             and not any(matches(tok, v) for v in snap_nums + q_nums))
                if only_core:
                    assert any(c.startswith("core:") for c in citations(seg)), (it["id"], seg)
        if any(c["name"] in CORE_TOOLS for c in _calls(it)):
            assert any(c.startswith("core:") for c in citations(answer)), it["id"]


def test_every_subtype_and_expected_kind_is_built(vitems):
    subs = {it["subtype"] for it in vitems}
    assert subs == {"appraisal_pass", "appraisal_rank", "appraisal_select", "appraisal_sensitivity",
                    "appraisal_envelope", "appraisal_normative", "fiscal_horizon", "fiscal_stabilise",
                    "fiscal_worst", "fiscal_no_horizon", "fiscal_normative"}, subs
    kinds = {(it["subtype"], it["expect"], it["abstain_reason"], it["clarify"]) for it in vitems}
    assert ("appraisal_envelope", "clarify", None, "envelope") in kinds
    assert ("fiscal_no_horizon", "clarify", None, "horizon") in kinds
    assert ("appraisal_normative", "abstain", "normative", None) in kinds
    assert ("fiscal_normative", "abstain", "normative", None) in kinds
    for it in vitems:
        names = [c["name"] for c in _calls(it)]
        if it["expect"] == "clarify":
            assert names == [], it["id"]
        elif it["family"] == "appraisal":
            assert names[-1] == "appraise_projects" and names.count("appraise_projects") == 1
            if it["expect"] == "answer":
                assert names[0] == "get_indicator"
        else:
            assert names[-1] == "fiscal_scenarios" and names.count("fiscal_scenarios") == 1


def test_fiscal_starts_from_the_snapshot_or_says_it_assumed(snap, vitems):
    """Debt from GC.DOD.TOTL.GD.ZS when the cell has a value, else the stated fallback, said in the answer."""
    from_snapshot = assumed = 0
    for it in vitems:
        if it["family"] != "fiscal" or it["expect"] == "clarify":
            continue
        doc = it["params"]["document"]
        debt = next((json.loads(m["content"]) for m in _results(it)
                     if json.loads(m["content"]).get("series") == "GC.DOD.TOTL.GD.ZS"), None)
        assert debt is not None, it["id"]
        answer = it["messages"][-1]["content"]
        if debt["status"] == "ok":
            assert doc["initial"]["debt"] == debt["value"] and debt["cite"][0]["id"] in answer
            from_snapshot += 1
        else:
            assert doc["initial"]["debt"] == it["params"]["assumptions"]["debt_fallback"]
            assert it["params"]["assumptions"]["debt_fallback"] in answer
            assumed += 1
        # The fixture scope has no CPI series, so inflation is the stated assumption with no call.
        assert "FP.CPI.TOTL.ZG" not in snap.series
        fallback = Fraction(it["params"]["assumptions"]["inflation_fallback"])
        assert doc["years"][0]["inflation"] == fraction_str(fallback / 100)
    assert from_snapshot and assumed


# --- the build -----------------------------------------------------------------------------------------------------


def test_without_the_flag_the_build_is_byte_identical(built):
    _, res = built
    assert res["files"] == BEFORE
    assert "verticals" not in res and "mix" not in res


def test_mix_shares_keep_the_floors():
    mix = mix_for(VERTICALS)
    assert sum(m[2] for m in mix) == 1
    assert sum(m[2] for m in mix if m[3] == "short") >= Fraction(35, 100)
    assert sum(m[2] for m in mix if m[1] in ABSTAIN_REASON or m[1] in CLARIFY) >= Fraction(25, 100)
    assert {m[0] for m in mix} >= set(FAMILIES)
    assert mix_for(()) is MIX


def test_floors_hold_and_families_reach_every_split(built_v, splits_v):
    _, res = built_v
    train = res["mix"]["train"]
    assert train["short"] >= 0.35, train
    assert train["abstain_or_clarify"] >= 0.25, train
    for name in ("train",) + HELD_OUT:
        fams = {it["family"] for it in splits_v[name]}
        assert set(FAMILIES) <= fams, (name, fams)
    assert res["verticals"] == list(VERTICALS)


def test_train_never_names_a_held_out_country_or_year(built_v, splits_v):
    _, res = built_v
    held = res["held_out_splits"]
    for it in splits_v["train"] + splits_v["dev"]:
        if it["family"] not in FAMILIES:
            continue
        assert it["params"]["country"] not in held["countries"], it["id"]
        assert not set(it["params"].get("years") or [it["params"]["year"]]) & set(held["years"]), it["id"]
        table, k = it["phrasing"].split("/")
        assert int(k) not in held["phrasings"][table], it["id"]


def test_system_prompt_names_the_new_clarifications(splits_v):
    system = splits_v["train"][0]["messages"][0]["content"]
    assert "budget_inputs, envelope, horizon)" in system


# --- reward --------------------------------------------------------------------------------------------------------


def test_gold_scores_one_and_dropping_the_core_call_scores_less(vitems, ex_v):
    dropped = 0
    for it in vitems:
        gold = gold_completion(it)
        s = score(it, gold, ex_v)
        assert s["components"] == dict.fromkeys(COMPONENTS, 1.0), (it["id"], s)
        core = [c for c in _calls(it) if c["name"] in CORE_TOOLS]
        if not core:
            continue
        line = tool_call_line(core[0]["name"], core[0]["arguments"])
        assert line in gold.split("\n")
        without = "\n".join(x for x in gold.split("\n") if x != line)
        worse = score(it, without, ex_v)
        assert worse["total"] < s["total"], (it["id"], worse)
        assert worse["components"]["tool"] < 1.0 and worse["components"]["grounding"] < 1.0
        dropped += 1
    assert dropped


# --- core citations and schema_version rendering -------------------------------------------------------------------


def test_core_citations_identify_the_result(vitems):
    """Every core id an answer cites is the output_sha256 of a tool result in the same trajectory, and different
    documents get different ids (the module certificates are one value per module)."""
    ids = {"appraise_projects": {}, "fiscal_scenarios": {}}
    for it in vitems:
        results = [json.loads(m["content"]) for m in _results(it)]
        outputs = {f"core:{r['output_sha256']}" for r in results if r["tool"] in CORE_TOOLS}
        for cid in citations(it["messages"][-1]["content"]):
            if cid.startswith("core:"):
                full, status = resolve_id(cid, outputs)
                assert status == "ok" and full in outputs, (it["id"], cid)
        for c, r in zip(_calls(it), results):
            if c["name"] in CORE_TOOLS:
                assert r["cite"][0]["id"] == f"core:{r['output_sha256']}"
                ids[c["name"]][json.dumps(c["arguments"], sort_keys=True)] = r["cite"][0]["id"]
    for name, by_doc in ids.items():
        assert len(by_doc) >= 2, name
        assert len(set(by_doc.values())) == len(by_doc), name


def test_schema_version_prints_its_own_value(snap):
    sch = schemas(snap.countries, snap.series, VERTICALS)
    text = tools_text(sch)
    assert "schema_version: clara.core.appraisal/0" in text and "schema_version: clara.core.fiscal/0" in text
    assert "schema_version: clara.core.lp.budget/1" in text  # the budget enum is still narrowed to budget/1
    decls = {d["function"]["name"]: d["function"] for d in g4.tool_list(sch, "scope", "schema")}
    version = {n: decls[n]["parameters"]["properties"]["document"]["properties"]["schema_version"]["enum"]
               for n in ("solve_budget", "appraise_projects", "fiscal_scenarios")}
    assert version == {"solve_budget": ["clara.core.lp.budget/1"], "appraise_projects": ["clara.core.appraisal/0"],
                       "fiscal_scenarios": ["clara.core.fiscal/0"]}
