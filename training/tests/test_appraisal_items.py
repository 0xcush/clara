"""The appraisal builders' gold `appraise_projects` calls: flows form by default in a flows build, the per-year
lists in a lists build, and in both the same document for the core."""

import random

import pytest

from clara_train import appraisal_items as AP
from clara_train.build import Builder, HeldOut, domain, question_tables
from clara_train.tools import VERTICALS, expand_appraisal

SEED = 7
SUBTYPES = AP.SUBTYPES + ("appraisal_at_country_rate",)


def _instances(n: int = 300) -> list[dict]:
    rng = random.Random(SEED)
    out = []
    for _ in range(n):
        inst = AP.make_instance(rng, rng.randint(50, 5000))
        if inst is not None:
            out.append(inst)
    return out


def test_flows_project_states_the_question_s_flows():
    one = {"id": "solar_plant", "k0": "120", "k1": None, "start": 1, "life": 8, "benefit": "21.7", "om": "1.1"}
    two = {"id": "urban_bypass", "k0": "219", "k1": "96", "start": 2, "life": 10, "benefit": "66.9", "om": "5.6"}
    assert AP.flows_project(one) == {"id": "solar_plant", "capital": ["120"],
                                     "annual": {"from": 1, "to": 8, "benefit": "21.7", "cost": "1.1"}}
    assert AP.flows_project(two) == {"id": "urban_bypass", "capital": ["219", "96"],
                                     "annual": {"from": 2, "to": 10, "benefit": "66.9", "cost": "5.6"}}


def test_every_instance_s_flows_document_expands_to_its_lists():
    insts = _instances()
    assert len(insts) > 100
    starts = set()
    for inst in insts:
        doc, meta = inst["document"], inst["meta"]
        flows = AP.call_document(doc, meta, "flows")
        assert {k: v for k, v in flows.items() if k != "projects"} == {k: v for k, v in doc.items() if k != "projects"}
        assert [p["id"] for p in flows["projects"]] == [p["id"] for p in doc["projects"]]
        for p, m in zip(flows["projects"], meta):
            assert len(p["capital"]) == m["start"] and p["annual"]["from"] == m["start"]
            assert p["annual"]["to"] == m["life"] and len(doc["projects"][meta.index(m)]["benefits"]) == m["life"] + 1
            starts.add(m["start"])
        assert expand_appraisal(flows) == doc
        assert AP.call_document(doc, meta, "lists") is doc
    assert starts == {1, 2}


def test_select_and_sensitivity_ride_along():
    inst = _instances(40)[0]
    doc = dict(inst["document"], select=True, budget="500",
               sensitivity={"rate_points": ["0.01"], "benefit_shifts": ["0.1"], "cost_shifts": ["0.1"]})
    flows = AP.call_document(doc, inst["meta"], "flows")
    assert flows["select"] is True and flows["budget"] == "500" and flows["sensitivity"] == doc["sensitivity"]
    assert expand_appraisal(flows) == doc


def test_an_unknown_form_is_refused():
    inst = _instances(40)[0]
    with pytest.raises(ValueError):
        AP.call_document(inst["document"], inst["meta"], "years")


def _builder(snap, guard, form):
    b = Builder(snap, guard, SEED, VERTICALS, form)
    b.set_domain(domain("train", snap, HeldOut.choose(snap, SEED, tables=question_tables(VERTICALS))))
    return b


def _made(b, subtype: str, lang: str, tries: int = 200):
    rng = random.Random(f"{subtype}:{lang}")
    for _ in range(tries):
        it = b.make(subtype, rng, lang)
        if it is not None:
            return it
    return None


def _appraisal_calls(it) -> list[dict]:
    return [c for m in it["messages"] for c in m.get("tool_calls") or [] if c["name"] == "appraise_projects"]


@pytest.mark.parametrize("lang", ["en", "es"])
def test_the_builders_write_flows_calls_and_keep_lists_params(snap, guard, lang):
    flows_b, lists_b = _builder(snap, guard, "flows"), _builder(snap, guard, "lists")
    called = 0
    for subtype in SUBTYPES:
        f, l = _made(flows_b, subtype, lang), _made(lists_b, subtype, lang)
        assert f is not None and l is not None, subtype
        assert f["id"] == l["id"] and f["params"] == l["params"], subtype
        assert f["messages"][-1] == l["messages"][-1] and f["messages"][1] == l["messages"][1], subtype
        cf, cl = _appraisal_calls(f), _appraisal_calls(l)
        if subtype == "appraisal_envelope":
            assert cf == cl == []
            continue
        assert len(cf) == len(cl) == 1, subtype
        doc_f, doc_l = cf[0]["arguments"]["document"], cl[0]["arguments"]["document"]
        assert all(set(p) == {"id", "capital", "annual"} for p in doc_f["projects"]), subtype
        assert all(set(p) == {"id", "benefits", "costs"} for p in doc_l["projects"]), subtype
        assert expand_appraisal(doc_f) == doc_l == f["params"]["document"], subtype
        called += 1
    assert called == len(SUBTYPES) - 1
