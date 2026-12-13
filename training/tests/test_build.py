import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from clara_train.build import BEGIN, END, LANGS, build, write_datasheet
from clara_train.numerals import json_numbers, matches, numbers
from clara_train.render import gold_completion, parse_completion, render_item
from clara_train.tools import core_solve

MANIFEST = Path(__file__).parent / "fixtures" / "manifest.json"
VDEM_MANIFEST = Path(__file__).parent / "fixtures" / "vdem" / "manifest.json"
FAMILIES = ("lookup", "comparison", "change", "budget", "memo", "abstention")
OUTPUTS = ("train.jsonl", "dev.jsonl", "train.rendered.jsonl", "dev.rendered.jsonl", "tools.json")


def test_two_builds_are_byte_identical(built, guard, tmp_path):
    out_a, res_a = built
    res_b = build(MANIFEST, tmp_path, seed=7, n_train=270, n_dev=30, guard=guard, vdem_manifest=VDEM_MANIFEST)
    for name in OUTPUTS:
        assert (out_a / name).read_bytes() == (tmp_path / name).read_bytes(), name
    assert res_a["files"] == res_b["files"]


def test_changed_seed_changes_output(built, guard, tmp_path):
    out_a, _ = built
    build(MANIFEST, tmp_path, seed=8, n_train=270, n_dev=30, guard=guard, vdem_manifest=VDEM_MANIFEST)
    assert (out_a / "train.jsonl").read_bytes() != (tmp_path / "train.jsonl").read_bytes()


def test_split_sizes_and_disjoint(items):
    split = Counter(it["split"] for it in items)
    assert split == {"train": 270, "dev": 30}
    assert len({it["id"] for it in items}) == len(items)
    assert len({it["params_sha256"] for it in items}) == len(items)


def test_abstention_share_and_every_family_in_every_language(items):
    share = sum(not it["answerable"] for it in items) / len(items)
    assert share >= 0.25, share
    present = {(it["family"], it["lang"]) for it in items}
    for f in FAMILIES:
        for lang in LANGS:
            assert (f, lang) in present, (f, lang)
    reasons = {it["abstain_reason"] for it in items if it["expect"] == "abstain"}
    assert reasons == {"missing", "after_snapshot", "out_of_scope", "normative"}
    assert {it["clarify"] for it in items if it["expect"] == "clarify"} <= {
        "country", "countries", "indicator", "metric", "period", "budget_inputs"}
    assert all(it["answerable"] == (it["expect"] == "answer") for it in items)


def _results(it):
    return [json.loads(m["content"]) for m in it["messages"] if m["role"] == "tool"]


def test_infeasible_items_never_carry_an_allocation(items):
    infeasible = [it for it in items if it["subtype"] == "infeasible"]
    assert infeasible
    for it in infeasible:
        solved = [r for r in _results(it) if r["tool"] == "solve_budget"]
        assert len(solved) == 1
        r = solved[0]
        assert r["status"] in ("infeasible", "infeasible_certified")
        assert "allocation" not in r and "tradeoff" not in r and "objective" not in r
        assert r["conflicting_constraints"]
        q = next(m["content"] for m in it["messages"] if m["role"] == "user")
        context = [n for x in _results(it) if x["tool"] != "solve_budget" for n in json_numbers(x)]
        allowed = [Fraction(t) for t in numbers(q)] + context
        ans = it["messages"][-1]["content"]
        assert all(any(matches(t, v) for v in allowed) for t in numbers(ans)), ans
        assert "units" not in ans and "unidades" not in ans


def test_core_results_match_a_direct_core_call(items):
    seen = 0
    for it in items:
        calls = [c for m in it["messages"] if m["role"] == "assistant" for c in m.get("tool_calls") or []]
        for c, r in zip(calls, _results(it)):
            if c["name"] != "solve_budget":
                continue
            direct = core_solve(c["arguments"]["document"])
            for k in ("input_sha256", "certificate_sha256", "output_sha256"):
                assert r[k] == direct[k], (it["id"], k)
            assert r["cite"][0]["id"] == f"core:{direct['certificate_sha256']}"
            points = (direct.get("tradeoff") or {}).get("points") or []
            assert [p["cite"][0]["certificate_sha256"] for p in r.get("tradeoff", [])] == \
                [p["certificate_sha256"] for p in points]
            seen += 1
        if seen >= 25:
            break
    assert seen >= 25


def test_stored_results_equal_a_re_execution(items, snap):
    from clara_train.tools import execute
    for it in items[::7]:
        calls = [c for m in it["messages"] if m["role"] == "assistant" for c in m.get("tool_calls") or []]
        for c, r in zip(calls, _results(it)):
            assert execute(snap, c["name"], c["arguments"]) == r


def test_rendered_convention_round_trips(items, tool_schemas):
    for it in items[::5]:
        parsed = parse_completion(gold_completion(it))
        assert not parsed["errors"]
        assert [{"name": n, "arguments": a} for n, a in parsed["calls"]] == it["plan"]
        assert parsed["answer"] == it["messages"][-1]["content"]
        r = render_item(it, tool_schemas)
        assert [m["role"] for m in r["messages"]] == [m["role"] for m in it["messages"]]
        assert all(isinstance(m["content"], str) and m["content"] for m in r["messages"])


def test_provenance_note_per_output_file(built):
    out, res = built
    for name in ("train.jsonl", "dev.jsonl", "train.rendered.jsonl", "dev.rendered.jsonl"):
        p = json.loads((out / f"{name}.provenance.json").read_text(encoding="utf-8"))
        assert p["sha256"] == res["files"][name]
        assert p["attribution"].startswith("World Bank, World Development Indicators / Worldwide Governance "
                                           "Indicators, CC BY 4.0; V-Dem Institute")
        assert p["snapshot_raw_root"] == res["raw_root"] and p["snapshot_view_root"] == res["view_root"]
        assert p["vdem_view_root"] == res["vdem_view_root"] and p["file_licence"] == "CC-BY-SA-4.0"
        assert "CC BY-SA 4.0" in p["share_alike"]
        assert p["generator_commit"]
        assert p["licences"] and all(v["licence_type"] in ("CC BY-4.0", "CC BY-SA 4.0") and v["read_at"]
                                     for v in p["licences"].values())


def test_datasheet_section_is_rewritten_between_markers(tmp_path, built):
    _, res = built
    ds = tmp_path / "DATASHEET.md"
    ds.write_text(f"# x\n\n{BEGIN}\nold\n{END}\ntail\n", encoding="utf-8")
    write_datasheet(ds, "new section\n")
    text = ds.read_text(encoding="utf-8")
    assert "old" not in text and "new section" in text and text.endswith("tail\n")


def _cites(o):
    if isinstance(o, dict):
        yield from (c for c in o.get("cite") or [] if isinstance(c, dict))
        for v in o.values():
            yield from _cites(v)
    elif isinstance(o, list):
        for v in o:
            yield from _cites(v)


def test_every_item_cites_against_the_masked_root(items, snap):
    assert all(it["snapshot_root"] == snap.root and it["raw_root"] == snap.raw_root for it in items)
    assert all(it["vdem_root"] == snap.vdem_root and it["vdem_raw_root"] == snap.vdem_raw_root for it in items)
    seen = set()
    for it in items:
        for r in _results(it):
            for c in _cites(r):
                if c["id"].startswith("wb:wdi:"):
                    assert snap.leaf_hash(c["chunk"]) == c["leaf_hash"]
                    seen.add("wb")
                elif c["id"].startswith("vdem:"):
                    assert snap.vdem.tree.leaf(c["chunk"])[1]["leaf_hash"] == c["leaf_hash"]
                    assert c["leaf_hash"] == snap.vdem.leaf
                    seen.add("vdem")
    assert seen == {"wb", "vdem"}
