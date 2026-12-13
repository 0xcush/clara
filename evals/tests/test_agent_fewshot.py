"""In-context shots: train split only, no shared cells, stable choice, rendered by the item's own renderer."""

import json
import re

import pytest
from clara_train import gemma4 as g4
from clara_train.gates import item_cells
from clara_train.render import render_item

from agent import report
from agent import shots as sm
from agent.backends import Scripted
from agent.formats import Gemma4, JsonTools
from agent.loop import opening
from agent.run import main, run_condition, write
from agent.systems import oracle_turns, script

TEST_SPLITS = ("test-template", "test-country", "test-year")


@pytest.fixture(scope="module")
def held_out(gov_items):
    return [it for s in TEST_SPLITS for it in gov_items[s]]


@pytest.fixture(scope="module")
def pool(gov_items):
    return gov_items["train"]


@pytest.fixture(scope="module")
def gemma(gov_env, gov_paths):
    return Gemma4(gov_env.schemas, g4.Template.load(gov_paths["templates"], "gemma-4-E4B-it"))


def run(items, env, backend, fmt, **kw):
    return run_condition("t", items, env, backend, fmt, seed=0, **kw)


def oracle(items, env, fmt, **kw):
    b = Scripted(script("oracle", items, fmt, env))
    return b, run(items, env, b, fmt, **kw)


# --- where shots may come from -------------------------------------------------------------------------------------

def test_shots_never_come_from_a_test_split(gov_items, gov_env, held_out, pool):
    for split in ("dev",) + TEST_SPLITS:
        bad = gov_items[split][0]
        with pytest.raises(sm.ShotError, match="train split only"):
            sm.select(pool + [bad], held_out[:1], 3, 0)
        with pytest.raises(sm.ShotError, match="train split only"):
            run(held_out[:1], gov_env, Scripted({}), JsonTools(gov_env.schemas), shots=[bad], k=1)
    for s in sm.select(pool, held_out, len(sm.FAMILY_ORDER), 0):
        assert s["split"] == "train" and s["source"] == "train"


def test_bench_file_is_not_a_shot_pool(fixture_copy):
    with pytest.raises(sm.ShotError, match="training item file"):
        sm.load_pool(fixture_copy / "items.jsonl")


def test_bench_environment_refuses_training_shots(bench_env, bench_items, pool):
    from agent.items import ItemError
    with pytest.raises(ItemError, match="train item in a bench environment"):
        run(bench_items[:1], bench_env, Scripted({}), JsonTools(bench_env.schemas), shots=pool[:1], k=1)


def _clash(shot, item, how):
    if how == "id":
        return dict(shot, id=item["id"])
    if how == "params_sha256":
        return dict(shot, params_sha256=item["params_sha256"])
    cell = sorted(item_cells(item))[0]
    return dict(shot, params=dict(shot["params"], cells=sorted(set(shot["params"]["cells"]) | {cell})))


@pytest.mark.parametrize("how", ["id", "params_sha256", "cell"])
def test_a_shot_sharing_an_id_params_or_cell_with_an_item_is_refused(gov_env, held_out, pool, how):
    item = next(it for it in held_out if item_cells(it))
    held = sm.Held(held_out)
    clean = next(s for s in pool if held.conflict(s) is None and s["family"] == item["family"])
    bad = _clash(clean, item, how)
    with pytest.raises(sm.ShotError, match="shares its " + ("cell" if how == "cell" else how)):
        run([item], gov_env, Scripted({}), JsonTools(gov_env.schemas), shots=[bad], k=1)
    assert held.conflict(bad) and held.conflict(clean) is None
    chosen = sm.select([bad] + [s for s in pool if s["family"] != item["family"]], held_out, 9, 0)
    assert bad["id"] not in {s["id"] for s in chosen}


def test_the_pool_drops_every_clashing_candidate(held_out, pool):
    cells = set().union(*(item_cells(it) for it in held_out))
    chosen = sm.select(pool, held_out, len(sm.FAMILY_ORDER), 0)
    assert chosen
    for s in chosen:
        assert not item_cells(s) & cells, s["id"]
        assert s["params_sha256"] not in {it["params_sha256"] for it in held_out}


# --- which shots ---------------------------------------------------------------------------------------------------

def test_selection_is_stable_and_follows_the_rule(held_out, pool):
    k = len(sm.FAMILY_ORDER)
    a = sm.select(pool, held_out, k, 0)
    b = sm.select(list(reversed(pool)), held_out, k, 0)
    assert [s["id"] for s in a] == [s["id"] for s in b]
    held = sm.Held(held_out)
    ok = [s for s in pool if held.conflict(s) is None]
    for lang in sorted({it["lang"] for it in held_out}):
        got = sm.plan(a, lang, k, 0)
        fams = [s["family"] for s in got]
        assert fams == [f for f in sm.FAMILY_ORDER if f in fams], fams
        for s in got:
            same = [c for c in ok if c["family"] == s["family"] and c["lang"] == lang]
            cands = same or [c for c in ok if c["family"] == s["family"] and c["lang"] == "en"]
            assert s["lang"] == (lang if same else "en")
            assert s["id"] == min(cands, key=lambda c: sm.rank(0, c))["id"]
        for f in sm.FAMILY_ORDER:
            if f not in fams:
                assert not [c for c in ok if c["family"] == f and c["lang"] in (lang, "en")], (lang, f)
    for k in range(4):
        for lang in ("en", "es"):
            assert sm.plan(sm.select(pool, held_out, k, 0), lang, k, 0) == sm.plan(a, lang, k, 0)[:k]
    assert sm.select(pool, held_out, k, 1) != a


def test_default_k_is_the_families_present_in_the_pool(gov_env, held_out, pool):
    """An old pool selects 9 and matches a run that asked for 9. One shot of every family selects 11.
    A family outside FAMILY_ORDER is refused, not skipped."""
    assert sm.default_k(pool) == 9
    assert [s["id"] for s in sm.select(pool, held_out, sm.default_k(pool), 0)] == [
        s["id"] for s in sm.select(pool, held_out, 9, 0)]
    held = sm.Held(held_out)
    base = next(s for s in pool if held.conflict(s) is None and s["lang"] == "en")
    old = [dict(base, id=f"old-{fam}", family=fam, params_sha256=f"old-{fam}") for fam in sm.FAMILY_ORDER[:9]]
    wide = [dict(base, id=f"wide-{fam}", family=fam, params_sha256=f"wide-{fam}") for fam in sm.FAMILY_ORDER]
    assert sm.default_k(old) == 9 and sm.default_k(wide) == 11
    assert [s["family"] for s in sm.select(old, held_out, sm.default_k(old), 0)] == list(sm.FAMILY_ORDER[:9])
    assert [s["family"] for s in sm.select(wide, held_out, sm.default_k(wide), 0)] == list(sm.FAMILY_ORDER)
    fmt = JsonTools(gov_env.schemas)
    _, (meta, rows) = oracle(held_out[:1], gov_env, fmt, shots=old)
    _, (explicit, explicit_rows) = oracle(held_out[:1], gov_env, fmt, shots=old, k=9)
    assert meta["shots"]["k"] == 9 and meta["shots"] == explicit["shots"] and len(rows[0]["shots"]) == 9
    assert rows[0]["shots"] == explicit_rows[0]["shots"]
    _, (wmeta, wrows) = oracle(held_out[:1], gov_env, fmt, shots=wide)
    assert wmeta["shots"]["k"] == 11 and len(wrows[0]["shots"]) == 11

    bad = dict(base, id="wide-health", family="health", params_sha256="wide-health")
    with pytest.raises(sm.ShotError, match="not in"):
        sm.select([bad] + wide, held_out, 11, 0)


# select(..., k=9, seed=0) on the build in the test below, one Spanish item with nothing held out.
# Appraisal and fiscal sit at the end of FAMILY_ORDER, so these nine are the selection a pool of the
# earlier families returned, and k=11 appends one shot of each.
K9_IDS = (
    "lookup-lookup-es-d32b83c378c0",
    "comparison-short_compare-es-e7049da80f03",
    "change-change-es-6050e6a6ef92",
    "compute-short_change-es-2921f847103c",
    "budget-feasible-es-98d3547c0194",
    "abstention-out_of_scope_country-es-44cf26738bb0",
    "clarify-change_period-es-caeb8742f773",
    "memo-memo-es-0edd50a7867e",
    "summary-summary-es-9aa693bc771e",
)
K11_TAIL = (
    ("appraisal", "appraisal-appraisal_select-es-d3c964152b30"),
    ("fiscal", "fiscal-fiscal_no_horizon-es-c28fc6844405"),
)


def test_k9_on_eleven_families_is_the_nine_family_selection(gov_paths, tmp_path):
    """A pool with a row of every family: k=9 stays the frozen nine, k=11 adds appraisal then fiscal."""
    from clara_train.build import build
    from clara_train.tools import VERTICALS
    from agent.items import load
    g = gov_paths
    out = tmp_path / "eleven"
    # n_dev changes which generated rows the split keeps in train, so the frozen ids are for this size.
    build(g["manifest"], out, seed=g["seed"], n_train=80, n_dev=4, n_held=8,
          vdem_manifest=g["vdem"], verticals=VERTICALS)
    pool = [s for s in load(out / "train.jsonl")[1] if s["family"] in sm.FAMILY_ORDER]
    assert {s["family"] for s in pool} == set(sm.FAMILY_ORDER)
    item = {"id": "probe-es", "lang": "es", "source": "dev", "split": "dev",
            "params": {"cells": []}, "params_sha256": "probe-es"}
    nine = sm.select(pool, [item], 9, 0)
    assert [s["id"] for s in nine] == list(K9_IDS)
    assert [s["family"] for s in nine] == list(sm.FAMILY_ORDER[:9])
    earlier = [s for s in pool if s["family"] in sm.FAMILY_ORDER[:9]]
    assert [s["id"] for s in sm.select(earlier, [item], 9, 0)] == list(K9_IDS)
    eleven = sm.select(pool, [item], 11, 0)
    assert [s["id"] for s in eleven[:9]] == list(K9_IDS)
    assert [(s["family"], s["id"]) for s in eleven[9:]] == list(K11_TAIL)


def test_a_language_without_a_shot_falls_back_to_english(held_out, pool):
    only_en = [s for s in pool if s["lang"] == "en"]
    pt_item = dict(held_out[0], lang="pt", id="pt-probe")
    got = sm.plan(sm.select(only_en, [pt_item], 3, 0), "pt", 3, 0)
    assert got and all(s["lang"] == "en" for s in got)


# --- what the model sees -------------------------------------------------------------------------------------------

def _merged(item, shots):
    """One training-shaped item: the shots' exchanges, then the item's own; what the prompt must render."""
    msgs = opening(item)
    tail = [m for m in item["messages"] if m["role"] not in ("system", "user")]
    return dict(item, id=item["id"], messages=msgs[:1] + sm.context(shots) + msgs[1:] + tail)


def test_gemma4_shot_prompts_are_the_training_text(gov_items, gov_env, gemma, held_out, pool):
    """Each step's prompt is the training rendering of shots + item up to the item's next span: the same renderer."""
    items = held_out
    chosen = sm.select(pool, items, 3, 0)
    b, (meta, rows) = oracle(items, gov_env, gemma, shots=chosen, k=3)
    for it, r in zip(items, rows):
        mine = sm.plan(chosen, it["lang"], 3, 0)
        assert r["shots"] == [s["id"] for s in mine] and len(mine) == 3
        x = g4.render(_merged(it, mine), gov_env.schemas, gemma.template, gemma.tools)
        n_item = len(oracle_turns(it, gemma))
        assert b.prompts[it["id"]] == [x["text"][:a] for a, _ in x["assistant_spans"][-n_item:]], it["id"]
        assert r["total"] == pytest.approx(1.0) and r["accuracy"] == 1, (r["id"], r["detail"])


def test_json_tools_shot_prompts_are_the_training_messages(gov_env, held_out, pool):
    fmt = JsonTools(gov_env.schemas)
    chosen = sm.select(pool, held_out, 3, 0)
    b, (_, rows) = oracle(held_out, gov_env, fmt, shots=chosen, k=3)
    for it, r in zip(held_out, rows):
        mine = sm.plan(chosen, it["lang"], 3, 0)
        want = render_item(_merged(it, mine), gov_env.schemas)["messages"]
        for p in b.prompts[it["id"]]:
            assert p == want[:len(p)] and p[-1]["role"] in ("user", "tool"), it["id"]
        assert r["total"] == pytest.approx(1.0), r["id"]


def _swap(text: str, old: dict, new: dict) -> str:
    """The shot's call text with its argument values replaced by the item's, in one pass."""
    table = {}
    for key, v in old.items():
        if isinstance(v, list):
            table.update({str(a): str(b) for a, b in zip(v, new[key])})
        else:
            table[str(v)] = str(new[key])
    pat = re.compile("|".join(re.escape(t) for t in sorted(table, key=len, reverse=True)))
    return pat.sub(lambda m: table[m.group(0)], text)


class Copycat(Scripted):
    """Knows only the item's plan. It finds the matching shot's turns in its prompt, keeps their syntax, swaps in the
    item's arguments, and closes with the shot's answer verbatim: right protocol, wrong figures."""

    def __init__(self, fmt, shot_for):
        super().__init__(self.turn)
        self.fmt = fmt
        self.shot_for = shot_for

    def text_of(self, prompt) -> str:
        return prompt if isinstance(prompt, str) else "\n".join(m["content"] for m in prompt)

    def turn(self, item, k):
        shot = self.shot_for[item["id"]]
        turns = oracle_turns(shot, self.fmt)
        shown = self.text_of(self.prompts[item["id"]][-1])
        assert all(t.removesuffix(g4.RESP_OPEN).removesuffix(g4.TURN_END) in shown for t in turns)
        if k < len(shot["plan"]):
            return _swap(turns[k], shot["plan"][k]["arguments"], item["plan"][k]["arguments"])
        return turns[-1]


@pytest.mark.parametrize("fmt_name", ["json-tools/1", "gemma4-it"])
def test_a_backend_copying_the_shot_protocol_gets_format_and_tool_right(gov_env, gemma, held_out, pool, fmt_name):
    fmt = gemma if fmt_name == "gemma4-it" else JsonTools(gov_env.schemas)
    chosen = sm.select(pool, held_out, 1, 0)
    shot_for, items = {}, []
    for it in held_out:
        (s,) = sm.plan(chosen, it["lang"], 1, 0)
        same = [c["name"] for c in s["plan"]] == [c["name"] for c in it["plan"] or []] and all(
            set(a["arguments"]) == set(b["arguments"]) for a, b in zip(s["plan"], it["plan"]))
        if it["family"] == "lookup" and same:
            shot_for[it["id"]] = s
            items.append(it)
    assert len(items) >= 3
    _, rows = run(items, gov_env, Copycat(fmt, shot_for), fmt, shots=chosen, k=1)
    for r in rows:
        assert r["outcome"] == "answer", (r["id"], r["turns"])
        assert r["components"]["format"] == 1.0 and r["components"]["tool"] == 1.0, (r["id"], r["detail"])
    _, zero = run(items, gov_env, Scripted({}), fmt)
    assert all(r["outcome"] == "no_action" and r["components"]["tool"] == 0.0 for r in zero)


# --- zero shots is today's run -------------------------------------------------------------------------------------

ROW_KEYS = {"kind", "condition", "id", "source", "split", "family", "style", "lang", "expect", "tool_dependent",
            "private", "outcome", "n_turns", "turns", "messages", "completion", "components", "total", "accuracy",
            "detail"}


@pytest.mark.parametrize("fmt_name", ["json-tools/1", "gemma4-it"])
def test_k0_transcripts_are_byte_identical(gov_env, gemma, held_out, pool, tmp_path, fmt_name):
    fmt = gemma if fmt_name == "gemma4-it" else JsonTools(gov_env.schemas)
    runs = {}
    for name, kw in {"none": {}, "k0": {"shots": pool, "k": 0}, "empty": {"shots": [], "k": 3}}.items():
        b, (meta, rows) = oracle(held_out, gov_env, fmt, **kw)
        assert "shots" not in meta and all(set(r) == ROW_KEYS for r in rows)
        write(tmp_path / f"{name}.jsonl", meta, rows)
        runs[name] = ((tmp_path / f"{name}.jsonl").read_bytes(), b.prompts)
    assert runs["none"] == runs["k0"] == runs["empty"]
    for it in held_out:
        assert runs["none"][1][it["id"]][0] == fmt.prompt(opening(it), False)


def test_shots_stay_out_of_the_transcript_messages(gov_env, held_out, pool):
    fmt = JsonTools(gov_env.schemas)
    _, (_, zero) = oracle(held_out, gov_env, fmt)
    _, (_, few) = oracle(held_out, gov_env, fmt, shots=sm.select(pool, held_out, 3, 0), k=3)
    for a, b in zip(zero, few):
        assert {k: v for k, v in b.items() if k != "shots"} == a


# --- the record ----------------------------------------------------------------------------------------------------

def test_meta_records_k_ids_and_digest_and_report_labels_k(gov_env, held_out, pool):
    from agent.items import items_sha256
    fmt = JsonTools(gov_env.schemas)
    chosen = sm.select(pool, held_out, 3, 0)
    _, (meta, rows) = oracle(held_out, gov_env, fmt, shots=chosen, k=3)
    sh = meta["shots"]
    assert sh["k"] == 3 and sh["seed"] == 0
    assert sh["ids"] == sorted({i for r in rows for i in r["shots"]})
    assert sh["by_lang"] == {lang: [s["id"] for s in sm.plan(chosen, lang, 3, 0)]
                             for lang in sorted({it["lang"] for it in held_out})}
    assert sh["sha256"] == items_sha256(sorted((s for s in chosen if s["id"] in sh["ids"]), key=lambda s: s["id"]))
    _, (zmeta, zrows) = oracle(held_out, gov_env, fmt)
    md = report.markdown([report.summary(zmeta, zrows, n_boot=20), report.summary(meta, rows, n_boot=20)])
    assert "## t (k=0)" in md and "## t (k=3)" in md and "| t (k=3) |" in md and sh["sha256"] in md


def test_cli_k_shot_run(gov_out, gov_paths, gov_items, tmp_path):
    base = ["--items", str(gov_out / "test-year.jsonl"), "--manifest", str(gov_paths["manifest"]),
            "--vdem-manifest", str(gov_paths["vdem"]), "--snapshot-seed", str(gov_paths["seed"]),
            "--backend", "scripted", "--format", "gemma4-it", "--templates-dir", str(gov_paths["templates"]),
            "--template-key", "gemma-4-E4B-it", "--out", str(tmp_path)]
    assert main(base + ["--condition", "e4b-3shot", "--shots-file", str(gov_out / "train.jsonl"), "--k", "3"]) == 0
    lines = [json.loads(x) for x in (tmp_path / "e4b-3shot.jsonl").read_text().splitlines()]
    meta, rows = lines[0], lines[1:]
    assert meta["shots"]["k"] == 3 and all(len(r["shots"]) == 3 for r in rows)
    assert all(r["total"] == pytest.approx(1.0) for r in rows)
    with pytest.raises(SystemExit):
        main(base + ["--condition", "x", "--k", "2"])
    assert main(base + ["--condition", "x", "--shots-file", str(gov_out / "dev.jsonl"), "--k", "2"]) == 2
