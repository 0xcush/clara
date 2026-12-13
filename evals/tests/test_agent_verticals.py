"""Appraisal and fiscal items on the v2 test split: the oracle scores them, and the tools actually run."""

import json

import pytest
from clara_train.build import HELD_OUT, build
from clara_train.render import render_item
from clara_train.tools import VERTICALS

from agent import report
from agent.backends import Scripted
from agent.env import Env
from agent.formats import JsonTools
from agent.loop import opening
from agent.run import main, run_condition
from agent.systems import script

# One answer, one clarify and one abstain subtype of each family. The clarify and abstain names are the ones the
# training mix uses for an underspecified envelope or horizon, and for a normative question.
WANTED = (
    ("appraisal", "appraisal_pass", "answer"),
    ("appraisal", "appraisal_envelope", "clarify"),
    ("appraisal", "appraisal_normative", "abstain"),
    ("fiscal", "fiscal_horizon", "answer"),
    ("fiscal", "fiscal_no_horizon", "clarify"),
    ("fiscal", "fiscal_normative", "abstain"),
)


@pytest.fixture(scope="module")
def vert_out(tmp_path_factory, gov_paths):
    """A few items from the training fixtures, built with both verticals. n_held=130 is the smallest count whose
    largest-remainder mix places every subtype above, including the 0.4% envelope and normative rows."""
    out = tmp_path_factory.mktemp("verticals")
    g = gov_paths
    build(g["manifest"], out, seed=g["seed"], n_train=16, n_dev=4, n_held=130,
          vdem_manifest=g["vdem"], verticals=VERTICALS)
    return out


@pytest.fixture(scope="module")
def vert_env(gov_paths):
    g = gov_paths
    return Env.training(g["manifest"], g["seed"], g["vdem"], verticals=VERTICALS)


@pytest.fixture(scope="module")
def test_rows(vert_out):
    """The v2 held-out splits (test-template, test-country, test-year)."""
    rows = []
    for name in HELD_OUT:
        rows += [json.loads(line) for line in (vert_out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    return rows


def _pick(rows):
    found = []
    for fam, sub, exp in WANTED:
        found.append(next(it for it in rows if it["family"] == fam and it["subtype"] == sub and it["expect"] == exp))
    return found


def _load(path):
    from agent.items import load
    return load(path)[1]


def test_the_prompt_matches_the_training_system_turn(vert_out, vert_env, gov_env):
    """Env declares the same verticals the build did, so its system prompt and the rendered tool list are the
    training row's system turn, byte for byte."""
    assert [t["name"] for t in vert_env.schemas][-2:] == ["appraise_projects", "fiscal_scenarios"]
    assert "appraise_projects" not in {t["name"] for t in gov_env.schemas}
    fmt = JsonTools(vert_env.schemas)
    seen = 0
    for name in HELD_OUT:
        rendered = {json.loads(line)["id"]: json.loads(line)
                    for line in (vert_out / f"{name}.rendered.jsonl").read_text(encoding="utf-8").splitlines()}
        for it in _load(vert_out / f"{name}.jsonl"):
            if it["family"] not in VERTICALS:
                continue
            assert it["messages"][0]["content"] == vert_env.system
            prompt = fmt.prompt(opening(it), False)[0]["content"]
            assert prompt == rendered[it["id"]]["messages"][0]["content"]
            assert prompt == render_item(it, vert_env.schemas)["messages"][0]["content"]
            seen += 1
    assert seen >= len(WANTED)
    assert "envelope, horizon" in vert_env.system and "the core id" in vert_env.system


def test_oracle_scores_each_family_and_the_report_has_both_rows(vert_out, vert_env, test_rows, tmp_path):
    raw = _pick(test_rows)
    path = tmp_path / "items.jsonl"
    path.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in raw), encoding="utf-8")
    items = _load(path)
    fmt = JsonTools(vert_env.schemas)
    meta, rows = run_condition("oracle", items, vert_env, Scripted(script("oracle", items, fmt, vert_env)), fmt,
                               seed=0)
    assert meta["verticals"] == ["appraisal", "fiscal"]
    by_sub = {it["subtype"]: r for it, r in zip(items, rows)}
    for _, sub, _ in WANTED:
        r = by_sub[sub]
        assert r["accuracy"] == 1 and r["total"] == pytest.approx(1.0), (sub, r["outcome"], r["detail"])
        assert "unknown tool" not in json.dumps(r["messages"])
    for fam, tool in (("appraisal", "appraise_projects"), ("fiscal", "fiscal_scenarios")):
        answer = next(r for it, r in zip(items, rows) if it["family"] == fam and it["expect"] == "answer")
        results = [json.loads(m["content"]) for m in answer["messages"] if m["role"] == "tool"]
        assert any(x["tool"] == tool and x["status"] != "error" for x in results), fam
    md = report.markdown([report.summary(meta, rows, n_boot=50)])
    assert "family=appraisal" in md and "family=fiscal" in md


def test_an_explicit_flag_that_omits_a_family_is_refused(vert_out, gov_paths, tmp_path, capsys):
    items = vert_out / "test-template.jsonl"
    g = gov_paths
    base = ["--items", str(items), "--manifest", str(g["manifest"]), "--vdem-manifest", str(g["vdem"]),
            "--snapshot-seed", str(g["seed"]), "--backend", "scripted", "--script", "oracle",
            "--condition", "vert", "--out", str(tmp_path)]
    assert main(base + ["--verticals", "appraisal"]) == 2
    err = capsys.readouterr().err
    assert "refused" in err and "fiscal" in err and "appraisal" not in err.split("omits", 1)[-1]

    picked = tmp_path / "six.jsonl"
    wanted = {sub for _, sub, _ in WANTED}
    rows = []
    for line in items.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["subtype"] in wanted:
            rows.append(row)
    picked.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert main(["--items", str(picked)] + base[2:] + ["--verticals", "fiscal,appraisal"]) == 0
    meta, got = report.read(tmp_path / "vert.jsonl")
    assert meta["verticals"] == ["appraisal", "fiscal"]
    assert {r["family"] for r in got} == {"appraisal", "fiscal"}
    assert all(r["accuracy"] == 1 for r in got)

    assert main(["--items", str(picked)] + base[2:] + ["--condition", "inferred"]) == 0
    inferred, _ = report.read(tmp_path / "inferred.jsonl")
    assert inferred["verticals"] == ["appraisal", "fiscal"]
