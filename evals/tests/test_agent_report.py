"""Report: per-split tables, seeded bootstrap intervals, run metadata."""

import json

import pytest

from agent import report, run as run_mod
from agent.backends import Scripted
from agent.formats import JsonTools
from agent.run import run_condition, write
from agent.systems import script


META = ("backend", "model_id", "model_revision", "adapter_sha256", "decoding", "seed", "items_file_sha256",
        "snapshot", "code_commit", "format", "closed_book", "max_turns")


@pytest.fixture(scope="module")
def runs(gov_items, gov_env):
    items = [it for name in ("dev", "test-template", "test-country", "test-year") for it in gov_items[name]]
    fmt = JsonTools(gov_env.schemas)
    out = []
    for kind in ("oracle", "abstain"):
        out.append(run_condition(kind, items, gov_env, Scripted(script(kind, items, fmt, gov_env), label=kind), fmt,
                                 seed=0))
    return out


def test_report_is_deterministic_for_a_seed(runs):
    a = [report.summary(m, r, n_boot=200, seed=11) for m, r in runs]
    b = [report.summary(m, r, n_boot=200, seed=11) for m, r in runs]
    c = [report.summary(m, r, n_boot=200, seed=12) for m, r in runs]
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert report.markdown(a) == report.markdown(b)
    assert report.markdown(a) != report.markdown(c)


def test_report_has_per_split_tables_and_intervals(runs):
    s = [report.summary(m, r, n_boot=200, seed=11) for m, r in runs]
    md = report.markdown(s)
    for needle in ("## oracle", "## abstain", "| split=dev |", "| split=test-country |", "split=test-year / family=",
                   "split=dev / style=", "split=dev / lang=es", "tool_dependent=True", "[95% CI]", "## Conditions"):
        assert needle in md, needle
    oracle, abstain = s
    assert oracle["strata"]["all"]["all"]["total"]["mean"] == pytest.approx(1.0)
    assert oracle["strata"]["all"]["all"]["total"]["ci95"] == pytest.approx([1.0, 1.0])
    ab = abstain["strata"]["all"]["all"]
    lo, hi = ab["accuracy"]["ci95"]
    assert lo < ab["accuracy"]["mean"] < hi
    cell = abstain["strata"]["split x family x style x lang"]
    assert sum(v["n"] for v in cell.values()) == ab["n"]


def test_intervals_do_not_move_when_a_condition_is_added(runs):
    alone = report.summary(*runs[1], n_boot=200, seed=11)
    both = [report.summary(m, r, n_boot=200, seed=11) for m, r in runs][1]
    assert alone == both


def test_cli_records_the_run(gov_out, gov_paths, tmp_path):
    g = gov_paths
    items = gov_out / "dev.jsonl"
    rc = run_mod.main(["--items", str(items), "--manifest", str(g["manifest"]), "--vdem-manifest", str(g["vdem"]),
                       "--snapshot-seed", str(g["seed"]), "--backend", "scripted", "--script", "abstain",
                       "--condition", "always-abstain", "--out", str(tmp_path), "--seed", "3"])
    assert rc == 0
    meta, rows = report.read(tmp_path / "always-abstain.jsonl")
    for k in META:
        assert k in meta, k
    from agent.items import file_sha256
    assert meta["items_file_sha256"] == file_sha256(items) and meta["seed"] == 3
    assert meta["adapter_sha256"] is None and meta["backend"] == "scripted"
    assert {"snapshot_root", "raw_root", "vdem_root", "vdem_raw_root"} <= set(meta["snapshot"])
    assert len(rows) == 30 and all(r["outcome"] == "abstain" for r in rows)
    assert report.main([str(tmp_path / "always-abstain.jsonl"), "--out", str(tmp_path / "R.md"),
                        "--json", str(tmp_path / "R.json"), "--n-boot", "100"]) == 0
    md = (tmp_path / "R.md").read_text(encoding="utf-8")
    assert "## always-abstain" in md and meta["items_file_sha256"] in md and meta["code_commit"] in md


def test_write_then_read_round_trips(runs, tmp_path):
    meta, rows = runs[0]
    write(tmp_path / "x.jsonl", meta, rows)
    assert report.read(tmp_path / "x.jsonl") == (meta, json.loads(json.dumps(rows)))
