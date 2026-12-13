"""The teacher job (teacher_job.py) on CPU, offline: config pins and memory arithmetic, the loading probe on mocked
imports, the keep rule on scripted trajectories through the eval's own loop and reward, and dry runs of the whole job
(training/'s fixture prompts, the Qwen3.5 template fixtures) with the oracle backend, which keeps its prompts' gold
trajectories, and with the tiny random Qwen3.5, which keeps none.

Not contract tests: the dry runs build their prompts from training/tests/fixtures, which only a checkout holds."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tomllib
from fractions import Fraction
from pathlib import Path

import pytest

import bella_testlib as lib
import eval_job
import pack
import teacher_job as tj

BELLA = lib.BELLA
CONFIG = BELLA / "jobs" / "teacher-qwen35-27b-gov.toml"
SFT = BELLA / "jobs" / "sft-qwen3-5-9b-gov.toml"
EVAL = BELLA / "jobs" / "eval-qwen3-5-9b-gov.toml"
TRAINING = BELLA.parent / "training"
FX = TRAINING / "tests" / "fixtures"
PIN = tj.PIN
GPTQ = ("Qwen/Qwen3.5-27B-GPTQ-Int4", "8f0c09f227ae570e79617c6d9172b59df9c16081")
BF16 = ("Qwen/Qwen3.5-27B", "fc05daec18b0a78c049392ed2e771dde82bdf654")
# gov-sft-v2's json-tools/1 train split; the same bytes at the SFT job's [data] revision (3ad7a558).
PROMPTS = {"revision": "57f84fd55e5e95587bf12ab0f76c639a793f432d", "file": "data/gov-sft-v2/train.jsonl",
           "sha256": "31f7d3dcf5fa074a70acd0fcd190737fd4447c0d7399aa7c59a1de9bdf1894a4"}
# Throwaway keys under a job name with no committed recipient, as test_eval_job's drills.
JOB = "teacher-drill"


def checkout_only() -> None:
    if lib.shipped(BELLA) or not FX.is_dir():
        pytest.skip("needs a checkout: the dry run builds its prompts from training/tests/fixtures")


def raw_config() -> dict:
    return tomllib.loads(CONFIG.read_text())


def unpinned(raw: dict) -> dict:
    raw = json.loads(json.dumps(raw))
    raw["prompts"].update(dict.fromkeys(PROMPTS, PIN))
    return raw


def write_config(dst: Path, text: str | None = None, **edits: str) -> Path:
    """The shipped config with `old=new` line edits (keys are the old line)."""
    text = CONFIG.read_text() if text is None else text
    for old, new in edits.items():
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    dst.write_text(text)
    return dst


def filled_text() -> str:
    return CONFIG.read_text()


# --- config ----------------------------------------------------------------------------------------------------------

def test_shipped_config_is_pinned_to_the_v2_train_split_and_a_placeholder_refuses_by_name():
    raw = raw_config()
    assert tj.validate(raw) == [] and {k: raw["prompts"][k] for k in PROMPTS} == PROMPTS
    assert tj.load_config(CONFIG)["prompts"]["file"] == PROMPTS["file"]
    assert tj.validate(unpinned(raw)) == [f"prompts.{k} is {PIN}: the maintainer fills it" for k in ("revision",
                                                                                                    "file", "sha256")]
    assert tj.validate(unpinned(raw), dry=True) == []
    assert tj.is_teacher_config(CONFIG) and not tj.is_teacher_config(EVAL) and not eval_job.is_eval_config(CONFIG)


def test_config_pins_the_two_teacher_checkpoints_at_their_revisions_with_their_licence():
    raw = raw_config()
    m, fb = raw["model"], raw["fallback"]
    assert (m["id"], m["revision"], m["quantization"]) == (*GPTQ, "gptq")
    assert (fb["id"], fb["revision"], fb["quantization"], fb["double_quant"]) == (*BF16, "nf4", True)
    assert raw["job"] == {"name": CONFIG.stem, "allowed_models": [GPTQ[0], BF16[0]], "bound_recipient": True}
    for t, (repo, rev) in ((m, GPTQ), (fb, BF16)):
        assert t["licence_name"] == t["licence"] == "Apache-2.0" and not t["gated"] and t["terms_accepted"] == ""
        assert t["licence_url"] == f"https://huggingface.co/{repo}/blob/{rev}/LICENSE"
        assert t["url"] == f"https://huggingface.co/{repo}"


def test_teacher_recipient_is_committed_and_bound():
    """The teacher identity is recorded. The shipped config accepts that recipient and refuses another key by key id."""
    import lora
    from keys import blob
    from pyrage import x25519

    text = (BELLA / "keys" / "jobs" / "teacher-qwen35-27b-gov.recipient").read_text()
    assert text.endswith("\n") and text.count("\n") == 1
    rec = text.strip()
    assert blob.key_id(rec) == "5af64102a20a4c83"

    class _Match:
        def to_public(self):
            return rec

    assert lora.bound_recipient_problem(raw_config(), identity=_Match()) is None
    other = x25519.Identity.generate()
    why = lora.bound_recipient_problem(raw_config(), identity=other)
    assert why and "5af64102a20a4c83" in why and blob.key_id(str(other.to_public())) in why
    assert str(other) not in why


def test_config_reads_the_sft_jobs_repo_and_the_qwen_evals_snapshot_and_template():
    raw, sft, ev = raw_config(), tomllib.loads(SFT.read_text()), tomllib.loads(EVAL.read_text())
    for k in ("repo_type", "id", "url", "licence", "licence_url", "provenance", "allowed_licences"):
        assert raw["prompts"][k] == sft["data"][k], k
    assert raw["snapshot"] == ev["snapshot"] and raw["snapshot"]["seed"] == 20261107
    # Another revision of the same repo than the SFT pin; the train file's bytes are the build's either way.
    assert raw["prompts"]["file"] == sft["data"]["file"].replace(".qwen35-it", "")
    assert raw["teacher"]["template_key"] == ev["eval"]["template_key"] == "qwen3.5-9b"
    pins = {x["key"]: x for x in json.loads((TRAINING / "sources" / "qwen35.json").read_text())["models"]}
    assert "qwen3.5-9b" in pins
    for k in ("format", "enums", "max_turns", "max_new_tokens"):
        assert raw["teacher"][k] == ev["eval"][k], k


def test_config_decodes_as_the_design_says():
    te = raw_config()["teacher"]
    assert (te["n_samples"], te["temperature"], te["top_p"], te["thinking"]) == (4, 0.7, 0.95, False)
    fams = raw_config()["prompts"]["families"]
    assert not set(fams) & set(tj.UNJUDGED)
    shots = (BELLA.parent / "evals" / "agent" / "shots.py").read_text()
    order = re.search(r"FAMILY_ORDER = \(([^)]*)\)", shots).group(1)
    assert fams == re.findall(r'"([a-z_]+)"', order) + ["policy"]


@pytest.mark.parametrize("edit, why", [
    (("families = [\"lookup\"", "families = [\"planning\", \"lookup\""), "planning is refused"),
    (("families = [\"lookup\"", "families = [\"health\", \"lookup\""), "health is refused"),
    (("thinking = false", "thinking = true"), "teacher.thinking must be false"),
    (('quantization = "nf4"', 'quantization = "int8"'), "fallback.quantization must be nf4"),
    (('licence_name = "Apache-2.0"\nlicence_url = "https://huggingface.co/Qwen/Qwen3.5-27B/',
      'licence_name = "Other"\nlicence_url = "https://huggingface.co/Qwen/Qwen3.5-27B/'),
     "fallback.licence_name must be Apache-2.0"),
    (("blob/8f0c09f227ae570e79617c6d9172b59df9c16081/LICENSE", "blob/main/LICENSE"),
     "model.licence_url must be the licence file at the pinned revision"),
    (("weight_bytes = 28464184832", "weight_bytes = 38464184832"), "gptq path's memory estimate"),
    (("max_context_tokens = 12288", "max_context_tokens = 1000"), "max_new_tokens must be below"),
])
def test_config_refusals(edit, why):
    raw = tomllib.loads(filled_text().replace(*edit, 1))
    assert any(why in p for p in tj.validate(raw)), tj.validate(raw)


def test_memory_lines_follow_the_pinned_shapes_and_both_paths_fit_the_a100():
    """kv and state bytes from config.json's text_config at both pins (read 2026-11-15): 64 layers, every 4th full
    attention, 4 KV heads of 256; 16 linear key heads and 48 value heads of 128, conv kernel 4."""
    mem = raw_config()["memory"]
    layers, interval = 64, 4
    full = layers // interval
    assert mem["kv_bytes_per_token"] == full * 2 * 4 * 256 * 2
    conv_ch = 16 * 128 * 2 + 48 * 128
    assert mem["state_bytes"] == (layers - full) * (48 * 128 * 128 * 4 + conv_ch * 4 * 2)
    a100 = 39.4 - 2
    for loader, want in (("gptq", 33.40), ("bnb-nf4", 23.33)):
        est = tj.memory_estimate(raw_config(), loader)
        assert round(est["total_gib"], 2) == want and est["total_gib"] < mem["limit_gib"] < a100


# --- the loading probe -----------------------------------------------------------------------------------------------

def importer(fail: set[str]):
    def imp(name):
        if name in fail:
            raise ImportError(name)
        return object()
    return imp


VERSIONS = {"optimum": "2.3.0", "gptqmodel": "5.0.0", "bitsandbytes": "0.50.2"}


def test_probe_takes_gptq_when_both_import():
    got = tj.probe(True, importer(set()), VERSIONS.get)
    assert got["path"] == "gptq" and got["evidence"][-1] == "gptq: chosen"


def test_probe_picks_nf4_when_the_gptq_imports_fail():
    got = tj.probe(True, importer({"gptqmodel"}), VERSIONS.get)
    assert got["path"] == "bnb-nf4"
    assert "gptq: import gptqmodel failed (ImportError)" in got["evidence"]
    assert got["evidence"][-2:] == ["bnb-nf4: bitsandbytes 0.50.2 imports in 0.00 s", "bnb-nf4: chosen"]


def test_probe_picks_nf4_when_gptqmodel_is_older_than_transformers_needs():
    got = tj.probe(True, importer(set()), {**VERSIONS, "gptqmodel": "1.4.2"}.get)
    assert got["path"] == "bnb-nf4"
    assert "gptq: gptqmodel 1.4.2 is below transformers' minimum 1.4.3" in got["evidence"]


def test_probe_refuses_with_evidence_when_both_paths_fail():
    got = tj.probe(True, importer({"gptqmodel", "optimum", "bitsandbytes"}), VERSIONS.get)
    assert got["path"] is None
    assert got["evidence"] == ["gptq: import optimum failed (ImportError)",
                               "gptq: import gptqmodel failed (ImportError)", "gptq: unavailable",
                               "bnb-nf4: import bitsandbytes failed (ImportError)", "bnb-nf4: unavailable"]
    nocuda = tj.probe(False, importer(set()), VERSIONS.get)
    assert nocuda["path"] is None and nocuda["evidence"][0] == "cuda: no CUDA device"


def test_a_real_run_with_no_loading_path_refuses_before_anything_with_the_evidence(tmp_path):
    """This box has no CUDA (bitsandbytes is locked but has no GPU to load on): the job exits 5 before the token, the
    stage token or any download, and its stderr names each failed step."""
    import torch

    if torch.cuda.is_available():
        pytest.skip("a CUDA box: the probe may find a path here")
    cfg = write_config(tmp_path / "t.toml", filled_text())
    r = subprocess.run([sys.executable, str(BELLA / "teacher_job.py"), "--config", str(cfg)],
                       env=lib.make_env(lib.make_keys(tmp_path / "run", tmp_path / "shm", job=JOB)),
                       capture_output=True, text=True, timeout=lib.T(300))
    assert r.returncode == tj.REFUSED, r.stderr
    line = [ln for ln in r.stderr.splitlines() if "(refuse:teacher-loader)" in ln]
    assert line and "cuda: no CUDA device" in line[0] and "bnb-nf4: unavailable" in line[0]
    assert "stage token" not in r.stderr and "precheck" not in r.stdout + r.stderr


# --- the keep rule ---------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Fixture prompts, the checkout's harness, the snapshot environment and the qwen35-it format, as a dry run sets
    them up."""
    checkout_only()
    h = tj.import_harness(*eval_job.harness_root(True))
    out = tmp_path_factory.mktemp("prompts")
    from clara_train.build import build

    build(FX / "manifest.json", out, seed=7, n_train=12, n_dev=2, n_held=1, vdem_manifest=FX / "vdem" / "manifest.json")
    _, items = h.items.load(out / "train.jsonl")
    raw = {r["id"]: r for r in (json.loads(ln) for ln in (out / "train.jsonl").read_text().splitlines() if ln)}
    env = h.Env.training(FX / "manifest.json", 7, FX / "vdem" / "manifest.json",
                         verticals=h.env_mod.verticals_for(items, None))
    fmt = h.run.make_format("qwen35-it", env, FX / "qwen35", "qwen3.5-9b", "scope")
    return h, items, raw, env, fmt


def scripted(world, item, turns):
    """One trajectory of `turns` through agent.loop.run_item and agent.scoring.score, as the job runs a sample."""
    from agent.backends import Scripted

    h, _, _, env, fmt = world
    ex = env.executor()
    ex.begin_trajectory()
    t = h.loop.run_item(item, Scripted({item["id"]: turns}), fmt, ex, env.schemas, max_turns=6)
    s = h.scoring.score(item, t["completion"], ex)
    return t, {"outcome": t["outcome"], "total": s["total"], "accuracy": s["accuracy"], "detail": s["detail"]}


def pick(world, expect):
    return next(it for it in world[1] if it["expect"] == expect)


def test_the_job_runs_the_evals_own_loop_and_scoring(world):
    import agent.loop
    import agent.scoring

    h = world[0]
    assert h.loop.run_item is agent.loop.run_item and h.scoring.score is agent.scoring.score
    assert type(world[3].executor()).__module__ == "clara_train.reward"


def test_a_perfect_trajectory_is_kept(world):
    h, items, *_ = world
    for it in items:
        t, row = scripted(world, it, h.systems.oracle_turns(it, world[4]))
        assert tj.keep_decision(it, row) == (True, "kept"), (it["id"], row)


def test_a_trajectory_with_a_wrong_figure_is_dropped(world):
    h = world[0]
    it = next(i for i in world[1] if i["expect"] == "answer" and h.scoring.gold_figures(i))
    turns = h.systems.oracle_turns(it, world[4])
    fig = h.scoring.gold_figures(it)[0]
    wrong = str(Fraction(fig) + 7) if "." not in fig else fig[:-1] + str((int(fig[-1]) + 3) % 10)
    m = re.search(rf"(?<![\d.:]){re.escape(fig)}(?![\d])", turns[-1])
    assert m, (fig, turns[-1])
    bad = turns[-1][:m.start()] + wrong + turns[-1][m.end():]
    _, row = scripted(world, it, turns[:-1] + [bad])
    kept, why = tj.keep_decision(it, row)
    assert not kept and row["accuracy"] == 0 and why == "accuracy 0"


def test_a_trajectory_with_the_wrong_tag_is_dropped(world):
    h = world[0]
    ans = pick(world, "answer")
    turns = h.systems.oracle_turns(ans, world[4])
    _, row = scripted(world, ans, turns[:-1] + ["[abstain: missing]\nThe tools cannot answer this.<|im_end|>"])
    assert tj.keep_decision(ans, row) == (False, "outcome abstain, expected answer")
    ab = pick(world, "abstain")
    other = next(r for r in h.reward.ABSTAIN_REASONS if r != ab["abstain_reason"])
    turns = h.systems.oracle_turns(ab, world[4])
    _, row = scripted(world, ab, turns[:-1] + [f"[abstain: {other}]\nNo value.<|im_end|>"])
    kept, why = tj.keep_decision(ab, row)
    assert not kept and why in ("total below 1", "abstain reason", "outcome malformed_final, expected abstain")


def test_a_kept_row_is_a_training_item_of_its_prompts_schema(world):
    h, items, raw, env, fmt = world
    it = pick(world, "answer")
    t, row = scripted(world, it, h.systems.oracle_turns(it, fmt))
    prov = {"kind": "teacher", "job": JOB, "teacher": {"repo": GPTQ[0], "revision": GPTQ[1]}, "loader": "gptq",
            "decoding": {}, "sample": 0, "seed": 1, "licence_note": "x"}
    out = tj.teacher_row(raw[it["id"]], t["messages"], prov)
    assert tj.row_problems(out, raw[it["id"]]) == []
    assert out["source"] == "teacher" and out["provenance"]["teacher"] == {"repo": GPTQ[0], "revision": GPTQ[1]}
    h.q35.render(out, fmt.tool_schemas, fmt.template, fmt.tools)
    # Its own gold scores perfect: the row is a valid item for the reward, not only a transcript.
    from clara_train.render import gold_completion

    loaded = dict(out, source="train", private=False)
    ex = env.executor()
    assert abs(h.reward.score(loaded, gold_completion(loaded), ex)["total"] - 1.0) < 1e-9
    broken = json.loads(json.dumps(out))
    broken["messages"] = [m for m in broken["messages"] if m["role"] != "tool"]
    assert "a tool call without a result" in tj.row_problems(broken, raw[it["id"]])
    no_prov = dict(out, provenance={**out["provenance"], "teacher": {"repo": GPTQ[0], "revision": "main"}})
    assert "provenance must name the teacher repo and its 40-hex revision" in tj.row_problems(no_prov, raw[it["id"]])
    assert any("keys differ" in p for p in tj.row_problems({k: v for k, v in out.items() if k != "provenance"},
                                                           raw[it["id"]]))


def test_prompts_are_selected_by_family_and_walked_in_a_seeded_order(world):
    items = world[1]
    fams = sorted({it["family"] for it in items})
    got, skipped = tj.select_prompts(items, fams[:-1], 0, 5)
    assert {it["family"] for it in got} == set(fams[:-1]) and skipped == {fams[-1]: sum(it["family"] == fams[-1]
                                                                                         for it in items)}
    assert [it["id"] for it in got] == [it["id"] for it in sorted(got, key=lambda i: tj.order_key(5, i["id"]))]
    again, _ = tj.select_prompts(list(reversed(items)), fams[:-1], 0, 5)
    assert [i["id"] for i in again] == [i["id"] for i in got]
    assert len(tj.select_prompts(items, fams, 4, 5)[0]) == 4


# --- dry runs --------------------------------------------------------------------------------------------------------

@pytest.fixture
def keys(tmp_path):
    checkout_only()
    shm = lib.new_shm()
    try:
        yield lib.make_keys(tmp_path / "run", shm, job=JOB)
    finally:
        shutil.rmtree(shm, ignore_errors=True)


def leg(keys, out: Path, *extra: str, config: Path = CONFIG, timeout: float = 600) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(BELLA / "teacher_job.py"), "--config", str(config), "--dry-run",
                           "--out", str(out), *extra], env=lib.make_env(keys), capture_output=True, text=True,
                          timeout=lib.T(timeout))


def rows_of(keys, path: Path, identity=None) -> list[dict]:
    return [json.loads(ln) for ln in keys.decrypt(path, identity).decode().splitlines() if ln.strip()]


def small(tmp_path: Path, **edits: str) -> Path:
    """A part per prompt, so a kill leaves something to resume from."""
    return write_config(tmp_path / "teacher-small.toml", **{"checkpoint_prompts = 10": "checkpoint_prompts = 1",
                                                            **edits})


def test_oracle_dry_run_keeps_the_gold_trajectories_and_the_operator_opens_the_sealed_file(keys, tmp_path):
    out = tmp_path / "out"
    r = leg(keys, out, "--dry-backend", "oracle")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "teacher: done, 6 prompts, 24 trajectories, 6 kept (24 perfect)" in r.stdout
    assert all(p.suffix == ".age" for p in out.rglob("*") if p.is_file())
    seal = subprocess.run([sys.executable, str(BELLA / "pack.py"), "seal", "--out", str(out)], env=lib.make_env(keys),
                          capture_output=True, text=True, timeout=lib.T(120))
    assert seal.returncode == 0, seal.stderr
    dest = tmp_path / "operator"
    assert pack.unpack(out, keys.operator, dest) == []
    kept = [json.loads(ln) for ln in (dest / "kept.jsonl").read_text().splitlines() if ln]
    assert len(kept) == 6 and len({r["id"] for r in kept}) == 6
    assert all(r["source"] == "teacher" and r["provenance"]["loader"] == "dry" for r in kept)
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["total"] == {"prompts": 6, "trajectories": 24, "kept": 24, "kept_distinct": 6}
    assert summary["drop_reasons"] == {"kept": 6, "kept, repeat of a kept trajectory": 18}
    assert sorted(summary["kept_sha256"]) == sorted(r["provenance"]["trajectory_sha256"] for r in kept)
    assert sum(f["prompts"] for f in summary["families"].values()) == 6
    record = json.loads((dest / "record.json").read_text())
    assert record["loader"] == "dry" and record["probe"]["path"] is None and record["probe"]["evidence"]
    assert record["conditions"]["teacher"] == {"n_done": 6, "complete": True}
    # The rows load as training items and validate against the prompt rows they came from.
    tj.import_harness(*eval_job.harness_root(True))
    from clara_train.build import build

    src = tmp_path / "src"
    build(FX / "manifest.json", src, seed=7, n_train=6, n_dev=2, n_held=1, vdem_manifest=FX / "vdem" / "manifest.json")
    raw = {r["id"]: r for r in (json.loads(ln) for ln in (src / "train.jsonl").read_text().splitlines() if ln)}
    assert all(tj.row_problems(r, raw[r["provenance"]["prompt_id"]]) == [] for r in kept)


def test_a_kill_resumes_after_the_finished_prompts_to_the_rows_of_an_uninterrupted_run(keys, tmp_path):
    cfg = small(tmp_path)
    ref = tmp_path / "ref"
    assert leg(keys, ref, "--dry-backend", "oracle", config=cfg).returncode == 0
    out = tmp_path / "out"
    first = leg(keys, out, "--dry-backend", "oracle", "--kill-after-prompts", "2", config=cfg)
    assert first.returncode == tj.SIGNAL_EXIT, first.stderr[-3000:]
    assert sorted(p.name for p in out.glob("part-*.age")) == ["part-teacher-000001.age", "part-teacher-000002.age"]
    assert not (out / tj.KEPT).exists()
    second = leg(keys, out, "--dry-backend", "oracle", "--kill-after-prompts", "2", config=cfg)
    assert second.returncode == 0, second.stderr[-3000:]
    assert "teacher: resuming at prompt 3 of 6" in second.stdout
    rec = json.loads(keys.decrypt(out / tj.RECORD))
    assert rec["sessions"][-1]["resumed_at"] == {"prompt": 2} and len(rec["sessions"]) == 2
    part_rows = [r for p in sorted(out.glob("part-*.age")) for r in rows_of(keys, p)]
    assert [r["id"] for r in part_rows] == [r["id"] for r in sorted(part_rows, key=lambda r: tj.order_key(
        20261115, r["id"]))] and len(part_rows) == 6
    assert rows_of(keys, out / tj.KEPT) == rows_of(keys, ref / tj.KEPT)
    # Under another config the record refuses to resume.
    other = write_config(tmp_path / "teacher-other.toml", cfg.read_text(), **{"n_samples = 4": "n_samples = 3"})
    third = leg(keys, out, "--dry-backend", "oracle", config=other)
    assert third.returncode == tj.CONFIG_EXIT and "(refuse:teacher-fingerprint)" in third.stderr


def test_model_dry_run_samples_the_tiny_qwen35_and_keeps_nothing(keys, tmp_path):
    cfg = write_config(tmp_path / "teacher-tiny.toml",
                       **{"n_samples = 4": "n_samples = 1", "prompts = 6": "prompts = 2"})
    out = tmp_path / "out"
    r = leg(keys, out, config=cfg)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "teacher: tiny random Qwen3.5 (dry run)" in r.stdout
    summary = json.loads(keys.decrypt(out / tj.SUMMARY))
    assert summary["total"]["kept_distinct"] == 0 and summary["total"]["trajectories"] == 2
    assert summary["generated_tokens"] > 0 and summary["tokens_per_second"] > 0
    assert rows_of(keys, out / tj.KEPT) == []
    rec = json.loads(keys.decrypt(out / tj.RECORD))
    assert rec["decoding"]["do_sample"] and rec["decoding"]["stop_tokens"] == ["<|im_end|>"]
    assert rec["decoding"]["temperature"] == 0.7 and rec["decoding"]["top_p"] == 0.95


def test_sampling_seeds_differ_per_sample_and_turn_and_repeat_per_prompt():
    s = {tj.turn_seed(1, "a", k, t) for k in range(4) for t in range(3)}
    assert len(s) == 12 and tj.turn_seed(1, "a", 2, 1) == tj.turn_seed(1, "a", 2, 1) != tj.turn_seed(2, "a", 2, 1)


# --- run.sh's lora stage hands a [teacher] config here ---------------------------------------------------------------

def test_lora_smoke_hands_a_teacher_config_to_teacher_job(monkeypatch):
    """run.sh's lora stage runs lora_smoke.py with the job's --config; a [teacher] config goes to teacher_job.main
    with argv untouched, in both spellings, and never to eval_job, fidelity_job or lora."""
    import fidelity_job
    import lora
    import lora_smoke

    seen = []
    monkeypatch.setattr(tj, "main", lambda argv: seen.append(("teacher", argv)) or 0)
    for name, mod in (("eval", eval_job), ("fidelity", fidelity_job), ("lora", lora)):
        monkeypatch.setattr(mod, "main", lambda argv, name=name: seen.append((name, argv)) or 0)
    argv = ["--dry-run", "--throttle", "0.25", "--max-minutes", "40", "--resume-from", "local", "--config", str(CONFIG)]
    assert lora_smoke.main(argv) == 0
    assert lora_smoke.main([f"--config={CONFIG}", "--dry-run"]) == 0
    assert lora_smoke.main(["--config", str(EVAL), "--dry-run"]) == 0
    assert seen == [("teacher", argv), ("teacher", [f"--config={CONFIG}", "--dry-run"]),
                    ("eval", ["--config", str(EVAL), "--dry-run"])]


def test_run_sh_lora_stage_runs_a_teacher_config_dry_and_seals_it(keys, tmp_path):
    """`run.sh lora --dry-run --config <teacher>`: the gate passes, the lora stage is this job (its probe and
    heartbeat lines), and the run is sealed with every job output age-encrypted under lora/<job>/."""
    checkout_only()
    cfg = write_config(tmp_path / "teacher-tiny.toml",
                       **{"n_samples = 4": "n_samples = 1", "prompts = 6": "prompts = 2"})
    r = lib.run_sh(lib.make_env(keys), "lora", "--dry-run", lib.ASSISTANT_OFF, "--config", str(cfg))
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    out = keys.root / "out"
    assert "teacher: probe " in r.stdout and "hb teacher " in r.stdout and "pack: sealed" in r.stdout
    assert "teacher: done, 2 prompts, 2 trajectories, 0 kept" in r.stdout and "lora: " not in r.stdout
    job = out / "lora" / raw_config()["job"]["name"]
    assert {p.name for p in job.iterdir()} >= {tj.KEPT, tj.SUMMARY, tj.RECORD}
    assert all(p.suffix == ".age" for p in job.rglob("*") if p.is_file())
    assert (out / "state" / "lora.done.age").is_file()


def test_teacher_job_takes_run_shs_lora_arguments(capsys):
    """The argv run.sh's lora stage builds parses here: --kill-at-step (the dry `all` drill) is --kill-after-prompts,
    and --dry-steps, lora.py's, is refused by name."""
    base = ["--dry-run", "--throttle", "0.25", "--max-minutes", "40", "--resume-from", "local", "--config", str(CONFIG)]
    args = tj.parser().parse_args([*base, "--kill-at-step", "6"])
    assert (args.kill_after_prompts, args.max_minutes, args.throttle, args.resume_from) == (6, 40.0, 0.25, "local")
    assert tj.parser().parse_args(["--config", str(CONFIG), "--kill-after-prompts", "2"]).kill_after_prompts == 2
    with pytest.raises(SystemExit) as e:
        tj.main([*base, "--dry-steps", "4"])
    assert e.value.code == 2 and "--dry-steps is lora.py's" in capsys.readouterr().err
