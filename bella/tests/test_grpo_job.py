"""CPU drills for the GRPO job. The dry run builds items from training/'s fixtures, so these skip on a cut."""

import contextlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import bella_testlib as lib

BELLA = lib.BELLA
CONFIG = BELLA / "jobs" / "grpo-gemma-4-e4b-gov.toml"
sys.path.insert(0, str(BELLA))
import grpo_job  # noqa: E402
import lora_smoke  # noqa: E402

CONTRACT = BELLA / "RUN_CONTRACT.md"
# grpo-gemma-4-e4b-gov.toml as the first real run (testbed, Nov 2026) wrote its checkpoints under it.
REAL_FINGERPRINT = "4d834d9545d71c5abba4be85e3189802dbb56acd8093530d3354c5ffed233088"
TRAIN_KEYS = {"step", "n", "reward_mean", "reward_std", "reward_terms", "frac_zero_std", "loss", "kl",
              "completion_tokens_mean", "seconds"}


def checkout_only():
    if lib.shipped(BELLA) or not (BELLA.parent / "training" / "tests" / "fixtures").is_dir():
        pytest.skip("needs the training fixtures (a checkout, not the shipped bundle)")


def _argv(out: Path, *args: str) -> list[str]:
    return [sys.executable, str(BELLA / "grpo_job.py"), "--config", str(CONFIG), "--dry-run", "--out", str(out), *args]


def run(env: dict, out: Path, *args: str, timeout: float = 600) -> subprocess.CompletedProcess:
    return subprocess.run(_argv(out, *args), env=env, cwd=BELLA.parent, capture_output=True, text=True, timeout=timeout)


def _drills_already_have_their_own_check() -> bool:
    """pytest of this file alone is the drill. A shard appends every file it owns, and paying the
    drill there as well spends the harness budget a second time."""
    named = [a for a in sys.argv if Path(a).name.startswith("test_") and a.endswith(".py")]
    return len(named) > 1


def test_shipped_config_rejects_a_held_out_path(tmp_path):
    cfg = grpo_job.load_config(CONFIG)
    assert cfg["snapshot"]["source"] == "repo"
    assert cfg["lora"]["dropout"] == 0
    assert (cfg["grpo"]["group_size"], cfg["grpo"]["max_new_tokens"], cfg["grpo"]["temperature"]) == (4, 384, 1.0)
    assert cfg["grpo"]["max_prompt_tokens"] == 3072 and cfg["grpo"]["ppo_epochs"] == 2
    assert cfg["grpo"]["kl_beta"] == 0.04 and cfg["grpo"]["clip_eps"] == 0.2
    assert cfg["train"]["lr"] == 1e-5 and cfg["train"]["micro_batch"] == 1
    assert cfg["checkpoint"]["chunk_minutes"] == 270
    assert (cfg["dry_run"]["steps"], cfg["dry_run"]["group_size"], cfg["dry_run"]["max_new_tokens"]) == (2, 2, 8)
    text = CONFIG.read_text(encoding="utf-8")
    assert text.count('file = "data/gov-sft-v1/train.jsonl"') == 1
    bad = tmp_path / "bad.toml"
    bad.write_text(text.replace('file = "data/gov-sft-v1/train.jsonl"',
                                'file = "data/gov-sft-v1/test-year.jsonl"'))
    with pytest.raises(grpo_job.ConfigError, match="test-year"):
        grpo_job.load_config(bad)


@pytest.mark.skipif(_drills_already_have_their_own_check(), reason="the drill is this file's own check")
def test_a_row_whose_split_is_not_train_refuses_before_the_model_loads(keys, tmp_path):
    d = tmp_path / "items"
    d.mkdir()
    (d / "train.jsonl").write_text(json.dumps(
        {"id": "x", "split": "test-year", "private": False, "licences": ["CC-BY-4.0"]}) + "\n")
    r = run(lib.make_env(keys), tmp_path / "out", "--dry-items", str(d))
    assert r.returncode == 2, r.stdout + r.stderr
    assert "test-year" in r.stderr
    assert "model loaded" not in r.stdout


def test_the_shipped_config_keeps_the_fingerprint_the_first_run_was_written_under():
    cfg = grpo_job.load_config(CONFIG)
    assert grpo_job.lora.fingerprint(cfg, False) == REAL_FINGERPRINT


def test_a_log_row_from_before_the_train_log_still_gives_its_reward_curve():
    """The 51 steps of the first run carry reward_mean/std, kl_mean and loss, and nothing newer."""
    old = {"step": 7, "n": 4, "reward_mean": 0.31, "reward_std": 0.0, "kl_mean": 0.002, "loss": -0.01,
           "generate_s": 40.0, "update_s": 3.0, "skipped_long": 0, "items": ["a", "b", "c", "d"]}
    e = grpo_job.train_entry(old)
    assert set(e) == TRAIN_KEYS
    assert (e["reward_mean"], e["reward_std"], e["kl"], e["loss"], e["frac_zero_std"]) == (0.31, 0.0, 0.002, -0.01, 1.0)
    assert e["reward_terms"] is None and e["completion_tokens_mean"] is None and e["seconds"] is None
    assert grpo_job.train_entry(dict(old, reward_std=0.2))["frac_zero_std"] == 0.0
    # Every rollout too long: no group reached the update, so no reward and no signal.
    empty = grpo_job.train_entry(dict(old, n=0, reward_mean=0.0, reward_std=0.0, loss=None, items=[]))
    assert (empty["reward_mean"], empty["kl"], empty["frac_zero_std"]) == (None, None, 1.0)


def test_a_redone_step_replaces_its_row():
    log = [{"step": 1, "v": "a"}, {"step": 2, "v": "b"}]
    grpo_job.put_step(log, {"step": 2, "v": "redone"})
    grpo_job.put_step(log, {"step": 3, "v": "c"})
    assert log == [{"step": 1, "v": "a"}, {"step": 2, "v": "redone"}, {"step": 3, "v": "c"}]


def _train_log(keys, out: Path) -> list[dict]:
    return json.loads(keys.decrypt(out / "record.json.age"))["train_log"]


def test_lora_smoke_hands_a_grpo_config_to_grpo_job(monkeypatch):
    seen = []
    monkeypatch.setattr(grpo_job, "main", lambda argv: seen.append(list(argv)) or 0)
    assert lora_smoke.main(["--config", str(CONFIG), "--dry-run", "--max-minutes", "270"]) == 0
    assert seen == [["--config", str(CONFIG), "--dry-run", "--max-minutes", "270"]]


def test_contract_names_the_job_the_270_min_chunk_and_the_r2_generate_bound():
    text = CONTRACT.read_text(encoding="utf-8")
    start = text.index("## GRPO")
    section = text[start:]
    assert "grpo-gemma-4-e4b-gov" in section
    assert "270" in section
    assert "60 s" in section


def _adapters(keys, out: Path) -> dict:
    return lib.read_ckpt(keys, out / "ckpt" / "step-000002.age")["adapter"]


@pytest.mark.skipif(_drills_already_have_their_own_check(), reason="the drill is this file's own check")
def test_dry_run_logs_a_heartbeat_and_kill_at_step_1_resumes_to_the_uninterrupted_adapter(keys, tmp_path):
    """Two steps on the tiny model, then the same run killed after step 1 and resumed. Heartbeat.__enter__ beats
    immediately, so this does not wait 120 s. The resumed adapter matches the uninterrupted one tensor for tensor."""
    checkout_only()
    env = lib.make_env(keys)
    plain = tmp_path / "plain"
    r = run(env, plain)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "hb grpo" in r.stdout
    # A heartbeat that stops matching PROGRESS_RE leaves the notebook cell, and the idle cull follows.
    import heartbeat

    hbs = [ln for ln in r.stdout.splitlines() if ln.startswith("hb grpo")]
    assert hbs and all(heartbeat.PROGRESS_RE.fullmatch(ln) for ln in hbs), hbs
    log = lib.read_log(keys, plain)
    assert [row["step"] for row in log] == [1, 2]
    for row in log:
        for key in ("generate_s", "update_s", "reward_mean", "reward_std", "kl_mean", "skipped_long"):
            assert key in row, row
        assert row["skipped_long"] == 0
    train = _train_log(keys, plain)
    assert [e["step"] for e in train] == [1, 2]
    for e in train:
        assert set(e) == TRAIN_KEYS, e
        assert e["n"] == 2 and e["frac_zero_std"] in (0.0, 1.0) and e["seconds"] > 0
        assert e["completion_tokens_mean"] > 0 and e["kl"] is not None and e["loss"] is not None
        assert set(e["reward_terms"]) >= {"format", "abstention"}
    print("DRY\n" + "\n".join(line for line in r.stdout.splitlines() if line.startswith("grpo: step")))

    killed = tmp_path / "killed"
    r = run(env, killed, "--kill-at-step", "1")
    assert r.returncode == 143, r.stdout + r.stderr
    step1 = killed / "ckpt" / "step-000001.age"
    assert step1.is_file() and step1.read_bytes().startswith(b"age-encryption.org/")
    assert lib.read_ckpt(keys, step1)["step"] == 1

    r = run(env, killed)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "resumed from step 1" in r.stdout
    resumed = _train_log(keys, killed)
    assert [e["step"] for e in resumed] == [1, 2]
    same = ("reward_mean", "reward_std", "reward_terms", "frac_zero_std", "loss", "kl", "completion_tokens_mean")
    for a_, b_ in zip(train, resumed):
        assert {k: a_[k] for k in same} == {k: b_[k] for k in same}
    a, b = _adapters(keys, plain), _adapters(keys, killed)
    assert a.keys() == b.keys() and a
    for name in a:
        assert torch.equal(a[name], b[name]), name


def test_a_real_run_builds_its_format_only_from_the_model_templates(monkeypatch, tmp_path):
    """The non-dry branch as far as the adapter fetch, with the downloads and the model load stubbed. Before
    model_templates there is no templates dir, and agent.run's fallback is a path the evalpack does not ship
    (testbed, Nov 2026): make_format must not see None."""
    checkout_only()
    import eval_job

    monkeypatch.setattr(sys, "path", list(sys.path))
    fx = BELLA.parent / "training" / "tests" / "fixtures"
    cfg = grpo_job.load_config(CONFIG)
    cfg["snapshot"] = {**cfg["snapshot"], "seed": 7}
    scratch, out = tmp_path / "scratch", tmp_path / "out"
    scratch.mkdir()
    vault = SimpleNamespace(scratch=scratch, out=out)
    calls, harness = [], {}

    real_root, real_import = eval_job.harness_root, eval_job.import_harness

    def import_harness(root, prov):
        h = real_import(root, prov)
        real_make = h.run.make_format

        def make_format(name, env, templates_dir, *rest):
            if templates_dir is None:
                raise AssertionError("make_format reached with no templates dir")
            calls.append(Path(templates_dir))
            return real_make(name, env, templates_dir, *rest)

        monkeypatch.setattr(h.run, "make_format", make_format)
        harness["h"] = h
        return h

    def fetch_file(cfg_, file, sha256, revision, what, token):
        probe = {**cfg, "items": {**cfg["items"], "split": {"train": {}}}}
        files, *_ = eval_job.dry_items(probe, harness["h"], scratch)
        return files["train"]

    real_check = grpo_job.check_train_file
    monkeypatch.setattr(eval_job, "harness_root", lambda dry: real_root(True))
    monkeypatch.setattr(eval_job, "import_harness", import_harness)
    monkeypatch.setattr(eval_job, "fetch_file", fetch_file)
    monkeypatch.setattr(eval_job, "restore_snapshot",
                        lambda cfg_, h, token, cache: (fx / "manifest.json", fx / "vdem" / "manifest.json"))
    # The fixture rows are synthetic; a real run's licence list does not take them.
    monkeypatch.setattr(grpo_job, "check_train_file", lambda p, allowed: real_check(p, allowed | {"synthetic"}))
    monkeypatch.setattr(grpo_job.lora, "pick_device", lambda dry: torch.device("cpu"))
    monkeypatch.setattr(grpo_job.lora, "plan_memory", lambda *a: (None, 0, 0, 0))
    monkeypatch.setattr(grpo_job.lora, "setup_determinism", lambda c: {})
    monkeypatch.setattr(grpo_job.lora, "bind_determinism", lambda *a: None)
    monkeypatch.setattr(grpo_job.lora, "model_dropper",
                        lambda cfg_, token: contextlib.nullcontext(SimpleNamespace(dropped=0)))
    monkeypatch.setattr(grpo_job.lora, "download_model", lambda cfg_, token: str(fx / "gemma4-it" / "gemma-4-E4B-it"))
    monkeypatch.setattr(grpo_job.lora, "load_model", lambda *a: (SimpleNamespace(), "stub"))
    import transformers

    tok = SimpleNamespace(pad_token_id=0, eos_token="<eos>")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda snap: tok)

    args = SimpleNamespace(dry_run=False, dry_items=None, dry_adapter=None)
    hb = SimpleNamespace(update=lambda **kw: None)
    with pytest.raises(grpo_job.AdapterRefusal):
        grpo_job.run_job(args, cfg, vault, None, None, hb, 0.0, None)
    assert calls == [scratch / "templates"]
