"""The GRPO eval job (eval_job.py with [adapter.grpo], jobs/eval-gemma-4-e4b-grpo.toml) on CPU: the GRPO checkpoint is
written the way grpo_job.py's save() writes one (wrap_policy over the SFT-merged dry base, vault.save_torch), then
loaded by the eval on the SFT-merged base, held to its sha256 and its exact LoRA parameter set. Jobs without
[adapter.grpo] fingerprint as before."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import torch

import bella_testlib as lib
import eval_job
import lora

BELLA = lib.BELLA
CONFIG = BELLA / "jobs" / "eval-gemma-4-e4b-grpo.toml"
E4B = BELLA / "jobs" / "eval-gemma-4-e4b-gov.toml"
EVAL_CONFIGS = [E4B, BELLA / "jobs" / "eval-gemma-4-12b-gov.toml", BELLA / "jobs" / "eval-qwen3-5-9b-gov.toml"]
JOB = "eval-drill"  # a job name with no committed recipient, so the drill's throwaway keys pass
STEP = 3
CPU = torch.device("cpu")


def checkout_only() -> None:
    if lib.shipped(BELLA) or not (BELLA.parent / "training" / "tests" / "fixtures").is_dir():
        pytest.skip("needs a checkout: the dry run builds its items from training/tests/fixtures")


@pytest.fixture
def keys(tmp_path):
    shm = lib.new_shm()
    try:
        yield lib.make_keys(tmp_path / "run", shm, job=JOB)
    finally:
        shutil.rmtree(shm, ignore_errors=True)


@pytest.fixture
def node_env(keys, monkeypatch):
    for k, v in lib.make_env(keys).items():
        if k.startswith(("BELLA_", "CLARA_")):
            monkeypatch.setenv(k, v)
    return keys


def configs(dry: bool = True) -> tuple[dict, dict, dict]:
    cfg = eval_job.load_config(CONFIG, dry=dry)
    sft = eval_job.sft_config(cfg)
    return cfg, sft, eval_job.grpo_config(cfg, sft)


def sft_merged(sft: dict, vault) -> torch.nn.Module:
    """The dry base with the dry SFT adapter (written beside the eval's outputs, where its dry run looks) merged."""
    state, _ = eval_job.open_adapter(vault, eval_job.write_dry_adapter(sft, vault, "dry-adapter.age"))
    return eval_job.merge_adapter(eval_job.apply_adapter(eval_job.dry_base(sft), state, sft, True, CPU))


def grpo_checkpoint(vault, sft: dict, grpo: dict, edit=None, dry: bool = True, name: str = "ckpt") -> Path:
    """A GRPO checkpoint as grpo_job.py's save() writes it: the policy wrap_policy builds on the SFT-merged base, its
    trainable tensors (here random, so the LoRA is not a no-op), AdamW and scheduler state, RNG, meta and log, under
    the GRPO config's fingerprint (a dry or a real run's), sealed by vault.save_torch to <name>/step-<step>.age."""
    import grpo_job

    model = grpo_job.wrap_policy(sft_merged(sft, vault), grpo, True, CPU)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    g = torch.Generator().manual_seed(97)
    with torch.no_grad():
        for _, p in trainable:
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    opt = torch.optim.AdamW([p for _, p in trainable], lr=grpo["train"]["lr"], foreach=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _s: 1.0)
    state = {"step": STEP, "samples_seen": STEP * grpo["grpo"]["group_size"],
             "fingerprint": lora.fingerprint(grpo, dry),
             "adapter": {n: p.detach().cpu().contiguous() for n, p in trainable},
             "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "rng": lora.rng_state(),
             "meta": {"train_seconds": 0.0}, "log": []}
    if edit:
        edit(state)
    return vault.save_torch(f"{name}/step-{STEP:06d}.age", state)


# --- the config ------------------------------------------------------------------------------------------------------

def test_the_grpo_config_is_the_e4b_eval_with_one_grpo_condition():
    """Model, items and their sample, snapshot, [eval] settings, memory and checkpoint are eval-gemma-4-e4b-gov's, so
    tools-grpo pairs with its tools-lora item for item; one condition, with tools and the adapter; [adapter.grpo] names
    the GRPO run, trained on the same SFT checkpoint, at the step and ciphertext sha256 from that run's record."""
    raw, base = tomllib.loads(CONFIG.read_text()), tomllib.loads(E4B.read_text())
    assert raw["job"] == {**base["job"], "name": "eval-gemma-4-e4b-grpo"}
    for sec in ("model", "snapshot", "memory", "checkpoint", "dry_run"):
        assert raw[sec] == base[sec], sec
    assert raw["items"] == {k: v for k, v in base["items"].items() if k != "shots"}
    assert {k: v for k, v in raw["eval"].items() if k != "condition"} == \
        {k: v for k, v in base["eval"].items() if k != "condition"}
    assert raw["eval"]["condition"] == [{"name": "tools-grpo", "tools": True, "adapter": True}]
    lora_cond, = [c for c in base["eval"]["condition"] if c["name"] == "tools-lora"]
    assert {k: v for k, v in lora_cond.items() if k != "name"} == {"tools": True, "adapter": True}
    grpo = raw["adapter"].pop("grpo")
    assert raw["adapter"] == base["adapter"]
    assert grpo == {"config": "grpo-gemma-4-e4b-gov.toml", "run": "grpo-gemma-4-e4b-gov", "step": 51,
                    "sha256": "761c80c514963d27cb019679a261b9b758a28d46f6a2593576227eeae0d46989"}
    for dry in (True, False):
        cfg, sft, g = configs(dry)
        assert g["job"]["name"] == grpo["run"] and g["adapter"] == {k: base["adapter"][k] for k in g["adapter"]}
        assert eval_job.merges_adapter(cfg["eval"]["condition"]) and eval_job.grpo_unset(cfg) is None


def test_the_recipient_is_the_sft_jobs_line_byte_for_byte():
    path = BELLA / "keys" / "jobs" / "eval-gemma-4-e4b-grpo.recipient"
    if not path.exists():
        pytest.skip("keys/jobs/eval-gemma-4-e4b-grpo.recipient is not committed yet")
    assert path.read_bytes() == (BELLA / "keys" / "jobs" / "eval-gemma-4-e4b-gov.recipient").read_bytes() == \
        (BELLA / "keys" / "jobs" / "grpo-gemma-4-e4b-gov.recipient").read_bytes()


def unset_config(dst: Path, step: int = 0, sha: str = "0" * 64) -> Path:
    """The shipped config with [adapter.grpo] step and sha256 as they were before the maintainer filled them. The
    SFT and GRPO configs are still looked up beside eval_job, as in the bundle."""
    raw = CONFIG.read_text()
    g = tomllib.loads(raw)["adapter"]["grpo"]
    path = dst / "eval-grpo-unset.toml"
    path.write_text(raw.replace(f"step = {g['step']}\n", f"step = {step}\n", 1)
                    .replace(f'sha256 = "{g["sha256"]}"', f'sha256 = "{sha}"', 1))
    return path


@pytest.mark.parametrize("step, sha", [(0, "0" * 64), (51, "0" * 64), (0, "a" * 64)])
def test_unset_grpo_step_or_sha256_load_but_a_real_run_refuses_them(tmp_path, step, sha):
    for dry in (True, False):
        cfg = eval_job.load_config(unset_config(tmp_path, step, sha), dry=dry)
        assert "maintainer fills them" in eval_job.grpo_unset(cfg)


def test_a_real_run_refuses_the_unset_grpo_step_and_sha256_before_the_stage_token(keys, tmp_path):
    r = subprocess.run([sys.executable, str(BELLA / "eval_job.py"), "--config", str(unset_config(tmp_path)), "--out",
                        str(tmp_path / "out")], env=lib.make_env(keys), capture_output=True, text=True,
                       timeout=lib.T(300))
    assert r.returncode == eval_job.CONFIG_EXIT, r.stdout[-2000:] + r.stderr[-2000:]
    assert "adapter.grpo step and sha256 are unset" in r.stderr and "(refuse:eval-config)" in r.stderr
    assert "precheck" not in r.stdout + r.stderr


GRPO_EDITS = [
    (lambda g: g.pop("sha256"), "adapter.grpo must hold exactly config, run, step"),
    (lambda g: g.update(extra=1), "adapter.grpo must hold exactly config, run, step"),
    (lambda g: g.update(step=True), "adapter.grpo must hold exactly config, run, step"),
    (lambda g: g.update(step=-1), "adapter.grpo.step must be an int below 1,000,000"),
    (lambda g: g.update(sha256="xyz"), "adapter.grpo.sha256 must be the checkpoint ciphertext's 64-hex sha256"),
    (lambda g: g.update(config="../grpo.toml"), "adapter.grpo.config must be a jobs/ file name"),
    (lambda g: g.update(run="a/b"), "adapter.grpo.run must be a job name"),
]


@pytest.mark.parametrize("edit, why", GRPO_EDITS)
def test_a_malformed_grpo_table_is_refused(edit, why):
    raw = tomllib.loads(CONFIG.read_text())
    edit(raw["adapter"]["grpo"])
    assert why in "; ".join(eval_job.validate(raw, dry=True))


def test_a_base_condition_after_the_grpo_policy_is_refused():
    """The SFT adapter is merged into the base weights, so a condition without the adapter after it would not run the
    base model."""
    raw = tomllib.loads(CONFIG.read_text())
    raw["eval"]["condition"].append({"name": "tools-base", "tools": True, "adapter": False})
    assert any("none without the adapter after the first" in p for p in eval_job.validate(raw, dry=True))
    raw["eval"]["condition"] = raw["eval"]["condition"][::-1]
    assert eval_job.validate(raw, dry=True) == []


@pytest.mark.parametrize("edit", [
    lambda c: c["adapter"].update(step=311),
    lambda c: c["adapter"]["grpo"].update(run="grpo-other"),
    lambda c: c["model"].update(revision="0" * 40),
])
def test_the_grpo_config_must_be_that_runs_own_on_the_pinned_sft_checkpoint(edit):
    cfg, sft, _ = configs(True)
    cfg = json.loads(json.dumps(cfg))
    edit(cfg)
    with pytest.raises(eval_job.ConfigError, match="adapter.grpo.config must be the GRPO run's own job config"):
        eval_job.grpo_config(cfg, sft)


# --- the fingerprint -------------------------------------------------------------------------------------------------

# eval_job.fingerprint as of 1e74fd7, before [adapter.grpo]: frozen here so a later edit cannot move both sides.
def pre_grpo_fingerprint(cfg, dry, pack, items, shots=None):
    body = {k: v for k, v in cfg.items() if not k.startswith("_") and k != "checkpoint"}
    ev = dict(body["eval"])
    ev["condition"] = [{k: v for k, v in c.items() if k != "attn_implementation"} for c in ev["condition"]]
    body["eval"] = ev
    body["snapshot"] = {**{k: v for k, v in body["snapshot"].items() if k not in ("prefix", "revision")},
                        "source": "urls"}
    body.update(dry=dry, evalpack=pack.get("sha256"), adapter_merged=eval_job.merges_adapter(cfg["eval"]["condition"]),
                item_set={s: {"items_sha256": v["items_sha256"], "ids_sha256": v["sample"]["ids_sha256"],
                           "strata": v["sample"]["strata"]} for s, v in items.items()})
    if shots:
        body["shots"] = {"file_sha256": shots["file_sha256"],
                         "conditions": {c: {"ids": r["ids"], "by_lang": r["by_lang"], "sha256": r["sha256"]}
                                        for c, r in shots["conditions"].items()}}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


PACK = {"sha256": "2" * 64}
ITEMS = {s: {"items_sha256": "0" * 64, "sample": {"ids_sha256": "1" * 64, "strata": {"a/en": 3}}}
         for s in ("test-template", "test-country", "test-year")}
SHOTS = {"file_sha256": "3" * 64, "conditions": {"tools-base-k9": {"ids": ["x"], "by_lang": {"en": ["x"]},
                                                                    "sha256": "4" * 64}}}
# The E4B eval's fingerprint under PACK and ITEMS, real and dry, computed with eval_job at 1e74fd7 on its config as
# of that commit: an edit to eval-gemma-4-e4b-gov.toml moves these and the frozen function's alike.
E4B_PINNED = {False: "0818c95f123de5347e8952367ef578bb1305d01d475604da06c36d6633330c2b",
              True: "afcc2bdebf9b45d5b2fac7b0fdc74b513bc0006e9542d0fd356153925014b096"}


@pytest.mark.parametrize("path", EVAL_CONFIGS, ids=lambda p: p.stem)
@pytest.mark.parametrize("dry", [False, True])
def test_an_eval_without_grpo_fingerprints_as_before(path, dry):
    cfg = eval_job.load_config(path, dry=dry)
    assert "grpo" not in cfg["adapter"]
    for shots in (None, SHOTS):
        assert eval_job.fingerprint(cfg, dry, PACK, ITEMS, shots) == pre_grpo_fingerprint(cfg, dry, PACK, ITEMS, shots)
        assert eval_job.fingerprint(cfg, dry, PACK, ITEMS, shots, None) == \
            pre_grpo_fingerprint(cfg, dry, PACK, ITEMS, shots)
    if path == E4B:
        assert eval_job.fingerprint(cfg, dry, PACK, ITEMS) == E4B_PINNED[dry]


def test_the_grpo_checkpoints_run_step_and_both_digests_are_in_the_fingerprint():
    cfg, _, _ = configs(True)
    rec = {"run": "grpo-gemma-4-e4b-gov", "step": 40, "ciphertext_sha256": "5" * 64, "plaintext_sha256": "6" * 64}
    fp = eval_job.fingerprint(cfg, True, PACK, ITEMS, None, rec)
    assert fp == eval_job.fingerprint(cfg, True, PACK, ITEMS, None, dict(rec))
    for k, v in (("step", 41), ("ciphertext_sha256", "7" * 64), ("plaintext_sha256", "8" * 64), ("run", "other")):
        assert eval_job.fingerprint(cfg, True, PACK, ITEMS, None, {**rec, k: v}) != fp, k


# --- loading the checkpoint ------------------------------------------------------------------------------------------

def real_args() -> argparse.Namespace:
    return argparse.Namespace(dry_grpo_adapter=None)


def pinned(cfg: dict, step: int, sha: str) -> dict:
    return {**cfg, "adapter": {**cfg["adapter"], "grpo": {**cfg["adapter"]["grpo"], "step": step, "sha256": sha}}}


def stub_fetch(monkeypatch, src: Path, asked: list) -> None:
    def fetch(store, name, dest, scratch):
        asked.append(name)
        shutil.copyfile(src, dest)
        return True

    monkeypatch.setattr(eval_job.lora, "fetch", fetch)


def test_a_real_run_fetches_the_pinned_step_and_loads_its_exact_lora(node_env, monkeypatch):
    """The real path with the hub stubbed: runs/<run>/step-<step>.age is fetched, held to the pin, opened; its record
    entry carries run, step and both digests; on the SFT-merged base every GRPO LoRA tensor is the checkpoint's."""
    keys = node_env
    cfg, sft, grpo = configs(True)
    vault = keys.vault(keys.root / "out")
    try:
        ct = grpo_checkpoint(vault, sft, grpo, dry=False)
        sha = hashlib.sha256(ct.read_bytes()).hexdigest()
        asked = []
        stub_fetch(monkeypatch, ct, asked)
        state, rec = eval_job.open_grpo(real_args(), pinned(cfg, STEP, sha), grpo, sft, vault, object(), False)
        assert asked == [f"runs/grpo-gemma-4-e4b-gov/step-{STEP:06d}.age"]
        assert rec == {"run": "grpo-gemma-4-e4b-gov", "step": STEP, "ciphertext_sha256": sha,
                       "plaintext_sha256": hashlib.sha256(keys.decrypt(ct)).hexdigest()}
        assert set(state) == {"step", "fingerprint", "adapter"}  # optimizer state is not kept
        peft = eval_job.apply_grpo(sft_merged(sft, vault), state, grpo, True, CPU)
        params = eval_job.adapter_params(peft)
        assert params and set(params) == set(state["adapter"])
        assert all(torch.equal(params[n], v) for n, v in state["adapter"].items())
        assert not peft.training
    finally:
        vault.close()


def test_a_ciphertext_off_its_sha256_is_refused_before_it_is_decrypted(node_env, monkeypatch):
    keys = node_env
    cfg, sft, grpo = configs(True)
    vault = keys.vault(keys.root / "out")
    try:
        ct = grpo_checkpoint(vault, sft, grpo)
        stub_fetch(monkeypatch, ct, [])
        opened = []
        monkeypatch.setattr(eval_job, "open_adapter", lambda *a: opened.append(a))
        with pytest.raises(eval_job.AdapterRefusal, match="does not match adapter.grpo.sha256"):
            eval_job.open_grpo(real_args(), pinned(cfg, STEP, "9" * 64), grpo, sft, vault, object(), False)
        assert opened == []
    finally:
        vault.close()


def test_a_checkpoint_of_another_step_or_config_is_refused(node_env, monkeypatch):
    keys = node_env
    cfg, sft, grpo = configs(True)
    vault = keys.vault(keys.root / "out")
    try:
        ct = grpo_checkpoint(vault, sft, grpo, dry=False)
        sha = hashlib.sha256(ct.read_bytes()).hexdigest()
        stub_fetch(monkeypatch, ct, [])
        with pytest.raises(eval_job.AdapterRefusal, match="not the step adapter.grpo.step pins"):
            eval_job.open_grpo(real_args(), pinned(cfg, STEP + 1, sha), grpo, sft, vault, object(), False)
        other = grpo_checkpoint(vault, sft, grpo, edit=lambda s: s.update(fingerprint="f" * 64), name="other")
        args = argparse.Namespace(dry_grpo_adapter=other)
        with pytest.raises(eval_job.AdapterRefusal, match="written under another config than adapter.grpo.config"):
            eval_job.open_grpo(args, cfg, grpo, sft, vault, None, True)
    finally:
        vault.close()


@pytest.mark.parametrize("edit, counts", [
    (lambda a: a.pop(sorted(a)[0]), "(1 missing, 0 unexpected)"),
    (lambda a: a.update({"base_model.model.extra.lora_A.default.weight": torch.zeros(1)}), "(0 missing, 1 unexpected)"),
], ids=["missing", "extra"])
def test_a_state_with_a_missing_or_extra_tensor_is_refused(node_env, edit, counts):
    keys = node_env
    cfg, sft, grpo = configs(True)
    vault = keys.vault(keys.root / "out")
    try:
        ct = grpo_checkpoint(vault, sft, grpo, edit=lambda s: edit(s["adapter"]))
        state, _ = eval_job.open_grpo(argparse.Namespace(dry_grpo_adapter=ct), cfg, grpo, sft, vault, None, True)
        why = r"not the LoRA of adapter\.grpo\.config " + re.escape(counts)
        with pytest.raises(eval_job.AdapterRefusal, match=why):
            eval_job.apply_grpo(sft_merged(sft, vault), state, grpo, True, CPU)
    finally:
        vault.close()


# --- the dry run, end to end -----------------------------------------------------------------------------------------

def leg(keys, *extra: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(BELLA / "eval_job.py"), "--config", str(CONFIG), "--dry-run", "--out",
           str(keys.root / "out"), *extra]
    return subprocess.run(cmd, env=lib.make_env(keys), capture_output=True, text=True, timeout=lib.T(900))


def rows(keys, path: Path) -> list[dict]:
    return [json.loads(ln) for ln in keys.decrypt(path).decode().splitlines() if ln.strip()]


def test_the_dry_run_evaluates_a_grpo_checkpoint_from_grpo_jobs_save_path(node_env):
    """The new config end to end on the tiny model: the SFT adapter merged, the GRPO checkpoint's LoRA on it; the
    record, the transcript meta, the summary and REPORT.md name the GRPO run, step and both digests; a state missing
    one tensor refuses the same run with the adapter refusal."""
    checkout_only()
    keys = node_env
    out = keys.root / "out"
    _, sft, grpo = configs(True)
    vault = keys.vault(out)
    try:
        ct = grpo_checkpoint(vault, sft, grpo)
    finally:
        vault.close()
    want = {"run": "grpo-gemma-4-e4b-gov", "step": STEP,
            "ciphertext_sha256": hashlib.sha256(ct.read_bytes()).hexdigest(),
            "plaintext_sha256": hashlib.sha256(keys.decrypt(ct)).hexdigest()}
    r = leg(keys, "--dry-grpo-adapter", str(ct))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert f"GRPO checkpoint grpo-gemma-4-e4b-gov step {STEP} held to its sha256 and opened" in r.stdout
    assert "GRPO grpo-gemma-4-e4b-gov step 3 on it, merged into the base weights" in r.stdout
    record = json.loads(keys.decrypt(out / "record.json.age"))
    sft_plain = hashlib.sha256(keys.decrypt(out / "dry-adapter.age")).hexdigest()
    assert record["adapter"]["grpo"] == want and record["adapter"]["merged"] is True
    assert record["adapter"]["plaintext_sha256"] == sft_plain
    assert list(record["conditions"]) == ["tools-grpo"] and record["conditions"]["tools-grpo"]["complete"]
    meta, *items = rows(keys, out / "transcript-tools-grpo.jsonl.age")
    assert len(items) == 6 and meta["adapter"]["grpo"] == want
    assert meta["adapter_sha256"] == want["plaintext_sha256"]
    summary = json.loads(keys.decrypt(out / "summary.json.age"))
    assert summary[0]["meta"]["adapter"]["grpo"] == want
    report = keys.decrypt(out / "REPORT.md.age").decode()
    assert "## Adapters" in report and f"- grpo: run `grpo-gemma-4-e4b-gov`, step {STEP}" in report
    assert want["ciphertext_sha256"] in report and want["plaintext_sha256"] in report and sft_plain in report
    # The same tree with a GRPO state one tensor short: refused when the adapter condition loads it.
    shutil.rmtree(out)
    vault = keys.vault(out)
    try:
        bad = grpo_checkpoint(vault, sft, grpo, edit=lambda s: s["adapter"].pop(sorted(s["adapter"])[0]), name="bad")
    finally:
        vault.close()
    r = leg(keys, "--dry-grpo-adapter", str(bad))
    assert r.returncode == eval_job.KEY_EXIT, r.stdout[-3000:] + r.stderr[-3000:]
    assert "(1 missing, 0 unexpected) (refuse:eval-adapter)" in r.stderr
    assert not list(out.glob("transcript-*")) and not list(out.glob("part-*"))
