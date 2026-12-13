"""lora.py drills that run no checkpoint store: a run record from another config, the shipped config's
end-to-end SIGTERM drill, and a chunk end under a chunked loss. The store and record resume paths are
in test_lora_resume.py."""

import hashlib
import re
import subprocess
import sys

import torch

import bella_testlib as lib
from test_lora_resume import SHIPPED, killed_at_12, losses, run_cfg, run_record, small_config


def test_resume_refuses_record_from_another_config(keys, tmp_path):
    cfg, out, env = killed_at_12(keys, tmp_path)
    other = small_config(tmp_path / "other.toml", lr="3e-4")
    r = run_cfg(env, other, out, "--drill-step", "0")
    assert r.returncode == 2 and "another config" in r.stderr, r.stdout + r.stderr


# Not in the node gate: about two minutes of CPU before every chunk. The small-config drills in
# test_lora_resume.py cover the same SIGTERM, resume and bit-identity paths there. The timeout leaves room for a loaded
# shared box: the drill takes about 110 s idle and overran 300 s at load average 33 on 16 cores.
def test_resume_shipped_config_dry_run_sigterm_at_150_to_epoch_end(keys, tmp_path):
    """The end-to-end drill of the shipped config: SIGTERM at step 150, resume to the epoch's end."""
    out = tmp_path / "out"
    r = run_cfg(lib.make_env(keys), SHIPPED, out, timeout=900)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "checkpoint step-000150.age written" in r.stdout and "exit 143" in r.stdout
    assert "resumed from step 150 " in r.stdout and "lora: done, 180 steps" in r.stdout
    assert [x["step"] for x in lib.read_log(keys, out)] == list(range(1, 181))
    rec = run_record(keys, out)
    assert {"config", "model", "data", "split", "seeds", "code", "sessions", "checkpoints"} <= set(rec)
    assert rec["config"]["sha256"] == hashlib.sha256(SHIPPED.read_bytes()).hexdigest()
    assert len(rec["split"]["eval_ids"]) == 320 and len(rec["split"]["train_ids"]) == 2880
    assert not set(rec["split"]["eval_ids"]) & set(rec["split"]["train_ids"])
    assert all(len(c["sha256"]) == 64 for c in rec["checkpoints"].values())
    for name in ("summary.json.age", "log.jsonl.age", "record.json.age"):
        assert (out / name).read_bytes().startswith(b"age-encryption.org/v1\n")
    assert sorted(p.name for p in (out / "adapter").iterdir())
    assert not [p for p in out.rglob("*") if p.is_file() and p.suffix != ".age"]

    # --dry-steps 4 (run.sh passes it for checks with a time budget): the same drill, shorter. Every stage line is the
    # default's but for its numbers; the kill and checkpoint after step 2, the resume from it, steps 1-4 logged once.
    short = tmp_path / "short"
    s = run_cfg(lib.make_env(keys), SHIPPED, short, "--dry-steps", "4", timeout=300)
    assert s.returncode == 0, s.stdout + s.stderr
    assert "checkpoint step-000002.age written" in s.stdout and "resumed from step 2 (step-000002.age)" in s.stdout
    assert "lora: done, 4 steps" in s.stdout
    assert [x["step"] for x in lib.read_log(keys, short)] == [1, 2, 3, 4]
    assert stage_lines(s.stdout + s.stderr) == stage_lines(r.stdout + r.stderr), \
        stage_lines(s.stdout + s.stderr) ^ stage_lines(r.stdout + r.stderr)
    assert run_record(keys, short)["sessions"][-1]["resumed_from"] == 2
    real = subprocess.run([sys.executable, str(lib.BELLA / "lora.py"), "--config", str(SHIPPED), "--dry-steps", "4"],
                          env=lib.make_env(keys), capture_output=True, text=True, timeout=lib.T(120))
    assert real.returncode == 2 and "dry-run options" in real.stderr


def stage_lines(text: str) -> set[str]:
    """A run's stage lines with every number blanked; the per-step progress lines, whose count is the step count,
    left out."""
    out = set()
    for ln in text.splitlines():
        if not ln.startswith(("lora:", "hub:")) or re.match(r"lora: step \d+/\d+ ", ln):
            continue
        out.add(re.sub(r"\d+(?:[.,]\d+)*", "#", ln))
    return out


def final_adapter(keys, out, step):
    return lib.read_ckpt(keys, out / "ckpt" / f"step-{step:06d}.age")["adapter"]


def test_resume_across_a_chunk_end_with_a_chunked_loss_gives_the_uninterrupted_parameters(keys, tmp_path):
    """loss_chunk_tokens below the sequence length (several chunks per micro-batch): a 0-min chunk (exit 75 after
    step 1) and the rerun end on the adapter an uninterrupted run trains, every tensor bit for bit, and the same
    per-step losses."""
    cfg = small_config(tmp_path / "chunked.toml", records=160)  # 16 held out, 144 // 16 = 9 steps: three short runs
    cfg.write_text(cfg.read_text().replace("cublas_workspace_config = \":4096:8\"\n",
                                           "cublas_workspace_config = \":4096:8\"\nloss_chunk_tokens = 7\n", 1))
    assert lora_config(cfg)["train"]["loss_chunk_tokens"] == 7
    env = lib.make_env(keys)
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    r = run_cfg(env, cfg, whole, "--drill-step", "0")
    assert r.returncode == 0 and "resumed" not in r.stdout, r.stdout + r.stderr
    r = run_cfg(env, cfg, parts, "--drill-step", "0", "--max-minutes", "0")
    assert r.returncode == 75 and "chunk of 0 min done at step 1" in r.stdout, r.stdout + r.stderr
    r = run_cfg(env, cfg, parts, "--drill-step", "0")
    assert r.returncode == 0 and "resumed from step 1 " in r.stdout, r.stdout + r.stderr
    a, b = final_adapter(keys, whole, 9), final_adapter(keys, parts, 9)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert losses(keys, parts) == losses(keys, whole)
    assert run_record(keys, whole)["eval_after"] == run_record(keys, parts)["eval_after"]


def lora_config(path):
    import lora

    return lora.load_config(path)
