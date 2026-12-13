"""R3: jobs run in chunks shorter than the idle cull and resume bit for bit after a chunk end or a
kill at any point: same step, RNG (python, numpy, torch), optimizer, scheduler and data position."""

import os
import re
import signal
import subprocess
import time

import pytest
import torch

import bella_testlib as lib
import lora_smoke
# test_sigterm's forkserver: torch and transformers imported once, each dry LoRA a fork that still runs
# lora_smoke.main, so its checkpoints, chunk exits and resume are the real ones. run.sh below stays a real exec.
from test_sigterm import _LoraLive, _run_lora


@pytest.mark.contract
def test_chunk_resume_exact(keys, tmp_path, baseline):
    assert lora_smoke.MAX_MINUTES <= 40
    assert re.search(r"\bmax_minutes=40\b", (lib.BELLA / "run.sh").read_text())
    out, env = tmp_path / "lora", lib.make_env(keys)
    codes = []
    # One chunk killed hard (SIGKILL, no handler), then chunks of 4.8 s wall each (load included). The forked chunks
    # skip the ~20 s of imports, so at --throttle 0.3 the 8 remaining steps (2.4 s) would fit in one chunk and no
    # boundary would happen; --throttle 1.0 makes them about 8 s, above the 4.8 s chunk on any host speed.
    live = _LoraLive(lib.lora_cmd(out, "--throttle", "0.3"), env)
    live.wait_for(r"checkpoint step-000004\.age")
    live.proc.send_signal(signal.SIGKILL)
    codes.append(live.finish())
    for _ in range(16):
        r = _run_lora(env, out, "--throttle", "1.0", "--max-minutes", "0.08")
        codes.append(r.returncode)
        assert r.returncode in (0, lora_smoke.CHUNK_EXIT), r.stdout + r.stderr
        if r.returncode == 0:
            break
    assert codes[0] == -signal.SIGKILL and codes[-1] == 0
    assert lora_smoke.CHUNK_EXIT in codes, codes  # at least one chunk boundary on the way

    final = lib.read_ckpt(keys, lib.ckpts(out)[-1])
    assert final["step"] == lib.STEPS and len(final["meta"]["resumed_from"]) == len(codes) - 1
    assert final["adapter"].keys() == baseline["adapter"].keys()
    for name, t in baseline["adapter"].items():
        assert torch.equal(final["adapter"][name], t), name
    assert [rec["loss"] for rec in lib.read_log(keys, out)] == baseline["losses"]


@pytest.mark.contract
def test_stale_temp_with_live_pid_does_not_block_resume(keys, tmp_path):
    """A temp named after a live pid of another process group (a pid reused across sessions) is
    stale: the sweep removes it, preflight agrees, and run.sh resumes."""
    import crypto

    env = lib.make_env(keys)
    out = keys.root / "out" / "lora"
    r = _run_lora(env, out, "--kill-at-step", "4")
    assert r.returncode == 143 and [p.name for p in lib.ckpts(out)] == ["step-000004.age"], r.stdout + r.stderr
    other = subprocess.Popen(["sleep", "120"], start_new_session=True)
    try:
        temp = out / "ckpt" / f".step-000008.age.tmp-{other.pid}"
        temp.write_bytes(crypto.AGE_MAGIC + b"half")
        assert crypto.temp_is_stale(temp)
        mine = out / "ckpt" / f".step-000009.age.tmp-{os.getpid()}"
        mine.write_bytes(b"x")
        assert not crypto.temp_is_stale(mine)
        os.utime(mine, (time.time() - crypto.STALE_TEMP_S - 5,) * 2)
        assert crypto.temp_is_stale(mine)  # too old, whoever owns the pid
        mine.unlink()
        r = lib.run_sh(env, "lora", "--dry-run", lib.ASSISTANT_OFF)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "resumed from step 4 " in r.stdout and not temp.exists()
    finally:
        other.kill()
        other.wait()
