"""lora_smoke.py resume paths beyond R2/R3: SIGKILL between checkpoints, a checkpoint from another
config, optimizer state placement, the python and numpy RNG states."""

import signal

import pytest
import torch

import bella_testlib as lib
import lora_smoke


def test_sigkill_resumes_from_last_periodic_checkpoint(keys, tmp_path, baseline):
    out, env = tmp_path / "lora", lib.make_env(keys)
    live = lib.Live(lib.lora_cmd(out, "--throttle", "0.4"), env)
    live.wait_for(r"checkpoint step-000004\.age")
    live.proc.send_signal(signal.SIGKILL)
    assert live.finish() == -signal.SIGKILL
    last = lib.ckpts(out)[-1]
    assert last.name == "step-000004.age"
    assert not [p for p in out.rglob("*") if p.is_file() and p.suffix != ".age"]  # no plaintext left behind
    r = lib.run_lora(env, out)
    assert r.returncode == 0, r.stderr
    assert "resumed from step 4 " in r.stdout
    # Steps after the checkpoint were redone, not duplicated, and match the uninterrupted run.
    log = lib.read_log(keys, out)
    assert [rec["step"] for rec in log] == list(range(1, lib.STEPS + 1))
    assert [rec["loss"] for rec in log] == baseline["losses"]


def test_refuses_checkpoint_from_other_config(keys, tmp_path):
    out, env = tmp_path / "lora", lib.make_env(keys)
    assert lib.run_lora(env, out, "--kill-at-step", "2").returncode == 143
    r = lib.run_lora(env, out, "--seq-len", "32")
    assert r.returncode == 2 and "was written with" in r.stderr


@pytest.mark.parametrize("torch_casts", [True, False], ids=["torch-cast", "no-torch-cast"])
def test_optimizer_state_follows_param_device(keys, tmp_path, monkeypatch, torch_casts):
    # A real checkpoint loads onto the CPU; the resumed params live elsewhere ('meta' stands in for
    # CUDA here). Without torch's own cast, the helper alone must move the state.
    out = tmp_path / "lora"
    assert lib.run_lora(lib.make_env(keys), out, "--kill-at-step", "4").returncode == 143
    st = lib.read_ckpt(keys, out / "ckpt" / "step-000004.age")
    if not torch_casts:
        monkeypatch.setattr(torch.optim.Optimizer, "_process_value_according_to_param_policy",
                            staticmethod(lambda param, value, *a, **k: value))
    params = [torch.nn.Parameter(torch.empty_like(t, device="meta")) for t in st["adapter"].values()]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0)
    lora_smoke.load_optimizer_state(opt, st["optimizer"])
    assert len(opt.state) == len(params)
    for p in params:
        state = opt.state[p]
        assert state["exp_avg"].device == p.device and state["exp_avg_sq"].device == p.device
        assert state["step"].device.type == "cpu"  # where Adam keeps it when not capturable/fused


def test_python_and_numpy_rng_restored(keys, tmp_path):
    """A checkpoint carries the python and numpy RNG states and resume puts them back: draws after
    a restore repeat the draws the uninterrupted job would have made. Fails if either is dropped
    from rng_state() or set_rng_state()."""
    import random

    import numpy as np

    out = tmp_path / "lora"
    assert lib.run_lora(lib.make_env(keys), out, "--kill-at-step", "6").returncode == 143
    st = lib.read_ckpt(keys, out / "ckpt" / "step-000006.age")
    assert {"python", "numpy", "torch"} <= set(st["rng"])

    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    saved = lora_smoke.rng_state()
    want = (random.random(), np.random.rand(3).tolist(), torch.rand(3).tolist())
    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    lora_smoke.set_rng_state(saved)
    assert (random.random(), np.random.rand(3).tolist(), torch.rand(3).tolist()) == want

    # The checkpoint's own states round-trip the same way.
    lora_smoke.set_rng_state(st["rng"])
    assert random.getstate() == st["rng"]["python"]
    got = np.random.get_state()
    assert got[0] == st["rng"]["numpy"][0] and np.array_equal(got[1], st["rng"]["numpy"][1])
    assert got[2:] == st["rng"]["numpy"][2:]
