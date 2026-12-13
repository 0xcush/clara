"""run.sh keeps the unpacked bundle after every real run, a finished epoch (exit 0) included (F12: the Stop steps
run crypto.py and preflight.py from it; the testbed guide's last Stop step removes it), and every launch, a resume included,
verifies it against BUNDLE.json before sourcing anything. The lora stage here is a stub that exits with the code the
test sets."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

import bella_testlib as lib
from test_runsh_gate import probe_bundle

STUB = """LONG_JOB = False
import sys
from pathlib import Path

sys.exit(int((Path(__file__).parent / "stub_rc.txt").read_text()))
"""


def stub_lora(bundle, rc):
    (bundle / "lora_smoke.py").write_text(STUB)
    (bundle / "node_check.py").write_text("import sys\n\nsys.exit(0)\n")
    (bundle / "stub_rc.txt").write_text(f"{rc}\n")
    lib.stamp_bundle(bundle)


def stop_steps(keys, env, bundle) -> tuple[subprocess.CompletedProcess, subprocess.CompletedProcess]:
    """the testbed guide Stop 22 (wipe-job) and 24 (preflight --after-wipe), run from the kept bundle as the testbed guide writes them."""
    venv_py = str(Path(env["CLARA_VENV"]) / "bin" / "python")
    # The cell's environment: no CLARA_OUT (the test's own; a real run writes to ~/.cache/clara/out).
    e = {k: v for k, v in env.items() if k != "CLARA_OUT"} | {"BELLA_JOB": keys.job_name}
    s22 = subprocess.run([sys.executable, "-I", "-B", str(bundle / "crypto.py"), "wipe-job"], env=e,
                         capture_output=True, text=True, timeout=lib.T(120))
    s24 = subprocess.run([venv_py, "-B", str(bundle / "preflight.py"), "--after-wipe"], env=e,
                         capture_output=True, text=True, timeout=lib.T(300))
    return s22, s24


def test_epoch_end_keeps_the_bundle_and_stop_22_and_24_run_from_it(keys, tmp_path):
    """F12: run.sh removed the bundle after a finished epoch, and Stop 22 and 24 then found no crypto.py
    or preflight.py. The bundle stays, and both Stop steps pass on it: wipe-job exits 0 and the after-wipe check
    reports 0 problems with the bundle present (it holds the bundle to BUNDLE.json's hashes)."""
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    stub_lora(bundle, 0)
    r = lib.run_sh(env, "lora", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (bundle / "BUNDLE.json").is_file() and (bundle / "crypto.py").is_file()
    assert keys.cache.exists()
    s22, s24 = stop_steps(keys, env, bundle)
    assert s22.returncode == 0, s22.stdout + s22.stderr
    assert s24.returncode == 0 and "preflight: 0 problems" in s24.stdout, s24.stdout + s24.stderr


def test_stop_22_and_24_refuse_a_tampered_kept_bundle_and_run_nothing(keys, tmp_path):
    """Each Stop step holds the kept bundle to BUNDLE.json (gate.py's check) before it runs: a changed file refuses
    with bundle-mismatch, wipe-job leaves the job dir as it was and the after-wipe check prints no result."""
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    stub_lora(bundle, 0)
    assert lib.run_sh(env, "lora", "--assistant-disabled-confirmed", script=script).returncode == 0
    with open(bundle / "README.md", "a") as fh:
        fh.write("changed after the run\n")
    job_dir = keys.shm / f"clara-{keys.job_name}"
    job_dir.mkdir(mode=0o700, exist_ok=True)
    s22, s24 = stop_steps(keys, env, bundle)
    for r, who in ((s22, "crypto: wipe-job"), (s24, "preflight: after-wipe")):
        assert r.returncode == 3, r.stdout + r.stderr
        assert f"{who}: the kept bundle differs from its BUNDLE.json" in r.stderr and \
            r.stderr.rstrip().endswith("nothing ran (refuse:bundle-mismatch)"), r.stderr
    assert job_dir.is_dir()  # nothing wiped
    assert "problems" not in s24.stdout, s24.stdout


def test_chunk_end_keeps_the_bundle_and_the_resume_reverifies_it(keys, tmp_path):
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    stub_lora(bundle, 75)
    r = lib.run_sh(env, "lora", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 75, r.stdout + r.stderr
    assert (bundle / "BUNDLE.json").is_file() and (bundle / "run.sh").is_file()
    # The resume checks the kept tree first: a file changed since the cut stops it before any stage.
    (bundle / "stub_rc.txt").write_text("0\n")
    r = lib.run_sh(env, "lora", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "contract suite" not in r.stderr and bundle.exists()
    lib.stamp_bundle(bundle)
    r = lib.run_sh(env, "lora", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 0, r.stdout + r.stderr
    assert bundle.exists()


def test_other_stage_or_uncut_tree_keeps_the_bundle(keys, tmp_path):
    """A report that exits 0 keeps the cut bundle, as every run does. (An uncut tree has no BUNDLE.json; a real run of
    one stops at verify-bundle first.)"""
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    stub_lora(bundle, 0)
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    assert bundle.exists(), r.stdout + r.stderr
    assert "BUNDLE.json" not in [p.name for p in lib.BELLA.iterdir()]


def test_resume_after_a_kill_wipes_the_killed_runs_plaintext_scratch(keys, tmp_path):
    """A SIGKILL runs no trap, so plaintext scratch stays in the job's tmpfs dir (RAM, never synced)
    until the next run of the same job, which reuses that dir and wipes it at exit, 75 included."""
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    stub_lora(bundle, 75)
    scratch = keys.shm / f"clara-{keys.job_name}"
    scratch.mkdir(mode=0o700, exist_ok=True)
    (scratch / "adapter-step-150.safetensors").write_bytes(b"plaintext left by a killed run")
    r = lib.run_sh(env, "lora", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 75, r.stdout + r.stderr
    assert not scratch.exists()
    assert bundle.exists()


def plant_secret_in_exit_row(bundle, code):
    """The seal records the README exit-table row for the job's code; a key-shaped string there (built at test time)
    makes only the seal refuse, not the open."""
    readme = bundle / "jobs" / "README.md"
    tok = "hf_" + "Zx8" * 12
    lines = readme.read_text().splitlines()
    i = next(i for i, ln in enumerate(lines) if ln.startswith(f"| {code} |"))
    lines[i] = f"| {code} | planted {tok} | stop |"
    readme.write_text("\n".join(lines) + "\n")
    lib.stamp_bundle(bundle)


@pytest.mark.parametrize("job_rc, want", [(75, 75), (0, 11)], ids=["failing-job-keeps-75", "ok-job-becomes-11"])
def test_a_refused_seal_never_hides_the_jobs_exit_code(keys, tmp_path, job_rc, want):
    """A failed seal is logged and the job's own code kept; only a job that succeeded turns into 11."""
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    stub_lora(bundle, job_rc)
    plant_secret_in_exit_row(bundle, job_rc)
    r = lib.run_sh(env, "lora", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == want, r.stdout + r.stderr
    assert f"launch receipt not sealed (exit 11); job exit {job_rc} kept" in r.stderr
    assert "Zx8Zx8" not in r.stdout + r.stderr


def test_a_sealed_receipt_prints_its_public_line(keys, tmp_path):
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    stub_lora(bundle, 75)
    r = lib.run_sh(env, "lora", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 75, r.stdout + r.stderr
    assert re.search(r"bella: receipt sha256 [0-9a-f]{64} key [0-9a-f]{16} exit 75 sealed", r.stdout), r.stdout
    assert list((keys.real_out / "receipts").glob("*.json.age"))


@pytest.mark.parametrize("suite_ok, want", [(False, 3), (True, None)])
def test_a_bad_job_config_exits_through_the_gate_or_lora_never_through_the_receipt(keys, tmp_path, suite_ok, want):
    """The receipt opens before the contract gate, so a receipt change could mask it (it once turned a config it could
    not parse into exit 11 ahead of the gate). A bad config must still reach the gate's 3, and past a passing gate
    lora's own code (stubbed here as lora.CONFIG_EXIT, what lora.py returns for a config it cannot load); the
    receipt only notes the config and opens and seals as usual."""
    cfg = tmp_path / "bad.toml"
    cfg.write_text("rank = 8\n")
    import lora

    want = want or lora.CONFIG_EXIT
    script, env, bundle = probe_bundle(keys, tmp_path, ok=suite_ok)
    stub_lora(bundle, lora.CONFIG_EXIT)
    r = lib.run_sh(env, "lora", "--config", str(cfg), "--assistant-disabled-confirmed", script=script)
    assert r.returncode == want, r.stdout + r.stderr
    assert "launch receipt not opened" not in r.stderr and "launch receipt not sealed" not in r.stderr, r.stderr
    assert "no run record or hub recorded" in r.stderr, r.stderr
    assert re.search(rf"bella: receipt sha256 [0-9a-f]{{64}} key [0-9a-f]{{16}} exit {want} sealed", r.stdout), r.stdout


RECEIPT_STUB = """import sys
from pathlib import Path

rc = int((Path(__file__).parent / "receipt_rc.txt").read_text())
sys.exit(rc if len(sys.argv) > 1 and sys.argv[1] == "open" else 0)
"""


def stub_receipt(bundle, rc):
    (bundle / "launch_receipt.py").write_text(RECEIPT_STUB)
    (bundle / "receipt_rc.txt").write_text(f"{rc}\n")
    lib.stamp_bundle(bundle)


@pytest.mark.parametrize("open_rc, want, line", [
    (8, 8, "run: launch receipt not opened: the job keys did not load (exit 8) (refuse:receipt-keys)"),
    (11, 11, "run: launch receipt not opened: it would hold a secret (exit 11) (refuse:receipt)"),
    (3, 11, "run: launch receipt not opened (exit 3) (refuse:receipt)"),
], ids=["keys-8", "secret-11", "other-3"])
def test_an_unopened_receipt_exits_with_the_cause(keys, tmp_path, open_rc, want, line):
    """open's 11 is only the secret refusal and 8 is a key or crypto fault. Any other non-zero from launch_receipt.py
    is still 11, and that line names the code it returned."""
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    stub_lora(bundle, 0)
    stub_receipt(bundle, open_rc)
    r = lib.run_sh(env, "lora", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == want, r.stdout + r.stderr
    assert line in r.stderr.splitlines(), r.stderr
