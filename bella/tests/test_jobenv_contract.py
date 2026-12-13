"""Cross-module contract: run.sh's BELLA_IMPORT_PINS, node_check's writer and the receipt seal's reader agree.

Each side once tested its own reading of the variable (a file path in one, the job dir in the other), so every receipt
would have said "not measured". This runs the writer and the reader on the value run.sh's own export line produces."""

import json
import os
import re
import subprocess

import bella_testlib as lib

import crypto
import jobenv
import launch_receipt as lr
import node_check

from test_launch_receipt import IMAGE


def runsh_import_pins(shm_root, job) -> str:
    """BELLA_IMPORT_PINS as run.sh's export line evaluates it."""
    m = re.findall(r'^\s*export BELLA_IMPORT_PINS="([^"]+)"\s*$', (lib.BELLA / "run.sh").read_text(), re.M)
    assert len(m) == 1, m
    env = {"PATH": os.environ["PATH"], "BELLA_SHM_ROOT": str(shm_root), "BELLA_JOB": job}
    return subprocess.run(["bash", "-c", f'printf %s "{m[0]}"'], env=env, capture_output=True, text=True,
                          check=True).stdout


def test_both_modules_take_the_contract_from_jobenv():
    assert node_check.IMPORT_PINS == jobenv.IMPORT_PINS_FILE
    assert (lr.PINS_ENV, lr.PINS_FILE) == (jobenv.IMPORT_PINS_ENV, jobenv.IMPORT_PINS_FILE)


def test_node_check_writes_what_the_seal_reads_under_run_sh_env(keys, tmp_path, monkeypatch):
    value = runsh_import_pins(keys.shm, keys.job_name)
    job_dir = keys.job_dir  # a tmpfs dir, as launch.py makes it on the node
    assert value == str(job_dir), "run.sh must export the job dir, not a file in it"
    job_dir.mkdir(mode=0o700, exist_ok=True)
    entries = [{"name": "peft", "version": "0.21.2", "class": "lock", "label": "pinned"},
               {"name": "torch", "version": "2.11.0+cu128", "class": "image", "label": "heuristic / TOFU"},
               {"name": "triton", "version": "3.6.0", "class": "unpinned", "label": "heuristic / TOFU"}]
    written = node_check.write_import_pins({"import_pins": [dict(e, record_sha256="a" * 64) for e in entries]},
                                           {jobenv.IMPORT_PINS_ENV: value})
    assert written == job_dir / jobenv.IMPORT_PINS_FILE
    monkeypatch.setenv(jobenv.IMPORT_PINS_ENV, value)
    vault = crypto.Vault(tmp_path / "out", identity=keys.job, recipients=[keys.operator.to_public(), keys.job.to_public()])
    lr.open_receipt(vault, IMAGE)
    path, _ = lr.seal_receipt(vault, 0)
    got = json.loads(vault.read_text(f"{lr.DIR}/{path.name}"))["import_pins"]
    assert got != "not measured"
    assert [d["name"] for d in got] == ["torch", "triton"]
    assert all(d["label"] == "heuristic / TOFU" for d in got)


def test_the_receipt_reads_the_vault_and_hub_lora_writes_for_the_shipped_config(monkeypatch, tmp_path):
    """lora.main picks its vault from $CLARA_OUT and the config (run.sh passes no --out); the receipt must look in the
    same place for record.json.age and log.jsonl.age, and name the same hub repo and prefix. Once the receipt read
    $CLARA_OUT/lora/ while lora wrote $CLARA_OUT/lora/<job.name>/, and every real receipt would have had no metrics."""
    import inspect

    import lora

    from test_launch_receipt import SHIPPED

    src = inspect.getsource(lora)
    seen = {}

    class Recorder:
        def __init__(self, out):
            seen["out"] = out

        def close(self):
            pass

    monkeypatch.setenv("CLARA_OUT", str(tmp_path))
    monkeypatch.setattr(lora, "Vault", Recorder)
    monkeypatch.setattr(lora, "open_store", lambda args, cfg, token: None)
    monkeypatch.setattr(lora, "run_job", lambda *a: 0)
    assert lora.main(["--config", str(SHIPPED), "--dry-run", "--drill-step", "0"]) == 0
    run = lr.job_run(SHIPPED)
    assert seen["out"] / lora.RECORD == tmp_path / run["record"]
    assert f'vault.write_text("{os.path.basename(run["log"])}"' in src
    assert 'prefix = f"runs/{job}/"' in src and run["hub"]["prefix"] == "runs/lora-gemma-2-2b-dolly/"
    assert 'spec = cfg["checkpoint"]["hub_repo"]' in src
    assert lr.job_run(SHIPPED, "file:///x")["hub"]["repo"] == "file:///x"
