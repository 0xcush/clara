"""R6: refuse to run while a code assistant could read the repo, unless the operator passes
--assistant-disabled-confirmed; that flag is the only override and it is logged.
Procedural, not a technical guarantee (THREAT_MODEL.md)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import assistant
import bella_testlib as lib

FAKE_OVERRIDES = {"BELLA_ASSISTANT_DISABLED_CONFIRMED": "1", "ASSISTANT_DISABLED_CONFIRMED": "1",
                  "CLARA_ASSISTANT_OK": "yes", "BELLA_ASSISTANT_CHECK": "0"}


def plant_jupyter_ai(tmp_path: Path) -> dict:
    cfg = tmp_path / "jcfg" / "jupyter_server_config.d"
    cfg.mkdir(parents=True)
    (cfg / "jupyter_ai.json").write_text(json.dumps({"ServerApp": {"jpserver_extensions": {"jupyter_ai": True}}}))
    return {"JUPYTER_CONFIG_PATH": str(tmp_path / "jcfg")}


def commands_log(keys) -> str:
    p = keys.root / "out" / "commands.log.age"
    return keys.decrypt(p).decode() if p.exists() else ""


@pytest.mark.contract
def test_assistant_override_flag_is_logged_via_run_sh(keys, tmp_path):
    env = lib.make_env(keys, **plant_jupyter_ai(tmp_path))
    r = lib.run_sh(env, "report", "--dry-run")
    assert r.returncode == 4 and "jupyter_ai" in r.stderr, r.stderr
    assert "refusing" in commands_log(keys)
    # No environment variable stands in for the flag.
    r = lib.run_sh({**env, **FAKE_OVERRIDES}, "report", "--dry-run")
    assert r.returncode == 4
    # A real run needs the flag even when nothing is detected (real-run env: no recipient override).
    script, clean, _ = lib.real_run(keys, tmp_path / "real")
    r = lib.run_sh(clean, "report", script=script)
    assert r.returncode == 4 and "--assistant-disabled-confirmed" in r.stderr, r.stderr
    # The flag lets it through and lands in the encrypted commands.log.
    r = lib.run_sh(env, "report", "--dry-run", "--assistant-disabled-confirmed")
    assert r.returncode == 0, r.stdout + r.stderr
    log = commands_log(keys)
    assert "operator confirmed disabled (--assistant-disabled-confirmed)" in log and "jupyter_ai" in log
    assert (keys.root / "out" / "report.md.age").exists()


@pytest.mark.contract
def test_assistant_override_is_flag_and_logged(keys, tmp_path):
    # Same contract through the notebook launcher.
    env = lib.make_env(keys, **plant_jupyter_ai(tmp_path), **FAKE_OVERRIDES)
    cmd = [sys.executable, str(lib.BELLA / "launch.py"), "report", "--dry-run"]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=lib.T(300))
    assert r.returncode == 4 and "refusing" in r.stderr
    assert not (keys.root / "out" / "report.md.age").exists()
    r = subprocess.run([*cmd, "--assistant-disabled-confirmed"], env=env, capture_output=True, text=True,
                       timeout=lib.T(300))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "run: report finished" in r.stdout  # run.sh's output relayed into the cell
    assert "operator confirmed disabled (--assistant-disabled-confirmed)" in commands_log(keys)
    src = (lib.BELLA / "assistant.py").read_text()
    assert "os.environ.get(" not in src.split("def decide")[1]  # decide() reads no environment


def test_detects_lab_extension_package_and_env(tmp_path, monkeypatch):
    lab = tmp_path / "jdata" / "labextensions" / "@jupyter-ai"
    (lab / "core").mkdir(parents=True)
    monkeypatch.setenv("JUPYTER_PATH", str(tmp_path / "jdata"))
    monkeypatch.setenv("ARIA_ENDPOINT", "x")
    hits = assistant.detect()
    assert any("lab extension @jupyter-ai/core" in h for h in hits)
    assert any("ARIA_ENDPOINT" in h for h in hits)
    assert not assistant.NAME_RE.search("variable") and not assistant.NAME_RE.search("aria2")


def test_decide_table():
    assert assistant.decide(False, True, [])[0] is True
    assert assistant.decide(False, False, [])[0] is False
    assert assistant.decide(False, True, ["x"])[0] is False
    assert assistant.decide(True, False, ["x"])[0] is True
