"""The hub credential of a config job: read once, gone from os.environ, from the process's initial
environment block and from every child's environment; in memory for the store only. Its value
appears in no output line, log, record field, file or exception text, even when the hub's own
exception text quotes it. A malformed value exits 5 before anything runs."""

import secrets
import subprocess
import sys

import pytest

import bella_testlib as lib
from test_lora_resume import cfg_cmd, fake_hf_calls, fake_hf_env, fake_hf_files, run_cfg, small_config

CHECK = """
import os, subprocess, sys
sys.path.insert(0, sys.argv[1])
import hub
v = os.environ["HF_TOKEN"]
got = hub.take_token("HF_TOKEN")
child = subprocess.run(["env"], capture_output=True, text=True).stdout
with open("/proc/self/environ", "rb") as fh:
    block = fh.read()
print(got == v, "HF_TOKEN" in os.environ, "HUGGING_FACE_HUB_TOKEN" in os.environ, v in child, v.encode() in block)
"""


def hf_secret():
    return "hf_" + secrets.token_hex(20)


@pytest.mark.contract
def test_token_take_clears_environ_initial_block_and_children(tmp_path):
    s = hf_secret()
    env = {"PATH": "/usr/bin:/bin", "HF_TOKEN": s, "HUGGING_FACE_HUB_TOKEN": s}
    r = subprocess.run([sys.executable, "-c", CHECK, str(lib.BELLA)], env=env, capture_output=True, text=True,
                       timeout=lib.T(60))
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["True", "False", "False", "False", "False"]


@pytest.mark.contract
@pytest.mark.parametrize("mode", ["ok", "403"])
def test_token_in_no_output_file_record_or_child_env(keys, tmp_path, mode):
    s = hf_secret()
    env = fake_hf_env(lib.make_env(keys), tmp_path, mode, secret=s)
    out = tmp_path / "out"
    live = lib.Live(cfg_cmd(small_config(tmp_path / "c.toml"), out, "--hub", "futuros/clara"), env, watch=True)
    rc = live.finish(timeout=300)
    assert rc == (0 if mode == "ok" else 14), live.text()  # 403: the final checkpoint never reached the store
    text = live.text()
    assert s not in text and s[3:] not in text
    if mode == "403":
        assert "hub: upload skipped (403)" in text  # the fake's exception text quoted the value
    calls = fake_hf_calls(tmp_path)
    assert calls and all(c["match"] and not c["in_environ"] and not c["in_child_env"] for c in calls)
    # Every process the job started, and the job itself after the scrub: no value in its environment.
    assert live.watch.environ and not [pid for pid, e in live.watch.environ.items() if s.encode() in e]
    files = [p for p in tmp_path.rglob("*") if p.is_file() and p.name != "sitecustomize.py"]
    assert out / "record.json.age" in files and out / "log.jsonl.age" in files
    assert lib.leaks([s, s[3:]], [], [], files, keys) == []
    if mode == "ok":
        assert fake_hf_files(tmp_path)


@pytest.mark.contract
@pytest.mark.parametrize("value", ["hf_with space0000", "hf_tab\there0000", "x"])
def test_token_malformed_exits_5_before_anything(keys, tmp_path, value):
    out = tmp_path / "out"
    r = run_cfg({**lib.make_env(keys), "HF_TOKEN": value}, small_config(tmp_path / "c.toml"), out)
    assert r.returncode == 5 and "HF_TOKEN is malformed" in r.stderr, r.stdout + r.stderr
    assert value not in r.stdout + r.stderr and not out.exists()
