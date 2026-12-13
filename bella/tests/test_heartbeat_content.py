"""Heartbeat and progress content: a config job's output lines carry step,
loss, tok/s and elapsed time or a fixed message, never a path, sample text or token material. The
drill runs with a planted credential, planted sample text and a path-shaped SLURM_JOB_ID."""

import json
import re
import secrets

import pytest

import bella_testlib as lib
import heartbeat
from test_lora_resume import cfg_cmd, small_config

ALLOWED_SLASH = re.compile(r"\b\d+/\d+\b|\btok/s\b")


def planted_records(path, marker, n=480):
    with open(path, "w") as fh:
        for i in range(n):
            fh.write(json.dumps({"instruction": f"{marker} item {i}: what is {i} plus one?", "context": marker,
                                 "response": f"{i + 1} {marker}"}) + "\n")
    return path


@pytest.mark.contract
def test_heartbeat_content_no_path_sample_text_or_token(keys, tmp_path):
    s = "hf_" + secrets.token_hex(20)
    marker = "PlantedSample" + secrets.token_hex(6)
    data = planted_records(tmp_path / "planted.jsonl", marker)
    out, hubdir = tmp_path / "out", tmp_path / "dirhub"
    env = {**lib.make_env(keys), "HF_TOKEN": s, "SLURM_JOB_ID": str(tmp_path / "job")}
    cmd = cfg_cmd(small_config(tmp_path / "c.toml"), out, "--dry-data", str(data), "--hub", f"file://{hubdir}",
                  "--heartbeat-interval", "1", "--throttle", "0.05")
    live = lib.Live(cmd, env)
    assert live.finish(timeout=300) == 0, live.text()
    lines = [ln for _, ln in live.lines]
    assert any(ln.startswith("hb lora ") for ln in lines) and any(ln.startswith("lora: step ") for ln in lines)
    assert "resumed from step 12 " in live.text() and list(hubdir.rglob("step-*.age"))
    dirs = [str(p) for p in (tmp_path, out, hubdir, keys.shm, keys.root, lib.BELLA)]
    for ln in lines:
        assert s not in ln and s[3:13] not in ln, ln
        assert marker not in ln and marker[len("PlantedSample"):] not in ln, ln
        assert not any(d in ln for d in dirs), ln
        assert "/" not in ALLOWED_SLASH.sub("", ln), ln
        if ln.startswith(("hb ", "lora: step ")):
            assert heartbeat.PROGRESS_RE.fullmatch(ln), ln
            assert "job=none" in ln or not ln.startswith("hb ")
    # The planted records were trained on, all 27 steps of them.
    assert len(lib.read_log(keys, out)) == 27


def test_heartbeat_job_field_is_numeric_or_none(monkeypatch):
    for value, want in [("12345", "12345"), ("../etc/x", "none"), ("hf_abc", "none"), ("", "none")]:
        monkeypatch.setenv("SLURM_JOB_ID", value)
        assert heartbeat.job_id() == want


FULL = "hub: upload of {} refused: repo storage full; checkpoints stay local-only until space is freed"


@pytest.mark.contract
def test_the_storage_full_line_is_a_progress_line_for_uploaded_names_only():
    """lora.py and eval_job.py say a full repo once; the cell shows it while the job runs. Only the file name varies,
    an encrypted upload's, so no path or free text reaches the pushed notebook."""
    for name in ("step-000010.age", "record.json.age", "part-gov-v3-000040.age", "transcript-sdpa.jsonl.age",
                 "REPORT.md.age"):
        assert heartbeat.PROGRESS_RE.fullmatch(FULL.format(name)), name
    for name in ("runs/x/step-000010.age", "step-000010", "st\u00e9p-000010.age", "x" * 81 + ".age", "a b.age"):
        assert not heartbeat.PROGRESS_RE.fullmatch(FULL.format(name)), name
    assert not heartbeat.PROGRESS_RE.fullmatch(FULL.format("step-000010.age") + " (400)")
