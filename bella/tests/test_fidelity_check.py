"""operator-side checker for a decrypted integer-replay fidelity run (tools/fidelity_check.py).

Hand-built rows and summary, plus one dry run of fidelity-gemma-4-e4b under throwaway keys.
The dry run needs a checkout (training/tests/fixtures), and skips outside one the way
test_fidelity_job.checkout_only does. Standard library only on the tool side: the dry run
imports the job, which this file does only inside that test.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import bella_testlib as lib

TOOL = lib.BELLA / "tools" / "fidelity_check.py"
COMMIT_A = "sha256:" + "ab" * 32
COMMIT_C = "sha256:" + "cd" * 32

# Two kept rows and one skip. Reply positions are t >= n_prompt - 1.
# a (calibration): n_prompt 3, disagree at t=2 (margin 0.7). c: n_prompt 2, disagree at t=1 (margin 3).
ROWS = [
    {"id": "a", "split": "test-country", "family": "budget", "lang": "es", "n_prompt": 3,
     "tokens": [10, 11, 12, 13, 14], "bf16_argmax": [1, 2, 3, 4, 5], "margin": [0.05, 0.2, 0.7, 1.5, 2.5],
     "int_argmax": {"int-w8-a12": [1, 2, 3, 4, 5], "int-w8-a16": [1, 2, 9, 4, 5]}},
    {"id": "b", "split": "test-year", "family": "budget", "lang": "es", "n_prompt": 8,
     "skipped": "prompt 8 tokens + reply 4 > max_tokens 12"},
    {"id": "c", "split": "test-template", "family": "fiscal", "lang": "en", "n_prompt": 2,
     "tokens": [7, 8, 9, 6], "bf16_argmax": [1, 1, 1, 1], "margin": [0.0, 3.0, 0.15, 0.05],
     "int_argmax": {"int-w8-a12": [1, 1, 1, 1], "int-w8-a16": [1, 0, 1, 1]}},
]
PROBE = {"identical": True, "argmax_equal": True, "tokens": 4, "sides": ["torch-cpu", "numpy"],
         "note": "dry run: the numpy int64 reference stands in for CUDA"}


def _rep(positions: int, disagree: int, buckets: list[tuple[int, int]]) -> dict:
    edges = [(0.0, 0.1), (0.1, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, None)]
    return {"positions": positions, "disagree": disagree,
            "rate": disagree / positions if positions else 0.0,
            "by_margin": [{"margin": [lo, hi], "n": n, "disagree": d, "rate": None if n == 0 else d / n}
                          for (lo, hi), (n, d) in zip(edges, buckets)]}


def _phase(commit: str, saturated: int, activations: int, sites: dict, reports: dict) -> dict:
    return {"weight_bits": 8, "act_bits": 12 if commit is COMMIT_C else 16, "commitment": commit,
            "saturated": saturated, "activations": activations, "saturated_sites": sites, **reports}


# Bucket (n, disagree) at [0, 0.1), [0.1, 0.5), [0.5, 1), [1, 2), [2, inf).
# int-w8-a12 agrees everywhere. int-w8-a16 disagrees at a.t2 and c.t1.
A12 = _phase(COMMIT_C, 1, 15, {"site": 1}, {
    "overall": _rep(9, 0, [(3, 0), (2, 0), (1, 0), (1, 0), (2, 0)]),
    "prompt": _rep(3, 0, [(2, 0), (1, 0), (0, 0), (0, 0), (0, 0)]),
    "reply": _rep(6, 0, [(1, 0), (1, 0), (1, 0), (1, 0), (2, 0)]),
    "excluding_calibration_items": _rep(4, 0, [(2, 0), (1, 0), (0, 0), (0, 0), (1, 0)]),
})
A16 = _phase(COMMIT_A, 6, 140, {"layers.0.attn": 1, "lm_head": 5}, {
    "overall": _rep(9, 2, [(3, 0), (2, 0), (1, 1), (1, 0), (2, 1)]),
    "prompt": _rep(3, 0, [(2, 0), (1, 0), (0, 0), (0, 0), (0, 0)]),
    "reply": _rep(6, 2, [(1, 0), (1, 0), (1, 1), (1, 0), (2, 1)]),
    "excluding_calibration_items": _rep(4, 1, [(2, 0), (1, 0), (0, 0), (0, 0), (1, 1)]),
})
SUMMARY = {
    "items": 3, "items_run": 2,
    "skipped": [{"id": "b", "why": ROWS[1]["skipped"]}],
    "positions": 9, "reply_tokens_generated": 4,
    "calibration": {"ids": ["a"], "tokens": 3, "seconds": 0.1},
    "determinism_probe": PROBE,
    "widths": {"int-w8-a12": A12, "int-w8-a16": A16},
}
RECORD = {"intmodel": {"int-w8-a12": {"weight_bits": 8, "act_bits": 12, "commitment": COMMIT_C},
                       "int-w8-a16": {"weight_bits": 8, "act_bits": 16, "commitment": COMMIT_A}},
          "probe": PROBE, "calibration": {"ids": ["a"]}}
TRANSCRIPTS = {
    "int-w8-a12": [
        {"id": "a", "int_argmax": ROWS[0]["int_argmax"]["int-w8-a12"], "saturated": {"site": 1},
         "activations": 10, "s_prefill": 0.1},
        {"id": "b", "skipped": ROWS[1]["skipped"]},
        {"id": "c", "int_argmax": ROWS[2]["int_argmax"]["int-w8-a12"], "saturated": {},
         "activations": 5, "s_prefill": 0.2},
    ],
    "int-w8-a16": [
        {"id": "a", "int_argmax": ROWS[0]["int_argmax"]["int-w8-a16"],
         "saturated": {"layers.0.attn": 1, "lm_head": 2}, "activations": 100, "s_prefill": 0.1},
        {"id": "b", "skipped": ROWS[1]["skipped"]},
        {"id": "c", "int_argmax": ROWS[2]["int_argmax"]["int-w8-a16"], "saturated": {"lm_head": 3},
         "activations": 40, "s_prefill": 0.2},
    ],
}


def write_run(tmp: Path, rows=None, summary=None, record=None, transcripts=None) -> Path:
    d = tmp / "run"
    d.mkdir()
    rows = ROWS if rows is None else rows
    summary = SUMMARY if summary is None else summary
    record = RECORD if record is None else record
    transcripts = TRANSCRIPTS if transcripts is None else transcripts
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "summary.json").write_text(json.dumps(summary) + "\n")
    (d / "record.json").write_text(json.dumps(record) + "\n")
    if transcripts is not None:
        for name, lines in transcripts.items():
            (d / f"transcript-{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    return d


def run_check(directory: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOL), str(directory), *extra],
                          capture_output=True, text=True, timeout=lib.T(60))


def findings(stdout: str) -> list[str]:
    return [ln for ln in stdout.splitlines() if ln.startswith("finding:")]


def cloned():
    return json.loads(json.dumps({"rows": ROWS, "summary": SUMMARY, "record": RECORD,
                                  "transcripts": TRANSCRIPTS}))


def test_help_names_items():
    r = subprocess.run([sys.executable, str(TOOL), "--help"], capture_output=True, text=True, timeout=lib.T(30))
    assert r.returncode == 0, r.stderr
    assert "--items" in r.stdout


def test_clean_pair_exits_0(tmp_path):
    d = write_run(tmp_path)
    items = tmp_path / "test-country.jsonl"
    # One file holds every split: the item's own split is what the row is held to.
    items.write_text("".join(json.dumps({"id": r["id"], "split": r["split"]}) + "\n" for r in ROWS)
                     + json.dumps({"id": "extra", "split": "test-country"}) + "\n")
    out = tmp_path / "out.json"
    r = run_check(d, "--items", str(items), "--json", str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stderr == ""
    assert r.stdout.splitlines() == [
        "phase int-w8-a12 positions 9 disagree 0 rate 0.000000 reply_rate 0.000000 "
        "saturated 1 commitment cdcdcdcdcdcd",
        "phase int-w8-a16 positions 9 disagree 2 rate 0.222222 reply_rate 0.333333 "
        "saturated 6 commitment abababababab",
        "fidelity_check: ok",
    ]
    got = json.loads(out.read_text())
    assert got["ok"] is True and got["findings"] == [] and [p["phase"] for p in got["phases"]] == [
        "int-w8-a12", "int-w8-a16"]


def test_absent_transcript_is_not_a_finding(tmp_path):
    d = write_run(tmp_path, transcripts={})
    r = run_check(d)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "fidelity_check: ok" in r.stdout


def test_flipped_int_argmax_names_disagree(tmp_path):
    blob = cloned()
    blob["rows"][0]["int_argmax"]["int-w8-a16"][0] = 0  # was 1, equal to bf16; now a disagreement
    d = write_run(tmp_path, **blob)
    r = run_check(d)
    assert r.returncode == 1, r.stdout + r.stderr
    assert any("disagree" in ln for ln in findings(r.stdout)), r.stdout


def test_edited_rate_names_rate(tmp_path):
    blob = cloned()
    blob["summary"]["widths"]["int-w8-a16"]["overall"]["rate"] = 0.0
    d = write_run(tmp_path, **blob)
    r = run_check(d)
    assert r.returncode == 1, r.stdout + r.stderr
    named = findings(r.stdout)
    assert any(".rate:" in ln for ln in named), r.stdout
    assert not any("disagree" in ln for ln in named), r.stdout


def test_commitment_mismatch_names_commitment(tmp_path):
    blob = cloned()
    blob["record"]["intmodel"]["int-w8-a16"]["commitment"] = "sha256:" + "ef" * 32
    d = write_run(tmp_path, **blob)
    r = run_check(d)
    assert r.returncode == 1, r.stdout + r.stderr
    assert any("commitment" in ln for ln in findings(r.stdout)), r.stdout


def test_probe_identical_false_names_identical(tmp_path):
    blob = cloned()
    blob["summary"]["determinism_probe"] = {**blob["summary"]["determinism_probe"], "identical": False}
    blob["record"]["probe"] = {**blob["record"]["probe"], "identical": False}
    d = write_run(tmp_path, **blob)
    r = run_check(d)
    assert r.returncode == 1, r.stdout + r.stderr
    named = findings(r.stdout)
    assert any("identical" in ln for ln in named), r.stdout
    assert all("differs" not in ln for ln in named), r.stdout


def test_id_missing_from_items_names_id(tmp_path):
    d = write_run(tmp_path)
    items = tmp_path / "held.jsonl"
    items.write_text("".join(json.dumps({"id": r["id"], "split": r["split"]}) + "\n"
                             for r in ROWS if r["id"] != "c"))
    r = run_check(d, "--items", str(items))
    assert r.returncode == 1, r.stdout + r.stderr
    named = findings(r.stdout)
    assert any(ln.startswith("finding: id:") and "'c'" in ln for ln in named), r.stdout


def test_token_length_names_tokens(tmp_path):
    """bf16_prefill and run_int each return one argmax per token, so the length is held to len(tokens)."""
    blob = cloned()
    blob["rows"][0]["tokens"] = blob["rows"][0]["tokens"][:-1]
    d = write_run(tmp_path, **blob)
    r = run_check(d)
    assert r.returncode == 1, r.stdout + r.stderr
    assert any(".tokens:" in ln for ln in findings(r.stdout)), r.stdout


def test_transcript_saturated_names_saturated(tmp_path):
    blob = cloned()
    blob["summary"]["widths"]["int-w8-a16"]["saturated"] = 0
    d = write_run(tmp_path, **blob)
    r = run_check(d)
    assert r.returncode == 1, r.stdout + r.stderr
    assert any(".saturated:" in ln for ln in findings(r.stdout)), r.stdout


def test_missing_directory_exits_2(tmp_path):
    r = run_check(tmp_path / "absent")
    assert r.returncode == 2, r.stdout + r.stderr
    assert "fidelity_check:" in r.stderr and r.stdout == ""


def test_dry_run_of_e4b_checks_clean_then_a_flipped_row(tmp_path):
    """Decrypt a dry run of fidelity-gemma-4-e4b the way the operator host sees it. The checker exits 0,
    then one toggled int_argmax exits 1. Skips outside a checkout: the dry run builds its items
    from training/tests/fixtures."""
    import test_fidelity_job as tf

    tf.checkout_only()
    keys, shm = tf.new_keys(tmp_path / "run")
    try:
        out = keys.root / "out"
        r = tf.run_job(keys, out, tf.CONFIGS["e4b"])
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        plain = tmp_path / "plain"
        plain.mkdir()
        for name in ("record.json", "rows.jsonl", "summary.json"):
            (plain / name).write_bytes(keys.decrypt(out / f"{name}.age", keys.operator))
        for src in out.glob("transcript-*.jsonl.age"):
            (plain / src.name.removesuffix(".age")).write_bytes(keys.decrypt(src, keys.operator))
        clean = run_check(plain)
        assert clean.returncode == 0, clean.stdout + clean.stderr
        assert "fidelity_check: ok" in clean.stdout
        assert any(ln.startswith("phase int-w") for ln in clean.stdout.splitlines())
        rows = [json.loads(ln) for ln in (plain / "rows.jsonl").read_text().splitlines() if ln.strip()]
        toggled = False
        for row in rows:
            am = row.get("int_argmax")
            if not isinstance(am, dict) or not am:
                continue
            phase, seq = next(iter(am.items()))
            bf = row["bf16_argmax"]
            # Toggle agreement at position 0 so the recomputed disagree count must move.
            seq[0] = bf[0] if seq[0] != bf[0] else seq[0] + 1
            toggled = True
            break
        assert toggled
        (plain / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        bad = run_check(plain)
        assert bad.returncode == 1, bad.stdout + bad.stderr
        assert "fidelity_check:" in bad.stdout and findings(bad.stdout)
    finally:
        shutil.rmtree(shm, ignore_errors=True)
