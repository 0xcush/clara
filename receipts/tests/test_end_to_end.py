"""A receipt for a real ``clara_core`` solve of ``core/tests/fixtures/budget_small.json``.

The core runs in its own project environment (``uv run --project core``), exactly as a
caller would run it; receipts never imports it.
"""

from __future__ import annotations

import base64
import hashlib
import os
import shutil
import subprocess

from helpers import REPO, write_keypair

from clara_receipts import jcs
from clara_receipts.receipt import Cite, CoreCall, Model, build_receipt
from clara_receipts.snapshot import Snapshot, snapshot_directory
from clara_receipts_verify.check import verify

FIXTURE = REPO / "core" / "tests" / "fixtures" / "budget_small.json"


def _core(*args: str) -> bytes:
    uv = shutil.which("uv")
    assert uv, "uv is needed to run clara_core in its own environment"
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}
    proc = subprocess.run(
        [uv, "run", "--quiet", "--frozen", "--project", str(REPO / "core"), "python", "-m", "clara_core.lp", *args],
        capture_output=True, env=env, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr.decode()
    return proc.stdout


def test_end_to_end_budget_small(tmp_path):
    stdout = _core("solve", str(FIXTURE))
    assert stdout.endswith(b"\n")
    output = stdout[:-1]  # the core's canonical bytes; the CLI only appends a newline
    result = jcs.loads(output)
    assert result["status"] == "optimal" and result["certificate"]["verified"] is True
    assert result["objective_exact"] == "49"

    # The core's canonical JSON (sorted keys, no whitespace, string numbers, ASCII keys) is JCS,
    # so the input digest the core reports is the digest of the JCS input bytes.
    input_bytes = jcs.dumps(jcs.loads(FIXTURE.read_bytes()))
    certificate_bytes = jcs.dumps(result["certificate"])
    assert jcs.dumps(result) == output
    assert certificate_bytes in output
    out_path = tmp_path / "out.json"
    out_path.write_bytes(output)
    assert b'"verified":true' in _core("verify", str(FIXTURE), str(out_path))

    src = tmp_path / "sources"
    (src / "core").mkdir(parents=True)
    (src / "core" / "budget_small.json").write_bytes(FIXTURE.read_bytes())
    (src / "note.md").write_text(
        "Synthetic note for the end-to-end test.\n\nPrograms are funded in order of benefit per unit cost.\n"
    )
    manifest = snapshot_directory(src)
    question = "How should a budget of 20 be split across programs a, b and c?\n"
    answer = "Fund a at 5, b at 1.4 and c at 3 units, for a total benefit of 49 [1][2].\n"
    _, pub, key = write_keypair(tmp_path)
    weights = b"no model weights: synthetic placeholder for the test"
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()

    envelope = build_receipt(
        key,
        question=question,
        answer=answer,
        snapshot=Snapshot(manifest),
        cites=[Cite("core/budget_small.json#k:budget"), Cite("note.md#p000001", (0, 22))],
        model=Model("synthetic/placeholder", hashlib.sha256(weights).hexdigest()),
        code_commit=commit,
        core=[CoreCall.from_bytes(input_bytes, output, certificate_bytes)],
    )
    pred = jcs.loads(base64.b64decode(jcs.loads(envelope)["payload"]))["predicate"]
    assert pred["core"][0]["input_sha256"] == result["input_sha256"]

    artefacts = {
        "question": question.encode(),
        "answer": answer.encode(),
        "weights": weights,
        "core[0].input": input_bytes,
        "core[0].output": output,
        "core[0].certificate": certificate_bytes,
    }
    verdict = verify(envelope, pub.read_bytes(), jcs.dumps(manifest), artefacts, require_artefacts=True)
    assert verdict["ok"], [c for c in verdict["checks"] if not c["ok"]]
    checks = {c["check"] for c in verdict["checks"]}
    assert {"signature", "snapshot.root", "citation[1].inclusion", "artefact:core[0].output", "artefacts_complete"} <= checks

    # A different solve output does not verify against the receipt.
    tampered = output.replace(b'"objective_exact":"49"', b'"objective_exact":"50"')
    assert not verify(envelope, pub.read_bytes(), None, {**artefacts, "core[0].output": tampered})["ok"]
