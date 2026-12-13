"""Regenerate the example receipts in examples/receipts/.

    uv run --project receipts python examples/make_examples.py --key KEY.pem [--allow-unencrypted-key]

Each example solves a budget fixture with clara_core (in its own environment, as a caller would), snapshots a
small source directory, and signs a receipt that binds the question, the answer, the snapshot root, the cited
chunks, the core's input, output and certificate, and the code commit. The signing key is supplied by the caller
and is never written into this repository; only its public key is (examples/receipts/example-pubkey.pem).
The model binding is a stated placeholder: these receipts show the format and the verifier, not a model answer.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

from clara_receipts import dsse, jcs
from clara_receipts.keys import load_private_key
from clara_receipts.receipt import Cite, CoreCall, Model, build_receipt
from clara_receipts.snapshot import Snapshot, snapshot_directory

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "examples" / "receipts"
PLACEHOLDER_WEIGHTS = b"no model weights: example receipt for the format and the verifier"

EXAMPLES = [
    {
        "name": "budget-lp",
        "fixture": "budget_small.json",
        "note": "Example note.\n\nPrograms are funded in order of benefit per unit cost until the budget binds.\n",
        "question": "How should a budget of 20 be split across programs a, b and c?\n",
        "answer": "Fund a at 5, b at 1.4 and c at 3 units, for a total benefit of 49 [1][2].\n",
        "cites": [("core/budget_small.json#k:budget", None), ("note.md#p000001", (0, 13))],
    },
]


def core(*args: str) -> bytes:
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}
    proc = subprocess.run(
        [shutil.which("uv") or "uv", "run", "--quiet", "--frozen", "--project", str(REPO / "core"),
         "python", "-m", "clara_core.lp", *args],
        capture_output=True, env=env, check=True, timeout=600,
    )
    return proc.stdout


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--key", required=True, type=Path)
    ap.add_argument("--allow-unencrypted-key", action="store_true")
    ap.add_argument("--passphrase-env")
    ap.add_argument("--code-commit", required=True, help="40-hex commit of the code that produced the example")
    a = ap.parse_args()
    passphrase = os.environb[a.passphrase_env.encode()] if a.passphrase_env else None
    key = load_private_key(a.key, passphrase, allow_unencrypted=a.allow_unencrypted_key)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "example-pubkey.pem").write_bytes(dsse.public_pem(key.public_key()))
    for ex in EXAMPLES:
        d = OUT / ex["name"]
        src = d / "sources"
        (src / "core").mkdir(parents=True, exist_ok=True)
        fixture = REPO / "core" / "tests" / "fixtures" / ex["fixture"]
        (src / "core" / ex["fixture"]).write_bytes(fixture.read_bytes())
        (src / "note.md").write_text(ex["note"])
        stdout = core("solve", str(fixture))
        output = stdout[:-1]  # the CLI appends one newline to the canonical bytes
        result = jcs.loads(output)
        assert result["status"] == "optimal" and result["certificate"]["verified"] is True
        files = {
            "question.txt": ex["question"].encode(),
            "answer.txt": ex["answer"].encode(),
            "core-input.json": jcs.dumps(jcs.loads(fixture.read_bytes())),
            "core-output.json": output,
            "core-certificate.json": jcs.dumps(result["certificate"]),
            "model-weights-placeholder.txt": PLACEHOLDER_WEIGHTS,
        }
        for name, data in files.items():
            (d / name).write_bytes(data)
        manifest = snapshot_directory(src)
        (d / "manifest.json").write_bytes(jcs.dumps(manifest))
        envelope = build_receipt(
            key,
            question=ex["question"],
            answer=ex["answer"],
            snapshot=Snapshot(manifest),
            cites=[Cite(c, span) if span else Cite(c) for c, span in ex["cites"]],
            model=Model("example/no-model", hashlib.sha256(PLACEHOLDER_WEIGHTS).hexdigest()),
            code_commit=a.code_commit,
            core=[CoreCall.from_bytes(files["core-input.json"], output, files["core-certificate.json"])],
        )
        (d / "receipt.json").write_bytes(envelope)
        print(d.relative_to(REPO), "objective", result["objective_exact"])


if __name__ == "__main__":
    main()
