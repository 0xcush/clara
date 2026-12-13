"""requirements-bella.txt (the node's hash-pinned install set) is exactly what uv exports from uv.lock."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

FHE = Path(__file__).resolve().parents[1]
REQS = FHE / "requirements-bella.txt"
# Run from the repo root; the header uv writes records this command, so it is compared too.
EXPORT = ["export", "--project", "fhe", "--frozen", "--no-dev", "--group", "node", "--no-emit-project",
          "--python", "3.11"]


def test_export_in_sync_with_lock(tmp_path):
    uv = os.environ.get("UV") or shutil.which("uv")
    if uv is None:
        pytest.skip("uv not on PATH")
    out = subprocess.run([uv, *EXPORT], cwd=FHE.parent, capture_output=True, text=True, check=True).stdout
    (tmp_path / "requirements-bella.txt").write_text(out)
    assert REQS.read_text() == out, "re-export: uv " + " ".join(EXPORT) + " > fhe/requirements-bella.txt"


def test_export_is_hash_pinned():
    text = REQS.read_text()
    pins = re.findall(r"^([A-Za-z0-9_.-]+)==(\S+) \\$", text, re.M)
    assert {n for n, _ in pins} == {"highspy", "numpy", "tenseal"}
    blocks = re.split(r"^(?=[A-Za-z0-9_.-]+==)", text, flags=re.M)[1:]
    assert len(blocks) == len(pins)
    assert all(re.search(r"--hash=sha256:[0-9a-f]{64}", b) for b in blocks)
    assert "desilofhe" not in text
