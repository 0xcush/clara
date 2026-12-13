"""Our VIPR checker against certificates we did not write: every example upstream ships at the pinned commit.

The files are fetched by ``tools/build_viprchk.sh`` into ``OUTDIR/examples`` next to the binary; the list with
sha256 and the verdict ``viprchk`` gave at the pin is committed in ``vipr_upstream_examples.txt``. Each file must
get the same accept/reject verdict from both checkers, including the ones meant to fail.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
from helpers import VIPR_SUMMARY, require_viprchk

from clara_core.milp import vipr_check

LIST = Path(__file__).parent / "vipr_upstream_examples.txt"
PIN = "99eec197a49b2bd9ad33c1f4c7afabe93caa6511"


def _listed() -> list[tuple[str, str, str]]:
    rows = []
    for line in LIST.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            sha, verdict, path = line.split()
            assert verdict in ("accept", "reject"), line
            rows.append((path, sha, verdict))
    return rows


EXAMPLES = _listed()


def _examples_dir() -> Path:
    path = require_viprchk()
    root = Path(os.environ.get("VIPR_EXAMPLES") or path.parent / "examples")
    if not root.is_dir():
        pytest.fail(f"{root}: no upstream examples next to {path}; rebuild with core/tools/build_viprchk.sh")
    return root


def test_vipr_upstream_examples_list_is_complete():
    """The list covers every .vipr file upstream ships, and the binary is the pinned build."""
    root = _examples_dir()
    assert vipr_check.viprchk_commit() == PIN
    shipped = sorted(str(p.relative_to(root)) for p in root.rglob("*.vipr"))
    assert shipped == sorted(path for path, _, _ in EXAMPLES)
    assert any(v == "reject" for _, _, v in EXAMPLES) and any(v == "accept" for _, _, v in EXAMPLES)


@pytest.mark.parametrize("path, sha, verdict", EXAMPLES, ids=[e[0] for e in EXAMPLES])
def test_vipr_upstream_examples_same_verdict(path, sha, verdict):
    f = _examples_dir() / path
    data = f.read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha, f"{path}: content differs from the pinned commit"
    text = data.decode()
    ours = vipr_check.check(text)
    upstream = vipr_check.check_with_viprchk(text)
    got = {"ours": "accept" if ours["passed"] else "reject",
           "viprchk": "accept" if upstream["passed"] else "reject"}
    VIPR_SUMMARY.append(f"vipr upstream example {path}: viprchk={got['viprchk']} ours={got['ours']}"
                        + ("" if ours["passed"] else f" ({ours['reason']})"))
    assert got["viprchk"] == verdict, upstream
    assert got["ours"] == got["viprchk"], ours
