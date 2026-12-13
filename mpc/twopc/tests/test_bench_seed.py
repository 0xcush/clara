"""The bench refuses a seeded dealer."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "bench.py"


def test_bench_refuses_seed():
    p = subprocess.run(
        [sys.executable, str(BENCH), "--quick", "--seed", "1"],
        capture_output=True,
        text=True,
    )
    assert p.returncode != 0
    assert "--seed" in (p.stderr + p.stdout)
