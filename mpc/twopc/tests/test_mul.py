"""Secure multiply and matmul are correct."""

from __future__ import annotations

import numpy as np

from clara_twopc.fixed import FRAC_BITS
from clara_twopc.local import run_matmul_once, run_mul_once


def test_secure_mul():
    rng = np.random.default_rng(0)
    a = rng.normal(scale=0.5, size=(4, 5))
    b = rng.normal(scale=0.5, size=(4, 5))
    got, stats = run_mul_once(a, b, seed=7)
    assert np.allclose(got, a * b, atol=2 * 2.0 ** (-FRAC_BITS) + 1e-6)
    assert stats["rounds"] > 0
    assert stats["bytes_sent"]["p0"] > 0 and stats["bytes_sent"]["p1"] > 0


def test_secure_matmul():
    rng = np.random.default_rng(1)
    a = rng.normal(scale=0.3, size=(3, 6))
    b = rng.normal(scale=0.3, size=(6, 4))
    got = run_matmul_once(a, b, seed=8)
    # one truncation on the summed products
    assert np.allclose(got, a @ b, atol=5 * 2.0 ** (-FRAC_BITS) + 1e-5)
