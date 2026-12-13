"""Byte and round counts are positive and identical for fixed shapes across two runs."""

from __future__ import annotations

import numpy as np

from clara_fhe.models import mlp
from clara_fhe.poly import Approx, cheb_fit, gelu
from clara_twopc.session import run_mlp_session


def test_byte_and_round_counts_stable():
    params = mlp.init(0)
    acts = {"gelu": Approx("gelu", -1.7, 1.7, cheb_fit(gelu, -1.7, 1.7, 3))}
    x = np.zeros((2, 8, 8), dtype=np.float64)
    # Different dealer seeds: payload sizes depend only on shapes, not on values.
    a = run_mlp_session(params, acts, x, seed=100)
    b = run_mlp_session(params, acts, x, seed=101)
    assert a["rounds"] > 0 and b["rounds"] == a["rounds"]
    for party in ("dealer", "p0", "p1"):
        assert a["bytes_sent"][party] > 0
        assert a["bytes_sent"][party] == b["bytes_sent"][party]
