"""Shares reconstruct."""

from __future__ import annotations

import numpy as np

from clara_twopc.fixed import decode, encode
from clara_twopc.share import make_rng, reconstruct, share, share_float


def test_share_reconstruct_uint64():
    rng = make_rng(seed=1)
    v = np.arange(12, dtype=np.uint64).reshape(3, 4)
    s0, s1 = share(v, rng=rng)
    assert reconstruct(s0, s1).tolist() == v.tolist()


def test_share_float_roundtrip():
    rng = make_rng(seed=2)
    x = np.array([[-1.5, 0.25], [0.0, 3.125]], dtype=np.float64)
    s0, s1 = share_float(x, rng=rng)
    assert np.allclose(decode(reconstruct(s0, s1)), x, atol=0.5 / (1 << 16))
