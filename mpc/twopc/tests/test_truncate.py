"""Truncation error stays within the SecureML bound."""

from __future__ import annotations

import numpy as np

from clara_twopc.fixed import FRAC_BITS, SCALE
from clara_twopc.share import make_rng, share
from clara_twopc.truncate import trunc_error_bound, truncate


def test_truncation_within_one_lsb():
    """Shared local truncation is within ±1 of clear arithmetic right-shift (Thm 1)."""
    rng = np.random.default_rng(3)
    x = rng.uniform(-0.9, 0.9, size=400)
    # product-scale encoding: 2·FRAC fractional bits
    raw = np.round(x * (SCALE * SCALE)).astype(np.int64).astype(np.uint64)
    s0, s1 = share(raw, rng=make_rng(seed=11))
    t0 = truncate(s0, 0, FRAC_BITS)
    t1 = truncate(s1, 1, FRAC_BITS)
    got = (t0 + t1).astype(np.int64)
    clear = raw.astype(np.int64) >> FRAC_BITS
    assert int(np.max(np.abs(got - clear))) <= 1
    # real-valued ulp bound on success
    assert trunc_error_bound() == 2.0 ** (-FRAC_BITS)
