"""SecureML local truncation of additive shares over Z_2^l.

After a fixed-point multiply the product carries 2·FRAC_BITS fractional bits.
Each party right-shifts its own share by FRAC_BITS (SecureML Fig. 4 / Theorem 1).

Theorem 1 (Mohassel & Zhang, IEEE S&P 2017, doi:10.1109/SP.2017.12): in Z_2^l,
for x in [0, 2^{l_x}] ∪ [2^l − 2^{l_x}, 2^l) with l > l_x + 1, writing
⟨⌊x⌋⟩_0 = ⌊⟨x⟩_0⌋ and ⟨⌊x⌋⟩_1 = 2^l − ⌊2^l − ⟨x⟩_1⌋ (truncation by l_D ≤ l_x
bits), with probability 1 − 2^{l_x+1−l} the reconstruction lies in
{⌊x⌋ − 1, ⌊x⌋, ⌊x⌋ + 1} — at most one least-significant bit of the remaining
fractional part. Failure (probability 2^{l_x+1−l}) can be an arbitrary wrap.

With l = 64, l_x = 40, l_D = 16: success probability 1 − 2^{−23} per truncation;
absolute error on the real value ≤ 2^{−FRAC_BITS} when it succeeds.
"""

from __future__ import annotations

import numpy as np

from .fixed import FRAC_BITS, LX_BITS, MOD_BITS


def truncate(share: np.ndarray, party: int, bits: int = FRAC_BITS) -> np.ndarray:
    """Local SecureML truncation of one party's share."""
    s = np.asarray(share, dtype=np.uint64)
    d = np.uint64(bits)
    if party == 0:
        return s >> d
    neg = np.uint64(0) - s
    return np.uint64(0) - (neg >> d)


def trunc_error_bound() -> float:
    """Absolute real error when Theorem 1 succeeds: one ulp of the fractional part."""
    return 2.0 ** (-FRAC_BITS)


def trunc_fail_prob() -> float:
    """Per-truncation failure probability 2^{l_x+1−l} from Theorem 1."""
    return 2.0 ** (LX_BITS + 1 - MOD_BITS)


def trunc_statement() -> str:
    return (
        f"SecureML local truncation (doi:10.1109/SP.2017.12, Theorem 1): "
        f"l={MOD_BITS}, l_x={LX_BITS}, l_D={FRAC_BITS}; "
        f"with probability 1−2^{{{LX_BITS}+1−{MOD_BITS}}}={1 - trunc_fail_prob():.6f} "
        f"reconstruction is within ±1 of ⌊x⌋ (real error ≤ {trunc_error_bound():.2e}); "
        f"failure probability {trunc_fail_prob():.2e} per truncation."
    )
