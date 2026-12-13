"""Fixed-point encoding in Z_2^64.

FRAC_BITS = 16: each real x maps to round(x * 2^16) mod 2^64. Chosen so that a
64-wide matmul of O(1) weights and glyph pixels stays well below 2^47 before
truncation (headroom for SecureML's lx bound with l = 64), while one ulp is
2^-16 ≈ 1.5e-5 — tight enough that MLP logit error stays under a few 1e-3 on
the poly forward. Wider fractions (20+) shrink overflow headroom for Horner
powers; narrower (12) visibly lifts logit error on the same weights.
"""

from __future__ import annotations

import numpy as np

MOD_BITS = 64
FRAC_BITS = 16
SCALE = 1 << FRAC_BITS
MOD = 1 << MOD_BITS

# Bound used for SecureML Theorem 1 failure probability: values after each
# multiply-then-truncate are assumed |x| < 2^{LX_BITS} in the ring (signed).
LX_BITS = 40


def encode(x: np.ndarray) -> np.ndarray:
    """Map float64 → uint64 two's-complement fixed-point."""
    v = np.asarray(x, dtype=np.float64)
    return np.round(v * SCALE).astype(np.int64).astype(np.uint64)


def decode(z: np.ndarray) -> np.ndarray:
    """Map uint64 fixed-point → float64 (signed)."""
    s = np.asarray(z, dtype=np.uint64).astype(np.int64)
    return s.astype(np.float64) / SCALE


def add_public(share: np.ndarray, public: np.ndarray, party: int) -> np.ndarray:
    """Add a public constant: only party 0 absorbs it into its share."""
    share = np.asarray(share, dtype=np.uint64)
    if party != 0:
        return share
    return share + encode(public)


def mul_public(share: np.ndarray, public: np.ndarray | float) -> np.ndarray:
    """Multiply a share by a public float (then truncate back to FRAC_BITS)."""
    share = np.asarray(share, dtype=np.uint64)
    pub = np.asarray(public, dtype=np.float64)
    # public encoded, product has 2*FRAC bits; caller must truncate
    return share * encode(pub)
