"""Online 2PC ops: open, multiply, matmul, public affine, Horner, MLP forward.

P0 holds weight shares; P1 holds input shares. Activation Approx coefficients are
treated as public circuit parameters (sent clear once by P0). Beaver triples come
from the dealer over TCP.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .beaver import TripleShares, _matmul_u64
from .fixed import FRAC_BITS, add_public, encode
from .net import Conn
from .truncate import truncate


@dataclass
class Peer:
    """One online party: links to peer and dealer."""

    party: int  # 0 or 1
    peer: Conn
    dealer: Conn

    def open(self, share: np.ndarray) -> np.ndarray:
        """Reconstruct by exchanging shares (1 round)."""
        _, other = self.peer.exchange_arrays(np.asarray(share, dtype=np.uint64))
        return np.asarray(share, dtype=np.uint64) + other

    def recv_triple(self, tag: str) -> TripleShares:
        meta = self.dealer.recv_json()
        if meta.get("tag") != tag:
            raise RuntimeError(f"expected triple {tag}, got {meta}")
        u = self.dealer.recv_array()
        v = self.dealer.recv_array()
        z = self.dealer.recv_array()
        return TripleShares(u=u, v=v, z=z)

    def mul(self, a: np.ndarray, b: np.ndarray, *, tag: str) -> np.ndarray:
        """Elementwise Beaver multiply + SecureML truncation back to FRAC_BITS."""
        a = np.asarray(a, dtype=np.uint64)
        b = np.asarray(b, dtype=np.uint64)
        t = self.recv_triple(tag)
        e = self.open(a - t.u)
        f = self.open(b - t.v)
        # ab = ef + e·b + f·a − ef  →  [c] = [z] + e[b] + f[a] − party·e·f
        ef = e * f if self.party == 1 else np.zeros_like(e)
        c = t.z + e * b + f * a - ef
        return truncate(c, self.party, FRAC_BITS)

    def matmul(self, a: np.ndarray, b: np.ndarray, *, tag: str) -> np.ndarray:
        """Secure [A] @ [B] with a matrix Beaver triple, then truncate."""
        a = np.asarray(a, dtype=np.uint64)
        b = np.asarray(b, dtype=np.uint64)
        t = self.recv_triple(tag)
        e = self.open(a - t.u)
        f = self.open(b - t.v)
        # C = Z + E@B + A@F − party·E@F
        ef = (
            _matmul_u64(e, f)
            if self.party == 1
            else np.zeros((a.shape[0], b.shape[1]), dtype=np.uint64)
        )
        c = t.z + _matmul_u64(e, b) + _matmul_u64(a, f) - ef
        return truncate(c, self.party, FRAC_BITS)

    def add(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.asarray(a, dtype=np.uint64) + np.asarray(b, dtype=np.uint64)

    def add_const(self, a: np.ndarray, public: np.ndarray | float) -> np.ndarray:
        pub = np.asarray(public, dtype=np.float64)
        if pub.shape != np.asarray(a).shape:
            pub = np.broadcast_to(pub, np.asarray(a).shape)
        return add_public(a, pub, self.party)

    def mul_const_trunc(self, a: np.ndarray, public: float | np.ndarray) -> np.ndarray:
        """Multiply by public float and truncate (no communication)."""
        pub = np.asarray(public, dtype=np.float64)
        prod = np.asarray(a, dtype=np.uint64) * encode(pub)
        return truncate(prod, self.party, FRAC_BITS)

    def horner(self, t: np.ndarray, coef: np.ndarray, *, tag: str) -> np.ndarray:
        """Evaluate sum coef[k] t^k by Horner on shares; coef is public."""
        coef = np.asarray(coef, dtype=np.float64)
        acc = self.add_const(np.zeros_like(t, dtype=np.uint64), float(coef[-1]))
        for i, c in enumerate(coef[-2::-1]):
            acc = self.mul(acc, t, tag=f"{tag}.h{i}")
            acc = self.add_const(acc, float(c))
        return acc

    def approx(
        self, z: np.ndarray, lo: float, hi: float, coef: np.ndarray, *, tag: str
    ) -> np.ndarray:
        """Approx on [lo,hi]: t = (z - mid)/half, then Horner(coef, t)."""
        mid = (lo + hi) / 2.0
        half = (hi - lo) / 2.0
        centered = self.add_const(z, -mid)
        t = self.mul_const_trunc(centered, 1.0 / half)
        return self.horner(t, coef, tag=tag)


def mlp_forward(
    peer: Peer,
    x: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    gelu: dict[str, Any],
) -> np.ndarray:
    """Secret-shared MLP: logits = gelu(x W1 + b1) W2 + b2. Returns logit shares."""
    z1 = peer.matmul(x, W1, tag="mlp.xW1")
    z1 = peer.add(z1, b1)
    h = peer.approx(z1, gelu["lo"], gelu["hi"], np.asarray(gelu["coef"]), tag="mlp.gelu")
    logits = peer.matmul(h, W2, tag="mlp.hW2")
    logits = peer.add(logits, b2)
    return logits
