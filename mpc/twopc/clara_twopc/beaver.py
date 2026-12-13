"""Beaver multiplication triples over Z_2^64 (dealer-trusted).

Beaver, CRYPTO'91, doi:10.1007/3-540-46766-1_34: a dealer samples (u, v) and
sets z = u·v, then distributes additive shares. Online, parties open
e = a−u, f = b−v and finish the product locally. Semi-honest security of the
online multiply inherits from the simulation argument there, under a trusted
dealer that does not collude with either party.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .share import Rng, make_rng, random_share, share


@dataclass
class Triple:
    u: np.ndarray
    v: np.ndarray
    z: np.ndarray


@dataclass
class TripleShares:
    """One party's shares of a Beaver triple."""

    u: np.ndarray
    v: np.ndarray
    z: np.ndarray


def make_triple(shape_a: tuple[int, ...], shape_b: tuple[int, ...], rng: Rng) -> Triple:
    """Elementwise triple: z = u * v with broadcasting shapes of a and b."""
    # Broadcast shape of the product
    u = random_share(shape_a, rng)
    v = random_share(shape_b, rng)
    z = u * v
    return Triple(u=u, v=v, z=z)


def make_matmul_triple(
    n: int, k: int, m: int, rng: Rng
) -> tuple[Triple, Triple]:
    """Matrix triples for A (n,k) @ B (k,m): U~(n,k), V~(k,m), Z = U@V.

    Returns one Triple whose u,v,z are the clear dealer values (to be shared).
    """
    u = random_share((n, k), rng)
    v = random_share((k, m), rng)
    # matmul in Z_2^64
    z = _matmul_u64(u, v)
    return Triple(u=u, v=v, z=z)


def _matmul_u64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.uint64)
    b = np.asarray(b, dtype=np.uint64)
    n, k = a.shape
    m = b.shape[1]
    out = np.zeros((n, m), dtype=np.uint64)
    for i in range(k):
        out += a[:, i : i + 1] * b[i : i + 1, :]
    return out


def share_triple(t: Triple, rng: Rng) -> tuple[TripleShares, TripleShares]:
    u0, u1 = share(t.u, rng=rng)
    v0, v1 = share(t.v, rng=rng)
    z0, z1 = share(t.z, rng=rng)
    return TripleShares(u0, v0, z0), TripleShares(u1, v1, z1)


def deal_elementwise(
    shape: tuple[int, ...], rng: Rng | None = None, *, seed: int | None = None
) -> tuple[TripleShares, TripleShares]:
    rng = rng or make_rng(seed=seed)
    t = make_triple(shape, shape, rng)
    return share_triple(t, rng)


def deal_matmul(
    n: int, k: int, m: int, rng: Rng | None = None, *, seed: int | None = None
) -> tuple[TripleShares, TripleShares]:
    rng = rng or make_rng(seed=seed)
    t = make_matmul_triple(n, k, m, rng)
    return share_triple(t, rng)
