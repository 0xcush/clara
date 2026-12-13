"""Additive secret sharing over Z_2^64."""

from __future__ import annotations

import os
import secrets
from typing import Callable

import numpy as np

Rng = Callable[[int], bytes]


def _csprng(n: int) -> bytes:
    return secrets.token_bytes(n)


def _seeded_rng(seed: int) -> Rng:
    """Test-only deterministic draw. Not for production / bench."""
    # Mix seed into a counter stream via secrets-incompatible but reproducible bytes.
    state = np.random.default_rng(seed)

    def draw(n: int) -> bytes:
        return state.bytes(n)

    return draw


def random_share(shape: tuple[int, ...], rng: Rng | None = None) -> np.ndarray:
    rng = rng or _csprng
    n = int(np.prod(shape))
    raw = rng(n * 8)
    return np.frombuffer(raw, dtype=np.uint64).reshape(shape).copy()


def share(
    value: np.ndarray,
    *,
    rng: Rng | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split `value` (uint64) into (share0, share1) with share0 + share1 ≡ value."""
    value = np.asarray(value, dtype=np.uint64)
    s0 = random_share(value.shape, rng)
    s1 = value - s0
    return s0, s1


def reconstruct(s0: np.ndarray, s1: np.ndarray) -> np.ndarray:
    return np.asarray(s0, dtype=np.uint64) + np.asarray(s1, dtype=np.uint64)


def share_float(
    x: np.ndarray,
    *,
    rng: Rng | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    from .fixed import encode

    return share(encode(x), rng=rng)


def make_rng(*, seed: int | None = None) -> Rng:
    """CSPRNG by default; `seed` is test-only (bench must refuse it)."""
    if seed is None:
        return _csprng
    return _seeded_rng(seed)


def urandom_rng() -> Rng:
    def draw(n: int) -> bytes:
        return os.urandom(n)

    return draw
