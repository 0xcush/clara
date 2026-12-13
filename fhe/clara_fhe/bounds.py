"""Predicted per-slot error of a CKKS circuit, from the parameters alone.

A heuristic high-probability bound, not a guarantee: it holds only as far as the independence heuristic
below holds, and the measured error over this bound is the evidence that it does. Derivation (README, "Error
bounds"). A zero-mean noise polynomial is modelled with independent coefficients of variance V (the usual CLT
heuristic); a slot is an evaluation at a primitive 2N-th root of unity z, so its real part has variance
N V / 2, and K_TAIL standard deviations of it, divided by the scale, is the term in message units. Terms
combine by the triangle inequality, which is conservative for independent terms.

    fresh   V = N s^4 + (2/3) N s^2 + s^2 + 1/12      (u e, e1 s, e0, encoding rounding; u taken as wide as e)
    rescale V = (1 + (2/3) N) / 12                     (rounding of c0 + c1 s after division by q)
    encode  V = 1 / 12                                 (rounding a plaintext to integer coefficients)
    keysw   V = sum_j r_j^2 N s^2 / 3 + rescale V      (digit d_j uniform on [0, q_j) times key error e_j, over P)

Key switching also has a mean. Digits on [0, q_j) have mean q_j / 2 and a floored mod-down has mean -1/2, so
the error carries (sum_j r_j e_j / 2 + (1 + s) / 2) times J = 1 + X + ... + X^(N-1). |J(z)| = 1 / |sin(a/2)|
for z = exp(i a), at most 2N / pi at the slot whose root is nearest 1, where it dominates: SEAL rotations show
a per-key error concentrated in slot 0. Bounded with |e_j(z)| <= K s sqrt(N) and |s(z)| <= K sqrt(2N/3):

    keysw_mean = (K s sqrt(N) sum_j r_j / 2 + (1 + K sqrt(2N/3)) / 2) * 2N / pi

Propagation in message units for values m with error e:
    m1 + m2      e1 + e2
    m * w (pt)   |w| e + |m| e_enc + e e_enc + rescale
    m1 * m2      |m1| e2 + |m2| e1 + e1 e2 + keysw / Delta + rescale
    rot(m)       e + keysw

OpenFHE's default decoder (FIXED_NOISE_DECRYPT) adds Gaussian noise of sqrt(2) times its own error estimate
(floored at 0.125 sqrt(N) per coefficient); assuming the estimate tracks the actual error, the decoded bound
is B + sqrt(2) max(B, floor). SEAL adds nothing.
"""

from __future__ import annotations

import math

import numpy as np

from .backend import K_TAIL, NoiseModel

U = 2.0 ** -53


class Terms:
    def __init__(self, nm: NoiseModel):
        n, s, r = nm.ring_dim, nm.sigma, nm.ks_ratios
        self.nm = nm

        def slot(v: float) -> float:
            return K_TAIL * math.sqrt(n * v / 2) / nm.scale

        v_rs = (1 + 2 * n / 3) / 12
        self.fresh = slot(n * s**4 + 2 * n * s**2 / 3 + s**2 + 1 / 12)
        self.rescale = slot(v_rs)
        self.encode = slot(1 / 12)
        mean = (K_TAIL * s * math.sqrt(n) * sum(r) / 2 + (1 + K_TAIL * math.sqrt(2 * n / 3)) / 2) * 2 * n / math.pi
        self.keysw = slot(sum(x * x for x in r) * n * s**2 / 3 + v_rs) + mean / nm.scale

    def mul_plain(self, e, m, w):
        return np.abs(w) * e + np.abs(m) * self.encode + e * self.encode + self.rescale

    def mul(self, e1, m1, e2, m2):
        return np.abs(m1) * e2 + np.abs(m2) * e1 + e1 * e2 + self.keysw / self.nm.scale + self.rescale

    def sum_slots(self, e: np.ndarray) -> float:
        """Rotate-and-add over len(e) slots (a power of two): each slot once, plus len-1 key switches."""
        return float(np.sum(e)) + (len(e) - 1) * self.keysw

    def finish(self, b, terms: int, magnitude: float):
        """Add float64 rounding of the plaintext pipeline, then the decoder's own noise."""
        nm = self.nm
        b = np.asarray(b, dtype=np.float64)
        b = b + U * (terms + 8 * math.log2(nm.ring_dim) * math.sqrt(nm.decode_slots)) * max(1.0, magnitude)
        if nm.openfhe_decode_noise:
            floor = K_TAIL * 0.125 * math.sqrt(nm.ring_dim) * math.sqrt(2 * nm.decode_slots) / nm.scale
            b = b + math.sqrt(2) * np.maximum(b, floor)
        return b
