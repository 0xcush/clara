"""Encrypted forward passes of the two models on the backend layer.

Roles: the data owner holds the secret key, encrypts its inputs and decrypts the logits; the model owner
evaluates with its weights and polynomials in the clear. The weights are not protected from the evaluator
(they are its own), and the logits returned to the data owner reveal what any query access reveals.

Packing (both models): one ciphertext per input feature, samples in slots, so a forward pass costs the same
for 1 sample as for a full batch.
  mlp    64 input ciphertexts, slot s = sample s; no rotations.
  block  8 input ciphertexts, one per pixel column i; sample s owns slots [16 s, 16 s + 16), token t sits in
         slot 16 s + t and again in 16 s + 8 + t. The copy makes left rotations by 1..7 read token
         (t + d) mod 8 of the same sample, which is all attention needs: S_d = sum_i q_i * rot(k_i, d) holds the
         score of token t against token t + d. Slots 8..15 of a block go stale after the first rotation and
         are never read for an output. Rotations: d = 1..7 for K and V, then 1, 2, 4 to pool over tokens.
         Slots per sample: 16, so N = 2^14 holds 512 samples.

Every affine map is folded into a plaintext operand. A polynomial is evaluated in factored form (poly.factor):
each quadratic factor (t - m)^2 + c needs its input kappa (t - m), then one squaring; factors multiply in a
tree. The linear layer that feeds the polynomial produces kappa t directly (weights scaled by kappa / half),
and one kappa serves every factor, so each factor's input is that ciphertext plus a constant.
kappa balances the factors' magnitudes around 1, which keeps alpha, and the noise it multiplies, small. A ciphertext carries a public multiplier `alpha` (value = alpha * plaintext), absorbed by the next
linear layer, so leading coefficients and normalisations cost no level. Softmax: E_d = p_exp(S_d),
Z = sum_d E_d, A V = p_inv(Z) * sum_d E_d * rot(V, d); the exp factor's kappa is chosen so that Z reaches the
inv factor with multiplier +-1, and inv multiplies the sum once instead of every E_d.

Levels (each linear layer and each multiplication consumes one):
  mlp    W1 into factors 1, squares 1, factor tree ceil(log2 k), W2 1        degree-6 GELU: 5
  block  QKV 1, scores 1, exp square 1, inv square alongside sum_d E_d rot(V) 1, times inv 1,
         W1 into factors 1, GELU squares 1, factor tree ceil(log2 k), head 1  degree-7 GELU: 10

`ShadowBackend` runs the same code on numpy arrays: it checks the packing against the plaintext poly model
without encryption noise, counts the levels consumed and records the largest slot magnitude.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import backend as backend_mod
from .backend import Backend, Params
from .models import block, mlp
from .poly import Approx, Factored, factor

HEADROOM_BITS = 20   # first and special prime exceed the scale by this much: |values| < 2^19 at decryption
MAX_BITS = {8192: 218, 16384: 438, 32768: 881}  # SEAL CoeffModulus::MaxBitCount(N, tc128), hestdparms.h
GROUP = 2 * block.T  # slots per sample in the block layout


@dataclass
class Val:
    ct: Any
    alpha: float = 1.0  # value = alpha * plaintext of ct


def _pow2(n: int) -> int:
    return 1 << max(0, math.ceil(math.log2(max(1, n))))


# --- numpy stand-in ------------------------------------------------------------------------------------------
@dataclass
class _Arr:
    v: np.ndarray
    level: int


class ShadowBackend(Backend):
    """The backend interface on float64 slot vectors: same circuit, no noise, levels counted."""

    name = "shadow"

    def __init__(self, params: Params, gpu: bool = False):
        super().__init__(params, gpu)
        self.peak, self.depth = 0.0, 0

    def _new(self, v, level):
        self.peak = max(self.peak, float(np.max(np.abs(v))))
        self.depth = max(self.depth, level)
        return _Arr(v, level)

    def keygen(self):
        pass

    def encrypt(self, values):
        return self._new(np.asarray(self._pad(values)), 0)

    def decrypt(self, ct, n, secret_key=None):
        return ct.v[:n].copy()

    def add(self, a, b):
        return self._new(a.v + b.v, max(a.level, b.level))

    def add_plain(self, a, values):
        return self._new(a.v + np.asarray(self._pad(values)), a.level)

    def add_const(self, a, c):
        return self._new(a.v + c, a.level)

    def mul_plain(self, a, values):
        return self._new(a.v * np.asarray(self._pad(values)), a.level + 1)

    def mul(self, a, b):
        return self._new(a.v * b.v, max(a.level, b.level) + 1)

    def rotate(self, a, k):
        return self._new(np.roll(a.v, -k), a.level)

    def lincomb(self, cts, coeffs):
        acc = np.zeros(self.params.slots)
        for c, w in zip(cts, coeffs):
            acc = acc + w * c.v
        return self._new(acc, max(c.level for c in cts) + 1)

    def dot(self, xs, ys):
        acc = np.zeros(self.params.slots)
        for a, b in zip(xs, ys):
            acc = acc + a.v * b.v
        return self._new(acc, max(c.level for c in [*xs, *ys]) + 1)

    def close(self):
        pass


# --- helpers on alpha-tagged values ---------------------------------------------------------------------------
def linear(be: Backend, srcs: list[Val], w, bias: float, kappa: float = 1.0) -> Val:
    """kappa * (sum_i w[i] * srcs[i] + bias), returned with alpha = 1 / kappa."""
    ct = be.lincomb([s.ct for s in srcs], [kappa * float(wi) * s.alpha for wi, s in zip(w, srcs)])
    return Val(be.add_const(ct, kappa * bias), 1.0 / kappa)


def kappa(fp: Factored) -> float:
    """Input scale that makes the product of the factors' peak magnitudes on t in [-1, 1] equal to 1.

    Normalising to the largest factor instead shrinks the others and multiplies the noise by alpha (a degree-7
    GELU with a far linear factor lost three digits that way); the shadow pass checks the resulting peaks.
    """
    return math.prod(pk for *_, pk in fp.factors) ** (-1.0 / degree(fp))


def degree(fp: Factored) -> int:
    return sum(2 if kind == "quad" else 1 for kind, *_ in fp.factors)


def finish(be: Backend, fp: Factored, k: float, kt) -> Val:
    """p(t) from kt = kappa t: factor inputs kappa (t - m_f) by a constant shift, squares, a product tree."""
    parts = []
    for kind, m, c, _ in fp.factors:
        y = be.add_const(kt, -k * m)
        parts.append(be.add_const(be.mul(y, y), k * k * c) if kind == "quad" else y)
    while len(parts) > 1:
        nxt = [be.mul(parts[i], parts[i + 1]) for i in range(0, len(parts) - 1, 2)]
        parts = nxt + ([parts[-1]] if len(parts) % 2 else [])
    return Val(parts[0], fp.lead / k ** degree(fp))


def act_from_linear(be: Backend, a: Approx, fp: Factored, srcs: list[Val], w, bias: float) -> Val:
    """p(t), t = (sum_i w[i] srcs[i] + bias - mid) / half."""
    k = kappa(fp)
    kt = linear(be, srcs, np.asarray(w) * (k / a.half), (bias - a.mid) / a.half * k)
    return finish(be, fp, k, kt.ct)


# --- models --------------------------------------------------------------------------------------------------
def pack(name: str, x: np.ndarray) -> list[np.ndarray]:
    """Slot vectors the data owner encrypts, one per ciphertext."""
    n = len(x)
    if name == "mlp":
        flat = x.reshape(n, mlp.D_IN)
        return [flat[:, i].copy() for i in range(mlp.D_IN)]
    cols = []
    for i in range(block.D):
        v = np.zeros(n * GROUP)
        for s in range(n):
            v[s * GROUP: s * GROUP + block.T] = x[s, :, i]
            v[s * GROUP + block.T: (s + 1) * GROUP] = x[s, :, i]
        cols.append(v)
    return cols


def slots(name: str, n: int) -> int:
    return _pow2(n if name == "mlp" else n * GROUP)


def rotations(name: str) -> tuple[int, ...]:
    return () if name == "mlp" else tuple(range(1, block.T))


def unpack(name: str, be: Backend, outs: list[Val], n: int) -> np.ndarray:
    """Logits (n, 10) from the output ciphertexts."""
    step = 1 if name == "mlp" else GROUP
    cols = [o.alpha * be.decrypt(o.ct, (n - 1) * step + 1)[::step] for o in outs]
    return np.stack(cols, axis=1)


def forward_mlp(be: Backend, xs: list[Val], p: dict, acts: dict[str, Approx]) -> list[Val]:
    a = acts["gelu"]
    fp = factor(a.coef)
    hid = [act_from_linear(be, a, fp, xs, p["W1"][:, m], float(p["b1"][m])) for m in range(mlp.D_HID)]
    return [linear(be, hid, p["W2"][:, c], float(p["b2"][c])) for c in range(mlp.D_OUT)]


def forward_block(be: Backend, xs: list[Val], p: dict, acts: dict[str, Approx]) -> list[Val]:
    T, n = block.T, be.params.slots
    pos = np.zeros((block.D, n))
    for t in range(T):
        pos[:, t::T] = p["P"][t][:, None]  # GROUP = 2 T: slot j holds token j mod T
    x = [Val(be.add_plain(v.ct, pos[i]), v.alpha) for i, v in enumerate(xs)]
    k = [linear(be, x, p["Wk"][:, j], float(p["bk"][j])) for j in range(block.DK)]
    v = [linear(be, x, p["Wv"][:, j], float(p["bv"][j])) for j in range(block.DV)]
    k_rot = {d: [be.rotate(kj.ct, d) if d else kj.ct for kj in k] for d in range(T)}
    v_rot = {d: [be.rotate(vj.ct, d) if d else vj.ct for vj in v] for d in range(T)}

    ae, ai = acts["exp"], acts["inv"]
    fe, fi = factor(ae.coef), factor(ai.coef)
    if [f[0] for f in fi.factors] != ["quad"]:
        raise ValueError("encrypted softmax needs a degree-2 inv polynomial with one quadratic factor")
    ki = kappa(fi)
    # One kappa for the exp factors, chosen so that Z = alpha_e sum_d E_d enters inv's factor as
    # +-sum_d E_d + const: |alpha_e| = |lead| / ke^deg must equal half_Z / ki.
    ke = (abs(fe.lead) * ki / ai.half) ** (1.0 / degree(fe))
    sc = ke * block.SCALE / ae.half  # S = SCALE q.k; SCALE / half and kappa go into Wq
    q = [linear(be, x, p["Wq"][:, j] * sc, float(p["bq"][j]) * sc).ct for j in range(block.DK)]
    e = []
    for d in range(T):
        kt = be.add_const(be.dot(q, k_rot[d]), -ke * ae.mid / ae.half)
        e.append(finish(be, fe, ke, kt))
    alpha_e = e[0].alpha
    sign = 1.0 if alpha_e > 0 else -1.0
    z = e[0].ct
    for ed in e[1:]:
        z = be.add(z, ed.ct)
    (_, mi, ci, _) = fi.factors[0]
    y = be.add_const(z, -sign * ki * (ai.mid / ai.half + mi))  # = sign * ki (t_Z - mi)
    inv = Val(be.add_const(be.mul(y, y), ki * ki * ci), fi.lead / (ki * ki))
    h = []
    for j in range(block.DV):
        s = be.dot([ed.ct for ed in e], [v_rot[d][j] for d in range(T)])
        h.append(Val(be.mul(s, inv.ct), alpha_e * inv.alpha))

    wo1 = _mm(p["Wo"], p["W1"])
    b_u = _mv(p["bo"], p["W1"]) + p["b1"]
    ag = acts["gelu"]
    fg = factor(ag.coef)
    src = x + h
    gl = [act_from_linear(be, ag, fg, src, np.concatenate([p["W1"][:, m], wo1[:, m]]), float(b_u[m]))
          for m in range(block.F)]
    woc, w2c = _mm(p["Wo"], p["Wc"]), _mm(p["W2"], p["Wc"])
    b_out = _mv(p["bo"] + p["b2"], p["Wc"]) + p["bc"]
    out = []
    for c in range(block.C):
        w = np.concatenate([p["Wc"][:, c], woc[:, c], w2c[:, c]]) / T
        r = linear(be, src + gl, w, 0.0)
        acc = r.ct
        for kk in (1, 2, 4):
            acc = be.add(acc, be.rotate(acc, kk))
        out.append(Val(be.add_const(acc, float(b_out[c]) / r.alpha), r.alpha))
    return out


def _mm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Folded weight products, plaintext; float64 rounding only (not part of the trained weights)."""
    return np.array([[float(sum(a[i, k] * b[k, j] for k in range(a.shape[1]))) for j in range(b.shape[1])]
                     for i in range(a.shape[0])])


def _mv(v: np.ndarray, m: np.ndarray) -> np.ndarray:
    return _mm(v[None, :], m)[0]


FORWARD = {"mlp": forward_mlp, "block": forward_block}


def run(name: str, be: Backend, x: np.ndarray, params: dict, acts: dict[str, Approx]):
    """Encrypt, evaluate, decrypt; returns (logits, input cts, output Vals)."""
    cts = [be.encrypt(v) for v in pack(name, x)]
    outs = evaluate(name, be, cts, params, acts)
    return unpack(name, be, outs, len(x)), cts, outs


def evaluate(name: str, be: Backend, cts: list, params: dict, acts: dict[str, Approx]) -> list[Val]:
    return FORWARD[name](be, [Val(c) for c in cts], params, acts)


@dataclass
class Plan:
    depth: int
    slots: int
    rotations: tuple[int, ...]
    peak: float
    shadow_logits: np.ndarray


def plan(name: str, x: np.ndarray, params: dict, acts: dict[str, Approx]) -> Plan:
    sh = ShadowBackend(Params(depth=0, slots=slots(name, len(x)), rotations=rotations(name)))
    logits, _, _ = run(name, sh, x, params, acts)
    return Plan(sh.depth, sh.params.slots, rotations(name), sh.peak, logits)


def ckks_params(pl: Plan, ring_dim: int = backend_mod.RING_DIM, scale_bits: int | None = None) -> Params:
    """Largest scale <= 40 bits whose chain [s + H, s x depth, s + H] fits MaxBitCount(ring_dim) at 128-bit."""
    if scale_bits is None:
        scale_bits = min(40, (MAX_BITS[ring_dim] - 2 * HEADROOM_BITS) // (pl.depth + 2))
    first = min(60, scale_bits + HEADROOM_BITS)
    if pl.peak >= 2.0 ** (first - scale_bits - 1):
        raise ValueError(f"largest slot value {pl.peak:.3g} leaves no headroom below 2^{first - scale_bits - 1}")
    return Params(depth=pl.depth, slots=pl.slots, rotations=pl.rotations, scale_bits=scale_bits,
                  first_bits=first, ring_dim=ring_dim)
