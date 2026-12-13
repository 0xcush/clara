"""The Gemma 4 text decoder written once, over an arithmetic: `FloatArith` (float64 numpy, the calibration mirror of
the transformers module) or `IntArith` (the integer model, on any `ops` backend).

The graph follows transformers 5.19 `Gemma4TextModel` / `Gemma4UnifiedTextModel` and their `ForCausalLM` heads op by
op: scaled embedding; optional per-layer embeddings (E models); per layer input RMSNorm, q/k/v projections, q/k
RMSNorm with gains, v RMSNorm without, RoPE (rotate-half) per layer type, causal attention with a sliding window on
local layers and scaling 1.0, k = v on global layers when `attention_k_eq_v`, KV shared from the last unshared layer
of the same type, o projection and post-attention RMSNorm into the residual; pre-FFN RMSNorm, GELU-tanh gated MLP,
post-FFN RMSNorm into the residual; the PLE block; `layer_scalar`; final RMSNorm, tied head, logit soft-capping.

Every value is produced at a named site. `FloatArith` records each site's absolute maximum (calibration);
`IntArith` reads each site's power-of-two exponent and clamps to the site's width, counting saturations.
"""

import math

import numpy as np

from . import tables
from .ops import lim

ACT, RESID, LOGIT = "act", "resid", "logit"
# fixed-point fraction bits of the normalised vector x / sqrt(sum x^2) inside RMSNorm, and of the reciprocal 2^60/sigma
NORM_FRAC = 30
RECIP = 60


def hexf(s):
    return float.fromhex(s) if isinstance(s, str) else float(s)


def folds(arch):
    """Constant multipliers the integer model folds into a weight's or a gain's recorded scale, keyed by scale set."""
    out = {"embed": hexf(arch["embed_scale"])}
    if arch["ple"]:
        p = arch["ple"]
        out["ple.embed"] = hexf(p["embed_scale"]) * hexf(p["input_scale"])
        out["ple.proj"] = hexf(p["proj_scale"])
        out["ple.norm"] = hexf(p["input_scale"])
    return out


def run(arch, A, tokens):
    """tokens: int array [B, T]. Returns A's (pre-cap logits, capped logits)."""
    B, T = tokens.shape
    H = arch["n_heads"]
    L = arch["n_layers"]
    x = A.embed("x0", RESID, tokens, "embed")
    pli = None
    if arch["ple"]:
        P = arch["ple"]["dim"]
        tok = A.embed("ple.tok", ACT, tokens, "ple.embed")
        xa = A.requant("ple.in", ACT, x)
        pp = A.linear("ple.proj", ACT, xa, "ple.proj")
        pp = A.map(pp, lambda t: t.reshape(B, T, L, P))
        pn = A.norm("ple.norm", ACT, pp, "ple.norm")
        pli = A.add("ple.sum", ACT, pn, A.map(tok, lambda t: t.reshape(B, T, L, P)))
    shared = {}
    for i, ly in enumerate(arch["layers"]):
        p = f"L{i}."
        D = ly["head_dim"]
        res = x
        h = A.norm(p + "in_norm", ACT, x, p + "in_norm")
        q = A.linear(p + "q", ACT, h, p + "q")
        q = A.map(q, lambda t, s=(B, T, H, D): t.reshape(s))
        q = A.norm(p + "q_norm", ACT, q, p + "q_norm")
        q = A.rope(p + "q_rope", ACT, q, ly["type"])
        if ly["kv_source"] != i:
            k, v = shared[ly["kv_source"]]
        else:
            Hk = ly["kv_heads"]
            kr = A.linear(p + "k", ACT, h, p + "k")
            vr = kr if ly["k_eq_v"] else A.linear(p + "v", ACT, h, p + "v")
            kr = A.map(kr, lambda t, s=(B, T, Hk, D): t.reshape(s))
            vr = A.map(vr, lambda t, s=(B, T, Hk, D): t.reshape(s))
            k = A.rope(p + "k_rope", ACT, A.norm(p + "k_norm", ACT, kr, p + "k_norm"), ly["type"])
            v = A.norm(p + "v_norm", ACT, vr, p + "v_norm")
            shared[i] = (k, v)
        o = A.attention(p + "attn", q, k, v, ly["window"])
        a = A.linear(p + "o", ACT, A.map(o, lambda t, s=(B, T, H * D): t.reshape(s)), p + "o")
        a = A.norm(p + "post_attn_norm", RESID, a, p + "post_attn_norm")
        x = A.add(p + "resid_attn", RESID, res, a)
        res = x
        h = A.norm(p + "pre_ff_norm", ACT, x, p + "pre_ff_norm")
        g = A.gelu(p + "gelu", A.linear(p + "gate", ACT, h, p + "gate"))
        m = A.mul(p + "mlp_act", ACT, g, A.linear(p + "up", ACT, h, p + "up"))
        dn = A.norm(p + "post_ff_norm", RESID, A.linear(p + "down", ACT, m, p + "down"), p + "post_ff_norm")
        x = A.add(p + "resid_ff", RESID, res, dn)
        if pli is not None:
            res = x
            xa = A.requant(p + "ple_in", ACT, x)
            g = A.gelu(p + "ple_gelu", A.linear(p + "ple_gate", ACT, xa, p + "ple_gate"))
            g = A.mul(p + "ple_act", ACT, g, A.map(pli, lambda t, i=i: t[:, :, i, :]))
            pr = A.norm(p + "ple_norm", RESID, A.linear(p + "ple_proj", ACT, g, p + "ple_proj"), p + "ple_norm")
            x = A.add(p + "resid_ple", RESID, res, pr)
        x = A.scale(p + "out", RESID, x, p + "layer_scalar")
    h = A.norm("final_norm", ACT, x, "final_norm")
    return A.logits("logits", h, arch["head_weight"], "head", arch["softcap"])


def causal_mask(T, window):
    i = np.arange(T)[:, None]
    j = np.arange(T)[None, :]
    m = j <= i
    if window is not None:
        m &= j > i - window
    return m


# --- float mirror -------------------------------------------------------------------------------------------------


class FloatArith:
    def __init__(self, arch, params):
        self.arch, self.p = arch, params
        self.mult = folds(arch)
        self.eps = hexf(arch["eps"])
        self.stats, self.kinds = {}, {}

    def _rec(self, site, kind, x):
        m = float(np.max(np.abs(x))) if x.size else 0.0
        self.stats[site] = max(self.stats.get(site, 0.0), m)
        self.kinds[site] = kind
        return x

    def map(self, x, fn):
        return fn(x)

    def embed(self, site, kind, tokens, w):
        return self._rec(site, kind, self.p[w][tokens] * self.mult.get(w, 1.0))

    def requant(self, site, kind, x):
        return self._rec(site, kind, x)

    def linear(self, site, kind, x, w, scales=None):
        return self._rec(site, kind, (x @ self.p[w].T) * self.mult.get(scales or w, 1.0))

    def norm(self, site, kind, x, g):
        ms = np.mean(x * x, axis=-1, keepdims=True) + self.eps
        return self._rec(site, kind, x * ms ** -0.5 * self.p[g] * self.mult.get(g, 1.0))

    def rope(self, site, kind, x, ltype):
        T, D = x.shape[1], x.shape[-1]
        inv = np.array(self.arch["rope"][ltype], dtype=np.uint32).view(np.float32).astype(np.float64)
        ang = np.arange(T, dtype=np.float64)[:, None] * inv[None, :]
        c = np.cos(ang)[None, :, None, :]
        s = np.sin(ang)[None, :, None, :]
        x1, x2 = x[..., : D // 2], x[..., D // 2:]
        return self._rec(site, kind, np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1))

    def attention(self, site, q, k, v, window):
        H, Hk = q.shape[2], k.shape[2]
        q = q.transpose(0, 2, 1, 3)
        k = np.repeat(k.transpose(0, 2, 1, 3), H // Hk, axis=1)
        v = np.repeat(v.transpose(0, 2, 1, 3), H // Hk, axis=1)
        s = q @ k.transpose(0, 1, 3, 2)
        s = np.where(causal_mask(q.shape[2], window), s, -np.inf)
        s = np.exp(s - s.max(axis=-1, keepdims=True))
        o = (s / s.sum(axis=-1, keepdims=True)) @ v
        return o.transpose(0, 2, 1, 3)

    def gelu(self, site, x):
        return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))

    def mul(self, site, kind, a, b):
        return self._rec(site, kind, a * b)

    def add(self, site, kind, a, b):
        return self._rec(site, kind, a + b)

    def scale(self, site, kind, x, c):
        return self._rec(site, kind, x * self.p[c])

    def logits(self, site, h, w, scales, softcap):
        lam = self._rec(site, LOGIT, (h @ self.p[w].T) * self.mult.get(scales, 1.0))
        if softcap is None:
            return lam, lam
        s = hexf(softcap)
        return lam, s * np.tanh(lam / s)


# --- integer model ------------------------------------------------------------------------------------------------


class Q:
    """An integer tensor t standing for t * 2^-f, clamped to `bits`."""

    __slots__ = ("bits", "f", "t")

    def __init__(self, t, f, bits):
        self.t, self.f, self.bits = t, f, bits


class IntArith:
    def __init__(self, im, ops, trace=False):
        self.im, self.o = im, ops
        self.cfg = im.cfg
        self.sat = {}
        self.trace = {} if trace else None
        self._w = {}

    # -- bookkeeping
    def bits(self, kind):
        return {ACT: self.cfg.act_bits, RESID: self.cfg.resid_bits, LOGIT: self.cfg.logit_bits}[kind]

    def _out(self, site, t, f, bits):
        t, n = self.o.clamp(t, bits)
        s = self.sat.setdefault(site, [0, 0])
        s[0] += n
        s[1] += int(np.prod(t.shape))
        if self.trace is not None:
            self.trace[site] = (self.o.numpy(t), f)
        return Q(t, f, bits)

    def _site(self, site, kind):
        return self.im.sites[site], self.bits(kind)

    def arr(self, name):
        if name not in self._w:
            self._w[name] = self.o.asarray(self.im.arrays[name])
        return self._w[name]

    def wt(self, name):
        key = name + ".T"
        if key not in self._w:
            self._w[key] = self.o.swap(self.o.asarray(self.im.arrays[name + ".w"]), 0, 1)
        return self._w[key]

    def map(self, x, fn):
        return Q(fn(x.t), x.f, x.bits)

    # -- ops
    def embed(self, site, kind, tokens, w):
        f, bits = self._site(site, kind)
        tok = np.asarray(tokens)
        rows = self.o.asarray(self.im.arrays[w + ".w"][tok])
        m = self.o.asarray(self.im.arrays[w + ".m"][tok])[..., None]
        s = self.o.asarray(self.im.arrays[w + ".s"][tok])[..., None]
        return self._out(site, self.o.requant(rows * m, s - f), f, bits)

    def requant(self, site, kind, x):
        f, bits = self._site(site, kind)
        return self._out(site, self.o.requant(x.t, x.f - f), f, bits)

    def linear(self, site, kind, x, w, scales=None):
        f, bits = self._site(site, kind)
        sc = scales or w
        qmax = self.im.meta[w]["qmax"]
        acc = self.o.matmul(x.t, self.wt(w), lim(x.bits), qmax)
        bound = lim(x.bits) * self.im.meta[w]["rowabs"] * self.im.meta[sc]["mmax"]
        if bound >= 1 << 62:
            raise OverflowError(f"{site}: accumulator bound 2^{bound.bit_length()} exceeds int64")
        y = self.o.requant(acc * self.arr(sc + ".m"), self.arr(sc + ".s") + (x.f - f))
        return self._out(site, y, f, bits)

    def norm(self, site, kind, x, g):
        f, bits = self._site(site, kind)
        o = self.o
        n = x.t.shape[-1]
        e = self.im.norm_eps(n, x.f)
        vmax = n * lim(x.bits) ** 2 + e
        if vmax >= 1 << 62:
            raise OverflowError(f"{site}: sum of squares bound exceeds 2^62")
        t = max(0, (62 - vmax.bit_length()) // 2)
        v = o.sum(x.t * x.t, -1, keepdims=True) + e
        sigma = o.isqrt(v << (2 * t))
        r = o.rne_div(o.asarray(np.int64(1 << RECIP)) + sigma * 0, sigma)
        u = o.requant(x.t * r, RECIP - t - NORM_FRAC)
        eg = self.im.consts[g][1]
        y = o.requant(u * self.arr(g + ".g"), NORM_FRAC + eg - f)
        return self._out(site, y, f, bits)

    def rope(self, site, kind, x, ltype):
        f, bits = self._site(site, kind)
        o = self.o
        T, D = x.t.shape[1], x.t.shape[-1]
        c, s = self.im.rope(ltype, T)
        c = o.asarray(c)[None, :, None, :]
        s = o.asarray(s)[None, :, None, :]
        x1, x2 = x.t[..., : D // 2], x.t[..., D // 2:]
        y = o.concat([x1 * c - x2 * s, x1 * s + x2 * c], -1)
        return self._out(site, o.requant(y, self.cfg.rope_bits + x.f - f), f, bits)

    def attention(self, site, q, k, v, window):
        o, cfg = self.o, self.cfg
        H, Hk = q.t.shape[2], k.t.shape[2]
        T = q.t.shape[1]
        qt = o.swap(q.t, 1, 2)
        kt = o.repeat(o.swap(k.t, 1, 2), H // Hk, 1)
        vt = o.repeat(o.swap(v.t, 1, 2), H // Hk, 1)
        s = o.matmul(qt, o.swap(kt, 2, 3), lim(q.bits), lim(k.bits))
        allowed = o.asarray(causal_mask(T, window).astype(np.int64)) == 1
        floor = -(1 << 62)
        mx = o.amax(o.where(allowed, s, floor), -1, keepdims=True)
        d = o.where(allowed, mx - s, 0)
        ex = self.im.exp_table()
        sh = q.f + k.f - cfg.exp_in_frac
        if sh < 0:
            d = o.minimum(d, len(ex))
        u = o.minimum(o.requant(d, sh), len(ex) - 1)
        e = o.where(allowed, o.asarray(ex)[u], 0)
        z = o.sum(e, -1, keepdims=True)
        acc = o.matmul(e, vt, int(ex[0]), lim(v.bits))
        y = o.swap(o.rne_div(acc, z), 1, 2)
        return self._out(site, y, v.f, v.bits)

    def gelu(self, site, x):
        o = self.o
        span = tables.gelu_span(x.f, lim(x.bits))
        tab = o.asarray(tables.gelu_table(x.f, span))
        idx = o.clip(x.t + span, 0, 2 * span - 1)
        y = o.where(x.t >= span, x.t, o.where(x.t < -span, 0, tab[idx]))
        return self._out(site, y, x.f, x.bits)

    def mul(self, site, kind, a, b):
        f, bits = self._site(site, kind)
        return self._out(site, self.o.requant(a.t * b.t, a.f + b.f - f), f, bits)

    def add(self, site, kind, a, b):
        f, bits = self._site(site, kind)
        return self._out(site, self.o.requant(a.t, a.f - f) + self.o.requant(b.t, b.f - f), f, bits)

    def scale(self, site, kind, x, c):
        f, bits = self._site(site, kind)
        m, s = self.im.consts[c]
        return self._out(site, self.o.requant(x.t * m, s + x.f - f), f, bits)

    def logits(self, site, h, w, scales, softcap):
        lam = self.linear(site, LOGIT, h, w, scales)
        if softcap is None:
            return lam, lam
        o, r = self.o, self.cfg.softcap_frac
        cap = hexf(softcap)
        span = tables.softcap_span(cap, r)
        tab = o.asarray(tables.softcap_table(cap, r))
        z = o.requant(lam.t, lam.f - r)
        capped = tab[o.clip(z, -span, span) + span]
        return lam, Q(capped, r, None)
