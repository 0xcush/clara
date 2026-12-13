"""One single-head attention block without layernorm over the 8 rows of a glyph, then mean-pool and a linear head.

    X  = X0 + P                                  X0: (T, 8) rows as tokens, P learned positions
    S  = (X Wq + bq)(X Wk + bk)^T / sqrt(dk)
    A  = softmax(S) by rows                      poly: E = p_exp(S), A = E * p_inv(sum_u E)
    X1 = X + A (X Wv + bv) Wo + bo
    X2 = X1 + act(X1 W1 + b1) W2 + b2            act: GELU or p_gelu
    logits = mean_t(X2) Wc + bc
"""

from __future__ import annotations

import numpy as np

from ..poly import SQRT2, Approx, bmm, exp, gelu, gelu_grad, inv, mm, tsum
from . import uniform

NAME = "block"
T, D, DK, DV, F, C = 8, 8, 8, 8, 16, 10
SCALE = 1.0 / (2.0 * SQRT2)  # 1 / sqrt(DK), DK = 8
SITES = ("exp", "inv", "gelu")
EXACT = {"exp": (exp, exp), "inv": (inv, lambda z: -1.0 / (z * z)), "gelu": (gelu, gelu_grad)}


def init(seed: int) -> dict:
    g = np.random.default_rng(seed)
    p = {"P": (g.random((T, D)) * 2.0 - 1.0) * 0.1}
    for name, (i, o) in {"q": (D, DK), "k": (D, DK), "v": (D, DV), "o": (DV, D), "1": (D, F), "2": (F, D),
                         "c": (D, C)}.items():
        p[f"W{name}"], p[f"b{name}"] = uniform(g, i, (i, o)), np.zeros(o)
    return p


def _acts(acts: dict[str, Approx] | None, mode: str):
    """Polynomials where given (mode "poly"), the original function at every other site."""
    if mode == "exact" or not acts:
        return EXACT
    return {s: (acts[s], acts[s].grad) if s in acts else EXACT[s] for s in SITES}


def lin(x, p, name):
    return mm(x, p[f"W{name}"]) + p[f"b{name}"]


def forward(p: dict, x0: np.ndarray, acts: dict[str, Approx] | None = None, mode: str = "poly"):
    fx = _acts(acts, mode)
    x = x0.reshape(len(x0), T, D) + p["P"]
    q, k, v = lin(x, p, "q"), lin(x, p, "k"), lin(x, p, "v")
    s = SCALE * bmm(q, np.swapaxes(k, 1, 2))
    e = fx["exp"][0](s)
    z = tsum(e, axis=2)
    r = fx["inv"][0](z)
    a = e * r[:, :, None]
    h = bmm(a, v)
    x1 = x + lin(h, p, "o")
    u = lin(x1, p, "1")
    gu = fx["gelu"][0](u)
    x2 = x1 + lin(gu, p, "2")
    pool = tsum(x2, axis=1) / T
    logits = lin(pool, p, "c")
    cache = {"x": x, "q": q, "k": k, "v": v, "s": s, "e": e, "z": z, "r": r, "a": a, "h": h, "x1": x1,
             "u": u, "gu": gu, "pool": pool, "sites": {"exp": s, "inv": z, "gelu": u}}
    return logits, cache


def _wgrad(x, d):
    """sum over every leading axis of x^T d."""
    return mm(x.reshape(-1, x.shape[-1]).T, d.reshape(-1, d.shape[-1])), tsum(d.reshape(-1, d.shape[-1]))


def backward(p: dict, c: dict, dlogits: np.ndarray, acts, mode: str, dsites: dict | None = None) -> dict:
    fx = _acts(acts, mode)
    ds = dsites or {}
    g = {}
    g["Wc"], g["bc"] = _wgrad(c["pool"], dlogits)
    dx2 = np.broadcast_to((mm(dlogits, p["Wc"].T) / T)[:, None, :], c["x"].shape)
    g["W2"], g["b2"] = _wgrad(c["gu"], dx2)
    du = mm(dx2, p["W2"].T) * fx["gelu"][1](c["u"]) + ds.get("gelu", 0.0)
    g["W1"], g["b1"] = _wgrad(c["x1"], du)
    dx1 = dx2 + mm(du, p["W1"].T)
    g["Wo"], g["bo"] = _wgrad(c["h"], dx1)
    dh = mm(dx1, p["Wo"].T)
    da = bmm(dh, np.swapaxes(c["v"], 1, 2))
    dv = bmm(np.swapaxes(c["a"], 1, 2), dh)
    dr = tsum(da * c["e"], axis=2)
    dz = dr * fx["inv"][1](c["z"]) + ds.get("inv", 0.0)
    de = da * c["r"][:, :, None] + dz[:, :, None]
    dsc = de * fx["exp"][1](c["s"]) + ds.get("exp", 0.0)
    dq = SCALE * bmm(dsc, c["k"])
    dk = SCALE * bmm(np.swapaxes(dsc, 1, 2), c["q"])
    dx = dx1
    for name, d in (("q", dq), ("k", dk), ("v", dv)):
        g[f"W{name}"], g[f"b{name}"] = _wgrad(c["x"], d)
        dx = dx + mm(d, p[f"W{name}"].T)
    g["P"] = tsum(dx, axis=0)
    return g
