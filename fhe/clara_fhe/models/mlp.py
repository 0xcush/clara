"""64-32-10 MLP: logits = act(x W1 + b1) W2 + b2, x the flattened 8 x 8 glyph; act is GELU or its fit."""

from __future__ import annotations

import numpy as np

from ..poly import Approx, gelu, gelu_grad, mm, tsum
from . import uniform

NAME = "mlp"
D_IN, D_HID, D_OUT = 64, 32, 10
SITES = ("gelu",)


def init(seed: int) -> dict:
    g = np.random.default_rng(seed)
    return {"W1": uniform(g, D_IN, (D_IN, D_HID)), "b1": np.zeros(D_HID),
            "W2": uniform(g, D_HID, (D_HID, D_OUT)), "b2": np.zeros(D_OUT)}


def _act(acts: dict[str, Approx] | None, mode: str):
    if mode == "exact" or not acts or "gelu" not in acts:
        return gelu, gelu_grad
    a = acts["gelu"]
    return a, a.grad


def forward(p: dict, x: np.ndarray, acts: dict[str, Approx] | None = None, mode: str = "poly"):
    """Returns logits (n, 10) and the cache for `backward`; cache["sites"] holds each activation's input."""
    f, _ = _act(acts, mode)
    x = x.reshape(len(x), D_IN)
    z1 = mm(x, p["W1"]) + p["b1"]
    h = f(z1)
    logits = mm(h, p["W2"]) + p["b2"]
    return logits, {"x": x, "z1": z1, "h": h, "sites": {"gelu": z1}}


def backward(p: dict, cache: dict, dlogits: np.ndarray, acts, mode: str, dsites: dict | None = None) -> dict:
    _, df = _act(acts, mode)
    x, z1, h = cache["x"], cache["z1"], cache["h"]
    g = {"W2": mm(h.T, dlogits), "b2": tsum(dlogits)}
    dz1 = mm(dlogits, p["W2"].T) * df(z1)
    if dsites:
        dz1 = dz1 + dsites["gelu"]
    g["W1"], g["b1"] = mm(x.T, dz1), tsum(dz1)
    return g
