"""Two small models for encrypted inference, each with a polynomial and an original-activation forward pass.

A model is its parameters plus one `Approx` per activation site. `mode="poly"` evaluates the polynomials
(the reference the encrypted pass is checked against); `mode="exact"` evaluates the original functions on the
same parameters, so poly vs exact is the approximation error and encrypted vs poly the encryption error.
Under "poly", a site missing from `acts` keeps its original function; training fits the sites in order.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..poly import Approx


def uniform(g: np.random.Generator, fan_in: int, shape) -> np.ndarray:
    """U(-a, a), a = sqrt(3 / fan_in): unit-variance pre-activations for unit-variance inputs."""
    a = np.sqrt(3.0 / fan_in)
    return (g.random(shape) * 2.0 - 1.0) * a


def arrays(params: dict, acts: dict[str, Approx]) -> dict[str, np.ndarray]:
    out = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
    for site, a in acts.items():
        out[f"act.{site}.range"] = np.array([a.lo, a.hi])
        out[f"act.{site}.coef"] = np.asarray(a.coef, dtype=np.float64)
    return out


def digest(arrs: dict[str, np.ndarray]) -> str:
    """sha256 over the arrays sorted by name: name, shape as JSON, then little-endian float64 bytes (C order)."""
    h = hashlib.sha256()
    for name in sorted(arrs):
        a = np.ascontiguousarray(arrs[name], dtype="<f8")
        h.update(name.encode() + b"\0" + json.dumps(list(a.shape)).encode() + b"\0")
        h.update(a.tobytes())
    return h.hexdigest()


def save(path: Path, params: dict, acts: dict[str, Approx]) -> str:
    arrs = arrays(params, acts)
    np.savez(path, **arrs)
    return digest(arrs)


def load(path: Path) -> tuple[dict, dict[str, Approx], str]:
    with np.load(path) as z:
        arrs = {k: z[k] for k in z.files}
    params = {k: v for k, v in arrs.items() if not k.startswith("act.")}
    sites = sorted({k.split(".")[1] for k in arrs if k.startswith("act.")})
    fn = {"gelu": "gelu", "exp": "exp", "inv": "inv"}
    acts = {s: Approx(fn[s], *map(float, arrs[f"act.{s}.range"]), arrs[f"act.{s}.coef"]) for s in sites}
    return params, acts, digest(arrs)
