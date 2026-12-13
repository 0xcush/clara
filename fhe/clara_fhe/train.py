"""Deterministic two-stage training of both models; writes <model>.npz and <model>.json to --out.

    uv run --project fhe python -m clara_fhe.train --out runs/fhe-infer-weights [--models mlp block]

Stage 1 trains with the original activations and a soft penalty that keeps each activation's input inside a
target interval, so that a low-degree polynomial can cover it. Sites are then fitted in forward order: the
input range of a site observed over the whole training set, with the polynomials of the sites before it
already in place, widened by MARGIN of its width on each side, is where its polynomial is fitted (Chebyshev
truncation, inputs scaled to [-1, 1]). Stage 2 continues from the stage-1 weights with the polynomials in
place of the activations, penalising inputs outside the fitted range. The stage-2 parameters and the
polynomials are the model.

Full-batch Adam on squared error to one-hot targets: the loss and every update are polynomial or use only
correctly rounded operations (`poly.py`), so the sha256 printed for each model is reproducible on any machine
with the pinned numpy. Weights are generated output and are never committed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import data, poly
from .models import arrays, block, digest, mlp, save

MODELS = {"mlp": mlp, "block": block}
MARGIN = 0.05
GELU_TARGET = 1e-2
DEGREES = range(2, 9)
CONFIG = {
    "mlp": {"seed": 11, "steps": (300, 150), "lr": (1e-2, 3e-3), "penalty": 30.0,
            "limits": {"gelu": 1.7}, "degree": {"gelu": None}},
    "block": {"seed": 12, "steps": (300, 150), "lr": (1e-2, 3e-3), "penalty": 30.0,
              "limits": {"exp": 1.0, "gelu": 1.7}, "degree": {"exp": 2, "inv": 2, "gelu": None}},
}


class Adam:
    def __init__(self, params: dict, lr: float, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.b1t, self.b2t = 1.0, 1.0  # running powers, multiplied rather than taken with pow()

    def step(self, params: dict, grads: dict) -> None:
        self.b1t *= self.b1
        self.b2t *= self.b2
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1.0 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1.0 - self.b2) * grads[k] * grads[k]
            mh, vh = self.m[k] / (1.0 - self.b1t), self.v[k] / (1.0 - self.b2t)
            params[k] = params[k] - self.lr * mh / (np.sqrt(vh) + self.eps)


def onehot(y: np.ndarray) -> np.ndarray:
    return (y[:, None] == np.arange(data.CLASSES)[None, :]).astype(np.float64)


def penalty(sites: dict, bounds: dict, weight: float) -> tuple[float, dict]:
    """weight * mean(relu(|t| - 1)^2) per site, t = (x - c) / w for the site's (c, w); value and gradient."""
    total, grads = 0.0, {}
    for s, (c, w) in bounds.items():
        t = (sites[s] - c) / w
        over = np.maximum(np.abs(t) - 1.0, 0.0)
        n = t.size
        total += weight * float(poly.tsum((over * over).reshape(-1))) / n
        grads[s] = weight * 2.0 * over * np.sign(t) / (n * w)
    return total, grads


def run_stage(model, params, x, y, acts, mode, steps, lr, bounds, weight, log):
    opt, target, n = Adam(params, lr), onehot(y), len(x)
    for it in range(steps):
        logits, cache = model.forward(params, x, acts, mode)
        diff = logits - target
        loss = float(poly.tsum((diff * diff).reshape(-1))) / n
        pen, dsites = penalty(cache["sites"], bounds, weight)
        grads = model.backward(params, cache, 2.0 * diff / n, acts, mode, dsites)
        opt.step(params, grads)
        if it % 100 == 0 or it == steps - 1:
            log(f"  {mode:5s} step {it:4d} loss {loss:.5f} penalty {pen:.2e}")
    return params


def accuracy(logits: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.argmax(logits, axis=1) == y))


def observed(model, params, x, acts, mode) -> dict:
    _, cache = model.forward(params, x, acts, mode)
    return {s: (float(np.min(v)), float(np.max(v))) for s, v in cache["sites"].items()}


def train(name: str, log=print) -> tuple[dict, dict, dict]:
    """Returns (params, acts, summary); deterministic in the config above."""
    model, cfg = MODELS[name], CONFIG[name]
    x, y = data.splits()["train"]
    params = model.init(cfg["seed"])
    log(f"{name}: stage 1, original activations")
    lim = {s: (0.0, v) for s, v in cfg["limits"].items()}
    run_stage(model, params, x, y, None, "exact", cfg["steps"][0], cfg["lr"][0], lim, cfg["penalty"], log)
    acts, tables, chosen, ranges = {}, {}, {}, {}
    for s in model.SITES:
        ranges[s] = lo, hi = observed(model, params, x, acts, "poly")[s]
        tables[s] = poly.tradeoff(s, lo, hi, MARGIN, DEGREES)
        d = cfg["degree"][s]
        if d is None:
            d = poly.lowest_degree(tables[s], GELU_TARGET) or max(DEGREES)
        chosen[s] = d
        acts[s] = poly.fit(s, lo, hi, d, MARGIN)
    log(f"{name}: stage 2, polynomials " + ", ".join(f"{s} deg {chosen[s]} on [{acts[s].lo:.3f}, {acts[s].hi:.3f}]"
                                                   for s in model.SITES))
    fitted = {s: (a.mid, a.half) for s, a in acts.items()}
    run_stage(model, params, x, y, acts, "poly", cfg["steps"][1], cfg["lr"][1], fitted, cfg["penalty"], log)
    lp, cache = model.forward(params, x, acts, "poly")
    le, _ = model.forward(params, x, None, "exact")
    summary = {
        "model": name, "config": {**cfg, "steps": list(cfg["steps"]), "lr": list(cfg["lr"])},
        "margin": MARGIN, "gelu_target_max_abs": GELU_TARGET,
        "observed_for_fit": {s: list(r) for s, r in ranges.items()},
        "fitted": {s: a.to_dict() for s, a in acts.items()},
        "degree": chosen, "tradeoff": tables,
        "fit_error": {s: a.errors() for s, a in acts.items()},
        "train_outside_fitted": {s: acts[s].outside(cache["sites"][s]) for s in model.SITES},
        "train_accuracy": {"poly": accuracy(lp, y), "exact": accuracy(le, y)},
        "train_data_sha256": data.digest(x, y),
        "weights_sha256": digest(arrays(params, acts)),
    }
    return params, acts, summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        params, acts, summary = train(name, log=lambda m: print(m, file=sys.stderr, flush=True))
        sha = save(args.out / f"{name}.npz", params, acts)
        assert sha == summary["weights_sha256"]
        (args.out / f"{name}.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(f"{name} sha256 {sha}")


if __name__ == "__main__":
    main()
