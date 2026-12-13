"""T10 plaintext row: latency of the plaintext polynomial forward pass, same weights and inputs as the CKKS run.

    uv run --project fhe --python 3.11 python paper/scripts/plain_latency.py WEIGHTS_DIR [--n 32] [--reps 200]

WEIGHTS_DIR is the `weights/` directory fhe/bench_infer.py --out leaves behind, so the three settings of
Table T10 share one set of weights. Reports the median and p95 milliseconds per pass over the batch, numpy only.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fhe"))

import bench_infer  # noqa: E402
from clara_fhe import data  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("weights", type=Path)
    ap.add_argument("--n", type=int, default=data.QUICK_EVAL)
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args(argv)
    x, _ = data.eval_subset(a.n)
    out = {}
    for name, model in bench_infer.MODELS.items():
        params, acts, sha = bench_infer.load(a.weights / f"{name}.npz")
        model.forward(params, x, acts, "poly")  # warm
        ms = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            model.forward(params, x, acts, "poly")
            ms.append((time.perf_counter() - t0) * 1e3)
        ms.sort()
        out[name] = {"n": a.n, "reps": a.reps, "weights_sha256": sha, "median_ms": statistics.median(ms),
                     "p95_ms": ms[int(0.95 * (len(ms) - 1))]}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
