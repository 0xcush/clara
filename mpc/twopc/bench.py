"""2PC inference bench for the clara_fhe MLP (loopback).

    uv run --project mpc/twopc --python 3.11 python mpc/twopc/bench.py --quick
    uv run --project mpc/twopc --python 3.11 python mpc/twopc/bench.py --out DIR

--quick: 32 eval inputs, 1 timed run. Full: 512 inputs, 5 runs. Trains weights into
a temp dir (or --weights) via clara_fhe.train. Refuses --seed: dealer randomness
must be a CSPRNG (same stance as fhe/bench_infer.py).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # repo root when laid out as mpc/twopc/bench.py

from clara_fhe import data  # noqa: E402
from clara_fhe.models import load, mlp  # noqa: E402
from clara_twopc.fixed import FRAC_BITS, LX_BITS, MOD_BITS  # noqa: E402
from clara_twopc.session import SECURITY_LABEL, run_mlp_session  # noqa: E402
from clara_twopc.truncate import trunc_error_bound, trunc_fail_prob, trunc_statement  # noqa: E402

SEEDING = (
    "Not seeded. The dealer draws Beaver triples from secrets/os.urandom; a seeded "
    "dealer is test-only and this bench refuses --seed (same stance as fhe/bench_infer.py)."
)


def _err(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(a - b)
    return {
        "max_abs": float(np.max(d)),
        "mean_abs": float(np.mean(d)),
        "argmax_agreement": float(np.mean(np.argmax(a, 1) == np.argmax(b, 1))),
    }


def _stats(xs: list[float]) -> dict:
    xs = sorted(xs)
    return {
        "median": float(statistics.median(xs)),
        "p95": float(xs[max(0, int(np.ceil(0.95 * len(xs))) - 1)]),
        "min": float(xs[0]),
        "max": float(xs[-1]),
        "n": len(xs),
    }


def run_model(name: str, weights: Path, n_eval: int, runs: int) -> dict:
    if name != "mlp":
        raise SystemExit(f"only mlp is implemented in this prototype; got {name}")
    params, acts, sha = load(weights / f"{name}.npz")
    x, y = data.eval_subset(n_eval)
    plain, _ = mlp.forward(params, x, acts, "poly")
    latencies = []
    errs = []
    bytes_rows = []
    rounds_rows = []
    last = None
    for _ in range(runs):
        t0 = time.perf_counter()
        out = run_mlp_session(params, acts, x, seed=None)
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed / n_eval)
        errs.append(_err(out["logits"], plain))
        bytes_rows.append(out["bytes_sent"])
        rounds_rows.append(out["rounds"])
        last = out
    acc = lambda lg: float(np.mean(np.argmax(lg, 1) == y))  # noqa: E731
    worst = max(errs, key=lambda e: e["max_abs"])
    # bytes should be stable across runs for fixed shapes
    b0 = bytes_rows[0]
    return {
        "model": name,
        "workload": f"twopc/{name}",
        "weights_sha256": sha,
        "n_params": int(sum(v.size for v in params.values())),
        "eval": {
            "n": n_eval,
            "definition": f"data.eval_subset({n_eval})",
            "sha256": data.digest(x, y),
        },
        "accuracy": {"poly": acc(plain), "twopc": acc(last["logits"])},
        "accuracy_delta": acc(last["logits"]) - acc(plain),
        "error_vs_poly": {
            **worst,
            "runs": runs,
            "per_run_max_abs": [e["max_abs"] for e in errs],
            "median_max_abs": statistics.median(e["max_abs"] for e in errs),
        },
        "latency_s_per_input": _stats(latencies),
        "bytes_sent": b0,
        "rounds": rounds_rows[0],
        "network": "loopback",
        "security_label": SECURITY_LABEL,
        "fixed_point": {
            "mod_bits": MOD_BITS,
            "frac_bits": FRAC_BITS,
            "lx_bits": LX_BITS,
            "trunc_error_bound": trunc_error_bound(),
            "trunc_fail_prob": trunc_fail_prob(),
            "statement": trunc_statement(),
        },
        "truncation": last["truncation"],
    }


def markdown(rep: dict) -> str:
    L = [
        "# clara_twopc 2PC inference",
        "",
        f"- created: {rep['created_utc']}",
        f"- command: `{rep['command']}`",
        f"- {rep['runs']} timed run(s); randomness: {rep['randomness']}",
        f"- network: {rep['network']}",
        "",
        "## Security",
        "",
        rep["security"],
        "",
        "| model | security label |",
        "|---|---|",
    ]
    for r in rep["results"]:
        L.append(f"| {r['model']} | {r['security_label']} |")
    L += [
        "",
        "## Accuracy and error (vs poly plaintext)",
        "",
        "| model | n | acc poly | acc 2pc | accuracy delta | max abs | mean abs | argmax agree |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rep["results"]:
        e = r["error_vs_poly"]
        L.append(
            f"| {r['model']} | {r['eval']['n']} | {r['accuracy']['poly']:.4f} | "
            f"{r['accuracy']['twopc']:.4f} | {r['accuracy_delta']:+.4f} | "
            f"{e['max_abs']:.2e} | {e['mean_abs']:.2e} | {e['argmax_agreement']:.4f} |"
        )
    L += [
        "",
        "## Latency and communication",
        "",
        "| model | ms/input median | ms/input p95 | bytes dealer | bytes p0 | bytes p1 | rounds | network |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rep["results"]:
        lat = r["latency_s_per_input"]
        b = r["bytes_sent"]
        L.append(
            f"| {r['model']} | {lat['median']*1e3:.2f} | {lat['p95']*1e3:.2f} | "
            f"{b['dealer']} | {b['p0']} | {b['p1']} | {r['rounds']} | {r['network']} |"
        )
    L += [
        "",
        "## Fixed-point",
        "",
        rep["results"][0]["fixed_point"]["statement"] if rep["results"] else "",
        "",
    ]
    return "\n".join(L) + "\n"


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--quick", action="store_true", help=f"{data.QUICK_EVAL} inputs, 1 run")
    ap.add_argument("--runs", type=int)
    ap.add_argument("--n-eval", type=int)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--models", nargs="*", default=["mlp"], choices=["mlp"])
    ap.add_argument("--seed", help=argparse.SUPPRESS)
    return ap


def main() -> None:
    ap = parser()
    args = ap.parse_args()
    if args.seed is not None:
        ap.error("--seed: dealer randomness cannot be seeded in the bench; " + SEEDING)
    args.runs = args.runs or (1 if args.quick else 5)
    n_eval = args.n_eval or (data.QUICK_EVAL if args.quick else data.N_EVAL)
    if not 1 <= n_eval <= data.N_EVAL:
        ap.error(f"--n-eval must be in 1..{data.N_EVAL}")

    if args.weights is None:
        td = tempfile.mkdtemp(prefix="clara-twopc-weights-")
        args.weights = Path(td)
        cmd = [
            sys.executable,
            "-m",
            "clara_fhe.train",
            "--out",
            str(args.weights),
            "--models",
            *args.models,
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            sys.stderr.write(p.stderr)
            sys.exit("training failed")
        for line in p.stdout.splitlines():
            print(line, flush=True)

    results = [run_model(name, args.weights, n_eval, args.runs) for name in args.models]
    rep = {
        "schema_version": "clara.twopc.infer/0",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join([Path(sys.executable).name] + sys.argv),
        "runs": args.runs,
        "quick": args.quick,
        "randomness": SEEDING,
        "network": "loopback",
        "security": SECURITY_LABEL + ". " + trunc_statement(),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        },
        "results": results,
    }
    md = markdown(rep)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
        (args.out / "report.md").write_text(md)
        print(f"wrote {args.out / 'report.json'} and {args.out / 'report.md'}")
    else:
        sys.stdout.write(md)

    for r in results:
        lat = r["latency_s_per_input"]
        b = r["bytes_sent"]
        print(
            f"twopc: {r['model']} n={r['eval']['n']} "
            f"acc_delta={r['accuracy_delta']:+.4f} max_abs={r['error_vs_poly']['max_abs']:.2e} "
            f"ms/input={lat['median']*1e3:.2f} "
            f"bytes_p0={b['p0']} bytes_p1={b['p1']} rounds={r['rounds']} "
            f"network loopback",
            flush=True,
        )


if __name__ == "__main__":
    main()
