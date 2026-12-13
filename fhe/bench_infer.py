"""Encrypted inference of the MLP and the attention block: accuracy, error split, latency, sizes, depth, memory.

    uv run --project fhe python fhe/bench_infer.py --out runs/fhe-infer-bench [--quick] [--runs N] [--n-eval N]
        [--weights DIR] [--models mlp block] [--backend tenseal|openfhe|desilofhe] [--gpu] [--ring-dim N]

Without --weights the models are trained first (clara_fhe.train, deterministic; about a minute on CPU) into
--out/weights. Each model runs in its own process, so peak RSS is per model. The eval subset is the first
--n-eval samples of the fixed eval split (quick: 32, full: 512); all of them share one ciphertext per input
feature, so one forward pass serves the whole subset. Writes report.json and report.md to --out, which must not
be a tracked part of a git work tree, and exits non-zero when an encrypted logit leaves the stated tolerance.

Key and encryption randomness is not seeded and cannot be from here (SEEDING); the stable encryption-error
figure is the median of the per-run maxima over the --runs runs, reported beside their measured range.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import math
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bench  # noqa: E402
from clara_fhe import backend, data, infer, poly, train  # noqa: E402
from clara_fhe.models import block, load, mlp  # noqa: E402

MODELS = {"mlp": mlp, "block": block}
# Encrypted vs poly-plaintext logits, max abs over the subset: a tolerance set from measurement, not derived:
# about 5x the worst of 10 measured runs (tenseal, N = 2^14, n = 512; README). The poly model is the reference.
TOLERANCE = {"mlp": 3e-6, "block": 4.5e-3}

# HomomorphicEncryption.org 128-bit classical limit on log2 QP for a uniform ternary secret, as SEAL tabulates
# it (CoeffModulus.MaxBitCount(N, TC128); tests/test_infer.py checks the two agree).
TC128_MAX_BITS = {1024: 27, 2048: 54, 4096: 109, 8192: 218, 16384: 438, 32768: 881}

SEEDING = (
    "Not seeded. tenseal 0.3.18 exposes SEAL's seeded factory (EncryptionParameters.set_random_generator("
    "Blake2xbPRNGFactory(seed))), but a seeded factory restarts the same stream for every draw in the context: "
    "two encryptions of one plaintext come out identical, and the components of a relinearisation key share "
    "their mask and error, which exposes s^2 (tests/test_infer.py shows both). A run seeded that way has "
    "neither the noise distribution nor the security of a real run, and per-draw seeds cannot be set from "
    "Python, so key generation and encryption use SEAL's CSPRNG. Weights and eval data are seeded."
)

SECURITY = (
    "The claim is each row's security label, computed from the backend that ran (security_label): proven "
    "(IND-CPA) only where that backend reported N and every prime and log2 QP is within the "
    "HomomorphicEncryption.org 128-bit classical table; otherwise no claim. What a proven label assumes: "
    "decision-RLWE at that row's parameters with a uniform ternary secret. "
    "Roles: the data owner generates the keys, encrypts the glyphs and alone decrypts the logits; the model "
    "owner evaluates with its weights and polynomial coefficients in plaintext. Protected: the inputs, every "
    "intermediate activation and the logits, against the evaluator and anyone who sees only ciphertexts and "
    "evaluation keys. Not protected: the weights, which the evaluator holds in the clear (they are its own, and "
    "nothing here hides them from the data owner either: the logits it decrypts allow the usual query-based "
    "model extraction); the circuit shape (layer sizes, polynomial degrees), which is public; correctness "
    "against a malicious evaluator (honest-but-curious only, nothing authenticates the result); circuit privacy "
    "(not claimed). In this benchmark both roles run in one process, which measures cost and error and protects "
    "nothing from whoever controls the machine; on the testbed a key generated in the session is readable by "
    "the node's admins while it runs. CKKS is not IND-CPA^D (Li and Micciancio, EUROCRYPT 2021, "
    "doi:10.1007/978-3-030-77870-5_23): decrypted logits handed to an untrusted party can leak the secret key, "
    "and no provable noise flooding is applied (SEAL adds none). The logits therefore go only to the key holder. "
    "desilofhe rows carry no security claim: the library exposes neither its parameters nor a security level."
)


def eval_n(args) -> int:
    return args.n_eval or (data.QUICK_EVAL if args.quick else data.N_EVAL)


def _err(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(a - b)
    return {"max_abs": float(np.max(d)), "mean_abs": float(np.mean(d)),
            "argmax_agreement": float(np.mean(np.argmax(a, 1) == np.argmax(b, 1)))}


def security_label(row: dict) -> str:
    """The per-row claim: proven only for parameters the backend reported in full and that pass TC128."""
    if row.get("backend") in backend.OPT_IN:
        return backend.NO_CLAIM
    p = row.get("params") or {}
    n, q, sp = p.get("ring_dim"), p.get("moduli_bits"), p.get("special_bits")
    if not (n in TC128_MAX_BITS and q and sp) or not str(p.get("security", "")).startswith("TC128"):
        return backend.NO_CLAIM
    bits = sum(math.ceil(b - 1e-9) for b in [*q, *sp])
    if bits > TC128_MAX_BITS[n]:
        return backend.NO_CLAIM
    return (f"proven (IND-CPA) under decision-RLWE, uniform ternary secret, N = {n}, log2 QP = {bits} <= "
            f"{TC128_MAX_BITS[n]} (128-bit classical); honest-but-curious, CKKS IND-CPA^D caveat (security)")


def enc_summary(errs: list[dict], tol: float) -> dict:
    """Worst run (checked against the tolerance), the median of per-run maxima, and their measured range."""
    worst = max(errs, key=lambda e: e["max_abs"])
    m = [e["max_abs"] for e in errs]
    return {**worst, "runs": len(errs), "per_run_max_abs": m, "median_max_abs": statistics.median(m),
            "range_max_abs": [min(m), max(m)], "tolerance": tol, "within": worst["max_abs"] <= tol}


def child(args) -> dict:
    name, model = args.child, MODELS[args.child]
    params, acts, sha = load(Path(args.weights) / f"{name}.npz")
    x, y = data.eval_subset(eval_n(args))
    exact, _ = model.forward(params, x, None, "exact")
    plain, cache = model.forward(params, x, acts, "poly")
    pl = infer.plan(name, x, params, acts)
    prm = infer.ckks_params(pl, ring_dim=args.ring_dim)

    t = {"keygen": [], "encrypt": [], "eval": [], "decrypt": []}
    errs, threads, be = [], 0, None
    for _ in range(args.runs):
        if be is not None:
            be.close()
        t0 = time.perf_counter()
        be = backend.make(args.backend, prm, gpu=args.gpu)
        be.keygen()
        t["keygen"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        cts = [be.encrypt(v) for v in infer.pack(name, x)]
        t["encrypt"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        outs = infer.evaluate(name, be, cts, params, acts)
        t["eval"].append(time.perf_counter() - t0)
        threads = max(threads, bench._threads())
        t0 = time.perf_counter()
        enc = infer.unpack(name, be, outs, len(x))
        t["decrypt"].append(time.perf_counter() - t0)
        errs.append(_err(enc, plain))
    info = be.info()
    acc = lambda lg: float(np.mean(np.argmax(lg, 1) == y))  # noqa: E731
    sites = {}
    for s, a in acts.items():
        fe = a.errors()
        sites[s] = {"range": [a.lo, a.hi], "degree": a.degree, "depth": poly.depth(a.degree),
                    "fit_max_abs": fe["max_abs"], "fit_mean_abs": fe["mean_abs"],
                    "eval_outside_fraction": a.outside(cache["sites"][s]),
                    "tradeoff": poly.tradeoff(s, a.lo, a.hi, 0.0, train.DEGREES)}
    res = {
        "model": name, "workload": f"infer/{name}", "backend": be.name,
        "device": ("gpu (desilofhe mode='gpu', untested)" if args.gpu else "cpu") + f", backend {be.name}",
        "weights_sha256": sha, "n_params": int(sum(v.size for v in params.values())),
        "eval": {"n": len(x), "definition": f"data.eval_subset({len(x)}): glyphs(seed={data.EVAL_SEED}, "
                 f"n={data.N_EVAL})[:{len(x)}]", "sha256": data.digest(x, y)},
        "accuracy": {"original": acc(exact), "poly": acc(plain), "encrypted": acc(enc)},
        "approximation_error": _err(plain, exact),
        "encryption_error": enc_summary(errs, TOLERANCE[name]),
        "shadow_vs_poly_max_abs": float(np.max(np.abs(pl.shadow_logits - plain))),
        "depth": pl.depth, "peak_slot_magnitude": pl.peak, "activations": sites,
        "params": info.__dict__,
        "latency_s": {k: bench._stats(v) for k, v in t.items()},
        "sizes_bytes": {"input_ciphertexts": len(cts), "input_bytes": sum(be.ciphertext_bytes(c) for c in cts),
                        "output_ciphertexts": len(outs),
                        "output_bytes": sum(be.ciphertext_bytes(o.ct) for o in outs),
                        "keys": be.key_bytes(), "secret_key": "not serialised"},
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "threads_observed": threads,
    }
    res["security_label"] = security_label(res)
    be.close()
    return res


def _fmt(x) -> str:
    return "n/a" if x is None else f"{x:.2e}"


def _ms(s: dict) -> str:
    return f"{s['median'] * 1e3:.0f} [{s['min'] * 1e3:.0f}, {s['max'] * 1e3:.0f}]"


def markdown(rep: dict) -> str:
    env = rep["environment"]
    L = ["# clara_fhe encrypted inference", "",
         f"- created: {rep['created_utc']}", f"- command: `{rep['command']}`",
         f"- commit: {rep['git_commit']}{' (dirty)' if rep['git_dirty'] else ''}",
         f"- host: {env['cpu']}, {env['cpu_count']} CPUs, OMP_NUM_THREADS={env['omp_num_threads']}",
         "- versions: " + ", ".join(f"{k} {v}" for k, v in env["versions"].items()),
         f"- {rep['runs']} timed runs per model, fresh keys each; randomness: {rep['randomness']}", "",
         "## Security", "", rep["security"], "", "| model | backend | security label |", "|---|---|---|",
         *[f"| {r['model']} | {r['backend']} | {r['security_label']} |" for r in rep["results"]], "",
         "## Models", "",
         "| model | params | weights sha256 | eval subset | eval sha256 |", "|---|---|---|---|---|"]
    for r in rep["results"]:
        L.append(f"| {r['model']} | {r['n_params']} | `{r['weights_sha256']}` | {r['eval']['definition']} | "
                 f"`{r['eval']['sha256'][:16]}...` |")
    L += ["", "## Accuracy and error", "",
          "Same weights throughout. Approximation error: poly plaintext vs the original activations (GELU, exp, "
          "1/x). Encryption error: decrypted logits vs poly plaintext; enc max, mean and argmax agreement are "
          "the worst run, which the tolerance checks. enc max median is the median of the per-run maxima over "
          "K runs (keys not seeded: steadier than one run, not bit-reproducible); enc max range is the "
          "measured spread over those runs, not a bound. The tolerance is set from measurement, not derived. "
          "Errors are on logits.", "",
          "| model | backend | device | n | acc original | acc poly | acc encrypted | approx max | approx mean | "
          "approx argmax agree | enc max | enc mean | enc argmax agree | enc max median (K) | "
          "enc max range (measured) | enc tolerance | within |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["results"]:
        a, ap, en = r["accuracy"], r["approximation_error"], r["encryption_error"]
        L.append(f"| {r['model']} | {r['backend']} | {r['device']} | {r['eval']['n']} | {a['original']:.4f} | "
                 f"{a['poly']:.4f} | {a['encrypted']:.4f} | {_fmt(ap['max_abs'])} | {_fmt(ap['mean_abs'])} | "
                 f"{ap['argmax_agreement']:.4f} | {_fmt(en['max_abs'])} | {_fmt(en['mean_abs'])} | "
                 f"{en['argmax_agreement']:.4f} | {_fmt(en['median_max_abs'])} ({en['runs']}) | "
                 f"{_fmt(en['range_max_abs'][0])} to {_fmt(en['range_max_abs'][1])} | {_fmt(en['tolerance'])} | "
                 f"{en['within']} |")
    L += ["", "Shadow pass (the encrypted circuit on float64, no noise) vs poly plaintext: " + ", ".join(
        f"{r['model']} {_fmt(r['shadow_vs_poly_max_abs'])}" for r in rep["results"]) + ".", "",
          "## Activations", "",
          f"Each polynomial is a Chebyshev truncation on the input range observed over the training set (upstream "
          f"polynomials in place), widened by {rep['margin']:.0%} of its width on each side; inputs are scaled to "
          f"[-1, 1]. Errors are against the original function on a {poly.GRID}-point grid of that range. GELU "
          f"target: max error <= {rep['gelu_target']:.0e} at the lowest degree reaching it. Outside: share of "
          "this eval subset's inputs to the site that fall outside the fitted range.", "",
          "| model | site | range | degree | depth | max err | mean err | outside (eval) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rep["results"]:
        for s, a in r["activations"].items():
            L.append(f"| {r['model']} | {s} | [{a['range'][0]:.4f}, {a['range'][1]:.4f}] | {a['degree']} | "
                     f"{a['depth']} | {_fmt(a['fit_max_abs'])} | {_fmt(a['fit_mean_abs'])} | "
                     f"{a['eval_outside_fraction']:.4f} |")
    L += [""] + [f"- {line}" for line in rep["gelu_statement"]]
    L += ["", "## Degree vs error vs depth", "",
          "Same range per site, degrees 2 to 8. Depth: levels of the factored evaluation (squares, then a product "
          "tree), with the input's affine map folded into the layer before. Degrees 2k and 2k+1 tie where the "
          "fitted function is odd plus a low-degree term.", "",
          "| model | site | " + " | ".join(f"d={d}" for d in train.DEGREES) + " |",
          "|---|---|" + "---|" * len(train.DEGREES)]
    for r in rep["results"]:
        for s, a in r["activations"].items():
            L.append(f"| {r['model']} | {s} max | " + " | ".join(_fmt(t["max_abs"]) for t in a["tradeoff"]) + " |")
            L.append(f"| {r['model']} | {s} mean | " + " | ".join(_fmt(t["mean_abs"]) for t in a["tradeoff"]) + " |")
            L.append(f"| {r['model']} | {s} depth | " + " | ".join(str(t["depth"]) for t in a["tradeoff"]) + " |")
    L += ["", "## Parameters", "",
          "| model | backend | N | log2 Q | primes (bits) | P (bits) | scale | depth used | slots | rotation keys | "
          "security |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["results"]:
        p = r["params"]
        primes = "not exposed" if p["moduli_bits"] is None else " ".join(f"{b:.0f}" for b in p["moduli_bits"])
        special = "n/a" if p["special_bits"] is None else " ".join(f"{b:.0f}" for b in p["special_bits"])
        rots = r["sizes_bytes"]["keys"]["rotation"]
        L.append(f"| {r['model']} | {r['backend']} | {p['ring_dim']} | {p['log2_q']} | {primes} | {special} | "
                 f"2^{p['scale_bits']} | {r['depth']} | {p['slots']} | {'none' if not rots else 'steps 1..7'} | "
                 f"{p['security']} |")
    L += ["", "## Latency (ms, median [min, max])", "",
          "One forward pass covers the whole subset and costs the same for one sample; eval / n is the cost "
          "amortised over this subset.", "",
          "| model | backend | device | keygen | encrypt | eval | decrypt | eval / n | threads | peak RSS MiB |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["results"]:
        lat = r["latency_s"]
        L.append(f"| {r['model']} | {r['backend']} | {r['device']} | {_ms(lat['keygen'])} | {_ms(lat['encrypt'])} | "
                 f"{_ms(lat['eval'])} | {_ms(lat['decrypt'])} | {lat['eval']['median'] * 1e3 / r['eval']['n']:.1f} | "
                 f"{r['threads_observed']} | {r['peak_rss_mib']:.0f} |")
    L += ["", "## Sizes (bytes, serialised)", "",
          "| model | input cts | input bytes | output cts | output bytes | public key | relin key | rotation keys |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rep["results"]:
        s = r["sizes_bytes"]
        L.append(f"| {r['model']} | {s['input_ciphertexts']} | {s['input_bytes']} | {s['output_ciphertexts']} | "
                 f"{s['output_bytes']} | {s['keys']['public']} | {s['keys']['relin']} | {s['keys']['rotation']} |")
    return "\n".join(L) + "\n"


def gelu_statement(results: list[dict]) -> list[str]:
    out = []
    for r in results:
        a = r["activations"]["gelu"]
        if a["fit_max_abs"] <= train.GELU_TARGET:
            out.append(f"{r['model']}: GELU max error {a['fit_max_abs']:.2e} <= {train.GELU_TARGET:.0e} at degree "
                       f"{a['degree']}, the lowest degree in 2..8 that reaches it on this range.")
        else:
            out.append(f"{r['model']}: GELU max error {a['fit_max_abs']:.2e} misses {train.GELU_TARGET:.0e}: no degree "
                       f"up to 8 reaches it on [{a['range'][0]:.3f}, {a['range'][1]:.3f}] (table below); degree "
                       f"{a['degree']} is used.")
    return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--quick", action="store_true", help=f"{data.QUICK_EVAL} eval samples, 2 timed runs")
    ap.add_argument("--runs", type=int)
    ap.add_argument("--n-eval", type=int, help=f"eval subset size, at most {data.N_EVAL}")
    ap.add_argument("--weights", type=Path, help="directory with <model>.npz from clara_fhe.train")
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--backend", default="tenseal", choices=sorted(backend.BACKENDS))
    ap.add_argument("--gpu", action="store_true", help="desilofhe mode='gpu'; untested, needs a desilofhe CUDA build")
    ap.add_argument("--ring-dim", type=int, default=backend.RING_DIM, choices=sorted(infer.MAX_BITS))
    ap.add_argument("--seed", help=argparse.SUPPRESS)  # refused in main(): see SEEDING
    ap.add_argument("--child", choices=list(MODELS), help=argparse.SUPPRESS)
    return ap


def main() -> None:
    ap = parser()
    args = ap.parse_args()
    if args.seed is not None:
        ap.error("--seed: key and encryption randomness cannot be seeded safely through tenseal; " + SEEDING)
    args.runs = args.runs or (2 if args.quick else 5)
    if args.n_eval is not None and not 1 <= args.n_eval <= data.N_EVAL:
        ap.error(f"--n-eval must be in 1..{data.N_EVAL}")
    if args.child:
        print(json.dumps(child(args), default=str))
        return
    if args.out is None:
        ap.error("--out is required")
    if args.gpu and args.backend != "desilofhe":
        ap.error("--gpu applies only to --backend desilofhe")
    if not backend.importable(args.backend):
        sys.exit(f"backend not installed: {args.backend}")
    bench._check_out(args.out)

    shas = {}
    if args.weights is None:
        args.weights = (args.out / "weights").resolve()
        cmd = [sys.executable, "-m", "clara_fhe.train", "--out", str(args.weights), "--models", *args.models]
        p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
        if p.returncode != 0:
            sys.stderr.write(p.stderr)
            sys.exit("training failed")
        for line in p.stdout.splitlines():
            print(line, flush=True)
            name, _, sha = line.split()
            shas[name] = sha

    results = []
    for name in args.models:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", name, "--runs", str(args.runs),
               "--weights", str(args.weights), "--n-eval", str(eval_n(args)), "--backend", args.backend,
               "--ring-dim", str(args.ring_dim)] + (["--gpu"] if args.gpu else [])
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            sys.stderr.write(p.stderr)
            sys.exit(f"{name} failed")
        r = json.loads(p.stdout.strip().splitlines()[-1])
        if shas and r["weights_sha256"] != shas[name]:
            sys.exit(f"{name}: loaded weights do not match the trained hash")
        results.append(r)
        a, e = r["accuracy"], r["encryption_error"]
        print(f"{name:5s} {r['backend']} N={r['params']['ring_dim']} depth={r['depth']} acc orig/poly/enc="
              f"{a['original']:.3f}/{a['poly']:.3f}/{a['encrypted']:.3f} enc err={e['max_abs']:.2e} "
              f"eval={r['latency_s']['eval']['median']:.1f} s", flush=True)

    versions = {"python": platform.python_version(), "numpy": np.__version__}
    for pkg in ("tenseal", "openfhe", "desilofhe"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    rep = {
        "schema_version": "clara.fhe.infer/0",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join([Path(sys.executable).name] + sys.argv),
        "git_commit": bench._git("rev-parse", "HEAD"), "git_dirty": bool(bench._git("status", "--porcelain", "--", ".")),
        "runs": args.runs, "quick": args.quick, "margin": train.MARGIN, "gelu_target": train.GELU_TARGET,
        "randomness": SEEDING,
        "environment": {"cpu": bench._cpu(), "cpu_count": os.cpu_count(), "platform": platform.platform(),
                        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"), "versions": versions},
        "security": SECURITY if args.backend not in backend.OPT_IN else backend.NO_CLAIM,
        "gelu_statement": gelu_statement(results), "results": results,
    }
    bench.check_claims(results)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    (args.out / "report.md").write_text(markdown(rep))
    bad = [r["model"] for r in results if not r["encryption_error"]["within"]]
    if bad:
        sys.exit(f"encrypted logits outside the tolerance: {', '.join(bad)}")
    print(f"wrote {args.out / 'report.json'} and {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
