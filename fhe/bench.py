"""Latency, size, memory and error of every workload on every installed backend.

    uv run --project fhe python fhe/bench.py --out runs/fhe-agg-bench [--quick] [--runs N] [--batch B]
        [--backend tenseal openfhe desilofhe] [--gpu]

Each (backend, workload) pair runs in its own process so peak RSS is per pair and OpenFHE's process-wide key
maps start empty. Inputs are seeded (--seed); ciphertext randomness comes from each library's CSPRNG and is
not seeded, so latencies and errors vary run to run while the reference outputs do not. Writes report.json
and report.md to --out, which must not be a tracked part of a git work tree.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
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
# clara_core pins Python 3.12 and the node runs 3.11, so it is imported from the tree rather than installed.
if (HERE.parent / "core" / "clara_core").is_dir():
    sys.path.insert(1, str(HERE.parent / "core"))

from clara_fhe import agg, backend  # noqa: E402
from clara_fhe.bounds import Terms  # noqa: E402

DEFAULT_FIXTURES = HERE.parent / "core" / "tests" / "fixtures"

SECURITY = (
    "proven (IND-CPA) under the decision-RLWE assumption at the parameters reported, which meet the "
    "HomomorphicEncryption.org 128-bit classical table as each library enforces it. CKKS is not IND-CPA^D "
    "(Li and Micciancio, EUROCRYPT 2021, doi:10.1007/978-3-030-77870-5_23): a decrypted result handed to an "
    "untrusted party can leak the secret key. No provable noise flooding is applied: SEAL adds none; OpenFHE's "
    "default FIXED_NOISE_DECRYPT adds Gaussian noise sized from its own error estimate, a heuristic, not the "
    "NOISE_FLOODING_DECRYPT mode. Decrypted outputs go only to the key holder. Evaluation keys are public; "
    "circuit privacy is not claimed. Rows for desilofhe carry no security claim: the library exposes neither "
    "its parameters nor a security level, so they are unverified."
)


def _threads() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("Threads:"):
            return int(line.split()[1])
    return -1


def _stats(xs: list[float]) -> dict:
    xs = sorted(xs)
    q = statistics.quantiles(xs, n=4) if len(xs) >= 2 else [xs[0]] * 3
    return {"median": statistics.median(xs), "min": xs[0], "max": xs[-1], "iqr": q[2] - q[0], "n": len(xs)}


def child(args) -> dict:
    fixtures = Path(args.fixtures)
    wl = next(w for w in agg.workloads(fixtures) if w.name == args.workload)
    insts = wl.instances(args.seed, args.batch)
    t = {"keygen": [], "encrypt": [], "eval": [], "decrypt": []}
    threads = 0
    be = None
    for r in range(args.runs):
        if be is not None:
            be.close()
        t0 = time.perf_counter()
        be = backend.make(args.backend, wl.params(), gpu=args.gpu)
        be.keygen()
        t["keygen"].append(time.perf_counter() - t0)
        inst = insts[r % len(insts)]
        t0 = time.perf_counter()
        enc = wl.encrypt(be, inst)
        t["encrypt"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        out = wl.evaluate(be, enc, inst)
        t["eval"].append(time.perf_counter() - t0)
        threads = max(threads, _threads())
        t0 = time.perf_counter()
        wl.decrypt(be, out)
        t["decrypt"].append(time.perf_counter() - t0)

    nm = be.noise_model()
    terms = Terms(nm) if nm is not None else None
    checks = [agg.check(wl, be, i, agg.run_one(wl, be, i), terms) for i in insts]
    np_err = max(float(np.max(np.abs(wl.numpy(i) - np.array([float(e) for e in i.exact])))) for i in insts)
    in_bytes = sum(be.ciphertext_bytes(c) for v in enc.values() for c in (v if isinstance(v, list) else [v]))
    info = be.info()
    extra = {}
    if wl.name == "budget":
        extra["core_cross_check"] = [{"instance": i.tag, "total_exact": str(i.exact[0]),
                                      "objective_exact": str(i.extra["objective_exact"])} for i in insts]
    if wl.name == "io_neumann":
        extra["truncation_max_abs"] = max(i.extra["truncation_max_abs"] for i in insts)
        extra["truncation_bound"] = max(i.extra["truncation_bound"] for i in insts)
    res = {
        "workload": wl.name, "backend": be.name, "summary": wl.summary, "roles": wl.roles,
        "params": info.__dict__, "noise_model": nm.__dict__ if nm is not None else None,
        "bound_terms": {k: getattr(terms, k) for k in ("fresh", "rescale", "encode", "keysw")} if terms else None,
        "error": {
            "instances": len(checks), "max_abs": max(c.max_abs for c in checks),
            "max_rel": max(c.max_rel for c in checks),
            "bound_abs": max(c.bound_abs for c in checks) if terms else None,
            "max_ratio_to_bound": max(c.ratio for c in checks) if terms else None,
            "within_bound": all(c.ok for c in checks) if terms else None,
            "float64_reference_max_abs_vs_exact": np_err,
        },
        "latency_s": {k: _stats(v) for k, v in t.items()},
        "sizes_bytes": {"input_ciphertexts": in_bytes, "output_ciphertext": be.ciphertext_bytes(out),
                        "keys": be.key_bytes(),
                        "secret_key": "not serialised"},
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "threads_observed": threads,
        "extra": extra,
    }
    be.close()
    return res


def _git(*a) -> str | None:
    try:
        return subprocess.run(["git", *a], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def select_backends(requested: list[str] | None) -> list[str]:
    """Named backends as given; otherwise the default set, which never includes an opt-in backend."""
    return list(requested) if requested else backend.available()


def check_claims(results: list[dict]) -> None:
    """Refuse a report in which an opt-in backend's row carries a security label: only the default backend's parameters are claimed."""
    for r in results:
        if r["backend"] not in backend.OPT_IN:
            continue
        labelled = [k for k in ("security", "security_label") if k in r and r[k] != backend.NO_CLAIM]
        if r["params"].get("security") != backend.NO_CLAIM or labelled:
            raise ValueError(f"{r['backend']}/{r['workload']}: row carries a security label; "
                             f"{r['backend']} rows carry no security claim")


def write_report(rep: dict, out: Path) -> None:
    check_claims(rep["results"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    (out / "report.md").write_text(markdown(rep))


def _check_out(out: Path) -> None:
    """Refuse a destination git would track: results leave the box only encrypted (bella/pack.py)."""
    out = out.resolve()
    anchor = next(p for p in [out, *out.parents] if p.exists())
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=anchor, capture_output=True, text=True)
    if top.returncode != 0:
        return
    root = Path(top.stdout.strip()).resolve()
    ignored = subprocess.run(["git", "check-ignore", "-q", str(out)], cwd=root).returncode == 0
    if not ignored:
        sys.exit(f"refusing --out {out}: inside the git work tree {root} and not ignored")


def _cpu() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2e}"


def markdown(rep: dict) -> str:
    L = [f"# clara_fhe benchmark", "",
         f"- created: {rep['created_utc']}", f"- command: `{rep['command']}`", f"- commit: {rep['git_commit']}",
         f"- host: {rep['environment']['cpu']}, {rep['environment']['cpu_count']} CPUs, "
         f"OMP_NUM_THREADS={rep['environment']['omp_num_threads']}",
         f"- versions: " + ", ".join(f"{k} {v}" for k, v in rep["environment"]["versions"].items()),
         f"- seed {rep['seed']}, {rep['runs']} timed runs per pair, batch {rep['batch']}",
         f"- randomness: {rep['randomness']}", "", "## Security", "", rep["security"], "",
         "## Parameters", "",
         "| workload | backend | N | log2 Q | primes (bits) | P (bits) | scale | depth | slots | security |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["results"]:
        p = r["params"]
        primes = "" if p["moduli_bits"] is None else " ".join(f"{b:.0f}" for b in p["moduli_bits"])
        special = "n/a" if p["special_bits"] is None else " ".join(f"{b:.0f}" for b in p["special_bits"])
        if p["moduli_bits"] is None and p["scale_bits"]:
            primes = f"{p['first_bits']} + {p['depth']} x {p['scale_bits']} (requested)"
        elif p["moduli_bits"] is None:
            primes = "not exposed"
        scale = f"2^{p['scale_bits']}" if p["scale_bits"] else "not exposed"
        log2_q = "not exposed" if p["log2_q"] is None else p["log2_q"]
        L.append(f"| {r['workload']} | {r['backend']} | {p['ring_dim']} | {log2_q} | {primes} | {special} | "
                 f"{scale} | {p['depth']} | {p['slots']} | {p['security']} |")
    L += ["", "## Error vs exact reference", "",
          "Errors against the `Fraction` reference; relative is max abs over max |reference|. The bound is the "
          "per-output heuristic high-probability bound predicted from the parameters, not a guarantee (README, "
          "Error bounds); ratio is max |error| / bound. "
          "n/a: the backend does not expose the parameters a bound needs; the error is measured, not bounded.", "",
          "| workload | backend | instances | max abs | max rel | bound | ratio | within | float64 ref err |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rep["results"]:
        e = r["error"]
        L.append(f"| {r['workload']} | {r['backend']} | {e['instances']} | {_fmt(e['max_abs'])} | {_fmt(e['max_rel'])} "
                 f"| {_fmt(e['bound_abs'])} | {_fmt(e['max_ratio_to_bound'])} | {e['within_bound']} | "
                 f"{_fmt(e['float64_reference_max_abs_vs_exact'])} |")
    L += ["", "## Latency (ms, median [min, max] over timed runs)", "",
          "| workload | backend | keygen | encrypt | eval | decrypt | threads | peak RSS MiB |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rep["results"]:
        lat = r["latency_s"]
        cell = lambda k: f"{lat[k]['median'] * 1e3:.1f} [{lat[k]['min'] * 1e3:.1f}, {lat[k]['max'] * 1e3:.1f}]"
        L.append(f"| {r['workload']} | {r['backend']} | {cell('keygen')} | {cell('encrypt')} | {cell('eval')} | "
                 f"{cell('decrypt')} | {r['threads_observed']} | {r['peak_rss_mib']:.0f} |")
    L += ["", "## Sizes (bytes, serialised)", "",
          "| workload | backend | input cts | output ct | public key | relin key | rotation keys |",
          "|---|---|---|---|---|---|---|"]
    for r in rep["results"]:
        s = r["sizes_bytes"]
        L.append(f"| {r['workload']} | {r['backend']} | {s['input_ciphertexts']} | {s['output_ciphertext']} | "
                 f"{s['keys']['public']} | {s['keys']['relin']} | {s['keys']['rotation']} |")
    notes = [r for r in rep["results"] if r["extra"]]
    if notes:
        L += ["", "## Notes", ""]
        for r in notes:
            x = r["extra"]
            if "truncation_max_abs" in x:
                L.append(f"- {r['workload']}/{r['backend']}: truncation of the Neumann series vs exact (I - A)^-1 f: "
                         f"max abs {_fmt(x['truncation_max_abs'])}, a priori bound {_fmt(x['truncation_bound'])}; "
                         "the error table measures CKKS against the truncated series.")
            if "core_cross_check" in x:
                L.append(f"- {r['workload']}/{r['backend']}: totals are cost^T x at clara_core's certified exact "
                         f"vertex for {len(x['core_cross_check'])} instances ("
                         + ", ".join(f"{c['instance']} = {c['total_exact']}" for c in x["core_cross_check"][:6])
                         + ", ...).")
    if rep["skipped"]:
        L += ["", "## Skipped", ""] + [f"- {s}" for s in rep["skipped"]]
    return "\n".join(L) + "\n"


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--quick", action="store_true", help="3 timed runs, batch 4")
    ap.add_argument("--runs", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--seed", type=int, default=20261030)
    ap.add_argument("--backend", "--backends", dest="backends", nargs="*",
                    help="default: every installed default backend (tenseal, openfhe); desilofhe only when named")
    ap.add_argument("--gpu", action="store_true", help="desilofhe mode='gpu'; untested, needs a desilofhe CUDA build")
    ap.add_argument("--workloads", nargs="*")
    ap.add_argument("--fixtures", default=str(DEFAULT_FIXTURES))
    ap.add_argument("--child", nargs=2, metavar=("BACKEND", "WORKLOAD"), help=argparse.SUPPRESS)
    return ap


def main() -> None:
    ap = parser()
    args = ap.parse_args()
    args.runs = args.runs or (3 if args.quick else 10)
    args.batch = args.batch or (4 if args.quick else 32)

    if args.child:
        args.backend, args.workload = args.child
        print(json.dumps(child(args), default=str))
        return
    if args.out is None:
        ap.error("--out is required")
    _check_out(args.out)

    skipped = []
    backends = select_backends(args.backends)
    if not backends:
        sys.exit("no CKKS backend importable (pip install tenseal)")
    missing = [b for b in backends if b not in backend.BACKENDS or not backend.importable(b)]
    if missing:
        sys.exit(f"backend not installed or unknown: {', '.join(missing)}")
    if args.gpu and "desilofhe" not in backends:
        ap.error("--gpu applies only to --backend desilofhe")
    fixtures = Path(args.fixtures)
    try:
        import clara_core  # noqa: F401
        have_core = fixtures.is_dir()
    except ImportError:
        have_core = False
    if not have_core:
        skipped.append(f"budget: clara_core or its fixtures ({fixtures}) not available")
    names = [w.name for w in agg.workloads(fixtures if have_core else None)]
    names = [n for n in names if not args.workloads or n in args.workloads]

    results = []
    for wl in names:
        for be in backends:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--child", be, wl, "--runs", str(args.runs),
                   "--batch", str(args.batch), "--seed", str(args.seed), "--fixtures", str(fixtures)]
            cmd += ["--gpu"] if args.gpu and be == "desilofhe" else []
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:
                sys.stderr.write(p.stderr)
                sys.exit(f"{be}/{wl} failed")
            r = json.loads(p.stdout.strip().splitlines()[-1])
            results.append(r)
            e = r["error"]
            print(f"{wl:11s} {be:9s} N={r['params']['ring_dim']:6d} err={e['max_abs']:.2e} bound={_fmt(e['bound_abs'])} "
                  f"eval={r['latency_s']['eval']['median'] * 1e3:8.1f} ms  within={e['within_bound']}", flush=True)

    versions = {"python": platform.python_version(), "numpy": np.__version__}
    for pkg in ("tenseal", "openfhe", "desilofhe", "highspy"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    rep = {
        "schema_version": "clara.fhe.bench/0",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join([Path(sys.executable).name] + sys.argv),
        "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain", "--", ".")),
        "seed": args.seed, "runs": args.runs, "batch": args.batch, "quick": args.quick,
        "randomness": "inputs seeded from --seed; ciphertext and key randomness from the libraries' CSPRNGs, "
                      "not seeded",
        "environment": {"cpu": _cpu(), "cpu_count": os.cpu_count(), "platform": platform.platform(),
                        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"), "versions": versions},
        "security": SECURITY, "results": results, "skipped": skipped,
    }
    write_report(rep, args.out)
    bad = [f"{r['backend']}/{r['workload']}" for r in results if r["error"]["within_bound"] is False]
    if bad:
        sys.exit(f"outside the predicted bound: {', '.join(bad)}")
    print(f"wrote {args.out / 'report.json'} and {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
