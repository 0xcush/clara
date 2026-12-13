"""GPU and environment probe: versions, bf16 matmul TFLOPS, memory bandwidth, ~300M-param train step.

    python bella/bench.py              # testbed A100
    python bella/bench.py --dry-run    # CPU, tiny shapes, proves the plumbing only

Fixed seeds and shapes; each measurement is repeated --repeats times after warmup and reported
as median, min, max. Writes $CLARA_OUT/bench.json.age (age-encrypted, crypto.Vault).
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

# Before any bella import: no bytecode beside the unpacked bundle (preflight.py --after-wipe).
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate  # noqa: E402
from crypto import CryptoError, Vault, exit_on_signal  # noqa: E402
from heartbeat import INTERVAL, Heartbeat  # noqa: E402
from node_check import setup_determinism  # noqa: E402

LONG_JOB = True
HEARTBEAT = True

PACKAGES = ["torch", "transformers", "accelerate", "datasets", "peft", "trl", "highspy", "pyrage", "numpy",
            "safetensors", "tokenizers", "huggingface-hub", "jsonschema", "jinja2"]


def stats(xs: list[float]) -> dict:
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(xs),
            "spread_pct": 100 * (max(xs) - min(xs)) / statistics.median(xs)}


def timed(fn, repeats: int, warmup: int, device) -> list[float]:
    """Seconds per call of fn, synchronised; CUDA events on GPU, perf_counter on CPU."""
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(repeats):
        if device.type == "cuda":
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            torch.cuda.synchronize()
            out.append(a.elapsed_time(b) / 1e3)
        else:
            t0 = time.perf_counter()
            fn()
            out.append(time.perf_counter() - t0)
    return out


def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count(),
           "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
           "cuda_available": torch.cuda.is_available(), "packages": {}}
    for p in PACKAGES:
        try:
            env["packages"][p] = md.version(p)
        except md.PackageNotFoundError:
            env["packages"][p] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        env["gpu"] = {"name": props.name, "memory_bytes": props.total_memory,
                      "capability": f"{props.major}.{props.minor}", "count": torch.cuda.device_count()}
    try:
        q = "name,driver_version,memory.total,power.limit,clocks.max.sm,clocks.max.mem"
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        env["nvidia_smi"] = r.stdout.strip() if r.returncode == 0 else f"exit {r.returncode}"
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        env["nvidia_smi"] = f"unavailable: {type(e).__name__}"
    return env


def bench_matmul(n: int, dtype, repeats: int, device) -> dict:
    g = torch.Generator(device=device).manual_seed(0)
    a = torch.randn(n, n, device=device, dtype=dtype, generator=g)
    b = torch.randn(n, n, device=device, dtype=dtype, generator=g)
    secs = timed(lambda: a @ b, repeats, 3, device)
    return {"n": n, "dtype": str(dtype), "tflops": stats([2 * n ** 3 / s / 1e12 for s in secs])}


def bench_bandwidth(nbytes: int, repeats: int, device) -> dict:
    src = torch.empty(nbytes, dtype=torch.uint8, device=device).fill_(1)
    dst = torch.empty_like(src)
    secs = timed(lambda: dst.copy_(src), repeats, 3, device)
    # a copy reads and writes every byte
    return {"bytes": nbytes, "gb_s": stats([2 * nbytes / s / 1e9 for s in secs])}


def bench_train(cfg_kw: dict, batch: int, seq: int, repeats: int, device) -> dict:
    from transformers import AutoModelForCausalLM, LlamaConfig

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(LlamaConfig(**cfg_kw)).to(device).train()
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=device.type == "cuda")
    x = torch.randint(0, cfg_kw["vocab_size"], (batch, seq), device=device,
                      generator=torch.Generator(device=device).manual_seed(0))
    amp = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    def step():
        with amp:
            loss = model(input_ids=x, labels=x).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    secs = timed(step, repeats, 3, device)
    out = {"config": cfg_kw, "params": params, "batch": batch, "seq": seq, "precision":
           "bf16 autocast, fp32 master + AdamW" if device.type == "cuda" else "fp32",
           "tok_s": stats([batch * seq / s for s in secs])}
    if device.type == "cuda":
        out["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
    del model, opt
    return out


def torch_threads(dry: bool) -> int:
    """Torch's CPU pool. A dry run may lower it with OMP_NUM_THREADS: the suite runs a dozen dry runs at once on the
    the shared development host sets it to 1 (tests/conftest.py), where 4 threads each spin and thrash. Never above the cap, since
    env.sh exports the affinity count (16 on the operator host) when the variable is unset. A real run ignores it, so a value
    left in a kernel never throttles one."""
    cap = min(4, os.cpu_count() or 1)
    raw = os.environ.get("OMP_NUM_THREADS")
    if not dry or raw is None:
        return cap
    if not (raw.isascii() and raw.isdigit() and int(raw) > 0):
        raise ValueError(f"OMP_NUM_THREADS={raw!r}: a dry run takes a positive integer thread count")
    return min(int(raw), cap)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repeats", type=int, default=None, help="default 20 (GPU), 3 (dry run)")
    ap.add_argument("--out", type=Path, default=None, help="default $CLARA_OUT/bench.json.age")
    ap.add_argument("--heartbeat-interval", type=float, default=INTERVAL)
    args = ap.parse_args(argv)
    if args.out is None:
        if "CLARA_OUT" not in os.environ:
            ap.error("CLARA_OUT is not set: source bella/env.sh first, or pass --out")
        args.out = Path(os.environ["CLARA_OUT"]) / "bench.json.age"
    exit_on_signal()
    if not args.dry_run:
        gate.consume_token("bench")
    try:
        vault = Vault(args.out.parent)
    except CryptoError as e:
        print(f"bench: {e}", file=sys.stderr)
        return 2
    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    if not args.dry_run and device.type != "cuda":
        print("bench: no CUDA device; use --dry-run for a CPU plumbing check", file=sys.stderr)
        return 2
    repeats = args.repeats or (3 if args.dry_run else 20)
    determinism = setup_determinism(0)
    if args.dry_run:
        try:
            torch.set_num_threads(torch_threads(True))
        except ValueError as e:
            ap.error(str(e))
    with Heartbeat("bench", args.heartbeat_interval) as hb:
        hb.update(phase="bench")
        res = run(args, device, repeats)
    res["determinism"] = determinism
    vault.write_text(args.out, json.dumps(res, indent=1) + "\n")
    m, b, t = res["matmul"]["tflops"], res["bandwidth"]["gb_s"], res["train"]["tok_s"]
    print(f"bench: matmul {m['median']:.2f} TFLOPS ({m['spread_pct']:.1f}% spread), "
          f"copy {b['median']:.1f} GB/s, train {res['train']['params'] / 1e6:.0f}M params "
          f"{t['median']:.0f} tok/s")
    return 0


def run(args, device, repeats: int) -> dict:
    t0 = time.time()
    res = {"dry_run": args.dry_run, "device": str(device), "repeats": repeats, "env": environment()}
    if args.dry_run:
        res["matmul"] = bench_matmul(256, torch.float32, repeats, device)
        res["bandwidth"] = bench_bandwidth(1 << 24, repeats, device)
        cfg = dict(vocab_size=1024, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                   num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128)
        res["train"] = bench_train(cfg, 2, 128, repeats, device)
    else:
        res["matmul"] = bench_matmul(8192, torch.bfloat16, repeats, device)
        res["bandwidth"] = bench_bandwidth(1 << 30, repeats, device)
        # ~300M params with tied embeddings; the exact count is recorded in the output.
        cfg = dict(vocab_size=32000, hidden_size=1024, intermediate_size=2816, num_hidden_layers=20,
                   num_attention_heads=16, num_key_value_heads=16, max_position_embeddings=1024,
                   tie_word_embeddings=True)
        res["train"] = bench_train(cfg, 8, 1024, repeats, device)
    res["seconds"] = round(time.time() - t0, 1)
    return res


if __name__ == "__main__":
    sys.exit(main())
