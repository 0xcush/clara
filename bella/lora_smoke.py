"""Resumable LoRA smoke test: Qwen2.5-0.5B on databricks-dolly-15k, fixed steps.

    python bella/lora_smoke.py              # testbed: real model and data from the HF Hub
    python bella/lora_smoke.py --dry-run    # CPU: tiny random Qwen2 + synthetic data, no download

Every output is age-encrypted through crypto.Vault; plaintext exists only in memory and in the
job's tmpfs scratch. A checkpoint (adapter, optimizer, scheduler, RNG, data position and the step
log) goes to $CLARA_OUT/lora/ckpt/step-NNNNNN.age every --ckpt-every steps, every --ckpt-minutes,
at the end of each --max-minutes chunk (exit 75) and on SIGTERM (exit 143); rerunning the same
command resumes from the newest one, bit for bit. With --config FILE the run is lora.py's job
from bella/jobs/ instead, grpo_job.py's for a GRPO config ([grpo]), eval_job.py's for an eval config ([eval]),
fidelity_job.py's for a fidelity config ([fidelity]), or teacher_job.py's for a teacher config ([teacher]). --hub
pushes each checkpoint (age files only) to the store hub.py opens, and --resume-from hf starts from the newest
checkpoint there.

SIGTERM is polled before and after every step and after every checkpoint, so a signal at any point
ends with one of two lines, both timed from the signal: "checkpoint step-N.age written X s after
the signal" or "checkpoint step-N.age already written, X s after the signal". The 60 s bound (R2)
therefore needs steps well under it; a first step over --step-warn-seconds (20) prints a warning,
and so does a resume whose checkpointed steps were that slow, before its first step. An eval pass
is not interruptible either.
A real run (no --dry-run) needs the stage token run.sh issues after the contract gate (gate.py).
log.jsonl.age holds {step, loss, lr, tok_s} per step, summary.json.age eval loss before/after,
throughput and peak memory, adapter/*.age the trained adapter.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import resource
import signal
import sys
import threading
import time
from pathlib import Path

# Before any bella import: no bytecode beside the unpacked bundle (preflight.py --after-wipe).
sys.dont_write_bytecode = True

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hub  # noqa: E402
import gate  # noqa: E402
from crypto import CryptoError, StopFlag, Vault  # noqa: E402
from heartbeat import INTERVAL, Heartbeat  # noqa: E402
from node_check import setup_determinism  # noqa: E402

LONG_JOB = True
HEARTBEAT = True

MODEL = "Qwen/Qwen2.5-0.5B"
MODEL_REV = "060db6499f32faf8b98477b0a26969ef7d8b9987"  # Apache-2.0
DATA = "databricks/databricks-dolly-15k"
DATA_REV = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"  # CC BY-SA 3.0, written by Databricks staff
DATA_FILE = "databricks-dolly-15k.jsonl"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# Args that change the trajectory; a checkpoint written under different values is not resumed.
FINGERPRINT = ["dry_run", "seed", "batch_size", "seq_len", "lr", "warmup", "rank", "alpha",
               "dropout", "train_records", "eval_records", "eval_blocks"]

CHUNK_EXIT = 75  # EX_TEMPFAIL: chunk done, rerun to continue
MAX_MINUTES = 40.0  # chunk length, below the 45-min idle cull and far below the 48 h wall
STEP_WARN_S = 20.0  # a SIGTERM waits for the current step; R2 allows 60 s in all
STOP = StopFlag()


class ByteTokenizer:
    """UTF-8 bytes + EOS; enough for the dry run, needs no download."""
    eos_token_id = 256
    vocab_size = 257

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))


def synthetic_records(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        a, b = rng.randrange(100), rng.randrange(100)
        out.append({"instruction": f"Add {a} and {b}.", "context": "", "response": str(a + b)})
    return out


def fmt(r: dict) -> str:
    ctx = f"### Context:\n{r['context']}\n\n" if r.get("context") else ""
    return f"### Instruction:\n{r['instruction']}\n\n{ctx}### Response:\n{r['response']}"


def load_model_and_data(args, device):
    from transformers import AutoModelForCausalLM

    if args.dry_run:
        from transformers import Qwen2Config

        tok = ByteTokenizer()
        cfg = Qwen2Config(vocab_size=tok.vocab_size, hidden_size=64, intermediate_size=128,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                          max_position_embeddings=args.seq_len, tie_word_embeddings=True)
        torch.manual_seed(args.seed)
        model = AutoModelForCausalLM.from_config(cfg)
        records = synthetic_records(args.train_records + args.eval_records, args.seed)
        encode, eos = tok.encode, tok.eos_token_id
    else:
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV, token=False)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, dtype=dtype, token=False)
        path = hf_hub_download(DATA, DATA_FILE, repo_type="dataset", revision=DATA_REV, token=False)
        with open(path) as fh:
            records = [json.loads(line) for line in fh]
        encode = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
        eos = tok.eos_token_id

    idx = list(range(len(records)))
    random.Random(args.seed).shuffle(idx)
    eval_idx = idx[: args.eval_records]
    train_idx = idx[args.eval_records: args.eval_records + args.train_records]

    def blocks(ids: list[int]) -> torch.Tensor:
        stream = []
        for i in ids:
            stream += encode(fmt(records[i])) + [eos]
        n = len(stream) // args.seq_len
        return torch.tensor(stream[: n * args.seq_len], dtype=torch.long).view(n, args.seq_len)

    return model, blocks(train_idx), blocks(eval_idx)[: args.eval_blocks]


def batch_indices(step: int, bs: int, n: int, seed: int) -> list[int]:
    """Samples for 0-based `step`: a fresh seeded permutation per epoch, so the data position is
    just step * bs and resuming needs no iterator state."""
    out = []
    for g in range(step * bs, (step + 1) * bs):
        epoch, pos = divmod(g, n)
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch))
        out.append(int(perm[pos]))
    return out


@torch.no_grad()
def evaluate(model, blocks: torch.Tensor, bs: int, device) -> float:
    model.eval()
    losses = []
    for i in range(0, len(blocks), bs):
        x = blocks[i: i + bs].to(device)
        losses.append(model(input_ids=x, labels=x).loss.float().item() * len(x))
    model.train()
    return sum(losses) / len(blocks)


def rng_state() -> dict:
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s: dict) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def load_optimizer_state(opt: torch.optim.Optimizer, sd: dict) -> None:
    """load_state_dict, then put each state tensor on its parameter's device: the checkpoint is
    loaded with map_location="cpu" while the adapter trains on CUDA. "step" stays on the CPU
    unless capturable/fused, as Adam keeps it; on CUDA it would cost a host sync per parameter."""
    opt.load_state_dict(sd)
    for group in opt.param_groups:
        step_on_cpu = not (group.get("capturable") or group.get("fused"))
        for p in group["params"]:
            state = opt.state.get(p, {})
            for k, v in state.items():
                if not torch.is_tensor(v) or (k == "step" and step_on_cpu):
                    continue
                if v.device != p.device:
                    state[k] = v.to(p.device)


def latest_checkpoint(ckdir: Path) -> Path | None:
    done = sorted(p for p in ckdir.glob("step-*.age") if re.fullmatch(r"step-\d{6}\.age", p.name, re.ASCII))
    return done[-1] if done else None


def save_checkpoint(vault: Vault, ckdir: Path, step: int, state: dict, keep: int) -> Path:
    path = vault.save_torch(ckdir / f"step-{step:06d}.age", state)
    for old in sorted(ckdir.glob("step-*.age"))[:-keep]:
        old.unlink(missing_ok=True)
    return path


def push(store, path: Path, timeout: float | None) -> None:
    """Upload in a thread so a SIGTERM checkpoint never waits past the grace for the network."""
    err: list[BaseException] = []

    def run() -> None:
        try:
            store.upload(path, f"lora/ckpt/{path.name}")
        except BaseException as e:  # reported below, never fatal: the local checkpoint stands
            err.append(e)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        print(f"lora: upload of {path.name} still running after {timeout:.0f} s; left behind", flush=True)
    elif err:
        print(f"lora: upload of {path.name} failed: {type(err[0]).__name__}", flush=True)


def peak_memory(device) -> int:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated()
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def _grpo_table(path: Path) -> bool:
    """True when a line is the [grpo] table header. Unreadable is false, so the caller falls through.
    grpo_job confirms it by parsing; this only decides whether to import it."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return False
    return any(re.fullmatch(r"\[\s*grpo\s*\]", ln.split("#", 1)[0].strip()) for ln in text.splitlines())


def _sweep_table(path: Path) -> bool:
    """True when a line opens [sweep] or one of its subtables, as _grpo_table: decides only whether to import
    sweep_job, whose is_sweep_config parses the file."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return False
    return any(re.fullmatch(r"\[\[?\s*sweep\s*[\].].*", ln.split("#", 1)[0].strip()) for ln in text.splitlines())


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if any(a == "--config" or a.startswith("--config=") for a in argv):
        # A job config (bella/jobs/*.toml): run.sh passes its lora arguments through. A [grpo] section goes to
        # grpo_job.py, a [teacher] section to teacher_job.py, a [fidelity] section to fidelity_job.py, a [sweep]
        # section to sweep_job.py (before [eval]: a sweep carries an [eval] table for its scoring), an [eval] section
        # to eval_job.py, and the rest to lora.py. --dry-steps is lora.py's; the other jobs refuse it.
        # tests/test_job_routing.py holds every committed job config to its route.
        import eval_job
        import fidelity_job
        import teacher_job

        cfgs = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--config"]
        cfgs += [a.split("=", 1)[1] for a in argv if a.startswith("--config=")]
        # Import grpo_job and sweep_job only for their own configs. Other launches do not load them.
        if cfgs and _grpo_table(Path(cfgs[-1])):
            import grpo_job
            return grpo_job.main(argv)
        if cfgs and teacher_job.is_teacher_config(Path(cfgs[-1])):
            return teacher_job.main(argv)
        if cfgs and fidelity_job.is_fidelity_config(Path(cfgs[-1])):
            return fidelity_job.main(argv)
        if cfgs and _sweep_table(Path(cfgs[-1])):
            import sweep_job
            if sweep_job.is_sweep_config(Path(cfgs[-1])):
                return sweep_job.main(argv)
        if cfgs and eval_job.is_eval_config(Path(cfgs[-1])):
            return eval_job.main(argv)
        import lora

        return lora.main(argv)
    if any(a == "--dry-steps" or a.startswith("--dry-steps=") for a in argv):
        print("lora: --dry-steps shortens a job's dry run; pass --config bella/jobs/<job>.toml (refuse:usage)",
              file=sys.stderr)
        return 2
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="default $CLARA_OUT/lora")
    ap.add_argument("--seed", type=int, default=int(os.environ.get("CLARA_SEED", 1234)))
    ap.add_argument("--steps", type=int)
    ap.add_argument("--ckpt-every", type=int)
    ap.add_argument("--ckpt-minutes", type=float, default=10.0, help="checkpoint at least this often")
    ap.add_argument("--max-minutes", type=float, default=MAX_MINUTES,
                    help="chunk length: checkpoint and exit 75 after this long (below the 45-min idle cull)")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--seq-len", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--train-records", type=int)
    ap.add_argument("--eval-records", type=int)
    ap.add_argument("--eval-blocks", type=int)
    ap.add_argument("--keep", type=int, default=2, help="checkpoints kept")
    ap.add_argument("--hub", default=None, help="checkpoint store: hf, an HF repo id, or file:///DIR (hub.py)")
    ap.add_argument("--hub-min-bytes", type=int, default=0, help="push checkpoints at least this large")
    ap.add_argument("--resume-from", choices=["local", "hf"], default="local")
    ap.add_argument("--heartbeat-interval", type=float, default=INTERVAL)
    ap.add_argument("--kill-at-step", type=int, default=None,
                    help="send ourselves SIGTERM after this step (resume drill)")
    ap.add_argument("--throttle", type=float, default=0.0, help="sleep per step, for kill tests")
    ap.add_argument("--step-warn-seconds", type=float, default=STEP_WARN_S)
    args = ap.parse_args(argv)
    # testbed defaults / dry-run defaults
    for k, real, dry in [("lr", 2e-4, 3e-3), ("steps", 200, 12), ("ckpt_every", 50, 4), ("batch_size", 8, 4), ("seq_len", 512, 64),
                         ("train_records", 4000, 400), ("eval_records", 200, 40), ("eval_blocks", 32, 8)]:
        if getattr(args, k) is None:
            setattr(args, k, dry if args.dry_run else real)
    if args.out is None:
        if "CLARA_OUT" not in os.environ:
            ap.error("CLARA_OUT is not set: source bella/env.sh first, or pass --out")
        args.out = Path(os.environ["CLARA_OUT"]) / "lora"
    if args.resume_from == "hf" and not args.hub:
        ap.error("--resume-from hf needs --hub")

    STOP.install()
    print("lora: stop handler installed", flush=True)
    if not args.dry_run:
        gate.consume_token("lora")
    t_start = time.monotonic()
    try:
        vault = Vault(args.out)
    except CryptoError as e:
        print(f"lora: {e}", file=sys.stderr)
        return 2
    store = hub.open_store(args.hub)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    if args.dry_run:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    determinism = setup_determinism(args.seed)
    with Heartbeat("lora", args.heartbeat_interval) as hb:
        rc = train(args, vault, store, device, determinism, hb, t_start)
    vault.close()
    return rc


def train(args, vault: Vault, store, device, determinism: dict, hb: Heartbeat, t_start: float) -> int:
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    hb.update(phase="load")
    model, train_blocks, held_out = load_model_and_data(args, device)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.to(device).train()
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([p for _, p in trainable], lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, args.warmup, args.steps)

    ckdir = args.out / "ckpt"
    ckdir.mkdir(parents=True, exist_ok=True)
    fingerprint = {k: getattr(args, k) for k in FINGERPRINT}
    run_cmd = " ".join([sys.executable, *sys.argv])

    if args.resume_from == "hf":
        hb.update(phase="download")
        name = hub.newest(store.list(), "lora/ckpt/")
        local = latest_checkpoint(ckdir)
        if name and (local is None or Path(name).name > local.name):
            store.download(name, ckdir / Path(name).name, vault.scratch)
            print(f"lora: fetched {Path(name).name} from the hub", flush=True)
    ck = latest_checkpoint(ckdir)
    if ck is not None:
        st = vault.load_torch(ck)
        if st["fingerprint"] != fingerprint:
            print(f"lora: {ck.name} was written with {st['fingerprint']}, now {fingerprint}; "
                  f"move {ckdir} aside to start over", file=sys.stderr)
            return 2
        params = dict(trainable)
        with torch.no_grad():
            for n, t in st["adapter"].items():
                params[n].copy_(t.to(device))
        load_optimizer_state(opt, st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        set_rng_state(st["rng"])
        start, meta, records = st["step"], st["meta"], st["log"]
        meta["resumed_from"].append(start)
        meta["commands"].append(run_cmd)
        print(f"lora: resumed from step {start} ({ck.name}), samples_seen {st['samples_seen']}", flush=True)
        # Warn before the first step too: the signal may come during it.
        slow = max((args.batch_size * args.seq_len / r["tok_s"] for r in records if r.get("tok_s")), default=0.0)
        if slow > args.step_warn_seconds:
            print(f"lora: warning: steps of the last run took up to {slow:.1f} s, over {args.step_warn_seconds:g} s; "
                  f"a SIGTERM waits for the current step or eval pass, so the 60 s bound (RUN_CONTRACT.md R2) "
                  f"needs shorter steps", flush=True)
    else:
        start, records = 0, []
        hb.update(phase="eval")
        eval_before = evaluate(model, held_out, args.batch_size, device)
        meta = {"eval_before": eval_before, "resumed_from": [], "train_seconds": 0.0, "commands": [run_cmd],
                "determinism": determinism}
        print(f"lora: fresh start, eval loss before {eval_before:.4f}", flush=True)
    if STOP:
        print("lora: stopped before the first step; nothing new to checkpoint", flush=True)
        return 143

    n_tok = args.batch_size * args.seq_len
    clock = {"run": time.monotonic(), "ckpt": time.monotonic()}
    saved = {"step": start if ck is not None else None}

    def save(step: int) -> Path:
        hb.update(phase="checkpoint")
        now = time.monotonic()
        meta["train_seconds"] += now - clock["run"]
        clock["run"] = now
        state = {"step": step, "samples_seen": step * args.batch_size, "fingerprint": fingerprint,
                 "adapter": {n: p.detach().cpu() for n, p in trainable},
                 "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                 "rng": rng_state(), "meta": meta, "log": records}
        path = save_checkpoint(vault, ckdir, step, state, args.keep)
        vault.write_text("log.jsonl.age", "".join(json.dumps(r) + "\n" for r in records))
        clock["ckpt"] = time.monotonic()
        saved["step"] = step
        return path

    def halt(step: int) -> int:
        """The only way out on a signal: make sure `step` is on disk, say so, exit 143."""
        if step == 0:
            print("lora: stopped before the first step; nothing new to checkpoint", flush=True)
            return 143
        if saved["step"] != step:
            path = save(step)
            print(f"lora: checkpoint {path.name} written {time.monotonic() - STOP.at:.2f} s after the signal",
                  flush=True)
        else:
            path = ckdir / f"step-{step:06d}.age"
            print(f"lora: checkpoint {path.name} already written, {time.monotonic() - STOP.at:.2f} s after the signal",
                  flush=True)
        if store is not None and path.stat().st_size >= args.hub_min_bytes:
            hb.update(phase="upload")
            push(store, path, max(1.0, 50.0 - (time.monotonic() - STOP.at)))  # inside the 60 s target
        print(f"lora: stopped after step {step}; rerun to resume", flush=True)
        return 143

    for step in range(start + 1, args.steps + 1):
        if STOP:
            return halt(step - 1)
        x = train_blocks[batch_indices(step - 1, args.batch_size, len(train_blocks), args.seed)].to(device)
        t0 = time.perf_counter()
        loss = model(input_ids=x, labels=x).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        rec = {"step": step, "loss": loss.item(), "lr": sched.get_last_lr()[0], "tok_s": round(n_tok / dt, 1)}
        records.append(rec)
        hb.update(phase="train", step=step, loss=rec["loss"], tok_s=rec["tok_s"])
        if step == start + 1 and dt > args.step_warn_seconds:
            print(f"lora: warning: a step takes {dt:.1f} s, over {args.step_warn_seconds:g} s; SIGTERM waits for the "
                  f"current step, so the 60 s bound (RUN_CONTRACT.md R2) needs shorter steps", flush=True)
        if step == start + 1 or step % 10 == 0 or step == args.steps:
            print(f"lora: step {step}/{args.steps} loss {rec['loss']:.4f} tok/s {rec['tok_s']:.0f}", flush=True)
        if args.kill_at_step == step:
            os.kill(os.getpid(), signal.SIGTERM)
        if args.throttle:
            time.sleep(args.throttle)
        if STOP:
            return halt(step)
        now = time.monotonic()
        chunk_over = now - t_start >= args.max_minutes * 60
        if (chunk_over or step % args.ckpt_every == 0 or step == args.steps
                or now - clock["ckpt"] >= args.ckpt_minutes * 60):
            path = save(step)
            print(f"lora: checkpoint {path.name}", flush=True)
            if STOP:
                return halt(step)
            if store is not None and path.stat().st_size >= args.hub_min_bytes:
                hb.update(phase="upload")
                push(store, path, None)
            if chunk_over and step < args.steps:
                print(f"lora: chunk of {args.max_minutes:g} min done at step {step}; rerun to resume", flush=True)
                return CHUNK_EXIT
            hb.update(phase="train")
    if STOP:
        return halt(args.steps)

    hb.update(phase="eval")
    eval_after = evaluate(model, held_out, args.batch_size, device)
    if STOP:
        return halt(args.steps)
    hb.update(phase="encrypt")
    adapter_dir = vault.scratch / "adapter"
    model.save_pretrained(adapter_dir)
    for f in sorted(adapter_dir.iterdir()):
        vault.write_file(f"adapter/{f.name}.age", f)
    tok_s = sorted(r["tok_s"] for r in records[1:]) or [0.0]
    summary = {
        "dry_run": args.dry_run, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "model": "tiny random Qwen2 (dry run)" if args.dry_run else f"{MODEL}@{MODEL_REV}",
        "data": "synthetic arithmetic (dry run)" if args.dry_run else f"{DATA}@{DATA_REV} ({DATA_FILE})",
        "data_licence": None if args.dry_run else "CC-BY-SA-3.0",
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "train_blocks": len(train_blocks), "eval_blocks": len(held_out),
        "trainable_params": sum(p.numel() for _, p in trainable),
        "total_params": sum(p.numel() for p in model.parameters()),
        "steps": args.steps, "eval_before": meta["eval_before"], "eval_after": eval_after,
        "final_loss": records[-1]["loss"], "tok_s_median": tok_s[len(tok_s) // 2],
        "peak_memory_bytes": peak_memory(device), "train_seconds": round(meta["train_seconds"], 2),
        "resumed_from": meta["resumed_from"], "commands": meta["commands"], "determinism": meta.get("determinism"),
    }
    vault.write_text("summary.json.age", json.dumps(summary, indent=1) + "\n")
    print(f"lora: done, eval loss {meta['eval_before']:.4f} -> {eval_after:.4f}, "
          f"resumed from {meta['resumed_from'] or 'none'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
