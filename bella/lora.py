"""Config-driven LoRA job for the BELLA II A100 (bella/jobs/*.toml); lora_smoke.py hands over here
when it is given --config, which is how `run.sh lora --config FILE` reaches it.

    python bella/lora.py --config bella/jobs/lora-gemma-2-2b-dolly.toml             # node, through run.sh
    python bella/lora.py --config bella/jobs/lora-gemma-2-2b-dolly.toml --dry-run   # CPU drill

A real run: stage token (gate.py), gated-access precheck (jobs/precheck.py), memory estimate from
the model's config (refused over [memory] limit_gib) and the memory gate (GPU estimate against the
device less 2 GiB, host overhead plus the largest tensor against MemAvailable less 2 GiB), then the
checkpoint store, data, tokenizer and weights; on CUDA the weights load straight to the device. The
hub token is read once from the variable the config names, removed from os.environ and from the
initial environment block before anything else starts, and held in memory by the checkpoint store
only; an ungated model is downloaded without it.

Checkpoints (adapter, optimizer, scheduler, RNG states, data position, step log) are age-encrypted
to $CLARA_OUT/lora/<job>/ckpt/step-NNNNNN.age every [checkpoint] every_steps optimizer steps, at the
end of the epoch (exit 0), of a --max-minutes chunk (exit 75) and on SIGTERM (exit 143). Each is
written locally first, its ciphertext sha256 goes into the encrypted run record (record.json.age),
and only then is it queued for upload to the private hub repo under runs/<job>/; once it is there the
run record follows it (`hub: uploaded record.json.age (newest step-NNNNNN.age)`), listing only checkpoints
already on the hub, so a session killed with no handler still resumes from the hub. Each upload attempt is bounded
in time from the file's size and a retryable failure is tried again on the eval job's schedule (hub.UPLOAD_RETRY);
each failed attempt logs `hub: upload of step-NNNNNN.age failed (<reason>), attempt i of n`, and a refusal or a
pass that fails throughout logs `hub: upload skipped (<reason>)` and leaves the checkpoint `local-only`. A full repo
(hub.storage_full) is said once, `hub: upload of <name> refused: repo storage full; checkpoints stay local-only until
space is freed` (on stderr; a progress line, so the cell shows it while the job runs), and no upload is tried for
the rest of the run. At a normal or chunk end the newest checkpoint must be on the hub: if it is not after the queue
drains, it is uploaded from the main thread (hub.FINAL_RETRY, within --upload-wait), and if that fails too the job
exits 14 instead of 0 or 75 with `hub: final checkpoint step-NNNNNN.age is not on the hub (<reason>)`. Checkpoint
hub lines also go to stderr, so launch.py shows the last of them under the exit line. At start,
local-only checkpoints with a matching sha256 are uploaded first; resume takes the newest checkpoint
whose ciphertext sha256 matches the record, local copy before hub copy, and never decrypts one that
does not match or has no recorded sha256. The record names the image interpreter run.sh checked (path, realpath, full
version, binary sha256); a resume on any other, from the local or the hub copy, exits 9 before a checkpoint is
decrypted (load_record).

Data: Dolly records (instruction/context/response, a seeded eval split) or, with `[data] format = "gemma4-it-spans"`
or `"qwen35-it-spans"`, text already rendered in the model's chat template with `assistant_spans`, the character spans
of the assistant tool calls and answers: tokens inside a span are trained on, every other token is -100. Its train
file is used whole and the eval is the dev file's first `eval_items`, both checked against their sha256 before
parsing. An item longer than max_seq_len is dropped and counted unless the cut falls after its last span. The two
formats differ only in the template that wrote the text; the loader reads text, character spans and the tokenizer's
offsets, and puts a BOS in front only when the tokenizer has one (Gemma 4 does, Qwen3.5 has none). `[lora]
target_within` limits the LoRA targets to one module path (the language model, not Gemma 4's vision and audio
towers).

Printed lines carry step, loss, tok/s and elapsed time, or a fixed message: never a path under the
data, cache or output dirs, sample text or token material. Exception text and tracebacks go to the
encrypted crash.txt.age only.

--dry-run: a tiny random Gemma-2 with a byte tokenizer on synthetic records, the same LoRA,
optimizer, schedule, accumulation and checkpoint cadence, SIGTERM at [dry_run] interrupt_at_step and
a resume in the same process to the end of the epoch. --dry-steps N runs the same drill over N steps (the schedule
spans N, SIGTERM after N // 2, `resumed from step N // 2`), its own fingerprint, for checks with a time budget.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import queue
import random
import re
import resource
import signal
import sys
import threading
import time
import tomllib
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path

# Before any bella import: no bytecode beside the unpacked bundle (preflight.py --after-wipe).
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "jobs"))
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
# Plain HTTP for every hub transfer, set before huggingface_hub is imported (it reads this once): hf_xet's writes
# could not be paced by PageDropper, and on CEDIA's node the cgroup charges the page cache of the download to the job
# (OOM-killed at 16 GiB, CEDIA g12b launch 1, 2026-11-08).
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import gate  # noqa: E402
import hub  # noqa: E402
from crypto import IMAGE_MISMATCH_EXIT, CryptoError, StopFlag, Vault, hf_token_var, load_job_identity  # noqa: E402
from heartbeat import INTERVAL, Heartbeat  # noqa: E402
from redact import redact  # noqa: E402

LONG_JOB = True
HEARTBEAT = True

CHUNK_EXIT, SIGNAL_EXIT, REFUSED, CONFIG_EXIT, KEY_EXIT = 75, 143, 5, 2, 8
# Instead of 0 or 75: the newest checkpoint is not on the hub after finish()'s own attempts (RUN_CONTRACT.md). 12 is
# the eval and fidelity jobs' upload exit and 13 fidelity's probe; the chain driver stops on any code but 0 and 75.
FINAL_UPLOAD_EXIT = 14
JOB_RECIPIENTS = Path(__file__).resolve().parent / "keys" / "jobs"


def bound_recipient_problem(cfg: dict, identity=None, recipients: Path = JOB_RECIPIENTS) -> str | None:
    """Why the job key may not run this bundle's job, or None. With `[job] bound_recipient = true` the bundle must
    carry keys/jobs/<job>.recipient (the public line make_blob.py new-job printed) and the job identity's recipient must
    equal it: a missing file fails closed, a key for another job is named by key ids only, never the key."""
    if not cfg["job"]["bound_recipient"]:
        return None
    from keys import blob

    name = cfg["job"]["name"]
    path = recipients / f"{name}.recipient"
    if path.is_symlink() or not path.is_file():
        return f"[job] bound_recipient is set, but keys/jobs/{name}.recipient is missing from the bundle"
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if len(lines) != 1:
        return f"keys/jobs/{name}.recipient: expected one recipient line, found {len(lines)}"
    # Compared as decoded keys, as crypto.check_job_recipient does: a recased record is the same key.
    try:
        bound = blob.encode_recipient(blob.parse_recipient(lines[0]))
    except blob.BlobError as e:
        return f"keys/jobs/{name}.recipient: {e}"
    try:
        mine = blob.encode_recipient(blob.parse_recipient(str((identity or load_job_identity()).to_public())))
    except CryptoError as e:
        return str(e)
    if mine != bound:
        return (f"the pasted job key is not this job's: its key id {blob.key_id(mine)}, this bundle is bound to "
                f"{blob.key_id(bound)} ({name})")
    return None
RECORD = "record.json.age"
CKPT_RE = re.compile(r"step-(\d{6})\.age", re.ASCII)
GIB = 1 << 30
STOP = StopFlag()
_SECRETS: list[str] = []
_SELF_KILL: dict[str, int | None] = {"step": None}

REV_RE = re.compile(r"[0-9a-f]{40}", re.ASCII)
# section -> key -> type. Every key is required; any other key or section is refused (but OPTIONAL's).
SCHEMA: dict[str, dict[str, type | tuple]] = {
    "job": {"name": str, "allowed_models": list, "bound_recipient": bool},
    "model": {"id": str, "revision": str, "url": str, "licence": str, "licence_name": str, "licence_url": str,
              "prohibited_use_url": str, "terms_accepted": str, "gated": bool, "token_env": str, "dtype": str,
              "attn_implementation": str},
    "data": {"id": str, "revision": str, "file": str, "url": str, "licence": str, "licence_url": str,
             "provenance": str, "eval_fraction": float, "split_seed": int},
    "lora": {"r": int, "alpha": int, "dropout": float, "target_modules": list},
    "train": {"max_seq_len": int, "micro_batch": int, "grad_accum": int, "gradient_checkpointing": bool,
              "optimizer": str, "lr": float, "weight_decay": float, "schedule": str, "warmup_ratio": float,
              "epochs": int, "max_grad_norm": float, "seed": int, "deterministic": bool,
              "cublas_workspace_config": str},
    "checkpoint": {"every_steps": int, "every_minutes": (int, float), "chunk_minutes": (int, float),
                   "keep_local": int, "hub_repo": str},
    "memory": {"limit_gib": (int, float)},
    "dry_run": {"hidden_size": int, "intermediate_size": int, "num_hidden_layers": int, "num_attention_heads": int,
                "num_key_value_heads": int, "head_dim": int, "records": int, "max_seq_len": int,
                "interrupt_at_step": int},
}


# section -> key -> type: checked when present; absent keeps the path the key was added beside.
OPTIONAL: dict[str, dict[str, type]] = {
    "train": {"loss_chunk_tokens": int},
    "lora": {"target_within": str},
    "data": {"format": str, "sha256": str, "dev_file": str, "dev_sha256": str, "eval_items": int,
             "allowed_licences": list, "repo_type": str},
}
# [data] format: absent is Dolly records (instruction/context/response, fmt(), a seeded eval split). SPANS is text
# rendered in the model's own chat template with the character spans of the assistant turns, the only characters
# trained on; its train file is used whole and the eval is the dev file's first eval_items items, both pinned by
# sha256. SPANS_KEYS are required with it and refused without it; DOLLY_KEYS the other way round. SPANS_FORMATS are
# the spans formats, one per chat template (training/clara_train/gemma4.py, qwen35.py); the data path is the same.
SPANS = "gemma4-it-spans"
SPANS_FORMATS = (SPANS, "qwen35-it-spans")
SPANS_KEYS = ("sha256", "dev_file", "dev_sha256", "eval_items", "allowed_licences")
DOLLY_KEYS = ("eval_fraction", "split_seed")
# A [data] value the maintainer fills after uploading the pinned build: validate refuses it by name. PIN is the same
# marker in the Qwen3.5 jobs, which ship before their data is built.
TODO = "TODO-maintainer"
PIN = "PIN-BY-MAINTAINER"
PLACEHOLDERS = {TODO: "the maintainer fills it after uploading the pinned build",
                PIN: "the maintainer pins it after building and uploading the data"}
SHA256_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)
# [data] repo_type: the hub repo kind data.id names. Absent is a dataset repo (Dolly), so configs without it keep their
# fingerprint; the governance data sits in the checkpoint model repo, which the node token may already read.
DATA_REPO_TYPES = ("dataset", "model")


def data_repo_type(d: dict) -> str:
    return d.get("repo_type", "dataset")


def is_spans(d: dict) -> bool:
    return d.get("format") in SPANS_FORMATS


class ConfigError(Exception):
    pass


class MemoryRefusal(ConfigError):
    """The memory gate: the estimate does not fit the device or the host, refused before any download."""


# --- output --------------------------------------------------------------------------------------


def mask(text: str) -> str:
    for v in _SECRETS:
        text = text.replace(v, "[REDACTED]")
    return redact(text)


def say(msg: str, err: bool = False) -> None:
    print(mask(msg), file=sys.stderr if err else sys.stdout, flush=True)


# Ops torch warned have no deterministic CUDA kernel (warn_only on CUDA): recorded, not printed.
NONDETERMINISTIC: list[str] = []


def quiet_libraries() -> None:
    """Library warnings and log records name files and may quote inputs: print the category only."""
    def show(message, category, filename, lineno, file=None, line=None):
        text = str(message)
        if "deterministic" in text and text[:200] not in NONDETERMINISTIC:
            NONDETERMINISTIC.append(text[:200])
        say(f"lora: library warning ({category.__name__})")

    warnings.showwarning = show

    class Plain(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            say(f"lora: library log {record.levelname.lower()} from {record.name.split('.')[0]}")

    root = logging.getLogger()
    root.handlers[:] = [Plain(logging.WARNING)]
    for name in ("transformers", "peft", "huggingface_hub", "accelerate", "torch"):
        lg = logging.getLogger(name)
        lg.handlers[:] = []
        lg.propagate = True
        lg.setLevel(logging.ERROR)
    try:
        from transformers.utils import logging as tlog

        tlog.set_verbosity_error()
        tlog.disable_progress_bar()
        lg = logging.getLogger("transformers")
        lg.handlers[:] = []
        lg.propagate = True
    except ImportError:
        pass


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- config --------------------------------------------------------------------------------------


def validate(raw: dict) -> list[str]:
    problems = []
    for sec in raw:
        if sec not in SCHEMA:
            problems.append(f"unknown section [{sec}]")
    for sec, keys in SCHEMA.items():
        tbl = raw.get(sec)
        if not isinstance(tbl, dict):
            problems.append(f"missing section [{sec}]")
            continue
        optional = OPTIONAL.get(sec, {})
        for k in tbl:
            if k not in keys and k not in optional:
                problems.append(f"unknown key {sec}.{k}")
            elif k in optional and (isinstance(tbl[k], bool) or not isinstance(tbl[k], optional[k])):
                problems.append(f"{sec}.{k} must be {optional[k].__name__}")
        for k, typ in keys.items():
            if sec == "data" and k in DOLLY_KEYS and is_spans(tbl):
                if k in tbl:
                    problems.append(f"data.{k} is a Dolly key; data.format {tbl['format']} reads a dev file instead")
                continue
            if k not in tbl:
                problems.append(f"missing key {sec}.{k}")
                continue
            v, types = tbl[k], typ if isinstance(typ, tuple) else (typ,)
            if isinstance(v, bool) and bool not in types or not isinstance(v, types):
                problems.append(f"{sec}.{k} must be {' or '.join(t.__name__ for t in types)}")
    problems += data_problems(raw.get("data")) if isinstance(raw.get("data"), dict) else []
    if problems:
        return problems
    m, d, j = raw["model"], raw["data"], raw["job"]
    for sec in ("model", "data"):
        if not REV_RE.fullmatch(raw[sec]["revision"]):
            problems.append(f"{sec}.revision must be a 40-hex commit hash, not a branch or tag")
    if not d["licence"].strip() or not d["licence_url"].startswith("https://"):
        problems.append("data.licence and data.licence_url (https) are required")
    if not m["licence"].strip() or not m["licence_url"].startswith("https://"):
        problems.append("model.licence and model.licence_url (https) are required")
    if not all(isinstance(x, str) for x in j["allowed_models"]) or m["id"] not in j["allowed_models"]:
        problems.append(f"model.id {m['id']!r} is not in job.allowed_models")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", j["name"], re.ASCII):
        problems.append("job.name must be a plain name")
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*TOKEN", m["token_env"], re.ASCII):
        problems.append("model.token_env must be an upper-case variable name ending in TOKEN")
    if m["dtype"] != "bfloat16":
        problems.append("model.dtype must be bfloat16")
    if m["gated"] and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", m["terms_accepted"], re.ASCII):
        problems.append("model.terms_accepted must be a YYYY-MM-DD date")
    # An ungated model has no terms to accept: a date there would claim an acceptance that never happened.
    if not m["gated"] and m["terms_accepted"]:
        problems.append("model.terms_accepted must be empty for an ungated model")
    if m["prohibited_use_url"] and not m["prohibited_use_url"].startswith("https://"):
        problems.append("model.prohibited_use_url must be https or empty")
    if not raw["lora"]["target_modules"] or not all(isinstance(x, str) for x in raw["lora"]["target_modules"]):
        problems.append("lora.target_modules must be a non-empty list of names")
    t = raw["train"]
    if t["optimizer"] != "adamw" or t["schedule"] != "cosine":
        problems.append("train.optimizer must be adamw and train.schedule cosine")
    if not is_spans(d) and not 0 < d["eval_fraction"] < 1 or not 0 <= t["warmup_ratio"] < 1:
        problems.append("data.eval_fraction must be in (0, 1) and train.warmup_ratio in [0, 1)")
    within = raw["lora"].get("target_within")
    if within is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", within,
                                               re.ASCII):
        problems.append("lora.target_within must be a dotted module path")
    for k in ("max_seq_len", "micro_batch", "grad_accum", "epochs"):
        if t[k] < 1:
            problems.append(f"train.{k} must be positive")
    if t.get("loss_chunk_tokens", 1) < 1:
        problems.append("train.loss_chunk_tokens must be positive")
    c = raw["checkpoint"]
    if c["every_steps"] < 1 or c["keep_local"] < 1 or c["chunk_minutes"] <= 0 or c["every_minutes"] <= 0:
        problems.append("checkpoint.every_steps, every_minutes, keep_local and chunk_minutes must be positive")
    if "/" not in c["hub_repo"]:
        problems.append("checkpoint.hub_repo must be an org/name repo id")
    return problems


def data_problems(d: dict) -> list[str]:
    """The [data] format's own keys: a spans format needs its files pinned by sha256, the eval size and the licence
    allowlist; Dolly takes none of them. A TODO-maintainer or PIN-BY-MAINTAINER value is named, never read as a
    pin."""
    problems, fmt_ = [], d.get("format")
    if fmt_ is not None and fmt_ not in SPANS_FORMATS:
        return [f"data.format must be {SPANS} or absent (Dolly records) or {' or '.join(SPANS_FORMATS[1:])}"]
    if "repo_type" in d and d["repo_type"] not in DATA_REPO_TYPES:
        problems.append(f"data.repo_type must be {' or '.join(DATA_REPO_TYPES)} or absent (dataset)")
    for k in SPANS_KEYS:
        if fmt_ in SPANS_FORMATS and k not in d:
            problems.append(f"missing key data.{k} (data.format {fmt_})")
        elif fmt_ is None and k in d:
            problems.append(f"data.{k} is a data.format {SPANS} key")
    for marker, why in PLACEHOLDERS.items():
        for k in sorted(k for k, v in d.items() if isinstance(v, str) and marker in v):
            problems.append(f"data.{k} is {marker}: {why}")
    if fmt_ not in SPANS_FORMATS or problems:
        return problems
    for k in ("sha256", "dev_sha256"):
        if not isinstance(d[k], str) or not SHA256_RE.fullmatch(d[k]):
            problems.append(f"data.{k} must be the file's 64-hex sha256")
    if isinstance(d["eval_items"], bool) or not isinstance(d["eval_items"], int) or d["eval_items"] < 1:
        problems.append("data.eval_items must be a positive int")
    lic = d["allowed_licences"]
    if not isinstance(lic, list) or not lic or not all(isinstance(x, str) and x.strip() for x in lic):
        problems.append("data.allowed_licences must be a non-empty list of licence ids")
    for k in ("file", "dev_file"):
        if not isinstance(d.get(k), str) or not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.jsonl", d[k],
                                                               re.ASCII) or ".." in d[k]:
            problems.append(f"data.{k} must be a .jsonl path in the data repo")
    if d.get("file") == d.get("dev_file"):
        problems.append("data.dev_file must differ from data.file")
    return problems


def load_config(path: Path) -> dict:
    path = Path(path)
    try:
        data = path.read_bytes()
        raw = tomllib.loads(data.decode())
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"config {path.name} unreadable ({type(e).__name__})") from None
    problems = validate(raw)
    if problems:
        raise ConfigError(f"config {path.name} refused: " + "; ".join(problems))
    raw["_sha256"] = hashlib.sha256(data).hexdigest()
    raw["_name"] = path.name
    return raw


def fingerprint(cfg: dict, dry: bool, dry_steps: int | None = None) -> str:
    """Everything that shapes the trajectory: a checkpoint written under another one is not resumed. A shortened
    dry run (--dry-steps) is its own trajectory; without it the fingerprint is what it always was."""
    body = {k: v for k, v in cfg.items() if not k.startswith("_") and k != "checkpoint"}
    body["dry"] = dry
    if dry_steps is not None:
        body["dry_steps"] = dry_steps
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


# --- model, data, memory -------------------------------------------------------------------------


class ByteTokenizer:
    """UTF-8 bytes; enough for the drill, no download."""
    bos_token_id, eos_token_id, pad_token_id, vocab_size = 256, 257, 258, 259

    def __call__(self, text: str) -> dict:
        return {"input_ids": [self.bos_token_id, *text.encode("utf-8")]}

    def offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """(ids, character offsets) of `text` alone, no BOS: every byte of character i spans (i, i + 1)."""
        ids, offs = [], []
        for i, ch in enumerate(text):
            b = ch.encode("utf-8")
            ids += list(b)
            offs += [(i, i + 1)] * len(b)
        return ids, offs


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


def dry_model_config(cfg: dict):
    from transformers import Gemma2Config

    d, tok = cfg["dry_run"], ByteTokenizer
    return Gemma2Config(vocab_size=tok.vocab_size, hidden_size=d["hidden_size"],
                        intermediate_size=d["intermediate_size"], num_hidden_layers=d["num_hidden_layers"],
                        num_attention_heads=d["num_attention_heads"], num_key_value_heads=d["num_key_value_heads"],
                        head_dim=d["head_dim"], max_position_embeddings=max(d["max_seq_len"], 128),
                        bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                        attn_implementation=cfg["model"]["attn_implementation"])


def count_params(model_config, targets: list[str], r: int, within: str | None = None) -> tuple[int, int]:
    """(base parameters, LoRA parameters) from a meta-device model: exact, nothing allocated."""
    return meta_counts(model_config, targets, r, within)[:2]


def is_target(name: str, targets: list[str], within: str | None) -> bool:
    """The module PEFT wraps: its last name in `targets` and, with `within`, under that module path (Gemma 4's vision
    and audio towers name their own q_proj ... down_proj, as wrappers PEFT refuses)."""
    return name.rsplit(".", 1)[-1] in targets and (within is None or name.startswith(within + "."))


def peft_targets(targets: list[str], within: str | None):
    """LoraConfig.target_modules for is_target: the list itself, or with `within` the regex PEFT full-matches."""
    if within is None:
        return targets
    return rf"{re.escape(within)}\.(?:.*\.)?(?:{'|'.join(re.escape(t) for t in targets)})"


def meta_counts(model_config, targets: list[str], r: int, within: str | None = None) -> tuple[int, int, int]:
    """(base parameters, LoRA parameters, elements of the largest single parameter) from a meta-device model."""
    from transformers import AutoModelForCausalLM

    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(model_config)
    params = list(m.parameters())
    total = sum(p.numel() for p in params)
    lora = sum(r * (mod.in_features + mod.out_features) for name, mod in m.named_modules()
               if isinstance(mod, torch.nn.Linear) and is_target(name, targets, within))
    return total, lora, max(p.numel() for p in params)


def memory_estimate(mc, total: int, lora: int, micro: int, seq: int, weight_bytes: int,
                    loss_chunk_tokens: int | None = None) -> dict:
    """Bytes at the configured micro-batch, an estimate: bf16 weights; fp32 LoRA weight, gradient
    and both AdamW moments; logits as bf16 plus the fp32 upcast and fp32 gradient of the loss, over the
    whole micro-batch or, with a chunked loss, over one chunk (each is recomputed in backward); with
    gradient checkpointing, each layer's bf16 input kept plus one layer recomputed at a time (eager
    attention scores, fp32 softmax and probabilities; MLP and residual intermediates). Self-contained:
    a100_check.py compiles this function alone and passes a plain namespace."""
    tc = mc.get_text_config() if hasattr(mc, "get_text_config") else mc
    h, layers, inter = tc.hidden_size, tc.num_hidden_layers, tc.intermediate_size
    heads, vocab, tokens = tc.num_attention_heads, tc.vocab_size, micro * seq
    logit_tokens = tokens if loss_chunk_tokens is None else min(loss_chunk_tokens, tokens)
    parts = {
        "weights": total * weight_bytes,
        "lora_adamw": lora * 16,
        "logits": logit_tokens * vocab * (2 + 4 + 4),
        "checkpointed_inputs": layers * tokens * h * 2,
        "live_layer": micro * heads * seq * seq * (2 + 4 + 2) + tokens * inter * 2 * 4 + tokens * h * 2 * 12,
    }
    parts["total"] = sum(parts.values())
    return parts


def estimate_line(est: dict, limit_gib: float, total: int, lora: int) -> str:
    gib = {k: v / GIB for k, v in est.items()}
    return (f"lora: memory estimate {gib['total']:.1f} GiB of {limit_gib:g} GiB allowed: params {total:,}, "
            f"LoRA params {lora:,}; weights {gib['weights']:.1f}, LoRA+AdamW {gib['lora_adamw']:.2f}, "
            f"logits {gib['logits']:.1f}, checkpointed inputs {gib['checkpointed_inputs']:.2f}, "
            f"live layer {gib['live_layer']:.2f}")


GATE_HEADROOM = 2 * GIB
# Host bytes besides the weights: the 2B run's host max RSS (testbed, Nov 2026, bundle 1355934: 15.25 GiB) less its
# largest safetensors shard (4,992,576,136 B) and its bf16 host copy (2,614,341,888 params x 2 B), both on the host
# at that peak on the load path it used. 6,153,302,904 B, about 5.73 GiB.
HOST_OVERHEAD_BYTES = int(15.25 * GIB) - 4_992_576_136 - 2 * 2_614_341_888
# Loaded straight to the GPU, the safetensors file is mmapped: its pages are file-backed and reclaimable, so the
# shard is not counted. What stays anonymous is one tensor at a time on its way to the device, at most the largest
# (Gemma 4 12B: the tied embedding, 262,144 x 3,840). Measured on CEDIA g12c (2026-11-08, 16 GB preset, steps 1-102):
# host_max_rss_after_load_bytes = after_train = 16,480,055,296 B (15.35 GiB) against this estimate's 7.6 GiB. The
# mmapped pages count in RSS while mapped, and ru_maxrss is a high-water mark; the run survived because those pages
# are clean and reclaimable. host_rss_after_load_bytes (VmRSS right after the post-load page drop) shows what stays.
# The estimate is kept as it is: it bounds the anonymous memory a load needs, not the reclaimable mapped pages.


def mem_available_bytes(meminfo: Path = Path("/proc/meminfo")) -> int | None:
    try:
        for ln in meminfo.read_text().splitlines():
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def gpu_total_bytes(device) -> int | None:
    if device.type != "cuda":
        return None
    return torch.cuda.get_device_properties(device).total_memory


def download_token(cfg: dict, token: str | None):
    """The token goes with a model download only when the model is gated; False keeps a stored one off it too."""
    return token if cfg["model"]["gated"] else False


def memory_gate(est_total: int, host_est: int | None, gpu_bytes: int | None, avail: int | None) -> list[str]:
    """Why the job does not fit, or []: the GPU estimate against the device's memory less GATE_HEADROOM (no CUDA
    device: not applied), the host estimate against MemAvailable less GATE_HEADROOM (dry run: not applied;
    MemAvailable unreadable: refused)."""
    why = []
    if gpu_bytes is not None and est_total > gpu_bytes - GATE_HEADROOM:
        why.append(f"GPU estimate {est_total / GIB:.1f} GiB exceeds the device's {gpu_bytes / GIB:.1f} GiB "
                   f"less {GATE_HEADROOM / GIB:g} GiB")
    if host_est is not None:
        if avail is None:
            why.append("host MemAvailable unreadable")
        elif host_est > avail - GATE_HEADROOM:
            why.append(f"host estimate {host_est / GIB:.1f} GiB exceeds MemAvailable {avail / GIB:.1f} GiB "
                       f"less {GATE_HEADROOM / GIB:g} GiB")
    return why


def gate_line(est_total: int, host_est: int | None, tensor: int | None, gpu_bytes: int | None,
              avail: int | None, staged: str = "largest tensor") -> str:
    gpu = (f"GPU {est_total / GIB:.1f} of {(gpu_bytes - GATE_HEADROOM) / GIB:.1f} GiB" if gpu_bytes is not None
           else "GPU not applied (no CUDA device)")
    if host_est is None:
        host = "host not applied (dry run)"
    else:
        room = f"{(avail - GATE_HEADROOM) / GIB:.1f}" if avail is not None else "unknown"
        host = (f"host {host_est / GIB:.1f} of {room} GiB (overhead {HOST_OVERHEAD_BYTES / GIB:.2f} + {staged} "
                f"{tensor / GIB:.2f})")
    return f"lora: memory gate: {gpu}; {host}"


def plan_memory(cfg: dict, dry: bool, device, token: str | None):
    """The model config, the estimate and the memory gate, before any weights, tokenizer or data are fetched: only
    config.json. Returns (model config, estimate, total params, LoRA params)."""
    t = cfg["train"]
    seq = cfg["dry_run"]["max_seq_len"] if dry else t["max_seq_len"]
    if dry:
        mc = dry_model_config(cfg)
    else:
        from transformers import AutoConfig

        m = cfg["model"]
        mc = AutoConfig.from_pretrained(m["id"], revision=m["revision"], token=download_token(cfg, token))
    total, lora_n, largest = meta_counts(mc, cfg["lora"]["target_modules"], cfg["lora"]["r"], target_within(cfg, dry))
    weight_bytes = 4 if dry else 2
    est = memory_estimate(mc, total, lora_n, t["micro_batch"], seq, weight_bytes, t.get("loss_chunk_tokens"))
    limit = cfg["memory"]["limit_gib"]
    say(estimate_line(est, limit, total, lora_n))
    if est["total"] > limit * GIB:
        raise ConfigError(f"memory estimate {est['total'] / GIB:.1f} GiB exceeds the {limit:g} GiB limit")
    # Off CUDA the weights load to the host as today: the whole model, not one tensor, is resident.
    tensor = None if dry else (largest if device.type == "cuda" else total) * weight_bytes
    host_est = None if tensor is None else HOST_OVERHEAD_BYTES + tensor
    gpu, avail = gpu_total_bytes(device), (mem_available_bytes() if host_est is not None else None)
    say(gate_line(est["total"], host_est, tensor, gpu, avail,
                  "largest tensor" if device.type == "cuda" else "host copy"))
    why = memory_gate(est["total"], host_est, gpu, avail)
    if why:
        raise MemoryRefusal("memory gate refused: " + "; ".join(why))
    return mc, est, total, lora_n


def load_records(cfg: dict, dry: bool, dry_data: Path | None) -> list[dict]:
    if dry:
        if dry_data is not None:
            with open(dry_data) as fh:
                return [json.loads(ln) for ln in fh if ln.strip()]
        return synthetic_records(cfg["dry_run"]["records"], cfg["train"]["seed"])
    from huggingface_hub import hf_hub_download

    d = cfg["data"]
    # Public dataset: no token on this request.
    path = hf_hub_download(d["id"], d["file"], repo_type=data_repo_type(d), revision=d["revision"], token=False)
    with open(path) as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def split_ids(n: int, cfg: dict) -> tuple[list[int], list[int]]:
    ids = list(range(n))
    random.Random(cfg["data"]["split_seed"]).shuffle(ids)
    n_eval = round(n * cfg["data"]["eval_fraction"])
    return sorted(ids[n_eval:]), sorted(ids[:n_eval])


def batch_ids(step: int, per_step: int, n: int, seed: int) -> list[int]:
    """Positions in the train list for 1-based `step`: a seeded permutation per epoch, so the data
    position is step * per_step and resuming needs no iterator state."""
    out = []
    for g in range((step - 1) * per_step, step * per_step):
        epoch, pos = divmod(g, n)
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch))
        out.append(int(perm[pos]))
    return out


def collate(seqs: list, pad: int) -> dict:
    """A list of token ids is trained on every token (Dolly); an (ids, labels) pair on its labels. Padding is -100."""
    pairs = [s if isinstance(s, tuple) else (s, s) for s in seqs]
    width = max(len(ids) for ids, _ in pairs)
    x = torch.full((len(pairs), width), pad, dtype=torch.long)
    y = torch.full((len(pairs), width), -100, dtype=torch.long)
    m = torch.zeros((len(pairs), width), dtype=torch.long)
    for i, (ids, labels) in enumerate(pairs):
        x[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        y[i, : len(ids)] = torch.tensor(labels, dtype=torch.long)
        m[i, : len(ids)] = 1
    return {"input_ids": x, "attention_mask": m, "labels": y.masked_fill(m == 0, -100)}


# --- spans data (gemma4-it-spans, qwen35-it-spans) -----------------------------------------------


def target_within(cfg: dict, dry: bool) -> str | None:
    """[lora] target_within on a real run; the dry run's tiny Gemma-2 has no towers and no such path."""
    return None if dry else cfg["lora"].get("target_within")


def check_span_record(r, n: int) -> str | None:
    """Why record n is not a spans record, or None: `text`, and `assistant_spans` a list of [start, end) character
    pairs, ascending, disjoint, non-empty, inside the text; `licences` a non-empty list. Never quotes the text."""
    if not isinstance(r, dict) or not isinstance(r.get("text"), str) or not r["text"]:
        return f"item {n}: no text"
    spans, last = r.get("assistant_spans"), 0
    if not isinstance(spans, list) or not spans:
        return f"item {n}: no assistant_spans"
    for sp in spans:
        if (not isinstance(sp, list) or len(sp) != 2 or not all(isinstance(v, int) and not isinstance(v, bool)
                                                                 for v in sp)):
            return f"item {n}: an assistant span is not a [start, end] pair of ints"
        a, b = sp
        if not last <= a < b <= len(r["text"]):
            return f"item {n}: assistant spans must be ascending, disjoint, non-empty and inside the text"
        last = b
    lic = r.get("licences")
    if not isinstance(lic, list) or not lic or not all(isinstance(x, str) for x in lic):
        return f"item {n}: no licences"
    return None


def token_offsets(tok, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """(ids, character offsets) of the rendered text, BOS first. The chat template writes its own BOS into the text;
    a tokenizer adding special tokens would double it, so none are added and a missing BOS is put in front."""
    if isinstance(tok, ByteTokenizer):
        ids, offs = tok.offsets(text)
    else:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = list(enc["input_ids"]), [(int(a), int(b)) for a, b in enc["offset_mapping"]]
    bos = getattr(tok, "bos_token_id", None)
    if bos is not None and (not ids or ids[0] != bos):
        ids, offs = [bos, *ids], [(0, 0), *offs]
    return ids, offs


def span_labels(offs: list[tuple[int, int]], ids: list[int], spans: list[list[int]]) -> tuple[list[int], int]:
    """(labels, straddling tokens): a token is trained iff its characters lie inside one span; a token with no
    characters (BOS) or any character outside every span is -100. A token across a span boundary is not trained and
    counted, so a boundary inside a token shows in the data line instead of training on non-assistant text."""
    labels, straddle, k = [], 0, 0
    for tid, (a, b) in zip(ids, offs):
        while k < len(spans) and spans[k][1] <= a:
            k += 1
        inside = b > a and k < len(spans) and spans[k][0] <= a and b <= spans[k][1]
        if not inside and b > a and k < len(spans) and a < spans[k][1] and b > spans[k][0]:
            straddle += 1
        labels.append(tid if inside else -100)
    return labels, straddle


def encode_spans(tok, records: list[dict], seq: int, stats: dict | None = None) -> list:
    """Per record (ids, labels), or None when it is dropped: an item longer than `seq` tokens is cut after token
    `seq` only when no span character lies past the cut (what is lost was never trained on); otherwise it is dropped
    and counted, never trained in part. An item with no trained token is dropped and counted too."""
    st = stats if stats is not None else {}
    st.update(cut_span=0, untrained=0, truncated=0, straddling_tokens=0, trained_tokens=0)
    out = []
    for r in records:
        ids, offs = token_offsets(tok, r["text"])
        if len(ids) > seq:
            cut_char = max(b for _, b in offs[:seq])
            if r["assistant_spans"][-1][1] > cut_char:
                st["cut_span"] += 1
                out.append(None)
                continue
            ids, offs = ids[:seq], offs[:seq]
            st["truncated"] += 1
        labels, straddle = span_labels(offs, ids, r["assistant_spans"])
        trained = sum(1 for y in labels[1:] if y != -100)
        if not trained:
            st["untrained"] += 1
            out.append(None)
            continue
        st["straddling_tokens"] += straddle
        st["trained_tokens"] += trained
        out.append((ids, labels))
    return out


def read_jsonl(path: Path, want_sha256: str | None = None) -> list[dict]:
    data = Path(path).read_bytes()
    if want_sha256 is not None and hashlib.sha256(data).hexdigest() != want_sha256:
        raise ConfigError("a data file's sha256 does not match its [data] pin; nothing trained")
    return [json.loads(ln) for ln in data.decode("utf-8").splitlines() if ln.strip()]


def synthetic_span_records(n: int, seed: int) -> list[dict]:
    """The dry run's spans records: a user turn and a model turn whose answer and turn close are the one span."""
    out = []
    for r in synthetic_records(n, seed):
        head = f"<u>{r['instruction']}</u><m>"
        text = f"{head}{r['response']}</m>"
        out.append({"text": text, "assistant_spans": [[len(head), len(text)]], "licences": ["synthetic"],
                    "sources": ["synthetic"]})
    return out


def load_span_records(cfg: dict, dry: bool, dry_data: Path | None, token: str | None) -> tuple[list, list]:
    """(train records, eval records): the train file whole and the dev file's first eval_items, each file checked
    against its sha256 before it is parsed, every record against check_span_record and its licences against
    [data] allowed_licences. The data repo is private: the hub token goes with this download."""
    d = cfg["data"]
    if dry:
        if dry_data is not None:
            train = read_jsonl(dry_data)
            dev = train[: d["eval_items"]]
        else:
            train = synthetic_span_records(cfg["dry_run"]["records"], cfg["train"]["seed"])
            dev = synthetic_span_records(d["eval_items"], cfg["train"]["seed"] + 1)
        allowed = set(d["allowed_licences"]) | {"synthetic"}
    else:
        from huggingface_hub import hf_hub_download

        def get(name: str, sha: str) -> list[dict]:
            return read_jsonl(hf_hub_download(d["id"], name, repo_type=data_repo_type(d), revision=d["revision"],
                                              token=token or False), sha)

        train, dev = get(d["file"], d["sha256"]), get(d["dev_file"], d["dev_sha256"])
        allowed = set(d["allowed_licences"])
    dev = dev[: d["eval_items"]]
    for name, recs in (("train", train), ("dev", dev)):
        for n, r in enumerate(recs):
            why = check_span_record(r, n)
            if why:
                raise ConfigError(f"{name} {why}")
            if not set(r["licences"]) <= allowed:
                raise ConfigError(f"{name} item {n}: a licence outside data.allowed_licences")
    if not train or not dev:
        raise ConfigError("the spans data has no train or no eval items")
    return train, dev


# --- run record and checkpoint store -------------------------------------------------------------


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


def code_identity() -> dict:
    info = {"bundle_sha256": gate.bundle_sha256(HERE), "commit": None, "dirty": None}
    b = HERE / gate.BUNDLE_JSON
    if b.is_file() and not b.is_symlink():
        meta = json.loads(b.read_text())
        info.update(commit=meta.get("commit"), dirty=meta.get("dirty"))
    else:
        import manifest

        info.update(manifest.git_commit(HERE))
    return info


HUB_RECORD = "hub/" + RECORD  # the hub's copy, encrypted in the job's tmpfs scratch by the upload thread


def record_text(record: dict) -> str:
    return json.dumps(record, indent=1, sort_keys=True) + "\n"


def hub_say(msg: str) -> None:
    """A hub line about a checkpoint: the job log (stdout) and stderr, whose last lines launch.py shows under the exit
    line of a nonzero exit (`launch: log:`), so the cause of a missing checkpoint is visible from the cell."""
    say(msg)
    say(msg, err=True)


class Uploader:
    """One thread uploads queued checkpoints, so training never waits on the hub. Each attempt is bounded in time
    (hub.upload_within, hub.attempt_bound of the file's size: a stalled upload is a failed attempt and the thread moves
    on), and a retryable failure (hub.retryable) is tried again on the eval job's schedule (hub.UPLOAD_RETRY). A
    refusal, or a pass whose attempts all fail, is logged with its reason label and leaves the checkpoint local-only;
    it never stops training. A full repo (hub.storage_full) is said once, and no upload is tried after it: every later
    checkpoint and record stays local-only with that label, and the final checkpoint's exit is FINAL_UPLOAD_EXIT.

    Each checkpoint upload that succeeds is followed on the same thread by an upload of the run
    record, so a session killed with no handler leaves a hub record that verifies every checkpoint
    the hub holds (testbed, Nov 2026: 7 checkpoints on the hub, no record, the next session started
    at step 1). Record uploads coalesce: one waits at most, and it serializes the newest record when
    it runs. It is built from the newest text the main thread wrote (`text`) with this session's
    confirmed uploads applied, and before finish() it lists only checkpoints already on the hub;
    finish()'s final record lists every checkpoint with its status, as before.

    end(deadline) starts the end of a run: a wait between attempts in progress is cut short, every pass from then on
    follows hub.FINAL_RETRY, no attempt runs past `deadline`, and a queued checkpoint with a newer one behind it is
    dropped (left local-only), so the newest goes next. finish() then uploads the newest itself if it is still not on
    the hub (upload_now) and exits FINAL_UPLOAD_EXIT when that fails too."""

    def __init__(self, store, prefix: str, record: dict, vault: Vault | None = None) -> None:
        self.store, self.prefix, self.record, self.vault = store, prefix, record, vault
        self.q: queue.Queue = queue.Queue()
        self.pending: set[str] = set()
        self.lock = threading.Lock()  # the record and `text` are mutated here and serialized by the main thread
        self.text = record_text(record)
        self.confirmed: dict[str, str] = {}  # checkpoint name -> uploaded_utc, this session
        self.record_queued = self.final = False
        self.ending = threading.Event()
        self.deadline: float | None = None  # monotonic; set by end()
        self.last: dict[str, str] = {}  # file name -> its last failure's label, for the line at exit
        self.full: str | None = None  # the storage-full label once the hub said so: no upload is tried after it
        self._t = threading.Thread(target=self._run, name="bella-upload", daemon=True)
        if store is not None:
            if vault is not None:
                _ = vault.scratch  # created on this thread, not raced by the upload thread
            self._t.start()

    def put(self, path: Path, checkpoint: bool = True) -> None:
        if self.store is None:
            if checkpoint:
                say("hub: upload skipped (no token)")
            return
        self.pending.add(path.name)
        self.q.put((path, checkpoint))

    def put_record(self, final: bool = False) -> None:
        """Queue a record upload unless one is already waiting; `final` lists local-only checkpoints too, and
        every record after it does."""
        if self.store is None or self.vault is None:
            return
        with self.lock:
            self.final = self.final or final
            if self.record_queued:
                return
            self.record_queued = True
        self.q.put((None, False))

    def end(self, deadline: float) -> None:
        """The end of a run: see the class doc. Called again, it moves the deadline (the final record's turn)."""
        self.deadline = deadline
        self.ending.set()

    def on_hub(self, name: str) -> bool:
        with self.lock:
            ent = self.record["checkpoints"].get(name)
            return name in self.confirmed or (ent is not None and ent.get("status") == "uploaded")

    def hub_record(self) -> tuple[str, str | None]:
        """(the record text for the hub, its newest checkpoint): caller holds `lock`."""
        rec = json.loads(self.text)
        for name, at in self.confirmed.items():
            ent = rec["checkpoints"].get(name)
            if ent is not None:
                ent["status"], ent["uploaded_utc"] = "uploaded", at
        if not self.final:
            rec["checkpoints"] = {n: e for n, e in rec["checkpoints"].items() if e.get("status") == "uploaded"}
        on_hub = [n for n, e in rec["checkpoints"].items() if e.get("status") == "uploaded"]
        return record_text(rec), max(on_hub, default=None)

    def _attempts(self, path: Path, delays: tuple[float, ...], tell=hub_say) -> str | None:
        """None once `path` is in the store, else the last failure's label. A refusal is not retried. After end(),
        the waits left follow FINAL_RETRY (a wait in progress is cut short) and nothing runs past the deadline."""
        delays, i, short = list(delays), 0, self.ending.is_set()
        if short:
            delays = list(hub.FINAL_RETRY)
        while True:
            if self.full is not None:
                self.last[path.name] = self.full
                return self.full
            left = None if self.deadline is None else self.deadline - time.monotonic()
            if left is not None and left <= 0:
                prior = self.last.get(path.name)
                return (f"{prior}; " if prior else "") + "no time left before the exit"
            try:
                bound = hub.attempt_bound(path.stat().st_size)
                hub.upload_within(self.store, path, self.prefix + path.name, bound if left is None else min(bound, left))
                return None
            except FileNotFoundError:
                return "local copy gone"
            except Exception as e:  # noqa: BLE001 - labelled by hub.reason, never shown
                why = self.last[path.name] = hub.reason(e)
                if hub.storage_full(e):
                    self.full = why
                    # stderr only: launch.py relays both streams, and this line is a progress line (PROGRESS_RE),
                    # so it reaches the cell once while the job runs and the exit line's log block after it.
                    say(f"hub: upload of {path.name} refused: repo storage full; checkpoints stay local-only until "
                        "space is freed", err=True)
                    return why
                if not hub.retryable(e):
                    return why
            if i == len(delays):
                return why
            if self.deadline is not None and time.monotonic() + delays[i] + 1.0 > self.deadline:
                return f"{why}; no time left for attempt {i + 2} before the exit"
            tell(f"hub: upload of {path.name} failed ({why}), attempt {i + 1} of {len(delays) + 1}, "
                 f"next in {delays[i]:g} s")
            if short:
                time.sleep(delays[i])
            elif self.ending.wait(delays[i]):
                short = True
                delays[i + 1:] = hub.FINAL_RETRY
            i += 1

    def _newer_pending(self, name: str) -> bool:
        step = int(hub.STEP_RE.fullmatch(name).group(1)) if hub.STEP_RE.fullmatch(name) else -1
        return any((m := hub.STEP_RE.fullmatch(n)) and int(m.group(1)) > step for n in list(self.pending))

    def _confirm(self, name: str) -> None:
        with self.lock:
            at = utc()
            ent = self.record["checkpoints"].get(name)
            if ent is not None:
                ent["status"], ent["uploaded_utc"] = "uploaded", at
            self.confirmed[name] = at

    def upload_now(self, path: Path) -> str | None:
        """The end of a run, from the main thread: `path` with FINAL_RETRY before the deadline end() set; None once
        it is on the hub, else the last failure's label."""
        why = self._attempts(path, hub.FINAL_RETRY)
        if why is None:
            self._confirm(path.name)
            hub_say(f"hub: uploaded {path.name}")
        return why

    def _upload_record(self) -> None:
        with self.lock:
            self.record_queued = False
            text, newest = self.hub_record()
        path = self.vault.write_text(self.vault.scratch / HUB_RECORD, text)
        try:
            why = self._attempts(path, hub.UPLOAD_RETRY, tell=say)
        finally:
            path.unlink(missing_ok=True)
        if why is not None:
            say(f"hub: upload skipped ({why}) for {RECORD}")
            return
        say(f"hub: uploaded {RECORD}" + (f" (newest {newest})" if newest else " (no checkpoint on the hub)"))

    def _run(self) -> None:
        while True:
            path, checkpoint = self.q.get()
            try:
                if path is None:
                    self._upload_record()
                    continue
                if checkpoint and self.ending.is_set() and self._newer_pending(path.name):
                    hub_say(f"hub: upload skipped (end of run, a newer checkpoint goes first) for {path.name}; "
                            "left local-only")
                    continue
                why = self._attempts(path, hub.UPLOAD_RETRY)
                if why is not None:
                    hub_say(f"hub: upload skipped ({why})" + (f" for {path.name}" if checkpoint else ""))
                    continue
                if checkpoint:
                    self._confirm(path.name)
                    hub_say(f"hub: uploaded {path.name}")
                    self.put_record()  # after the checkpoint: the hub never holds a record naming one it lacks
            except BaseException as e:  # noqa: BLE001 - logged by label; the local copy stands
                why = "local copy gone" if isinstance(e, FileNotFoundError) else hub.reason(e)
                say(f"hub: upload skipped ({why})" + (f" for {RECORD}" if path is None else ""))
            finally:
                if path is not None:
                    self.pending.discard(path.name)
                self.q.task_done()

    def drain(self, timeout: float) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        while self.q.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.05)
        if self.q.unfinished_tasks:
            hub_say(f"hub: {self.q.unfinished_tasks} upload(s) still running after {timeout:.0f} s; left local-only")
            return False
        return True


def hub_names(store) -> set[str]:
    if store is None:
        return set()
    try:
        return set(store.list())
    except Exception as e:  # noqa: BLE001
        say(f"hub: listing skipped ({hub.reason(e)})")
        return set()


def fetch(store, name: str, dest: Path, scratch: Path) -> bool:
    try:
        store.download(name, dest, scratch)
        return True
    except Exception as e:  # noqa: BLE001
        say(f"hub: download of {Path(name).name} skipped ({hub.reason(e)})")
        return False


# The image interpreter run.sh resolved and checked, handed to a real run's stages only (never kept across its env -i
# re-exec). The local check (crypto.image_mismatch) reads the node's commands.log and has nothing to read on a new
# node; this one reads the run record, which the hub holds too.
IMAGE_ENV = (("name", "BELLA_IMAGE_NAME"), ("realpath", "BELLA_IMAGE_REALPATH"), ("version", "BELLA_IMAGE_VERSION"),
             ("sha256", "BELLA_IMAGE_SHA256"))


class ImageRefusal(SystemExit):
    """Exit 9 from inside load_record, so every job that loads its record through it stops before any checkpoint is
    decrypted, without a handler of its own."""

    def __init__(self, line: str) -> None:
        say(f"lora: {line} (refuse:resume-image)", err=True)
        super().__init__(IMAGE_MISMATCH_EXIT)


def image_identity() -> dict | None:
    """This run's image interpreter from run.sh, or None when it names none (a dry run, a direct start). A partial
    set fails closed: the pin must never lapse because one variable went missing."""
    got = {k: os.environ.get(v, "") for k, v in IMAGE_ENV}
    if not any(got.values()):
        return None
    missing = [v for k, v in IMAGE_ENV if not got[k]]
    if missing:
        raise ImageRefusal(f"image interpreter only partly named ({', '.join(missing)} unset); refusing to run")
    return got


def image_line(img: dict) -> str:
    return f"{img['name']} ({img['realpath']}, Python {img['version']}, sha256 {img['sha256']})"


IMAGE_UNSET = ("lora: no image interpreter named (BELLA_IMAGE_* unset: a dry run or a direct start); "
               "nothing recorded or checked")


def stamp_image(record: dict) -> None:
    """A new run record names this run's image interpreter, if run.sh named one."""
    now = image_identity()
    if now is None:
        say(IMAGE_UNSET)
    else:
        record["image"] = now


def check_image(record: dict) -> None:
    """A resume runs on the image interpreter its run started on: same path, realpath, full version and binary
    sha256, else exit 9. A record from before the pin is not held to one; the next record write adds this run's."""
    now = image_identity()
    if now is None:
        say(IMAGE_UNSET)
        return
    was = record.get("image")
    if was is None:
        say("lora: run record names no image interpreter (predates the image pin); resume not held to one")
        record["image"] = now
        return
    if {k: was.get(k) for k, _ in IMAGE_ENV} != now:
        raise ImageRefusal(f"image interpreter changed since this run's record: was {image_line(was)}, "
                           f"now {image_line(now)}; refusing to resume")


def load_record(vault: Vault, store, prefix: str, listing: set[str]) -> dict | None:
    """The local run record, else the hub's copy. Local is never older: the hub copy is uploaded
    from it. Either is held to this run's image interpreter (check_image) before it is returned."""
    local = vault.out / RECORD
    if not local.exists() and prefix + RECORD in listing:
        if fetch(store, prefix + RECORD, local, vault.scratch):
            say("lora: run record fetched from the hub")
    if not local.exists():
        return None
    record = json.loads(vault.read_text(RECORD))
    check_image(record)
    return record


def verified(path: Path, ent: dict | None) -> str | None:
    """None if the ciphertext matches the record, else why it is refused."""
    want = (ent or {}).get("sha256")
    if not want:
        return "no recorded sha256"
    if hub.sha256_file(path) != want:
        return "sha256 does not match the run record"
    return None


def pick_checkpoint(vault: Vault, ckdir: Path, record: dict, store, prefix: str, listing: set[str]) -> Path | None:
    """Newest checkpoint whose ciphertext sha256 matches the record: local copy first, then the hub.
    Nothing that fails the check is decrypted."""
    ents = record["checkpoints"] if record else {}
    names = set(ents)
    names |= {p.name for p in ckdir.glob("step-*.age") if CKPT_RE.fullmatch(p.name)}
    names |= {n[len(prefix):] for n in listing if n.startswith(prefix) and CKPT_RE.fullmatch(n[len(prefix):])}
    for name in sorted(names, reverse=True):
        ent = ents.get(name)
        local = ckdir / name
        if local.exists():
            why = verified(local, ent)
            if why is None:
                return local
            say(f"lora: {name} (local) refused: {why}; not decrypted")
            if not (ent or {}).get("sha256"):
                continue
        if prefix + name in listing:
            got = ckdir / f"fetched-{name}"
            if fetch(store, prefix + name, got, vault.scratch):
                why = verified(got, ent)
                if why is None:
                    os.replace(got, local)
                    say(f"lora: fetched {name} from the hub")
                    return local
                got.unlink(missing_ok=True)
                say(f"lora: {name} (hub) refused: {why}; not decrypted")
    return None


def upload_pending(record: dict, ckdir: Path, up: Uploader, wait: float) -> None:
    """Before training resumes: every local-only checkpoint of an earlier session whose ciphertext
    still matches its recorded sha256 goes to the hub."""
    todo = []
    for name, ent in sorted(record["checkpoints"].items()):
        p = ckdir / name
        if ent.get("status") != "local-only" or not p.exists():
            continue
        why = verified(p, ent)
        if why:
            say(f"lora: {name} not uploaded: {why}")
            continue
        todo.append(p)
    if not todo:
        return
    if up.store is None:
        say(f"hub: upload skipped (no token) for {len(todo)} local-only checkpoint(s)")
        return
    say(f"hub: uploading {len(todo)} local-only checkpoint(s) from an earlier session")
    for p in todo:
        up.put(p)
    up.drain(wait)


# --- training ------------------------------------------------------------------------------------


def load_model(source: str, revision: str | None, token, attn: str, device, direct: bool | None = None):
    """(model, load path). On CUDA each tensor goes from the mmapped safetensors to the device in bf16 (device_map):
    no host copy of the model, whose bf16 weights alone are most of a 32 GB host for 12B. Elsewhere the host path, as
    before. `direct` forces either path (tests)."""
    from transformers import AutoModelForCausalLM

    kw = {"revision": revision, "token": token, "dtype": torch.bfloat16, "attn_implementation": attn}
    if device.type == "cuda" if direct is None else direct:
        target = "cpu" if device.type == "cpu" else (device.index if device.index is not None
                                                      else torch.cuda.current_device())
        return AutoModelForCausalLM.from_pretrained(source, device_map={"": target}, **kw), "device_map"
    return AutoModelForCausalLM.from_pretrained(source, **kw), "host"


# The model files a run reads: weights, configs and tokenizer; never the README or other repo files.
MODEL_FILES = ("*.json", "*.safetensors", "*.model", "*.jinja")
DROP_EVERY_S = 10.0
BLOB_ID_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}", re.ASCII)
# huggingface_hub writes a blob to <etag>.<8 hex>.incomplete, then renames it to <etag>.
BLOB_NAME_RE = re.compile(r"(?P<id>[0-9a-f]{40}|[0-9a-f]{64})(?:\.[0-9a-f]{8})?(?:\.incomplete)?", re.ASCII)


class PageDropper:
    """Drops the page cache of one model's blob files (posix_fadvise DONTNEED) every `every_s` while running and once
    more on stop. CEDIA's slurm cgroup (v1, 16 GiB) charges the page cache of files written to the network-mounted home to the
    job: a plain-HTTP download raised its usage 1:1 with bytes written (13.76 GiB at 15.9 GB, RSS 0.09 GiB); a drop
    every 10 s held it near 2.2 GiB (measured 2026-11-08). Only files directly in `blobs` (which must be
    <HF hub cache>/<repo folder>/blobs, no symlink on the way) whose name is one of `blob_ids`, or its in-progress
    .incomplete, are opened, with O_NOFOLLOW; nothing else is touched. No os.posix_fadvise: a no-op with a note."""

    def __init__(self, cache: Path, folder: str, blob_ids, every_s: float = DROP_EVERY_S):
        self.cache, self.folder, self.every_s = Path(cache), folder, every_s
        self.ids = frozenset(b for b in blob_ids if BLOB_ID_RE.fullmatch(b))
        self.blobs = self.cache / folder / "blobs"
        self.dropped = 0
        self._stop = threading.Event()
        self._thread = None
        self.available = hasattr(os, "posix_fadvise")
        if not self.available:
            say("lora: page cache drop unavailable (no os.posix_fadvise); the download's page cache stays charged")

    def files(self) -> list[Path]:
        if "/" in self.folder or self.folder in ("", ".", ".."):
            return []
        real = os.path.realpath(self.blobs)
        if real != os.path.join(os.path.realpath(self.cache), self.folder, "blobs"):
            return []
        try:
            entries = list(os.scandir(real))
        except OSError:
            return []
        out = []
        for e in entries:
            m = BLOB_NAME_RE.fullmatch(e.name)
            if m and m["id"] in self.ids and e.is_file(follow_symlinks=False):
                out.append(Path(real) / e.name)
        return sorted(out)

    def drop(self) -> int:
        if not self.available:
            return 0
        n = 0
        for p in self.files():
            try:
                fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            except OSError:
                continue  # renamed or removed between the listing and the open
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                n += 1
            except OSError:
                pass
            finally:
                os.close(fd)
        self.dropped += n
        return n

    def _run(self) -> None:
        while not self._stop.wait(self.every_s):
            self.drop()

    def __enter__(self):
        if self.available:
            self._thread = threading.Thread(target=self._run, name="page-drop", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.drop()
        return False


def model_dropper(cfg: dict, token: str | None) -> PageDropper:
    """A PageDropper for the pinned model's MODEL_FILES blobs, named from the hub's file metadata at the pin: the git
    blob id of a regular file, the LFS sha256 of an LFS one, as huggingface_hub names them in the cache."""
    from huggingface_hub import HfApi, constants
    from huggingface_hub.file_download import repo_folder_name
    from huggingface_hub.utils import filter_repo_objects

    m = cfg["model"]
    info = HfApi().model_info(m["id"], revision=m["revision"], files_metadata=True, token=download_token(cfg, token))
    if getattr(info, "sha", None) != m["revision"]:
        raise ConfigError(f"the hub resolved revision {m['revision']} to {getattr(info, 'sha', None)}")
    sibs = {s.rfilename: s for s in info.siblings or []}
    wanted = set(filter_repo_objects(list(sibs), allow_patterns=list(MODEL_FILES)))
    ids = [(sibs[f].lfs or {}).get("sha256") or sibs[f].blob_id for f in sorted(wanted)]
    return PageDropper(Path(constants.HF_HUB_CACHE), repo_folder_name(repo_id=m["id"], repo_type="model"),
                       [i for i in ids if isinstance(i, str)])


def download_model(cfg: dict, token: str | None) -> str:
    """The pinned snapshot's MODEL_FILES, downloaded over plain HTTP into the HF cache; its local dir."""
    from huggingface_hub import constants, snapshot_download

    constants.HF_HUB_DISABLE_XET = True  # also when huggingface_hub was imported before this module set the variable
    m = cfg["model"]
    return snapshot_download(m["id"], revision=m["revision"], allow_patterns=list(MODEL_FILES),
                             token=download_token(cfg, token))


def linear_attention_path(config) -> str | None:
    """Which kernels a model with linear-attention layers (Qwen3.5's Gated DeltaNet) runs on, or None for a model with
    none. transformers binds the kernels when it imports the modeling file: flash-linear-attention (`fla`) and
    causal-conv1d when importable, else its torch reference code, whose warning quiet_libraries hides. The bella
    venv installs neither (README, "Qwen3.5-9B"): fla runs on Triton, which needs a C compiler the node lacks."""
    import importlib.util

    tc = config.get_text_config() if hasattr(config, "get_text_config") else config
    if "linear_attention" not in (getattr(tc, "layer_types", None) or ()):
        return None
    have = [name for name in ("fla", "causal_conv1d") if importlib.util.find_spec(name) is not None]
    return "the torch reference path (no fla, no causal_conv1d)" if not have else f"{' and '.join(have)} kernels"


def encode_dolly(tok, records: list[dict], seq: int) -> list[list[int]]:
    eos = tok.eos_token_id
    return [list(tok(fmt(r))["input_ids"])[: seq - 1] + [eos] for r in records]


def build(cfg: dict, dry: bool, device, token: str | None, records: list[dict], mc, encode=None):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    t = cfg["train"]
    seq = cfg["dry_run"]["max_seq_len"] if dry else t["max_seq_len"]
    if dry:
        tok, how = ByteTokenizer(), "dry"
        model = AutoModelForCausalLM.from_config(mc)
        rss_now = host_rss()
    else:
        from transformers import AutoTokenizer

        m = cfg["model"]
        # Dropped while the files download and load, and once more with the weights on the GPU (or the host).
        with model_dropper(cfg, token) as drop:
            snap = download_model(cfg, token)
            tok = AutoTokenizer.from_pretrained(snap)
            model, how = load_model(snap, None, False, m["attn_implementation"], device)
        rss_now = host_rss()  # right after the post-load drop: what the drop left resident
        say(f"lora: model files at {m['revision'][:12]} over HTTP; {drop.dropped} page-cache drops on its blobs")
        if path := linear_attention_path(model.config):
            say(f"lora: linear-attention layers on {path}")
    model.config.use_cache = False
    if t["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lc = cfg["lora"]
    targets = peft_targets(lc["target_modules"], target_within(cfg, dry))
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                             target_modules=targets, task_type="CAUSAL_LM"))
    model.to(device).train()

    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    enc = (encode or encode_dolly)(tok, records, seq)
    return model, enc, pad, how, rss_now


def _chunk_ce(head, cap, h, y):
    logits = head(h)
    if cap is not None:
        logits = logits / cap
        logits = torch.tanh(logits)
        logits = logits * cap
    return torch.nn.functional.cross_entropy(logits.float(), y, ignore_index=-100, reduction="sum")


def lm_loss(model, batch: dict, chunk: int | None):
    """Mean next-token cross-entropy over the labelled positions. chunk None: the model's own loss, full logits.
    chunk N: the decoder's last hidden states through lm_head, the final logit softcap and an fp32 cross-entropy N
    positions at a time, as the model's forward does them, each chunk recomputed in backward: no tokens x vocab fp32
    tensor ever exists whole."""
    if chunk is None:
        return model(**batch).loss
    from functools import partial

    from torch.utils.checkpoint import checkpoint

    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    hs = inner.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    hs = hs.last_hidden_state
    h, y = hs[:, :-1].reshape(-1, hs.size(-1)), batch["labels"][:, 1:].reshape(-1)
    # Gemma's config carries the softcap (None when off); Qwen3.5's has no such key and no cap.
    cap = getattr(inner.config.get_text_config(), "final_logit_softcapping", None)
    fn = partial(_chunk_ce, inner.get_output_embeddings(), cap)
    total = None
    for i in range(0, h.size(0), chunk):
        part = (checkpoint(fn, h[i: i + chunk], y[i: i + chunk], use_reentrant=False, preserve_rng_state=False)
                if torch.is_grad_enabled() else fn(h[i: i + chunk], y[i: i + chunk]))
        total = part if total is None else total + part
    return total / (y != -100).sum()


@torch.no_grad()
def evaluate(model, enc: list[list[int]], ids: list[int], micro: int, pad: int, device,
             chunk: int | None = None) -> float:
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(ids), micro):
        b = collate([enc[j] for j in ids[i: i + micro]], pad)
        k = int((b["labels"][:, 1:] != -100).sum())  # Dolly: every unpadded position after the first
        loss = lm_loss(model, {key: v.to(device) for key, v in b.items()}, chunk).float().item()
        tot, n = tot + loss * k, n + k
    model.train()
    return tot / max(n, 1)


def checkpoint_due(step: int, every_steps: int, since_save_s: float, every_minutes: float) -> bool:
    """Every `every_steps` optimizer steps or `every_minutes` of wall clock since the last save, whichever
    comes first; chunk ends, the last step and SIGTERM save on their own."""
    return step % every_steps == 0 or since_save_s >= every_minutes * 60


def metrics_header(cfg: dict, trainable: list, dry: bool) -> dict:
    """What every memory peak and step time was measured under, as run (a dry run's own sequence
    length): the 9b plan scales from these."""
    t = cfg["train"]
    return {"max_seq_len": cfg["dry_run"]["max_seq_len"] if dry else t["max_seq_len"], "micro_batch": t["micro_batch"], "grad_accum": t["grad_accum"],
            "gradient_checkpointing": t["gradient_checkpointing"], "optimizer": t["optimizer"],
            "param_dtype": cfg["model"]["dtype"], "master_dtype": str(trainable[0][1].dtype).removeprefix("torch.")}


def host_max_rss() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def host_rss(status: Path = Path("/proc/self/status")) -> int | None:
    """Resident bytes now (VmRSS), not ru_maxrss's high-water mark: read right after the post-load page drop, it shows
    what the drop left (on g12c the high-water mark stayed at the 15.35 GiB of mapped safetensors pages). None where
    there is no such line."""
    try:
        for ln in status.read_text().splitlines():
            if ln.startswith("VmRSS:"):
                parts = ln.split()
                if len(parts) == 3 and parts[2] == "kB" and parts[1].isdigit():
                    return int(parts[1]) * 1024
                return None
    except OSError:
        return None
    return None


def chunk_metrics(device, step_times: list[float], first: int, last: int | None, rc: int,
                  rss_after_load: int | None = None, rss_now_after_load: int | None = None) -> dict:
    """One chunk's peaks (reset at its start) and mean seconds per optimizer step. On CPU the CUDA
    peaks are null and the device says why. The host peak is the process's since it started (ru_maxrss
    cannot be reset), recorded on every device: the 9b plan holds the load path to a host budget. It is
    read twice, once the model is loaded and at the chunk's end, so the load path's share shows apart. The current
    RSS (VmRSS) right after the post-load page drop is recorded beside them."""
    cuda = device.type == "cuda"
    rss = host_max_rss()
    return {"exit": rc, "first_step": first, "last_step": last, "device": str(device),
            "mean_s_per_step": round(sum(step_times) / len(step_times), 4) if step_times else None,
            "max_memory_reserved": torch.cuda.max_memory_reserved() if cuda else None,
            "max_memory_allocated": torch.cuda.max_memory_allocated() if cuda else None,
            "host_max_rss_bytes": rss, "host_max_rss_after_load_bytes": rss_after_load,
            "host_max_rss_after_train_bytes": rss, "host_rss_after_load_bytes": rss_now_after_load,
            "ended_utc": utc()}


SHARE_ALIKE = ("CC-BY-SA-4.0",)


def output_labels(cfg: dict, dry: bool, data_licences: list[str] | None = None) -> dict:
    """The licence every adapter output carries: a Model Derivative of the base under its terms,
    trained on the dataset under its licence. With the licences of the items it was trained on (spans data), those
    too, and a share-alike licence among them is the adapter's own."""
    m, d = cfg["model"], cfg["data"]
    # Gemma Terms call a trained adapter a Model Derivative; Apache-2.0 calls it a Derivative Work.
    kind = "Model Derivative" if m["licence_name"] == "Gemma" else "Derivative Work"
    labels = {"kind": kind if not dry else "dry-run adapter of a tiny random model (no Gemma weights)",
              "base_model": f"{m['id']}@{m['revision']}", "base_licence": m["licence"],
              "base_licence_url": m["licence_url"], "prohibited_use_url": m["prohibited_use_url"],
              "trained_on": f"{d['id']}@{d['revision']}", "data_licence": d["licence"],
              "data_licence_url": d["licence_url"], "distribution": "private, age-encrypted; not distributed"}
    if data_licences is not None:
        sa = [x for x in SHARE_ALIKE if x in data_licences]
        labels["trained_on_licences"] = sorted(set(data_licences))
        labels["adapter_licence"] = sa[0] if sa else None
        labels["share_alike"] = (f"trained on {sa[0]} items: the adapter is distributed, if ever, under {sa[0]}"
                                 if sa else "no share-alike item trained on")
    return labels


def peak_memory(device) -> int:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated()
    return host_max_rss()


def determinism_label(warn_only: bool) -> str:
    if warn_only:
        return ("bitwise resume measured on CPU; best-effort on CUDA, ops without a deterministic kernel "
                "listed in nondeterministic_ops")
    if NONDETERMINISTIC:
        return ("bitwise resume measured on CPU; an earlier session of this run recorded ops without a "
                "deterministic kernel, listed in nondeterministic_ops")
    return "bitwise resume measured on CPU"


def bind_determinism(determinism: dict, device, record: dict) -> None:
    """Once the device and the run record are known, before any model op. On CUDA an op without a deterministic
    kernel would raise at its first call, on a paid slot: warn instead, and the run record names every such op
    (NONDETERMINISTIC). CPU stays strict, also on a GPU node (a dry run): the device trained on decides, not
    whether CUDA is present. A resumed run keeps the ops its record names, since the trajectory it continues
    went through them, even when this session trains no step."""
    warn_only = device.type == "cuda"
    torch.use_deterministic_algorithms(torch.are_deterministic_algorithms_enabled(), warn_only=warn_only)
    earlier = (record.get("determinism") or {}).get("nondeterministic_ops") or []
    NONDETERMINISTIC[:0] = [op for op in dict.fromkeys(earlier) if op not in NONDETERMINISTIC]
    determinism.update({"deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
                        "label": determinism_label(warn_only)})


def setup_determinism(cfg: dict) -> dict:
    """Seeds and process-wide flags, strict until bind_determinism knows the device."""
    t = cfg["train"]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = t["cublas_workspace_config"]  # before CUDA initialises
    seed = t["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(t["deterministic"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = t["deterministic"]
    # TF32 off for float32 matmuls and convolutions (the fp32 LoRA master path): explicit, not a default.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {"seeds": {"python": seed, "numpy": seed, "torch": seed, "cuda": seed, "data_order": seed,
                      "split": cfg["data"].get("split_seed")},
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "label": determinism_label(False),
            "nondeterministic_ops": NONDETERMINISTIC,
            "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "torch": torch.__version__, "threads": torch.get_num_threads(),
            "CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"]}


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


def pick_device(dry: bool):
    return torch.device("cuda" if torch.cuda.is_available() and not dry else "cpu")


def run_job(args, cfg: dict, vault: Vault, store, token: str | None, hb: Heartbeat, t_start: float,
            kill_at: int | None) -> int:
    from transformers import get_cosine_schedule_with_warmup

    dry, t, job = args.dry_run, cfg["train"], cfg["job"]["name"]
    device = pick_device(dry)
    prefix = f"runs/{job}/"
    ckdir = vault.out / "ckpt"
    ckdir.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(cfg, dry, args.dry_steps if dry else None)
    command = " ".join(sys.argv)

    hb.update(phase="download")
    determinism = setup_determinism(cfg)
    # The memory gate before the checkpoint store, the data, the tokenizer or the weights are fetched.
    mc, est, total, lora_n = plan_memory(cfg, dry, device, token)
    listing = hub_names(store)
    record = load_record(vault, store, prefix, listing)
    if record is not None and record.get("fingerprint") != fp:
        say("lora: the run record was written under another config; move the output dir aside to start over "
            "(refuse:lora-fingerprint)", err=True)
        return CONFIG_EXIT
    if record is None:
        record = {"version": 1, "job": job, "fingerprint": fp, "checkpoints": {}, "sessions": []}
        stamp_image(record)
    bind_determinism(determinism, device, record)
    up = Uploader(store, prefix, record, vault)
    upload_pending(record, ckdir, up, args.upload_wait)
    ck = pick_checkpoint(vault, ckdir, record, store, prefix, listing)

    hb.update(phase="load")
    spans = is_spans(cfg["data"])
    if spans:
        train_recs, dev_recs = load_span_records(cfg, dry, args.dry_data, token)
        records, data_stats = train_recs + dev_recs, {}
        model, enc, pad, load_path, rss_now = build(
            cfg, dry, device, token, records, mc,
            encode=lambda tok, recs, seq: encode_spans(tok, recs, seq, data_stats))
        n_train = len(train_recs)
        train_ids = [i for i in range(n_train) if enc[i] is not None]
        eval_ids = [i for i in range(n_train, len(records)) if enc[i] is not None]
        if not train_ids or not eval_ids:
            raise ConfigError("every train or every eval item was dropped by max_seq_len or had no trained token")
        say(f"lora: data {cfg['data']['format']}: train {len(train_ids)} of {n_train} items, eval {len(eval_ids)} of "
            f"{len(dev_recs)}; dropped {data_stats['cut_span']} cut inside a span by max_seq_len, "
            f"{data_stats['untrained']} with no trained token; {data_stats['truncated']} cut after their last span; "
            f"{data_stats['trained_tokens']:,} trained tokens, {data_stats['straddling_tokens']} across a span edge")
        trained_licences = sorted({x for i in train_ids for x in records[i]["licences"]})
    else:
        records = load_records(cfg, dry, args.dry_data)
        train_ids, eval_ids = split_ids(len(records), cfg)
        model, enc, pad, load_path, rss_now = build(cfg, dry, device, token, records, mc)
    rss_after_load = host_max_rss()
    now = "unknown" if rss_now is None else f"{rss_now / GIB:.2f} GiB"
    say(f"lora: model loaded ({load_path}), host max RSS {rss_after_load / GIB:.2f} GiB, RSS now {now}")
    chunk = t.get("loss_chunk_tokens")
    per_step = t["micro_batch"] * t["grad_accum"]
    steps = t["epochs"] * (len(train_ids) // per_step)
    if dry and args.dry_steps:
        if args.dry_steps > steps:
            raise ConfigError(f"--dry-steps {args.dry_steps} is more than the dry run's {steps} steps")
        # The same drill, shorter: the schedule spans the N steps, the drill kills after N/2 (main).
        steps = args.dry_steps
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([p for _, p in trainable], lr=t["lr"], weight_decay=t["weight_decay"])
    sched = get_cosine_schedule_with_warmup(opt, math.ceil(t["warmup_ratio"] * steps), steps)
    m, d = cfg["model"], cfg["data"]
    record.update({
        "config": {"file": cfg["_name"], "sha256": cfg["_sha256"]},
        "model": {k: m[k] for k in ("id", "revision", "url", "licence", "licence_url", "prohibited_use_url",
                                    "terms_accepted")} if not dry else {"id": "tiny random Gemma-2 (dry run)"},
        "data": {k: d[k] for k in ("id", "revision", "file", "url", "licence", "licence_url", "provenance")}
        if not dry else {"id": "synthetic arithmetic (dry run)"},
        "split": ({"format": d["format"], "train_items": n_train, "eval_items": len(dev_recs), "train_ids": train_ids,
                   "eval_ids": [i - n_train for i in eval_ids], "trained_licences": trained_licences,
                   **data_stats, **({k: d[k] for k in ("sha256", "dev_file", "dev_sha256")} if not dry else {})}
                  if spans else {"seed": d["split_seed"], "eval_fraction": d["eval_fraction"], "train_ids": train_ids,
                                 "eval_ids": eval_ids}),
        "seeds": determinism["seeds"], "determinism": determinism, "code": code_identity(),
        "params": {"total": total, "lora": lora_n}, "memory_estimate_bytes": est, "steps_per_epoch": steps,
    })
    session = {"started_utc": utc(), "command": command, "resumed_from": None, "exit": None}
    record["sessions"].append(session)

    if ck is not None:
        from lora_smoke import load_optimizer_state

        st = vault.load_torch(ck)
        if st["fingerprint"] != fp:
            say(f"lora: {ck.name} was written under another config; move the output dir aside (refuse:lora-fingerprint)",
                err=True)
            return CONFIG_EXIT
        params = dict(trainable)
        with torch.no_grad():
            for n, v in st["adapter"].items():
                params[n].copy_(v.to(device))
        load_optimizer_state(opt, st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        set_rng_state(st["rng"])
        start, meta, log = st["step"], st["meta"], st["log"]
        session["resumed_from"] = start
        say(f"lora: resumed from step {start} ({ck.name}), samples_seen {st['samples_seen']}")
    else:
        hb.update(phase="eval")
        eval_before = evaluate(model, enc, eval_ids, t["micro_batch"], pad, device, chunk)
        start, meta, log = 0, {"eval_before": eval_before, "train_seconds": 0.0}, []
        say(f"lora: fresh start, {steps} steps, eval loss before {eval_before:.4f}")
    record["eval_before"] = meta["eval_before"]
    saved = {"step": start if ck is not None else None, "at": time.monotonic()}
    clock = {"run": time.monotonic()}
    step_times: list[float] = []
    record["metrics_header"] = metrics_header(cfg, trainable, dry)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def write_record() -> Path:
        with up.lock:
            text = up.text = record_text(record)
        path = vault.write_text(RECORD, text)
        vault.write_text("log.jsonl.age", "".join(json.dumps(r) + "\n" for r in log))
        return path

    def save(step: int) -> Path:
        hb.update(phase="checkpoint")
        now = time.monotonic()
        meta["train_seconds"] += now - clock["run"]
        clock["run"] = now
        state = {"step": step, "samples_seen": step * per_step, "fingerprint": fp,
                 "adapter": {n: p.detach().cpu() for n, p in trainable}, "optimizer": opt.state_dict(),
                 "scheduler": sched.state_dict(), "rng": rng_state(), "meta": meta, "log": log}
        path = vault.save_torch(ckdir / f"step-{step:06d}.age", state)
        with up.lock:
            record["checkpoints"][path.name] = {"step": step, "sha256": hub.sha256_file(path),
                                                "bytes": path.stat().st_size, "status": "local-only",
                                                "written_utc": utc()}
        write_record()
        saved["step"] = step
        saved["at"] = time.monotonic()
        for old in sorted(ckdir.glob("step-*.age"))[:-cfg["checkpoint"]["keep_local"]]:
            if old.name not in up.pending:
                old.unlink(missing_ok=True)
        hb.update(phase="upload")
        up.put(path)
        return path

    def final_on_hub(rc: int) -> int:
        """rc, or FINAL_UPLOAD_EXIT when the newest checkpoint is not on the hub and upload_now cannot put it there."""
        names = [n for n in record["checkpoints"] if hub.STEP_RE.fullmatch(n)]
        if store is None or not names:
            return rc
        newest = max(names, key=lambda n: int(hub.STEP_RE.fullmatch(n).group(1)))
        if up.on_hub(newest):
            return rc
        why = up.upload_now(ckdir / newest)
        if why is None:
            return rc
        hub_say(f"hub: final checkpoint {newest} is not on the hub ({why}); exit {FINAL_UPLOAD_EXIT} instead of {rc}, "
                "its local copy stands until the session ends (refuse:lora-upload)")
        return FINAL_UPLOAD_EXIT

    def finish(rc: int, wait: float) -> int:
        hb.update(phase="upload")
        up.end(time.monotonic() + max(0.0, wait))
        up.drain(wait)
        if rc in (0, CHUNK_EXIT):
            rc = final_on_hub(rc)
        session.update({"exit": rc, "ended_utc": utc(), "last_step": saved["step"]})
        record.setdefault("chunks", []).append(chunk_metrics(device, step_times, start + 1, saved["step"], rc,
                                                             rss_after_load, rss_now))
        record["peak_memory_bytes"] = max(record.get("peak_memory_bytes", 0), peak_memory(device))
        write_record()
        up.end(time.monotonic() + max(wait, 1.0))
        up.put_record(final=True)
        up.drain(max(wait, 1.0))
        return rc

    def halt(step: int) -> int:
        if saved["step"] != step and step > start:
            path = save(step)
            say(f"lora: checkpoint {path.name} written {time.monotonic() - STOP.at:.2f} s after the signal")
        elif step > 0:
            say(f"lora: checkpoint step-{step:06d}.age already written, {time.monotonic() - STOP.at:.2f} s after the signal")
        say(f"lora: stopped after step {step}; rerun the same command to resume (refuse:stopped)", err=True)
        return finish(SIGNAL_EXIT, 50.0 - (time.monotonic() - STOP.at))

    if STOP:
        return halt(start)
    hb.update(phase="train")
    for step in range(start + 1, steps + 1):
        if STOP:
            return halt(step - 1)
        pos = batch_ids(step, per_step, len(train_ids), t["seed"])
        t0 = time.perf_counter()
        loss_sum, n_tok = 0.0, 0
        for a in range(t["grad_accum"]):
            mb = collate([enc[train_ids[i]] for i in pos[a * t["micro_batch"]: (a + 1) * t["micro_batch"]]], pad)
            loss = lm_loss(model, {k: v.to(device) for k, v in mb.items()}, chunk)
            (loss / t["grad_accum"]).backward()
            loss_sum += loss.detach().float().item()
            n_tok += int(mb["attention_mask"].sum())
            if args.pause_in_step == step and a == 0:
                say(f"lora: paused inside step {step}")
                time.sleep(600)
        torch.nn.utils.clip_grad_norm_([p for _, p in trainable], t["max_grad_norm"])
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        step_times.append(dt)
        rec = {"step": step, "loss": loss_sum / t["grad_accum"], "lr": sched.get_last_lr()[0],
               "tok_s": round(n_tok / dt, 1), "s_step": round(dt, 4)}
        if step % 25 == 0:  # sizing data for the next job: peaks so far in this chunk (null on CPU)
            cuda = device.type == "cuda"
            rec["max_memory_reserved"] = torch.cuda.max_memory_reserved() if cuda else None
            rec["max_memory_allocated"] = torch.cuda.max_memory_allocated() if cuda else None
        log.append(rec)
        hb.update(phase="train", step=step, loss=rec["loss"], tok_s=rec["tok_s"])
        if step == start + 1 or step % 10 == 0 or step == steps:
            recent = step_times[-10:]
            say(f"lora: step {step}/{steps} loss {rec['loss']:.4f} tok/s {rec['tok_s']:.0f} "
                f"s_step {sum(recent) / len(recent):.2f}")
        if kill_at == step:
            _SELF_KILL["step"] = step
            os.kill(os.getpid(), signal.SIGTERM)
        if args.throttle:
            time.sleep(args.throttle)
        if STOP:
            return halt(step)
        chunk_over = time.monotonic() - t_start >= args.max_minutes * 60
        c = cfg["checkpoint"]
        if chunk_over or step == steps or checkpoint_due(step, c["every_steps"], time.monotonic() - saved["at"],
                                                         c["every_minutes"]):
            path = save(step)
            say(f"lora: checkpoint {path.name}")
            if STOP:
                return halt(step)
            if chunk_over and step < steps:
                say(f"lora: chunk of {args.max_minutes:g} min done at step {step}; rerun the same command to continue")
                return finish(CHUNK_EXIT, args.upload_wait)
            hb.update(phase="train")
    if STOP:
        return halt(steps)

    hb.update(phase="eval")
    eval_after = evaluate(model, enc, eval_ids, t["micro_batch"], pad, device, chunk)
    hb.update(phase="encrypt")
    adapter = vault.scratch / "adapter"
    model.save_pretrained(adapter)
    labels = output_labels(cfg, dry, trained_licences if spans else None)
    (adapter / "LICENCE.json").write_text(json.dumps(labels, indent=1, sort_keys=True) + "\n")
    outputs = []
    for f in sorted(adapter.iterdir()):
        vault.write_file(f"adapter/{f.name}.age", f)
        outputs.append({"path": f"adapter/{f.name}.age", **labels})
    record["outputs"] = outputs
    rates = sorted(r["tok_s"] for r in log[1:]) or [0.0]
    record.update({"eval_after": eval_after, "final_loss": log[-1]["loss"] if log else None,
                   "tok_s_median": rates[len(rates) // 2], "train_seconds": round(meta["train_seconds"], 2),
                   "device": str(device),
                   "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None})
    vault.write_text("summary.json.age", json.dumps({k: record.get(k) for k in (
        "config", "model", "data", "eval_before", "eval_after", "final_loss", "tok_s_median", "train_seconds",
        "peak_memory_bytes", "params", "memory_estimate_bytes", "device", "gpu", "steps_per_epoch")},
        indent=1) + "\n")
    say(f"lora: done, {steps} steps, eval loss {meta['eval_before']:.4f} -> {eval_after:.4f}")
    return finish(0, args.upload_wait)


def open_store(args, cfg: dict, token: str | None):
    spec = args.hub
    if spec is None and not args.dry_run:
        spec = cfg["checkpoint"]["hub_repo"]
    if spec is None or (not token and not spec.startswith("file://")):
        return None
    try:
        return hub.open_store(spec, token=token)
    except Exception as e:  # noqa: BLE001 - the run goes on with local checkpoints only
        say(f"hub: store not opened ({hub.reason(e)}); checkpoints stay local-only")
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="default $CLARA_OUT/lora/<job name>")
    ap.add_argument("--max-minutes", type=float, default=None, help="chunk length; default [checkpoint] chunk_minutes")
    ap.add_argument("--resume-from", choices=["local", "hf"], default="local",
                    help="accepted for run.sh; resume always tries the local copy first, then the hub")
    ap.add_argument("--hub", default=None, help="checkpoint store override (hub.py spec); real runs use the config's")
    ap.add_argument("--upload-wait", type=float, default=300.0, help="seconds to wait for queued uploads at exit")
    ap.add_argument("--heartbeat-interval", type=float, default=INTERVAL)
    ap.add_argument("--throttle", type=float, default=0.0, help="sleep per step, for kill drills")
    ap.add_argument("--kill-at-step", type=int, default=None, help="SIGTERM ourselves after this step, no resume")
    ap.add_argument("--drill-step", type=int, default=None,
                    help="dry run: SIGTERM after this step, then resume in-process; 0 disables")
    ap.add_argument("--pause-in-step", type=int, default=None, help="dry run: sleep inside this step (kill tests)")
    ap.add_argument("--dry-data", type=Path, default=None,
                    help="dry run: jsonl records instead of synthetic ones (spans: the train file, its first "
                         "eval_items the eval)")
    ap.add_argument("--dry-steps", type=int, default=None,
                    help="dry run: N steps in all, the drill's kill and checkpoint after N/2 (default: the config's)")
    args = ap.parse_args(argv)
    if not args.dry_run and (args.pause_in_step or args.dry_data or args.drill_step or args.dry_steps):
        ap.error("--pause-in-step, --dry-data, --drill-step and --dry-steps are dry-run options")
    if args.dry_steps is not None and args.dry_steps < 2:
        ap.error("--dry-steps needs at least 2 steps (the drill kills after N/2)")

    STOP.install()
    quiet_libraries()
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        say(f"lora: {e} (refuse:lora-config)", err=True)
        return CONFIG_EXIT
    # crypto.py job puts the piped token in hf_token_var(); reading another name would report the
    # token missing and leave it in os.environ for every child.
    if cfg["model"]["token_env"] != hf_token_var():
        say(f"lora: config {cfg['_name']} reads the hub token from model.token_env = {cfg['model']['token_env']}, "
            f"but CLARA_HF_TOKEN_ENV delivers it in {hf_token_var()}; make the two agree (refuse:lora-config)", err=True)
        return CONFIG_EXIT
    # Before anything else starts (heartbeat, uploads, any child): the token leaves the environment.
    try:
        token = hub.take_token(cfg["model"]["token_env"])
    except hub.MalformedToken as e:
        say(f"lora: {e} (refuse:lora-token)", err=True)
        return REFUSED
    if token:
        _SECRETS.append(token)
    if not args.dry_run:
        gate.consume_token("lora")
        import precheck

        rc, msg = precheck.check(cfg["model"], token, write_repo=cfg["checkpoint"]["hub_repo"])
        say(msg, err=bool(rc))
        if rc:
            return rc
        # After the hub precheck (metadata only), before the model, tokenizer or data is fetched. run.sh's
        # crypto.py check refuses the same key before any stage; this catches a direct lora.py run.
        # A dry run uses throwaway keys: nothing to bind.
        why = bound_recipient_problem(cfg)
        if why:
            say(f"lora: {why} (refuse:lora-bound-key)", err=True)
            return KEY_EXIT
    else:
        say("lora: precheck skipped (dry run: tiny random model, nothing downloaded)")
    if args.max_minutes is None:
        args.max_minutes = float(cfg["checkpoint"]["chunk_minutes"])
    if args.out is None:
        if "CLARA_OUT" not in os.environ:
            ap.error("CLARA_OUT is not set: source bella/env.sh first, or pass --out")
        args.out = Path(os.environ["CLARA_OUT"]) / "lora" / cfg["job"]["name"]
    if args.dry_run:
        try:
            torch.set_num_threads(torch_threads(True))
        except ValueError as e:
            ap.error(str(e))
        if args.drill_step is None and args.kill_at_step is None:
            args.drill_step = args.dry_steps // 2 if args.dry_steps else cfg["dry_run"]["interrupt_at_step"]
    t_start = time.monotonic()
    try:
        vault = Vault(args.out)
    except CryptoError:
        say("lora: the job keys did not load (crypto.py check) (refuse:lora-keys)", err=True)
        return 8
    try:
        store = open_store(args, cfg, token)
        with Heartbeat("lora", args.heartbeat_interval) as hb:
            if args.drill_step:
                rc = run_job(args, cfg, vault, store, token, hb, t_start, args.drill_step)
                if rc != SIGNAL_EXIT or _SELF_KILL["step"] != args.drill_step:
                    return rc
                say(f"lora: drill: SIGTERM after step {args.drill_step} handled, exit {rc}; resuming as a new session would")
                STOP.at = STOP.signum = None
                return run_job(args, cfg, vault, store, token, hb, time.monotonic(), None)
            return run_job(args, cfg, vault, store, token, hb, t_start, args.kill_at_step)
    except MemoryRefusal as e:
        say(f"lora: {e} (refuse:memory)", err=True)
        return CONFIG_EXIT
    except ConfigError as e:
        say(f"lora: {e} (refuse:lora-config)", err=True)
        return CONFIG_EXIT
    except Exception as e:  # noqa: BLE001 - the text may quote data or a request; it goes encrypted
        try:
            vault.write_text("crash.txt.age", mask("".join(traceback.format_exception(e))))
            say(f"lora: crashed ({type(e).__name__}); traceback in crash.txt.age (refuse:lora-crash)", err=True)
        except Exception:  # noqa: BLE001
            say(f"lora: crashed ({type(e).__name__}) (refuse:lora-crash)", err=True)
        return 1
    finally:
        vault.close()


if __name__ == "__main__":
    sys.exit(main())
