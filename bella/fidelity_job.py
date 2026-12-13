"""Integer-replay fidelity job for the BELLA II A100 (bella/jobs/fidelity-*.toml): how often the pure-integer Gemma 4
of training/clara_train/intmodel (training/INTMODEL.md) picks another greedy token than the bf16 model, per position,
on the governance eval's prompts, at each [fidelity] widths pair; and what the integer prefill costs next to bf16.

    bash bella/run.sh lora --config bella/jobs/fidelity-gemma-4-e4b.toml --max-minutes 270 --assistant-disabled-confirmed
    python bella/fidelity_job.py --config bella/jobs/fidelity-gemma-4-e4b.toml --dry-run --out DIR   # CPU drill

run.sh's lora stage runs lora_smoke.py, which hands a config with a [fidelity] section here (as it hands an [eval] one
to eval_job.py), so the stage token, the HF token pipe, the launch receipt and the launcher are lora's. The harness and
the integer model are imported from the bundle's evalpack/ (eval_job.harness_root), held to BUNDLE.json first.

A real run, in order: stage token, hub precheck, the memory gate (a100_check gets the same estimate), then eval_job's
item path unchanged: the split files from the private checkpoint repo at the pinned revision, each held to its sha256,
every row checked (held-out split, licences on the allowlist, never `private`), the stratified sample, the snapshot
restored and the items' roots held to it; the model files over HTTP under lora.py's page-cache drops, the weights
straight to the GPU in bf16, the Gemma 4 template from the model's own files held to training/'s pins. The base model
only: no adapter.

Phase `bf16`, per item: the first-turn prompt as the eval's `tools-base` condition renders it (agent.loop.opening, the
format's own prompt with the tool declarations, the HF backend's own encoding), greedy generation of up to
[fidelity] reply_tokens tokens, then one prefill of prompt + reply with the head applied in position chunks: per
position the bf16 argmax and the top-1 minus top-2 soft-capped logit. Phase `int-w<W>-a<A>`, per [fidelity] widths
pair: the integer model quantised from the same weights (weights per row at W bits, activations at A), calibrated on
the prompts of the first [fidelity] calibration_items items through the float64 mirror of training's graph, run on the
GPU; its prefill over the same token sequences, compared position by position. Integer weights stay on the GPU at
their storage width (int8 / int16) and are cast per matmul; the head runs in position x vocabulary chunks and
attention in query-row chunks, so no [T, T] or [T, vocab] int64 tensor exists whole. The bf16 model is freed before
the first integer prefill. One determinism probe per run: the first item's first [fidelity] probe_tokens tokens
through the integer model on torch-CPU (chunked float64, 4 threads) and on CUDA; the logit integers must be identical.
A mismatch is reported and turns exit 0 into exit 13 after every output is sealed and uploaded.

Every output is age-encrypted under $CLARA_OUT/lora/<job>/ to the operator recipient and the pasted job key (no bound
recipient): progress parts per phase every [fidelity] checkpoint_items items or checkpoint_minutes
(part-<phase>-<NNNNNN>.age), each phase's rows when it completes (transcript-<phase>.jsonl.age), the run record
(record.json.age), and at the end rows.jsonl.age (per item: token ids, bf16 argmax and margin, the integer argmax per
widths pair) and summary.json.age. Parts and transcripts upload to [checkpoint] hub_repo under runs/<job>/ through
eval_job.Uploads; a kill resumes from the newest parts that match the record (local copy, then hub). A part the hub
still answers 400 after those passes is re-encrypted once (Uploads.reseal, as upload_now does) and tried once more;
still refused, it is skipped and later parts go ahead. The calibration
statistics and each integer model's commitment go into the record; a resume re-derives the integer model from them
and refuses (exit 2) when the commitment differs. Exits: 0 done, 75 chunk over, 143 signal, 12 an upload failed,
13 the determinism probe found a CPU/CUDA difference.

--dry-run: a tiny random Gemma 4 ([dry_run] pattern: E4B-style or 12B-style, as training/tests/test_intmodel.py builds
them) in float32 on the CPU, eval_job's hashed-word tokens, items built by training/ from its committed fixture
snapshot (2 per held-out split); the probe compares torch-CPU with the numpy int64 reference instead of CUDA.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import signal
import sys
import time
import tomllib
import traceback
from pathlib import Path
from types import SimpleNamespace

# Before any bella import: no bytecode beside the unpacked bundle (preflight.py --after-wipe).
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "jobs"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import eval_job as ej  # noqa: E402
import gate  # noqa: E402
import hub  # noqa: E402
import lora  # noqa: E402
from crypto import CryptoError, StopFlag, Vault  # noqa: E402
from heartbeat import INTERVAL  # noqa: E402

LONG_JOB = True
HEARTBEAT = True

CHUNK_EXIT, SIGNAL_EXIT, REFUSED, CONFIG_EXIT, KEY_EXIT, HUB_EXIT = 75, 143, 5, 2, 8, 12
PROBE_EXIT = 13
STOP = StopFlag()
say = lora.say
GIB = 1 << 30
BF16 = "bf16"
BUCKETS = (0.0, 0.1, 0.5, 1.0, 2.0, float("inf"))
DRY_VOCAB = 512  # above eval_job.DryTokenizer's ids (words below 256, bos/eos/pad 256-258)

# Chunk sizes of the integer and float64 passes: element budgets, not tuned. ATTN_BYTES bounds one [B, H, rows, keys]
# int64 score block; HEAD_VOCAB x HEAD_POS one head block; ROW_BYTES one float64 row block of a matrix being quantised.
ATTN_BYTES = 128 << 20
HEAD_VOCAB = 8192
HEAD_POS = 1024
BF16_POS = 256
ROW_BYTES = 256 << 20

# The text decoders by the fields that size this job, counted on meta-device models built from each model's
# config.json at its pin (the values tests/test_lora_memory.py records): bf16_bytes is the one safetensors file,
# vision and audio towers included (a100_check.MODEL_BYTES); text_params the language model's parameters, embeddings
# and per-layer embeddings included; rows their matrices' output rows (one int64 multiplier and shift each);
# largest_matrix the largest matrix outside the embeddings; kv_bytes_per_token one token's k and v over every layer
# at int64 (graph.run keeps each layer's k and v to the end); largest_tensor the largest single tensor, bf16 (the one
# staged on the host on its way to the GPU).
MODEL_SHAPES = {
    "google/gemma-4-E4B-it": {
        "bf16_bytes": 15_992_595_884, "text_params": 7_463_013_376, "rows": 1_857_536, "largest_matrix": 27_525_120,
        "hidden": 2560, "ff": 10240, "heads": 8, "head_dim": 512, "layers": 42, "vocab": 262_144, "ple_dim": 10_752,
        # 24 unshared layers (KV shared by the last 18): 20 sliding x 2 x 256 + 4 full x 2 x 512 per k or v
        "kv_bytes_per_token": 2 * 8 * (20 * 2 * 256 + 4 * 2 * 512), "largest_tensor": 262_144 * 10_752 * 2},
    "google/gemma-4-12B-it": {
        "bf16_bytes": 23_919_549_408, "text_params": 11_907_350_272, "rows": 2_502_656, "largest_matrix": 58_982_400,
        "hidden": 3840, "ff": 15360, "heads": 16, "head_dim": 512, "layers": 48, "vocab": 262_144, "ple_dim": 0,
        # 40 sliding layers x 8 KV heads x 256, 8 full layers x 1 KV head x 512 (k = v, kept twice)
        "kv_bytes_per_token": 2 * 8 * (40 * 8 * 256 + 8 * 1 * 512), "largest_tensor": 262_144 * 3840 * 2},
}


class ConfigError(ej.ConfigError):
    pass


class Stopped(Exception):
    """A signal arrived inside a long step with nothing new to checkpoint."""


# --- config --------------------------------------------------------------------------------------------------------

SCHEMA: dict[str, dict[str, type | tuple]] = {
    "job": {"name": str, "allowed_models": list, "bound_recipient": bool},
    "model": dict(ej.SCHEMA["model"]),
    "items": {k: v for k, v in ej.SCHEMA["items"].items()},
    "snapshot": dict(ej.SCHEMA["snapshot"]),
    "fidelity": {"format": str, "template_key": str, "enums": str, "condition": str, "reply_tokens": int,
                 "calibration_items": int, "widths": list, "probe_tokens": int, "max_tokens": int,
                 "checkpoint_items": int, "checkpoint_minutes": (int, float)},
    "checkpoint": {"chunk_minutes": (int, float), "hub_repo": str, "keep_local": int},
    "memory": {"limit_gib": (int, float)},
    "dry_run": {"reply_tokens": int, "items_per_split": int, "pattern": str},
}
OPTIONAL = {"snapshot": {"prefix": str, "revision": str}}
PATTERNS = ("e4b", "12b")


def is_fidelity_config(path: Path) -> bool:
    """Whether a job config is this job's (a [fidelity] section). Unreadable: lora.py decides."""
    try:
        return isinstance(tomllib.loads(Path(path).read_text()).get("fidelity"), dict)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return False


def widths(cfg: dict) -> list[tuple[int, int]]:
    return [(int(w), int(a)) for w, a in cfg["fidelity"]["widths"]]


def phase_name(w: int, a: int) -> str:
    return f"int-w{w}-a{a}"


def validate(raw: dict, dry: bool = False) -> list[str]:
    """Every problem with a fidelity config, empty when it may run. A TODO-maintainer value is named; a dry run
    tolerates one only in the split files and the items revision, which it replaces with fixture items."""
    problems = [f"unknown section [{s}]" for s in raw if s not in SCHEMA]
    for sec, keys in SCHEMA.items():
        tbl = raw.get(sec)
        if not isinstance(tbl, dict):
            problems.append(f"missing section [{sec}]")
            continue
        opt = OPTIONAL.get(sec, {})
        problems += [f"unknown key {sec}.{k}" for k in tbl if k not in keys and k not in opt]
        problems += [f"missing key {sec}.{k}" for k in keys if k not in tbl]
        problems += [f"{sec}.{k} has the wrong type" for k, t in {**keys, **opt}.items()
                     if k in tbl and not ej._typed(tbl[k], t)]
    if problems:
        return problems
    for path in ej.todo_fields(raw):
        if dry and (path[:2] in (("items", "split"), ("items", "revision"))):
            continue
        problems.append(f"{'.'.join(path)} is {lora.TODO}: the maintainer fills it")
    j, m, it, sn, fc = (raw[k] for k in ("job", "model", "items", "snapshot", "fidelity"))
    if not lora.REV_RE.fullmatch(m["revision"]):
        problems.append("model.revision must be a 40-hex commit hash")
    if m["id"] not in j["allowed_models"]:
        problems.append(f"model.id {m['id']!r} is not in job.allowed_models")
    if m["id"] not in MODEL_SHAPES:
        problems.append(f"model.id {m['id']!r} has no recorded shape (MODEL_SHAPES)")
    if not ej.NAME_RE.fullmatch(j["name"]):
        problems.append("job.name must be lower-case words joined by -")
    if j["bound_recipient"]:
        problems.append("job.bound_recipient must be false: the fidelity job has no job key of its own")
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*TOKEN", m["token_env"], re.ASCII):
        problems.append("model.token_env must be an upper-case variable name ending in TOKEN")
    if m["dtype"] != "bfloat16":
        problems.append("model.dtype must be bfloat16")
    if m["gated"] or m["terms_accepted"]:
        problems.append("model.gated must be false and terms_accepted empty: ungated models only")
    if m["attn_implementation"] not in ej.ATTN:
        problems.append(f"model.attn_implementation must be {' or '.join(ej.ATTN)}")
    if not m["licence_url"].startswith("https://") or not it["licence_url"].startswith("https://"):
        problems.append("model.licence_url and items.licence_url must be https")
    if it["repo_type"] not in lora.DATA_REPO_TYPES or "/" not in it["id"]:
        problems.append("items.repo_type must be dataset or model and items.id an org/name repo")
    if lora.TODO not in it["revision"] and not lora.REV_RE.fullmatch(it["revision"]):
        problems.append("items.revision must be a 40-hex commit hash")
    lic = it["allowed_licences"]
    if not lic or not all(isinstance(x, str) and x.strip() for x in lic):
        problems.append("items.allowed_licences must be a non-empty list of licence ids")
    if it["max_items_per_split"] < 1:
        problems.append("items.max_items_per_split must be positive")
    if it["sample"] not in ej.SAMPLES:
        problems.append(f"items.sample must be {' or '.join(ej.SAMPLES)}")
    splits = it["split"]
    if not splits or any(s not in ej.HELD_OUT for s in splits):
        problems.append(f"items.split must name held-out splits only ({', '.join(ej.HELD_OUT)})")
    for s, ent in splits.items():
        if not isinstance(ent, dict) or set(ent) != {"file", "sha256"} or not all(isinstance(v, str)
                                                                                    for v in ent.values()):
            problems.append(f"items.split.{s} must hold exactly file and sha256")
            continue
        if lora.TODO not in ent["file"] and not (ej.PATH_RE.fullmatch(ent["file"]) and ent["file"].endswith(".jsonl")
                                                 and ".." not in ent["file"].split("/")):
            problems.append(f"items.split.{s}.file must be a .jsonl path in the repo")
        if lora.TODO not in ent["sha256"] and not lora.SHA256_RE.fullmatch(ent["sha256"]):
            problems.append(f"items.split.{s}.sha256 must be the file's 64-hex sha256")
    if sn["source"] not in ej.SNAPSHOT_SOURCES:
        problems.append(f"snapshot.source must be {' or '.join(ej.SNAPSHOT_SOURCES)}")
    if (sn["source"] == "repo") != ("prefix" in sn):
        problems.append("snapshot.prefix is required with source repo and refused with urls")
    if "revision" in sn and (sn["source"] != "repo" or not lora.REV_RE.fullmatch(sn["revision"])):
        problems.append("snapshot.revision needs source repo and a 40-hex commit hash")
    for k in ("manifest", "vdem_manifest"):
        if not ej.PATH_RE.fullmatch(sn[k]) or not sn[k].endswith(".json") or ".." in sn[k].split("/"):
            problems.append(f"snapshot.{k} must be a .json path in evalpack/")
    if fc["format"] != "gemma4-it":
        problems.append("fidelity.format must be gemma4-it: the integer model is Gemma 4's")
    if fc["condition"] != "tools-base":
        problems.append("fidelity.condition must be tools-base: the first turn rendered with tools, zero-shot")
    if fc["enums"] not in ("scope", "none"):
        problems.append("fidelity.enums must be scope or none")
    for k in ("reply_tokens", "calibration_items", "probe_tokens", "checkpoint_items"):
        if fc[k] < 1:
            problems.append(f"fidelity.{k} must be positive")
    if fc["checkpoint_minutes"] <= 0:
        problems.append("fidelity.checkpoint_minutes must be positive")
    if fc["max_tokens"] < fc["reply_tokens"] + 16:
        problems.append("fidelity.max_tokens must leave room for a prompt before reply_tokens")
    ws = fc["widths"]
    good = isinstance(ws, list) and ws and all(isinstance(p, list) and len(p) == 2 and all(ej._typed(x, int)
                                                                                       for x in p) for p in ws)
    if not good:
        problems.append("fidelity.widths must be a non-empty list of [weight_bits, act_bits] pairs")
    else:
        for w, a in ws:
            if not (2 <= w <= 16 and 4 <= a <= 16):
                problems.append(f"fidelity.widths [{w}, {a}]: weight_bits 2..16, act_bits 4..16")
        if len({tuple(p) for p in ws}) != len(ws):
            problems.append("fidelity.widths must name each pair once")
    c = raw["checkpoint"]
    if c["chunk_minutes"] <= 0 or c["keep_local"] < 1 or "/" not in c["hub_repo"]:
        problems.append("checkpoint.chunk_minutes and keep_local must be positive and hub_repo an org/name repo")
    d = raw["dry_run"]
    if d["reply_tokens"] < 1 or d["items_per_split"] < 1 or d["pattern"] not in PATTERNS:
        problems.append(f"dry_run.reply_tokens and items_per_split must be positive, pattern {' or '.join(PATTERNS)}")
    return problems


def load_config(path: Path, dry: bool = False) -> dict:
    path = Path(path)
    try:
        data = path.read_bytes()
        raw = tomllib.loads(data.decode())
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"config {path.name} unreadable ({type(e).__name__})") from None
    if problems := validate(raw, dry):
        raise ConfigError(f"config {path.name} refused: " + "; ".join(problems))
    raw["_sha256"], raw["_name"] = hashlib.sha256(data).hexdigest(), path.name
    return raw


# --- memory --------------------------------------------------------------------------------------------------------

def memory_estimate(shape: dict, tokens: int, reply_tokens: int, weight_bits: list, attn_bytes: int,
                    head_vocab: int, head_pos: int, bf16_pos: int, row_bytes: int) -> dict:
    """Peak bytes the job allocates on the GPU, an estimate: the largest of its four stages at `tokens` positions
    (calibration runs prompts only: `tokens - reply_tokens`). The CUDA context, allocator fragmentation and the
    estimate's own error are a100_check's headroom, as for the other jobs. Self-contained: a100_check.py compiles this
    function alone with MODEL_SHAPES' entry and the module constants.

    bf16: the weights; one eager layer's scores (bf16, fp32 softmax, bf16 probabilities); MLP and hidden-state
    intermediates (lora.memory_estimate's live layer); one head chunk of `bf16_pos` positions (bf16 logits, three
    soft-cap temporaries, fp32 copy and top-2); the generation KV cache in bf16 at full length on every layer (the
    sliding layers keep less). calibrate: the bf16 weights; the float64 mirror's k and v, which graph.run keeps for
    every layer; one layer's float64 intermediates (four of the MLP width: the GELU runs in row blocks); one attention
    block; the largest matrix and one head chunk cast to float64. quantize: each float matrix is freed once quantised
    (release), so the larger of the bf16 weights and the integer weights (storage width, plus an int64 multiplier and
    shift per row) beside the vision and audio towers, plus the largest tensor's integers and a float64 row block with
    its temporaries. int: the integer weights; the kept k and v at int64; the largest of one linear (float64 operands,
    int64 result, requant temporaries), one attention block and one head block; the residual and per-layer-input
    activations."""
    d, ff, heads = shape["hidden"], shape["ff"], shape["heads"]
    T, V, ple = tokens, shape["vocab"], shape["ple_dim"]
    C = tokens - reply_tokens
    bf16 = shape["bf16_bytes"]
    attn = 6 * attn_bytes
    ints = sum(shape["text_params"] * (1 if b <= 8 else 2) + shape["rows"] * 16 for b in sorted(set(weight_bits)))
    parts = {
        "bf16": bf16 + heads * T * T * (2 + 4 + 2) + T * ff * 2 * 4 + T * d * 2 * 12 + bf16_pos * V * (2 * 4 + 4 * 2)
        + shape["kv_bytes_per_token"] // 4 * T,
        "calibrate": bf16 + shape["kv_bytes_per_token"] * C + 8 * C * (ff * 4 + d * 12 + ple * 3) + attn
        + 8 * (shape["largest_matrix"] + d * head_vocab + C * head_vocab),
        "quantize": max(bf16, ints + bf16 - 2 * shape["text_params"])
        + shape["largest_tensor"] // 2 * max(1 if b <= 8 else 2 for b in weight_bits) + 4 * row_bytes,
        "int": ints + shape["kv_bytes_per_token"] * T + 8 * T * (d * 8 + ple * 3)
        + max(8 * (T * (d + ff) * 2 + shape["largest_matrix"] + T * ff * 6), attn,
              8 * (d * head_vocab + head_pos * head_vocab * 8)),
    }
    parts["total"] = max(parts.values())
    return parts


def estimate(cfg: dict) -> dict:
    fc = cfg["fidelity"]
    return memory_estimate(MODEL_SHAPES[cfg["model"]["id"]], fc["max_tokens"], fc["reply_tokens"],
                           [w for w, _ in widths(cfg)], ATTN_BYTES, HEAD_VOCAB, HEAD_POS, BF16_POS, ROW_BYTES)


def plan_memory(cfg: dict, dry: bool, device) -> dict:
    """The estimate and the memory gate, before anything is fetched: refuses above [memory] limit_gib, or when the GPU
    estimate exceeds the device less lora.GATE_HEADROOM, or lora's host overhead plus the largest bf16 tensor (staged
    on the host on its way to the GPU) exceeds MemAvailable less the same headroom."""
    est = estimate(cfg)
    limit = cfg["memory"]["limit_gib"]
    say(f"fidelity: memory estimate {est['total'] / GIB:.1f} GiB of {limit:g} GiB allowed at "
        f"{cfg['fidelity']['max_tokens']} tokens: bf16 {est['bf16'] / GIB:.1f}, "
        f"calibrate {est['calibrate'] / GIB:.1f}, "
        f"quantize {est['quantize'] / GIB:.1f}, int {est['int'] / GIB:.1f}")
    if est["total"] > limit * GIB:
        raise lora.MemoryRefusal(f"memory estimate {est['total'] / GIB:.1f} GiB exceeds the {limit:g} GiB limit")
    if dry:
        say("fidelity: memory gate not applied (dry run)")
        return est
    tensor = MODEL_SHAPES[cfg["model"]["id"]]["largest_tensor"] if device.type == "cuda" else \
        MODEL_SHAPES[cfg["model"]["id"]]["bf16_bytes"]
    host = lora.HOST_OVERHEAD_BYTES + tensor
    gpu, avail = lora.gpu_total_bytes(device), lora.mem_available_bytes()
    say(lora.gate_line(est["total"], host, tensor, gpu, avail).replace("lora:", "fidelity:", 1))
    if why := lora.memory_gate(est["total"], host, gpu, avail):
        raise lora.MemoryRefusal("memory gate refused: " + "; ".join(why))
    return est


# --- the integer model on the GPU ------------------------------------------------------------------------------------

def intmodel_modules(h: SimpleNamespace) -> SimpleNamespace:
    """clara_train.intmodel, imported from the harness root import_harness put on sys.path, and held to it."""
    import importlib

    # By module path: the package's __init__ binds `fidelity` and `forward` to functions of the same names.
    fid, graph, mm, ops = (importlib.import_module(f"clara_train.intmodel.{n}")
                           for n in ("fidelity", "graph", "model", "ops"))
    for mod in (fid, graph, mm, ops):
        if not Path(mod.__file__).resolve().is_relative_to(Path(h.root).resolve()):
            raise ConfigError(f"{mod.__name__} imported from outside the evalpack")
    return SimpleNamespace(fid=fid, graph=graph, mm=mm, ops=ops)


def lazy_extract(im_mods: SimpleNamespace, model) -> tuple[dict, dict]:
    """intmodel's own extract() with its float64 copy swapped for the module's tensor: the architecture and parameter
    names come from that code unchanged, and nothing is copied (float64 copies of E4B's text decoder are ~60 GB)."""
    mm = im_mods.mm
    real = mm._np
    mm._np = lambda t: t.detach()
    try:
        return mm.extract(model)
    finally:
        mm._np = real


def make_float_arith(im_mods: SimpleNamespace):
    graph = im_mods.graph

    class TorchFloatArith(graph.FloatArith):
        """graph.FloatArith (the calibration mirror) in torch float64 on `device`: parameters stay the module's own
        tensors and are cast per op; embeddings are gathered before the cast; attention runs in query-row blocks over
        the keys a block may see; the head in vocabulary chunks, recording only its absolute maximum. The same graph
        as the numpy mirror, its sums in another order: absmax agrees to rounding (tests/test_fidelity_job.py)."""

        def __init__(self, arch, params, device):
            super().__init__(arch, params)
            self.device = torch.device(device)

        def f64(self, name):
            v = self.p[name]
            if isinstance(v, float):
                return v
            if isinstance(v, np.ndarray):
                return torch.as_tensor(v, dtype=torch.float64, device=self.device)
            return v.to(device=self.device, dtype=torch.float64)

        def _rec(self, site, kind, x):
            m = float(x.abs().amax()) if x.numel() else 0.0
            self.stats[site] = max(self.stats.get(site, 0.0), m)
            self.kinds[site] = kind
            return x

        def embed(self, site, kind, tokens, w):
            W = self.p[w]
            rows = W[torch.as_tensor(np.asarray(tokens), device=W.device)].to(self.device, torch.float64)
            return self._rec(site, kind, rows * self.mult.get(w, 1.0))

        def linear(self, site, kind, x, w, scales=None):
            return self._rec(site, kind, (x @ self.f64(w).T) * self.mult.get(scales or w, 1.0))

        def norm(self, site, kind, x, g):
            ms = (x * x).mean(-1, keepdim=True) + self.eps
            return self._rec(site, kind, x * ms ** -0.5 * self.f64(g) * self.mult.get(g, 1.0))

        def rope(self, site, kind, x, ltype):
            T, D = x.shape[1], x.shape[-1]
            inv = np.array(self.arch["rope"][ltype], dtype=np.uint32).view(np.float32).astype(np.float64)
            ang = torch.arange(T, dtype=torch.float64, device=self.device)[:, None] * \
                torch.as_tensor(inv, device=self.device)[None, :]
            c, s = torch.cos(ang)[None, :, None, :], torch.sin(ang)[None, :, None, :]
            x1, x2 = x[..., : D // 2], x[..., D // 2:]
            return self._rec(site, kind, torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1))

        def attention(self, site, q, k, v, window):
            H, Hk = q.shape[2], k.shape[2]
            q = q.transpose(1, 2)
            k = k.transpose(1, 2).repeat_interleave(H // Hk, dim=1)
            v = v.transpose(1, 2).repeat_interleave(H // Hk, dim=1)
            T = q.shape[2]
            mask = torch.as_tensor(graph.causal_mask(T, window), device=self.device)
            rows = attn_rows(q.shape[0] * H, T)
            out = []
            for i0 in range(0, T, rows):
                i1 = min(T, i0 + rows)
                lo = 0 if window is None else max(0, i0 - window + 1)
                s = q[:, :, i0:i1] @ k[:, :, lo:i1].transpose(-1, -2)
                s = s.masked_fill(~mask[i0:i1, lo:i1], float("-inf"))
                s = torch.exp(s - s.amax(-1, keepdim=True))
                out.append((s / s.sum(-1, keepdim=True)) @ v[:, :, lo:i1])
            return torch.cat(out, dim=2).transpose(1, 2)

        def gelu(self, site, x):
            # In row blocks: the formula's temporaries at the MLP width would otherwise be several [T, ff] float64.
            out = torch.empty_like(x)
            xs, os_ = x.reshape(-1, x.shape[-1]), out.view(-1, x.shape[-1])
            step = max(1, ATTN_BYTES // max(1, x.shape[-1] * 8))
            for r0 in range(0, xs.shape[0], step):
                b = xs[r0:r0 + step]
                os_[r0:r0 + step] = 0.5 * b * (1 + torch.tanh(np.sqrt(2 / np.pi) * (b + 0.044715 * b ** 3)))
            return out

        def logits(self, site, h, w, scales, softcap):
            W, mult, m = self.p[w], self.mult.get(scales, 1.0), 0.0
            for v0 in range(0, W.shape[0], HEAD_VOCAB):
                z = (h @ W[v0:v0 + HEAD_VOCAB].to(self.device, torch.float64).T) * mult
                m = max(m, float(z.abs().amax()))
            self.stats[site] = max(self.stats.get(site, 0.0), m)
            self.kinds[site] = graph.LOGIT
            return None, None

    return TorchFloatArith


def attn_rows(heads: int, keys: int) -> int:
    return max(1, ATTN_BYTES // max(1, heads * keys * 8))


def calibration_stats(im_mods, arch: dict, params: dict, seqs: list[list[int]], device, hb) -> tuple[dict, dict]:
    """Per-site absolute maxima over `seqs` through the float64 mirror on `device` (model.calibrate's first half)."""
    FA = make_float_arith(im_mods)
    stats, kinds = {}, {}
    with torch.no_grad():
        for seq in seqs:
            if STOP:
                raise Stopped
            hb.update(phase="setup")
            A = FA(arch, params, device)
            im_mods.graph.run(arch, A, np.asarray(seq, dtype=np.int64)[None, :])
            for k, v in A.stats.items():
                stats[k] = max(stats.get(k, 0.0), v)
            kinds.update(A.kinds)
    return stats, kinds


def sites_from_stats(im_mods, stats: dict, kinds: dict, qcfg) -> dict:
    """model.calibrate's second half, unchanged: each site's exponent from its absmax, width and headroom."""
    g, lim = im_mods.graph, im_mods.ops.lim
    width = {g.ACT: qcfg.act_bits, g.RESID: qcfg.resid_bits, g.LOGIT: qcfg.logit_bits}
    return {k: (im_mods.mm._exp2_fit(v, lim(width[kinds[k]])) if v > 0 else width[kinds[k]] - 1) - qcfg.headroom_bits
            for k, v in stats.items()}


def quantize_rows(im_mods, w, bits: int, mult_bits: int, fold: float, extra, device) -> tuple:
    """model.quantize_matrix for per-row integer scales, in row blocks on `device`: the same IEEE float64 division and
    round-half-to-even per element, the integer weights left on the device at their storage width."""
    qmax = im_mods.ops.lim(bits)
    R, C = w.shape
    step = max(1, ROW_BYTES // max(1, C * 8))
    wq = torch.empty((R, C), dtype=torch.int8 if bits <= 8 else torch.int16, device=device)
    scale = np.empty(R, dtype=np.float64)
    for r0 in range(0, R, step):
        x = w[r0:r0 + step].to(device=device, dtype=torch.float64)
        amax = x.abs().amax(1)
        amax = torch.where(amax > 0, amax, torch.ones_like(amax))
        sc = amax / qmax
        wq[r0:r0 + step] = torch.round(x / sc[:, None]).clamp_(-qmax, qmax).to(wq.dtype)
        scale[r0:r0 + step] = sc.cpu().numpy()
        del x
    sets = {None: im_mods.mm._mult(scale * fold, mult_bits)}
    for name, f in extra:
        sets[name] = im_mods.mm._mult(scale * f, mult_bits)
    return wq, sets


def quantize_weights(im_mods, arch: dict, params: dict, bits: list[int], device, hb) -> dict[int, tuple[dict, dict]]:
    """{weight_bits: (arrays, consts)}: model.quantize's loop over the extracted parameters, one pass for every
    weight width. Matrices go through quantize_rows (integer weights on `device`); gains, constants, multipliers and
    shifts as quantize writes them (numpy int64). Default QuantConfig otherwise (per-row integer scales)."""
    mm, lim = im_mods.mm, im_mods.ops.lim
    q0 = mm.QuantConfig()
    fold = im_mods.graph.folds(arch)
    out = {b: ({}, {}) for b in bits}
    freed = [0]
    for name, w in params.items():
        if STOP:
            raise Stopped
        hb.update(phase="setup")
        if isinstance(w, float):
            m, s = mm._mult(np.array([abs(w) or 1.0]), q0.mult_bits)
            for b in bits:
                out[b][1][name] = [int(np.sign(w)) * int(m[0]), int(s[0])]
        elif w.ndim == 1:
            wv = w if isinstance(w, np.ndarray) else w.detach().to("cpu", torch.float64).numpy()
            g = wv * np.sqrt(wv.shape[0]) * fold.get(name, 1.0)
            gmax = float(np.abs(g).max()) or 1.0
            eg = mm._exp2_fit(gmax, lim(q0.gain_bits))
            for b in bits:
                out[b][0][name + ".g"] = np.rint(g * 2.0 ** eg).astype(np.int64)
                out[b][1][name] = [0, eg]
        else:
            extra = [("head", 1.0)] if name == "embed" and arch["tied"] else []
            for b in bits:
                wq, sets = quantize_rows(im_mods, w, b, q0.mult_bits, fold.get(name, 1.0), extra, device)
                out[b][0][name + ".w"] = wq
                for set_name, (m, s) in sets.items():
                    out[b][0][(set_name or name) + ".m"] = m
                    out[b][0][(set_name or name) + ".s"] = s
            freed[0] += release(w)
    say(f"fidelity: quantised; {freed[0] / (1 << 20):.1f} MiB of float weights released as they were read")
    return out


def release(t) -> int:
    """Free a float matrix once it is quantised, when the tensor owns its whole storage (a tied head shares the
    embedding's, which goes with it): the bf16 model is spent after this, and on 12B its 22 GiB beside the 11 GiB of
    int8 weights would not fit the A100 with the job's activations. Returns the bytes freed (0 when not its own)."""
    if not torch.is_tensor(t):
        return 0
    st = t.untyped_storage()
    n = st.nbytes()
    if t.storage_offset() != 0 or n != t.numel() * t.element_size():
        return 0
    st.resize_(0)
    return n


def array_meta(arrays: dict) -> dict:
    """IntModel.__init__'s meta (qmax and the largest row sum of |w| per matrix, mmax per scale set), in row blocks."""
    meta = {}
    for k, v in arrays.items():
        base, kind = k.rsplit(".", 1)
        if kind == "w":
            qmax, rowabs = 0, 0
            step = max(1, ROW_BYTES // max(1, v.shape[1] * 8))
            for r0 in range(0, v.shape[0], step):
                blk = v[r0:r0 + step].to(torch.int64).abs()
                qmax = max(qmax, int(blk.amax()))
                rowabs = max(rowabs, int(blk.sum(1).amax()))
            meta.setdefault(base, {}).update(qmax=qmax, rowabs=rowabs)
        elif kind == "m":
            meta.setdefault(base, {})["mmax"] = int(np.abs(v).max())
    return meta


def make_intmodel(im_mods, arch, qcfg, sites, kinds, consts, arrays):
    """An IntModel whose matrices are torch tensors at their storage width (on the GPU in a real run); everything else
    as quantize() makes it. Built without IntModel.__init__, which would make int64 host copies of every matrix."""
    im = im_mods.mm.IntModel.__new__(im_mods.mm.IntModel)
    im.arch, im.cfg, im.sites, im.kinds, im.consts = arch, qcfg, dict(sites), dict(kinds), consts
    im.arrays, im.meta = arrays, array_meta(arrays)
    return im


_NP = {torch.int8: np.int8, torch.int16: np.int16, torch.int64: np.int64}


def commitment(im_mods, im) -> str:
    """IntModel.commitment over the same header and bytes: the header from IntModel.header itself (dtype and shape
    stand-ins for the device tensors), the arrays hashed in name order, device tensors in row blocks."""
    def stub(a):
        if torch.is_tensor(a):
            return np.lib.stride_tricks.as_strided(np.zeros(1, dtype=_NP[a.dtype]), shape=tuple(a.shape),
                                                   strides=(0,) * a.ndim)
        return a

    view = SimpleNamespace(arch=im.arch, cfg=im.cfg, sites=im.sites, kinds=im.kinds, consts=im.consts,
                           arrays={k: stub(v) for k, v in im.arrays.items()})
    h = hashlib.sha256()
    h.update(json.dumps(im_mods.mm.IntModel.header(view), sort_keys=True, separators=(",", ":")).encode())
    for k in sorted(im.arrays):
        a = im.arrays[k]
        if torch.is_tensor(a):
            step = max(1, ROW_BYTES // max(1, a[0].numel() * a.element_size())) if a.ndim else 1
            for r0 in range(0, a.shape[0], step):
                h.update(a[r0:r0 + step].contiguous().cpu().numpy().tobytes(order="C"))
        else:
            h.update(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes(order="C"))
    return "sha256:" + h.hexdigest()


class IntOut(SimpleNamespace):
    """The head's result: greedy tokens [B, T], and with keep_logits the pre-cap and capped logit integers."""


def make_job_arith(im_mods):
    graph, ops_mod = im_mods.graph, im_mods.ops
    lim = ops_mod.lim

    class JobArith(graph.IntArith):
        """graph.IntArith with the matrices at their storage width: each is cast per matmul as ops.py casts its
        operands (exact by its chunk rule), moved to the ops' device only when it lives elsewhere (the CPU probe reads
        the GPU's weights one matrix at a time). Attention runs in query-row blocks over the keys a block may see, the
        head in position x vocabulary blocks with a running argmax (lowest id on ties): the same integers as
        IntArith, op for op (tests/test_fidelity_job.py), with no [T, T] or [T, vocab] int64 tensor whole."""

        def __init__(self, im, ops, keep_logits=False, head_vocab=None, head_pos=None):
            super().__init__(im, ops)
            self.keep = keep_logits
            self.head_vocab, self.head_pos = head_vocab or HEAD_VOCAB, head_pos or HEAD_POS
            self.numpy = isinstance(ops, ops_mod.NumpyOps)

        def weight(self, key, r0=None, r1=None):
            w = self.im.arrays[key]
            if r0 is not None:
                w = w[r0:r1]
            if torch.is_tensor(w):
                return w.cpu().numpy() if self.numpy else w.to(self.o.device)
            return w if self.numpy else torch.as_tensor(w, device=self.o.device)

        def wt(self, name):
            return self.o.swap(self.weight(name + ".w"), 0, 1)

        def embed(self, site, kind, tokens, w):
            f, bits = self._site(site, kind)
            tok = np.asarray(tokens)
            W = self.im.arrays[w + ".w"]
            rows = W[torch.as_tensor(tok, device=W.device)] if torch.is_tensor(W) else W[tok]
            if torch.is_tensor(rows) and self.numpy:
                rows = rows.cpu().numpy()
            rows = self.o.asarray(rows)
            m = self.o.asarray(self.im.arrays[w + ".m"][tok])[..., None]
            s = self.o.asarray(self.im.arrays[w + ".s"][tok])[..., None]
            return self._out(site, self.o.requant(rows * m, s - f), f, bits)

        def attention(self, site, q, k, v, window):
            o, cfg = self.o, self.cfg
            H, Hk = q.t.shape[2], k.t.shape[2]
            T = q.t.shape[1]
            qt = o.swap(q.t, 1, 2)
            kt = o.repeat(o.swap(k.t, 1, 2), H // Hk, 1)
            vt = o.repeat(o.swap(v.t, 1, 2), H // Hk, 1)
            mask = graph.causal_mask(T, window)
            ex = self.im.exp_table()
            exa = o.asarray(ex)
            sh = q.f + k.f - cfg.exp_in_frac
            floor = -(1 << 62)
            rows = attn_rows(q.t.shape[0] * H, T)
            out = []
            for i0 in range(0, T, rows):
                i1 = min(T, i0 + rows)
                lo = 0 if window is None else max(0, i0 - window + 1)
                s = o.matmul(qt[:, :, i0:i1], o.swap(kt[:, :, lo:i1], 2, 3), lim(q.bits), lim(k.bits))
                allowed = o.asarray(mask[i0:i1, lo:i1].astype(np.int64)) == 1
                mx = o.amax(o.where(allowed, s, floor), -1, keepdims=True)
                d = o.where(allowed, mx - s, 0)
                if sh < 0:
                    d = o.minimum(d, len(ex))
                u = o.minimum(o.requant(d, sh), len(ex) - 1)
                e = o.where(allowed, exa[u], 0)
                z = o.sum(e, -1, keepdims=True)
                acc = o.matmul(e, vt[:, :, lo:i1], int(ex[0]), lim(v.bits))
                out.append(o.rne_div(acc, z))
            y = o.swap(o.concat(out, 2), 1, 2)
            return self._out(site, y, v.f, v.bits)

        def logits(self, site, h, w, scales, softcap):
            f, bits = self._site(site, graph.LOGIT)
            o = self.o
            qmax = self.im.meta[w]["qmax"]
            bound = lim(h.bits) * self.im.meta[w]["rowabs"] * self.im.meta[scales]["mmax"]
            if bound >= 1 << 62:
                raise OverflowError(f"{site}: accumulator bound 2^{bound.bit_length()} exceeds int64")
            M, S = self.arr(scales + ".m"), self.arr(scales + ".s")
            V = self.im.arrays[w + ".w"].shape[0]
            B, T = h.t.shape[0], h.t.shape[1]
            r = self.cfg.softcap_frac
            if softcap is not None:
                cap = graph.hexf(softcap)
                span = graph.tables.softcap_span(cap, r)
                tab = o.asarray(graph.tables.softcap_table(cap, r))
            sat, toks, lam_rows, cap_rows = 0, [], [], []
            for p0 in range(0, T, self.head_pos):
                x = h.t[:, p0:p0 + self.head_pos]
                best = arg = None
                lam_cols, cap_cols = [], []
                for v0 in range(0, V, self.head_vocab):
                    v1 = min(V, v0 + self.head_vocab)
                    acc = o.matmul(x, o.swap(self.weight(w + ".w", v0, v1), 0, 1), lim(h.bits), qmax)
                    y = o.requant(acc * M[v0:v1], S[v0:v1] + (h.f - f))
                    y, n = o.clamp(y, bits)
                    sat += n
                    cmax, carg = o.amax(y, -1), o.argmax(y, -1) + v0
                    if best is None:
                        best, arg = cmax, carg
                    else:
                        up = cmax > best  # strict: the lower id keeps a tie, as argmax over the whole row does
                        best, arg = o.where(up, cmax, best), o.where(up, carg, arg)
                    if self.keep:
                        lam_cols.append(o.numpy(y))
                        if softcap is not None:
                            z = o.requant(y, f - r)
                            cap_cols.append(o.numpy(tab[o.clip(z, -span, span) + span]))
                toks.append(o.numpy(arg))
                if self.keep:
                    lam_rows.append(np.concatenate(lam_cols, axis=-1))
                    if softcap is not None:
                        cap_rows.append(np.concatenate(cap_cols, axis=-1))
            s = self.sat.setdefault(site, [0, 0])
            s[0] += sat
            s[1] += B * T * V
            lam = np.concatenate(lam_rows, axis=1) if self.keep else None
            capped = (np.concatenate(cap_rows, axis=1) if softcap is not None else lam) if self.keep else None
            return IntOut(tokens=np.concatenate(toks, axis=1), lam=lam, capped=capped, lam_exp=f)

    return JobArith


def run_int(im_mods, im, tokens, ops, keep_logits: bool = False, **chunks) -> IntOut:
    """The integer prefill of `tokens` [B, T] on `ops`: greedy tokens, saturation per site, logits on request."""
    A = make_job_arith(im_mods)(im, ops, keep_logits=keep_logits, **chunks)
    with torch.no_grad():
        out = im_mods.graph.run(im.arch, A, np.atleast_2d(np.asarray(tokens, dtype=np.int64)))
    out.saturation = A.sat
    return out


def probe_side(im_mods, im, tokens, side: str) -> IntOut:
    """One side of the determinism probe: torch-cpu (chunked float64, 4 threads), torch-cuda, or numpy (int64)."""
    if side == "numpy":
        return run_int(im_mods, im, tokens, im_mods.ops.NumpyOps(), keep_logits=True)
    if side == "torch-cpu":
        n = torch.get_num_threads()
        torch.set_num_threads(4)
        try:
            return run_int(im_mods, im, tokens, im_mods.ops.TorchOps("cpu"), keep_logits=True)
        finally:
            torch.set_num_threads(n)
    return run_int(im_mods, im, tokens, im_mods.ops.TorchOps("cuda"), keep_logits=True)


def digest(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<i8").tobytes()).hexdigest()


def determinism_probe(im_mods, im, tokens: list[int], dry: bool) -> dict:
    """The same tokens on two backends; `identical` when the pre-cap and capped logit integers agree everywhere."""
    sides = ("torch-cpu", "numpy" if dry else "torch-cuda")
    outs = {}
    for side in sides:
        t0 = time.monotonic()
        r = probe_side(im_mods, im, tokens, side)
        outs[side] = (r, round(time.monotonic() - t0, 3))
    (a, _), (b, _) = outs[sides[0]], outs[sides[1]]
    same = bool(np.array_equal(a.lam, b.lam) and np.array_equal(a.capped, b.capped))
    return {"tokens": len(tokens), "sides": list(sides), "identical": same,
            "argmax_equal": bool(np.array_equal(a.tokens, b.tokens)),
            "positions_differing": int(np.any(a.lam != b.lam, axis=-1).sum()) if a.lam.shape == b.lam.shape else None,
            "lam_sha256": {s: digest(outs[s][0].lam) for s in sides},
            "capped_sha256": {s: digest(outs[s][0].capped) for s in sides},
            "seconds": {s: outs[s][1] for s in sides},
            "note": "dry run: the numpy int64 reference stands in for CUDA" if dry else None}


# --- the bf16 model --------------------------------------------------------------------------------------------------

def dry_model(pattern: str):
    """A tiny random Gemma 4 in float32: training/tests/test_intmodel.py's E-style (per-layer embeddings, 5:1, KV shared
    by the second half) or 12B-style (k = v on global layers, one global KV head) layout, q/k norm gains scaled by
    head_dim^-1/4 as that test does, with a vocabulary above the dry tokenizer's ids."""
    from transformers.models.gemma4 import Gemma4ForCausalLM, Gemma4TextConfig
    from transformers.models.gemma4_unified import Gemma4UnifiedForCausalLM, Gemma4UnifiedTextConfig

    tok = ej.DryTokenizer
    common = dict(vocab_size=DRY_VOCAB, hidden_size=64, intermediate_size=128, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=16, global_head_dim=32, sliding_window=8,
                  final_logit_softcapping=30.0, max_position_embeddings=16384, bos_token_id=tok.bos_token_id,
                  eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, attn_implementation="eager")
    pat = ["sliding_attention"] * 5 + ["full_attention"]
    torch.manual_seed(0)
    if pattern == "e4b":
        m = Gemma4ForCausalLM(Gemma4TextConfig(**common, num_hidden_layers=12, layer_types=pat * 2,
                                               num_kv_shared_layers=6, hidden_size_per_layer_input=16,
                                               vocab_size_per_layer_input=DRY_VOCAB))
    else:
        m = Gemma4UnifiedForCausalLM(Gemma4UnifiedTextConfig(**common, num_hidden_layers=6, layer_types=pat,
                                                             attention_k_eq_v=True, num_global_key_value_heads=1))
    with torch.no_grad():
        for layer in m.model.layers:
            at = layer.self_attn
            at.q_norm.weight.mul_(at.head_dim ** -0.25)
            if not at.is_kv_shared_layer:
                at.k_norm.weight.mul_(at.head_dim ** -0.25)
    m.generation_config.pad_token_id = tok.pad_token_id
    m.generation_config.eos_token_id = tok.eos_token_id
    return m.eval().float()


class _Capture(torch.nn.Module):
    """Stands in for lm_head during the prefill: keeps the final hidden states and returns one logit per position, so
    the model's own [T, vocab] logits never exist; the real head then runs in position chunks."""

    def forward(self, h):
        self.h = h
        return h.new_zeros((*h.shape[:-1], 1))


def softcap_of(model) -> float | None:
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    return cfg.final_logit_softcapping


def bf16_prefill(model, ids: torch.Tensor) -> tuple[list[int], list[float]]:
    """(argmax, top-1 minus top-2) per position of one prefill over `ids` [1, T]: the model's decoder once, then its
    own lm_head and soft-capping as its forward applies them (divide, tanh, multiply, in the model's dtype), on
    BF16_POS positions at a time. Argmax is the first maximum (lowest id on ties); the margin is taken in float32."""
    head, cap = model.lm_head, softcap_of(model)
    grab = _Capture()
    model.lm_head = grab
    try:
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
    finally:
        model.lm_head = head
    h = grab.h
    am, mg = [], []
    with torch.no_grad():
        for p0 in range(0, h.shape[1], BF16_POS):
            z = head(h[:, p0:p0 + BF16_POS])
            if cap is not None:
                z = z / cap
                z = torch.tanh(z)
                z = z * cap
            top = torch.topk(z.float(), 2, dim=-1).values
            am += z.argmax(-1)[0].tolist()
            mg += (top[..., 0] - top[..., 1])[0].tolist()
    return am, mg


def first_turn(h, fmt, item: dict) -> str:
    """The prompt the eval's tools-base condition sends on its first turn: the item's opening messages through the
    format's own prompt with tool declarations (agent.loop.run_item, closed_book False, no shots)."""
    from agent.loop import opening

    return fmt.prompt(opening(item), False)


def encoder(h, tok):
    """agent.backends.HF's own prompt encoding over this job's tokenizer."""
    hf = h.HF.__new__(h.HF)
    hf._tok = tok
    return hf._ids


# --- summary ---------------------------------------------------------------------------------------------------------

def report(im_mods, positions: list[tuple]) -> dict:
    """FidelityReport's rate and margin buckets over (item, position, int token, float token, agree, margin)."""
    r = im_mods.fid.FidelityReport(positions, buckets=BUCKETS)
    return {"positions": r.n, "disagree": r.disagreements, "rate": r.rate,
            "by_margin": [{**b, "margin": [b["margin"][0], None if b["margin"][1] == float("inf") else b["margin"][1]]}
                          for b in r.by_margin()]}


def summarize(im_mods, cfg: dict, record: dict, base: list[dict], phases: dict[str, list[dict]], dry: bool) -> dict:
    """summary.json: per widths pair the disagreement rate overall, by bf16 margin bucket, on prompt and reply
    positions, without the calibration items, saturation per site and the commitment; bf16 and integer wall time and
    tokens/s, peak GPU memory, the determinism probe and what was skipped. A position t is a reply position when its
    argmax is a generation decision (t >= n_prompt - 1: the last prompt token predicts the first reply token)."""
    calib = set(record.get("calibration", {}).get("ids", []))
    kept = [b for b in base if "skipped" not in b]
    gen_s = sum(b["s_generate"] for b in kept)
    gen_tok = sum(len(b["tokens"]) - b["n_prompt"] for b in kept)
    pre_s = sum(b["s_prefill"] for b in kept)
    pre_tok = sum(len(b["tokens"]) for b in kept)
    out = {
        "job": cfg["job"]["name"], "dry_run": dry,
        "model": record["model"], "items": sum(1 for _ in base), "items_run": len(kept),
        "skipped": [{"id": b["id"], "why": b["skipped"]} for b in base if "skipped" in b],
        "positions": pre_tok, "reply_tokens_generated": gen_tok,
        "bf16": {"generate_seconds": round(gen_s, 3), "generate_tok_s": round(gen_tok / gen_s, 2) if gen_s else None,
                 "prefill_seconds": round(pre_s, 3), "prefill_tok_s": round(pre_tok / pre_s, 2) if pre_s else None,
                 "prefill_agrees_with_generation": sum(b["reply_agree"] for b in kept),
                 "reply_decisions": sum(len(b["tokens"]) - b["n_prompt"] for b in kept),
                 "peak_gpu_bytes": record.get("peak_gpu_bytes", {}).get(BF16)},
        "calibration": {k: v for k, v in record.get("calibration", {}).items() if k in ("ids", "tokens", "seconds")},
        "quantize_seconds": record.get("quantize_seconds"),
        "determinism_probe": record.get("probe"),
        "widths": {},
    }
    for w, a in widths(cfg):
        name = phase_name(w, a)
        rows = {r["id"]: r for r in phases.get(name, [])}
        allp, prompt, reply, nocal = [], [], [], []
        sat_sites: dict[str, int] = {}
        sat, acts, int_s = 0, 0, 0.0
        for si, b in enumerate(kept):
            r = rows[b["id"]]
            for k, n in r["saturated"].items():
                sat_sites[k] = sat_sites.get(k, 0) + n
            sat += sum(r["saturated"].values())
            acts += r["activations"]
            int_s += r["s_prefill"]
            P = b["n_prompt"]
            for t, (ft, it, m) in enumerate(zip(b["bf16_argmax"], r["int_argmax"], b["margin"])):
                p = (si, t, it, ft, it == ft, m)
                allp.append(p)
                (reply if t >= P - 1 else prompt).append(p)
                if b["id"] not in calib:
                    nocal.append(p)
        out["widths"][name] = {
            "weight_bits": w, "act_bits": a, "commitment": record.get("intmodel", {}).get(name, {}).get("commitment"),
            "overall": report(im_mods, allp), "prompt": report(im_mods, prompt), "reply": report(im_mods, reply),
            "excluding_calibration_items": report(im_mods, nocal),
            "saturated": sat, "activations": acts, "saturated_sites": dict(sorted(sat_sites.items())),
            "prefill_seconds": round(int_s, 3), "prefill_tok_s": round(pre_tok / int_s, 2) if int_s else None,
            "peak_gpu_bytes": record.get("peak_gpu_bytes", {}).get(name),
        }
    return out


# --- the job ---------------------------------------------------------------------------------------------------------

def _is_400(why: str) -> bool:
    return why == "400" or why.startswith("400 ")


class FidelityUploads(ej.Uploads):
    """eval_job.Uploads, and one re-encryption when a part is still refused with 400 after its passes.

    The hub has refused one ciphertext with 400 on every attempt while accepting every other file (testbed, Nov 2026,
    part-int-w8-a16-000010.age). The same pair upload_now uses for a transcript: Uploads.reseal (plaintext only in
    memory, the record's sha256 updated) and then Uploads._attempts, here once. Still refused, the part is skipped
    and later parts go ahead, as Uploads does today."""

    def __init__(self, *args, **kwargs) -> None:
        self._queue_entry = None  # the entry _delays just scheduled; cleared so upload_now is not a second reseal
        self._resealed: set[str] = set()  # _Entry is slotted; the name is enough, and a part is resealed once
        super().__init__(*args, **kwargs)

    def _delays(self, entry):
        self._queue_entry = entry
        return super()._delays(entry)

    def _attempts(self, path, delays, then="", shorten=False):
        entry, self._queue_entry = self._queue_entry, None
        why, refused = super()._attempts(path, delays, then, shorten)
        if entry is None or entry.path != path or entry.kind != "part" or why is None or refused:
            return why, refused
        if self.vault is None or not _is_400(why) or path.name in self._resealed:
            return why, refused
        # A first pass is held and retried. This is the pass that would skip the part.
        if not (entry.quick or entry.passes >= 1):
            return why, refused
        self._resealed.add(path.name)
        sha = self.reseal(path)
        say(f"hub: {path.name} re-encrypted after {why}; new sha256 {sha[:12]}")
        return super()._attempts(path, ())


def fingerprint(cfg: dict, dry: bool, pack: dict, items: dict) -> str:
    """Everything that shapes a row: the config but [checkpoint], the harness and integer-model code (the evalpack
    digest), and the items and the sample that chose them. [snapshot] in its urls form, as eval_job's: transport is not
    identity."""
    body = {k: v for k, v in cfg.items() if not k.startswith("_") and k != "checkpoint"}
    body["snapshot"] = {**{k: v for k, v in body["snapshot"].items() if k not in ("prefix", "revision")},
                        "source": "urls"}
    body.update(dry=dry, evalpack=pack.get("sha256"),
                item_set={s: {"items_sha256": v["items_sha256"], "ids_sha256": v["sample"]["ids_sha256"],
                              "strata": v["sample"]["strata"]} for s, v in items.items()})
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def peak_reset(device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak(device) -> int | None:
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


def run_job(args, cfg: dict, vault: Vault, store, token: str | None, hb, t_start: float) -> int:
    dry, fc, job = args.dry_run, cfg["fidelity"], cfg["job"]["name"]
    prefix = f"runs/{job}/"
    out = vault.out
    out.mkdir(parents=True, exist_ok=True)
    command = " ".join(sys.argv)
    device = torch.device("cuda" if torch.cuda.is_available() and not dry else "cpu")

    hb.update(phase="setup")
    root, pack = ej.harness_root(dry)
    h = ej.import_harness(root, pack)
    imm = intmodel_modules(h)
    work = vault.scratch

    # Items before anything large is fetched: a refused file costs nothing.
    hb.update(phase="download")
    allowed = set(cfg["items"]["allowed_licences"])
    templates_dir = None
    if dry:
        allowed |= {"synthetic"}
        if args.dry_items is not None:
            files = {s: args.dry_items / f"{s}.jsonl" for s in cfg["items"]["split"]}
            fx = HERE.parent / "training" / "tests" / "fixtures"
            manifest_p, vdem_p, snap_seed, templates_dir = (fx / "manifest.json", fx / "vdem" / "manifest.json",
                                                             args.dry_snapshot_seed, fx / "gemma4-it")
        else:
            files, manifest_p, vdem_p, snap_seed, templates_dir = ej.dry_items(cfg, h, work)
    else:
        files = ej.fetch_items(cfg, token)
    items, all_items = {}, {}
    cap = cfg["items"]["max_items_per_split"]
    for split, f in files.items():
        n = ej.check_rows(f, split, allowed)
        _, rows = h.items.load(f)
        rows = ej.stratified_sample(rows, cap, cfg["items"]["sample_seed"], split)
        items[split] = {"file": f.name if dry else cfg["items"]["split"][split]["file"],
                        "file_sha256": hub.sha256_file(f), "rows_in_file": n, "n": len(rows),
                        "items_sha256": h.items.items_sha256(rows), "sample": ej.sample_record(rows, cfg)}
        all_items[split] = rows
        say(f"fidelity: {split} {len(rows)} of {n} items, {len(items[split]['sample']['strata'])} family x lang strata")
    ordered = [it for s in cfg["items"]["split"] for it in all_items[s]]
    if not dry:
        cache = Path(os.environ.get("CLARA_CACHE") or Path.home() / ".cache" / "clara") / "eval" / job
        manifest_p, vdem_p = ej.restore_snapshot(cfg, h, token, cache)
        snap_seed = cfg["snapshot"]["seed"]
    env = h.Env.training(manifest_p, snap_seed, vdem_p)
    env.check(ordered)
    say(f"fidelity: {len(ordered)} items over {len(items)} splits; snapshot roots match")

    fp = fingerprint(cfg, dry, pack, items)
    listing = lora.hub_names(store)
    record = lora.load_record(vault, store, prefix, listing)
    if record is not None and record.get("fingerprint") != fp:
        raise ej.Fingerprint("the run record was written under another config, code or item set")
    if record is None:
        record = {"version": 1, "kind": "fidelity", "job": job, "fingerprint": fp, "checkpoints": {},
                  "conditions": {}, "sessions": []}
    shape_label = f"tiny random Gemma 4, {cfg['dry_run']['pattern']} layout (dry run)"
    record.update({"config": {"file": cfg["_name"], "sha256": cfg["_sha256"]}, "code": lora.code_identity(),
                   "evalpack": pack, "items": items,
                   "model": {k: cfg["model"][k] for k in ("id", "revision", "url", "licence", "licence_url")}
                   if not dry else {"id": shape_label},
                   "snapshot": env.roots(), "licences": sorted({x for it in ordered for x in it["licences"]}),
                   "memory_estimate": args.estimate})
    cp = {"n": 0, "total_s": 0.0, "max_s": 0.0}
    session = {"started_utc": lora.utc(), "command": command, "resumed_at": None, "exit": None, "checkpoints": cp,
               "upload_failed": None}
    record["sessions"].append(session)
    up = FidelityUploads(store, prefix, record, vault=vault,
                         on_hub={n[len(prefix):] for n in listing if n.startswith(prefix)})
    hb.uploads = up
    phases = [BF16] + [phase_name(w, a) for w, a in widths(cfg)]
    prior = any(c.get("n_done") for c in record["conditions"].values())

    def write_record() -> Path:
        with up.lock:
            text = up.text = json.dumps(record, indent=1, sort_keys=True) + "\n"
        return vault.write_text(lora.RECORD, text)

    up.on_reseal = write_record

    def finish(rc: int, wait: float, outputs: tuple[Path, ...] = ()) -> int:
        """eval_job's finish: drain the uploads, upload `outputs` and the record; a file that did not reach the store
        turns 0 or 75 into HUB_EXIT, a signal keeps 143."""
        hb.update(phase="upload")
        retry = rc != SIGNAL_EXIT
        ok = up.drain(wait)
        up.close()
        ok = all([up.upload_now(p, retry, reseal=True) for p in [*up.take_deferred(), *outputs]]) and ok
        if not ok and rc in (0, CHUNK_EXIT, PROBE_EXIT):
            rc = HUB_EXIT
        session.update({"exit": rc, "ended_utc": lora.utc(), "upload_failed": up.failed or up.held,
                        "upload_skipped": list(up.skipped)})
        if not up.upload_now(write_record(), retry) and rc in (0, CHUNK_EXIT, PROBE_EXIT):
            rc = HUB_EXIT
            session["exit"] = rc
            write_record()
        if rc == HUB_EXIT:
            why = up.failed or up.held or "see the hub lines above"
            say(f"fidelity: not every file reached the checkpoint repo ({why}); the local copies stand; rerun the "
                "same command to resume and upload them (refuse:eval-upload)", err=True)
        return rc

    def stop_now() -> int:
        say("fidelity: stopped; rerun the same command to resume (refuse:stopped)", err=True)
        return finish(SIGNAL_EXIT, max(1.0, 50.0 - (time.monotonic() - (STOP.at or time.monotonic()))))

    def fetched(name: str) -> Path | None:
        ent = record["checkpoints"].get(name) or record["conditions"].get(
            name[len("transcript-"):-len(".jsonl.age")], {}).get("file_entry")
        local = out / name
        if local.exists() and lora.verified(local, ent) is None:
            return local
        if prefix + name in listing:
            got = out / f"fetched-{name}"
            if lora.fetch(store, prefix + name, got, vault.scratch) and lora.verified(got, ent) is None:
                os.replace(got, local)
                return local
            got.unlink(missing_ok=True)
        return None

    def read_rows(path: Path) -> list[dict]:
        return [json.loads(ln) for ln in vault.read_text(path).splitlines() if ln.strip()]

    def done_rows(phase: str) -> list[dict]:
        st = record["conditions"].get(phase, {})
        if st.get("complete"):
            path = fetched(f"transcript-{phase}.jsonl.age")
            if path is not None:
                rows = read_rows(path)
                if [r["id"] for r in rows] != [it["id"] for it in ordered]:
                    raise ej.Fingerprint(f"the {phase} rows hold other items than this item set")
                return rows
            say(f"fidelity: transcript-{phase}.jsonl.age missing or not matching the record; its parts are read")
            st["complete"] = False
        parts = sorted(((n, e) for n, e in record["checkpoints"].items() if e.get("condition") == phase),
                       key=lambda kv: kv[1]["items"][1])
        rows: list[dict] = []
        for name, ent in parts:
            if ent["items"][0] != len(rows):
                break
            path = fetched(name)
            if path is None:
                say(f"fidelity: {name} missing or not matching the record; its items run again")
                break
            got = read_rows(path)
            if len(got) != ent["items"][1] - ent["items"][0]:
                raise ej.Fingerprint(f"{name} holds another number of rows than the record")
            rows += got
        if [r["id"] for r in rows] != [it["id"] for it in ordered[:len(rows)]]:
            raise ej.Fingerprint(f"the progress parts of {phase} hold other items than this item set")
        return rows

    def write_part(phase: str, start: int, rows: list[dict]) -> None:
        if not rows:
            return
        t0 = time.monotonic()
        hb.update(phase="checkpoint")
        end = start + len(rows)
        path = vault.write_text(f"part-{phase}-{end:06d}.age", ej.dumps_rows(rows))
        with up.lock:
            record["checkpoints"][path.name] = {"step": phases.index(phase) * n_items + end, "condition": phase,
                                                "items": [start, end],
                                                "sha256": hub.sha256_file(path), "bytes": path.stat().st_size,
                                                "status": "local-only", "written_utc": lora.utc()}
        record["conditions"][phase]["n_done"] = end
        write_record()
        up.put(path)
        dt = time.monotonic() - t0
        cp.update(n=cp["n"] + 1, total_s=round(cp["total_s"] + dt, 3), max_s=round(max(cp["max_s"], dt), 3))
        hb.update(phase="eval")

    def complete(phase: str, rows: list[dict]) -> None:
        hb.update(phase="encrypt")
        path = vault.write_text(f"transcript-{phase}.jsonl.age", ej.dumps_rows(rows))
        record["conditions"][phase].update(complete=True, n_done=len(rows),
                                           file_entry={"sha256": hub.sha256_file(path)}, written_utc=lora.utc())
        write_record()
        up.put(path, checkpoint=False)

    # Earlier sessions' local-only files whose ciphertext matches the record go first (eval_job.upload_earlier).
    names = [n for n, e in sorted(record["checkpoints"].items(), key=lambda kv: kv[1].get("written_utc", ""))
             if e.get("status") == "local-only"]
    names += [f"transcript-{n}.jsonl.age" for n, st in record["conditions"].items()
              if st.get("complete") and prefix + f"transcript-{n}.jsonl.age" not in listing]
    todo = [out / n for n in names if (out / n).exists() and lora.verified(out / n, record["checkpoints"].get(n) or
            record["conditions"].get(n[len("transcript-"):-len(".jsonl.age")], {}).get("file_entry")) is None]
    if todo and store is not None:
        say(f"hub: uploading {len(todo)} local-only file(s) from an earlier session")
        for p in todo:
            part = p.name.startswith("part-")
            up.put(p, checkpoint=part, quick=not part or "upload_skipped" in record["checkpoints"].get(p.name, {}))

    model = tok = None
    t_part = [time.monotonic()]
    n_items = len(ordered)

    def load_model():
        nonlocal templates_dir
        hb.update(phase="load")
        if dry:
            return dry_model(cfg["dry_run"]["pattern"]), ej.DryTokenizer()
        from transformers import AutoTokenizer

        with lora.model_dropper(cfg, token) as drop:
            snap = lora.download_model(cfg, token)
            tk = AutoTokenizer.from_pretrained(snap)
            m, how = lora.load_model(snap, None, False, cfg["model"]["attn_implementation"], device)
        say(f"fidelity: model files at {cfg['model']['revision'][:12]} over HTTP, {drop.dropped} page-cache drops, "
            f"loaded ({how})")
        templates_dir = ej.model_templates(snap, fc["template_key"], work)
        return m.eval(), tk

    def due(pending: list) -> bool:
        return len(pending) >= fc["checkpoint_items"] or time.monotonic() - t_part[0] >= fc["checkpoint_minutes"] * 60

    def loop(phase: str, rows: list[dict], one) -> int | None:
        """Items from len(rows) on through `one`, parts as they fall due; None when the phase is done."""
        st = record["conditions"].setdefault(phase, {"n_done": 0, "complete": False})
        if prior and session["resumed_at"] is None:
            session["resumed_at"] = {"condition": phase, "item": len(rows)}
            say(f"fidelity: resuming at {phase}, item {len(rows) + 1} of {n_items}")
        pending, start = [], len(rows)
        for item in ordered[len(rows):]:
            if up.failed:
                write_part(phase, start, pending)
                say(f"fidelity: stopped in {phase} after item {len(rows)}: an upload failed", err=True)
                return finish(HUB_EXIT, args.upload_wait)
            if STOP:
                write_part(phase, start, pending)
                return stop_now()
            row = one(item, len(rows))
            rows.append(row)
            pending.append(row)
            st["n_done"] = len(rows)
            step = phases.index(phase) * n_items + len(rows)
            hb.update(phase="eval", step=step)
            if len(rows) == 1 or len(rows) % 10 == 0 or len(rows) == n_items:
                say(f"fidelity: {phase} item {len(rows)}/{n_items}")
            if args.kill_after_items == step:
                os.kill(os.getpid(), signal.SIGTERM)
            if args.throttle:
                time.sleep(args.throttle)
            chunk_over = time.monotonic() - t_start >= args.max_minutes * 60
            if chunk_over or due(pending):
                write_part(phase, start, pending)
                start, pending, t_part[0] = len(rows), [], time.monotonic()
                if chunk_over and len(rows) < n_items:
                    say(f"fidelity: chunk of {args.max_minutes:g} min done at {phase} item {len(rows)}; rerun the "
                        "same command to continue")
                    return finish(CHUNK_EXIT, args.upload_wait)
        write_part(phase, start, pending)
        complete(phase, rows)
        return None

    # --- phase bf16 ---
    base = done_rows(BF16)
    if not record["conditions"].get(BF16, {}).get("complete"):
        model, tok = load_model()
        fmt = h.run.make_format(fc["format"], env, templates_dir, fc["template_key"], fc["enums"])
        encode = encoder(h, tok)
        reply_n = cfg["dry_run"]["reply_tokens"] if dry else fc["reply_tokens"]
        pad = getattr(tok, "pad_token_id", None)
        pad = pad if pad is not None else getattr(tok, "eos_token_id", None)
        peak_reset(device)

        def one_bf16(item, i):
            ids = encode(first_turn(h, fmt, item)).to(device)
            P = int(ids.shape[1])
            meta = {"id": item["id"], "split": item.get("split"), "family": item.get("family"),
                    "lang": item.get("lang"), "n_prompt": P}
            if P + reply_n > fc["max_tokens"]:
                say(f"fidelity: item {i + 1} skipped: its prompt is {P} tokens, over max_tokens less reply_tokens")
                return {**meta, "skipped": f"prompt {P} tokens + reply {reply_n} > max_tokens {fc['max_tokens']}"}
            t0 = time.monotonic()
            with torch.no_grad():
                gen = model.generate(ids, do_sample=False, max_new_tokens=reply_n, pad_token_id=pad)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.monotonic()
            seq = gen[:, : P + reply_n]
            am, mg = bf16_prefill(model, seq)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.monotonic()
            toks = seq[0].tolist()
            agree = sum(1 for t in range(P - 1, len(toks) - 1) if am[t] == toks[t + 1])
            return {**meta, "tokens": toks, "bf16_argmax": am, "margin": mg, "reply_agree": agree,
                    "s_generate": round(t1 - t0, 4), "s_prefill": round(t2 - t1, 4)}

        rc = loop(BF16, base, one_bf16)
        record.setdefault("peak_gpu_bytes", {})[BF16] = max(record.get("peak_gpu_bytes", {}).get(BF16) or 0,
                                                            peak(device) or 0) or None
        if rc is not None:
            return rc
        say(f"fidelity: {BF16} done, {sum('skipped' not in b for b in base)} of {n_items} items run")
    kept = [b for b in base if "skipped" not in b]
    if not kept:
        raise ConfigError("every item's prompt is over max_tokens; nothing to compare")

    # --- the integer models ---
    todo_phases = [(w, a) for w, a in widths(cfg) if not record["conditions"].get(phase_name(w, a), {}).get("complete")]
    ims, probe_due = {}, record.get("probe") is None
    if todo_phases or probe_due:
        if model is None:
            model, tok = load_model()
        arch, params = lazy_extract(imm, model)
        cal = record.get("calibration")
        if cal is None:
            hb.update(phase="setup")
            seqs = [b["tokens"][: b["n_prompt"]] for b in kept[: fc["calibration_items"]]]
            t0 = time.monotonic()
            peak_reset(device)
            try:
                stats, kinds = calibration_stats(imm, arch, params, seqs, device, hb)
            except Stopped:
                return stop_now()
            cal = {"ids": [b["id"] for b in kept[: fc["calibration_items"]]], "tokens": sum(map(len, seqs)),
                   "seconds": round(time.monotonic() - t0, 3), "stats": stats, "kinds": kinds,
                   "peak_gpu_bytes": peak(device)}
            record["calibration"] = cal
            write_record()
            say(f"fidelity: calibrated on {len(seqs)} prompts ({cal['tokens']} tokens) in {cal['seconds']:.0f} s")
        bits = sorted({w for w, _ in widths(cfg)})
        t0 = time.monotonic()
        try:
            q = quantize_weights(imm, arch, params, bits, device, hb)
        except Stopped:
            return stop_now()
        record["quantize_seconds"] = round(time.monotonic() - t0, 3)
        # The bf16 model is not needed again in this session: freed before the first integer prefill.
        del params, model
        model = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        for w, a in widths(cfg):
            name = phase_name(w, a)
            qcfg = imm.mm.QuantConfig(weight_bits=w, act_bits=a)
            sites = sites_from_stats(imm, cal["stats"], cal["kinds"], qcfg)
            arrays, consts = q[w]
            ims[name] = make_intmodel(imm, arch, qcfg, sites, cal["kinds"], consts, arrays)
            c = commitment(imm, ims[name])
            ent = record.setdefault("intmodel", {}).setdefault(name, {"weight_bits": w, "act_bits": a})
            if ent.get("commitment") not in (None, c):
                raise ej.Fingerprint(f"the {name} integer model's commitment differs from the run record's")
            ent["commitment"] = c
            say(f"fidelity: {name} integer model {c}")
        write_record()

    if probe_due:
        hb.update(phase="eval")
        first = kept[0]["tokens"][: fc["probe_tokens"]]
        im0 = ims[phase_name(*widths(cfg)[0])]
        record["probe"] = {"phase": phase_name(*widths(cfg)[0]), "id": kept[0]["id"],
                           **determinism_probe(imm, im0, first, dry)}
        write_record()
        say(f"fidelity: determinism probe over {len(first)} tokens: "
            + ("identical" if record["probe"]["identical"] else "MISMATCH"))

    ops_dev = imm.ops.TorchOps(str(device))
    for w, a in widths(cfg):
        name = phase_name(w, a)
        rows = done_rows(name)
        if record["conditions"].get(name, {}).get("complete"):
            continue
        im = ims[name]
        by_id = {b["id"]: b for b in base}
        peak_reset(device)

        def one_int(item, i, im=im):
            b = by_id[item["id"]]
            if "skipped" in b:
                return {"id": item["id"], "skipped": b["skipped"]}
            t0 = time.monotonic()
            r = run_int(imm, im, [b["tokens"]], ops_dev)
            if device.type == "cuda":
                torch.cuda.synchronize()
            return {"id": item["id"], "int_argmax": r.tokens[0].tolist(),
                    "saturated": {k: v[0] for k, v in sorted(r.saturation.items()) if v[0]},
                    "activations": sum(v[1] for v in r.saturation.values()),
                    "s_prefill": round(time.monotonic() - t0, 4)}

        rc = loop(name, rows, one_int)
        pk = record.setdefault("peak_gpu_bytes", {})
        pk[name] = max(pk.get(name) or 0, peak(device) or 0) or None
        if rc is not None:
            return rc
        say(f"fidelity: {name} done")

    hb.update(phase="report")
    phase_rows = {phase_name(w, a): done_rows(phase_name(w, a)) for w, a in widths(cfg)}
    summary = summarize(imm, cfg, record, base, phase_rows, dry)
    by_phase = {n: {r["id"]: r for r in rs} for n, rs in phase_rows.items()}
    combined = []
    for b in base:
        row = {k: b[k] for k in ("id", "split", "family", "lang", "n_prompt") if k in b}
        if "skipped" in b:
            row["skipped"] = b["skipped"]
        else:
            row.update(tokens=b["tokens"], bf16_argmax=b["bf16_argmax"], margin=b["margin"],
                       int_argmax={n: rs[b["id"]]["int_argmax"] for n, rs in by_phase.items()})
        combined.append(row)
    rows_path = vault.write_text("rows.jsonl.age", ej.dumps_rows(combined))
    summary_path = vault.write_text("summary.json.age", json.dumps(summary, indent=1, sort_keys=True) + "\n")
    labels = {"licences": record["licences"],
              "licence": ej.SHARE_ALIKE if ej.SHARE_ALIKE in record["licences"] else record["licences"][0]}
    record["outputs"] = [{"path": p.name, **labels} for p in
                         [out / f"transcript-{p}.jsonl.age" for p in phases] + [rows_path, summary_path]]
    for name, s in summary["widths"].items():
        say(f"fidelity: {name} disagreement {s['overall']['rate']:.4f} over {s['overall']['positions']} positions, "
            f"{s['saturated']} saturated")
    rc = 0
    if not record["probe"]["identical"]:
        say("fidelity: the determinism probe found CPU and CUDA logits that differ; outputs sealed "
            "(refuse:fidelity-probe)", err=True)
        rc = PROBE_EXIT
    say("fidelity: done; summary.json.age written")
    return finish(rc, args.upload_wait, (rows_path, summary_path))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="default $CLARA_OUT/lora/<job name>")
    ap.add_argument("--max-minutes", type=float, default=None, help="chunk length; default [checkpoint] chunk_minutes")
    ap.add_argument("--resume-from", choices=["local", "hf"], default="local",
                    help="accepted for run.sh; resume always tries the local copy first, then the hub")
    ap.add_argument("--hub", default=None, help="checkpoint store override (hub.py spec); real runs use the config's")
    ap.add_argument("--upload-wait", type=float, default=300.0)
    ap.add_argument("--heartbeat-interval", type=float, default=INTERVAL)
    ap.add_argument("--throttle", type=float, default=0.0, help="sleep per item, for kill drills")
    ap.add_argument("--kill-after-items", "--kill-at-step", dest="kill_after_items", type=int, default=None,
                    help="SIGTERM ourselves after the N-th item of the run (phases counted in order)")
    ap.add_argument("--dry-items", type=Path, default=None, help="dry run: a dir of <split>.jsonl item files")
    ap.add_argument("--dry-snapshot-seed", type=int, default=7)
    ap.add_argument("--dry-steps", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if not args.dry_run and args.dry_items is not None:
        ap.error("--dry-items is a dry-run option")
    if args.dry_steps is not None:
        ap.error("--dry-steps is lora.py's; the fidelity job has no steps to shorten")

    STOP.install()
    lora.quiet_libraries()
    try:
        cfg = load_config(args.config, args.dry_run)
    except ConfigError as e:
        say(f"fidelity: {e} (refuse:eval-config)", err=True)
        return CONFIG_EXIT
    try:
        token = hub.take_token(cfg["model"]["token_env"])
    except hub.MalformedToken as e:
        say(f"fidelity: {e} (refuse:lora-token)", err=True)
        return REFUSED
    if token:
        lora._SECRETS.append(token)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    if not args.dry_run:
        gate.consume_token("fidelity")
        import precheck

        rc, msg = precheck.check(cfg["model"], token, write_repo=cfg["checkpoint"]["hub_repo"])
        say(msg, err=bool(rc))
        if rc:
            return rc
    else:
        say("fidelity: precheck skipped (dry run: tiny random model, fixture items, nothing downloaded)")
    try:
        args.estimate = {k: v for k, v in plan_memory(cfg, args.dry_run, device).items()}
    except lora.MemoryRefusal as e:
        say(f"fidelity: {e} (refuse:memory)", err=True)
        return CONFIG_EXIT
    if args.max_minutes is None:
        args.max_minutes = float(cfg["checkpoint"]["chunk_minutes"])
    if args.out is None:
        if "CLARA_OUT" not in os.environ:
            ap.error("CLARA_OUT is not set: source bella/env.sh first, or pass --out")
        args.out = Path(os.environ["CLARA_OUT"]) / "lora" / cfg["job"]["name"]
    args.out = args.out.resolve()
    if args.dry_run:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    t_start = time.monotonic()
    try:
        vault = Vault(args.out)
    except CryptoError:
        say("fidelity: the job keys did not load (crypto.py check) (refuse:lora-keys)", err=True)
        return KEY_EXIT
    try:
        store = lora.open_store(args, cfg, token)
        with ej.EvalHeartbeat("fidelity", args.heartbeat_interval) as hb:
            return run_job(args, cfg, vault, store, token, hb, t_start)
    except ej.PrivateItems as e:
        say(f"fidelity: {e} (refuse:eval-private)", err=True)
        return REFUSED
    except ej.Fingerprint as e:
        say(f"fidelity: {e}; move the output dir aside to start over (refuse:eval-fingerprint)", err=True)
        return CONFIG_EXIT
    except ej.ConfigError as e:
        say(f"fidelity: {e} (refuse:eval-config)", err=True)
        return CONFIG_EXIT
    except Exception as e:  # noqa: BLE001 - the text may quote an item or a request; it goes encrypted
        if type(e).__name__ in ("ItemError", "PrivacyError", "LicenceError", "SnapshotError", "TemplateFileError"):
            say(f"fidelity: the harness refused the items or snapshot ({type(e).__name__}) (refuse:eval-config)",
                err=True)
            code = CONFIG_EXIT
        else:
            code = 1
        try:
            vault.write_text("crash.txt.age", lora.mask("".join(traceback.format_exception(e))))
            if code == 1:
                say(f"fidelity: crashed ({type(e).__name__}); traceback in crash.txt.age (refuse:eval-crash)", err=True)
        except Exception:  # noqa: BLE001
            if code == 1:
                say(f"fidelity: crashed ({type(e).__name__}) (refuse:eval-crash)", err=True)
        return code
    finally:
        vault.close()


if __name__ == "__main__":
    sys.exit(main())
