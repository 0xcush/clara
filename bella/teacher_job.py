"""Teacher trajectories for the governance SFT set on the BELLA II A100 (bella/jobs/teacher-*.toml): a self-hosted
Apache-2.0 teacher runs the agent loop of evals/agent/ on training/'s train-split prompts, and only the trajectories
the verifier scores perfect are kept (rejection sampling). The kept trajectories are new training items.

    bash bella/run.sh lora --config bella/jobs/teacher-qwen35-27b-gov.toml    # the testbed: gate, heartbeat, seal
    python bella/teacher_job.py --config bella/jobs/teacher-qwen35-27b-gov.toml --dry-run --out DIR   # CPU drill

run.sh's lora stage reaches this job through lora_smoke.py, which hands a [teacher] config here as it hands [eval]
and [fidelity] configs to theirs, with run.sh's stage token, heartbeat, launch receipt and seal around it.

Licence (data rule 2): the teacher is open weights under Apache-2.0 that we run ourselves, so its outputs may be
training data; no subscription model is ever a teacher here. [model] and [fallback] carry the licence URL at the pin.

A real run, in order: stage token, hub precheck of the model the probe picks, bound job key. The loading probe:
(1) `gptq`, [model] (the GPTQ-Int4 checkpoint) through transformers' GPTQ quantizer, which needs optimum and gptqmodel
importable at transformers' minimum versions; (2) `bnb-nf4`, [fallback] (the bf16 checkpoint) quantized to NF4 at
load by bitsandbytes; (3) neither: the job refuses with the probe's evidence before anything is downloaded. Both need
CUDA. The probe's lines go into the run record and its choice into the fingerprint. vllm is never a path (it pins its
own torch; RUN_CONTRACT.md: never reinstall torch).

Then the prompt file from the private checkpoint repo at its pin, held to its sha256, every row checked as eval_job
checks a split file (split train, licences on the allowlist, never `private`); rows of [prompts] families only, a
stratified cap when max_prompts is set, in a seeded order (sha256 of seed and id). The snapshot is restored as the
eval job restores it and the prompts' roots are held to it. The model files over HTTP under lora.py's page-cache
drops, the Qwen3.5 template from the model's own files held to training/'s pin for [teacher] template_key.

Each prompt runs n_samples trajectories through agent.loop.run_item, the loop the eval uses, over the executor the
reward uses (clara_train.reward.Executor on the pinned snapshot, through agent.env), so tool results are the bytes a
training row holds. Sampling is seeded per (seed, prompt, sample, turn); thinking stays off (the template closes an
empty think block); generation stops on <|im_end|> as well as the model's eos. A trajectory is kept when
agent.scoring.score gives total 1.0 and accuracy 1 and its outcome is the item's `expect` (for abstain and clarify
items, with the item's own reason), and the template renders it as a qwen35-it training row. Kept trajectories that
repeat one already kept for the same prompt are counted, not kept twice.

Outputs, age-encrypted under $CLARA_OUT/lora/<job>/: progress parts every checkpoint_prompts prompts or
checkpoint_minutes (part-teacher-<NNNNNN>.age: one row per finished prompt, its samples' outcomes and its kept rows),
the run record (record.json.age) and, when every prompt is done, kept.jsonl.age (the new training items: train.jsonl's
schema, `source` "teacher", the teacher's repo and revision in `provenance`) and summary.json.age (kept/total per
family, drop reasons, tokens/s, the sha256 of every kept trajectory). Parts go to [checkpoint] hub_repo under
runs/<job>/ through eval_job's upload thread. A kill resumes after the last finished prompt whose part matches the
record. Exits: 0 done, 75 chunk over (rerun), 143 signal (rerun), 12 an upload failed (rerun), 2 config, 5 no loading
path or a private prompt, 8 keys.

--dry-run: the probe runs and is recorded, then a tiny random Qwen3.5 ([dry_run] shapes) with eval_job's hashed-word
tokenizer, prompts built by training/ on its committed fixture snapshot, and the Qwen3.5 template fixtures. The random
model keeps nothing; --dry-backend oracle replays each prompt's own gold turns through the same loop, so the keep
path, the outputs and the seal run end to end (a drill only; a real run refuses it). Nothing is downloaded.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import re
import signal
import sys
import time
import tomllib
import traceback
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

# Before any bella import: no bytecode beside the unpacked bundle (preflight.py --after-wipe).
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "jobs"))

import torch  # noqa: E402

import eval_job  # noqa: E402
import gate  # noqa: E402
import hub  # noqa: E402
import lora  # noqa: E402
from crypto import CryptoError, StopFlag, Vault  # noqa: E402
from heartbeat import INTERVAL  # noqa: E402

LONG_JOB = True
HEARTBEAT = True

CHUNK_EXIT, SIGNAL_EXIT, REFUSED, CONFIG_EXIT, KEY_EXIT, HUB_EXIT = 75, 143, 5, 2, 8, 12
STOP = StopFlag()
say = lora.say
PIN = lora.PIN
PLACEHOLDERS = eval_job.PLACEHOLDERS
SHA256_RE = lora.SHA256_RE
RECORD = lora.RECORD
COND = "teacher"
KEPT, SUMMARY = "kept.jsonl.age", "summary.json.age"
GIB = 1 << 30

LOADERS = ("gptq", "bnb-nf4")
# transformers 5.19's minimums (quantizers/quantizer_gptq.py MIN_GPTQ_VERSION, MIN_OPTIMUM_VERSION;
# utils/import_utils.py BITSANDBYTES_MIN_VERSION). The probe asks for what that version would load with.
NEEDS = {"gptq": (("optimum", "optimum", "1.24.0"), ("gptqmodel", "gptqmodel", "1.4.3")),
         "bnb-nf4": (("bitsandbytes", "bitsandbytes", "0.46.1"),)}
# Families whose items this keep rule cannot judge: `health` is not scored (agent.shots), and `planning` is GRPO's
# planning_score, whose accuracy is not reward.score's.
UNJUDGED = {"health": "not a scored family", "planning": "scored by reward.planning_score, not reward.score"}
DRY_BACKENDS = ("model", "oracle")
TOTAL_TOL = 1e-9


class ConfigError(eval_job.ConfigError):
    pass


class PrivatePrompts(ConfigError):
    """A prompt row flagged private: it never runs on the testbed (data rules 1 and 4)."""


class NoLoader(ConfigError):
    """Neither loading path is available on this node."""


class Fingerprint(ConfigError):
    """The run record or a progress part belongs to another config, code, prompt set or loading path."""


# --- config --------------------------------------------------------------------------------------------------------

MODEL_KEYS = {"id": str, "revision": str, "url": str, "licence": str, "licence_name": str, "licence_url": str,
              "prohibited_use_url": str, "terms_accepted": str, "gated": bool, "token_env": str, "dtype": str,
              "attn_implementation": str, "weight_bytes": int}
SCHEMA: dict[str, dict[str, type | tuple]] = {
    "job": {"name": str, "allowed_models": list, "bound_recipient": bool},
    "model": {**MODEL_KEYS, "quantization": str},
    "fallback": {**MODEL_KEYS, "quantization": str, "double_quant": bool},
    "prompts": {"repo_type": str, "id": str, "revision": str, "file": str, "sha256": str, "url": str, "licence": str,
                "licence_url": str, "provenance": str, "allowed_licences": list, "families": list,
                "max_prompts": int, "sample_seed": int},
    "snapshot": {"manifest": str, "vdem_manifest": str, "source": str, "seed": int},
    "teacher": {"format": str, "template_key": str, "enums": str, "max_turns": int, "max_new_tokens": int,
                "max_context_tokens": int, "n_samples": int, "temperature": (int, float), "top_p": (int, float),
                "top_k": int, "thinking": bool, "seed": int, "checkpoint_prompts": int,
                "checkpoint_minutes": (int, float)},
    "checkpoint": {"chunk_minutes": (int, float), "hub_repo": str, "keep_local": int},
    "memory": {"limit_gib": (int, float), "kv_bytes_per_token": int, "state_bytes": int, "activation_gib": (int, float),
               "context_gib": (int, float)},
    "dry_run": {"hidden_size": int, "intermediate_size": int, "num_hidden_layers": int, "num_attention_heads": int,
                "num_key_value_heads": int, "head_dim": int, "linear_num_key_heads": int,
                "linear_num_value_heads": int, "linear_key_head_dim": int, "linear_value_head_dim": int,
                "prompts": int, "max_new_tokens": int},
}
OPTIONAL = {"snapshot": {"prefix": str, "revision": str}}
# Values a dry run replaces with its own (fixture prompts): a placeholder there does not stop a drill.
DRY_FILLS = {("prompts", "revision"), ("prompts", "file"), ("prompts", "sha256")}


def is_teacher_config(path: Path) -> bool:
    """Whether a job config is this job's (a [teacher] section). Unreadable: the caller decides."""
    try:
        return isinstance(tomllib.loads(Path(path).read_text()).get("teacher"), dict)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return False


def _model_problems(sec: str, m: dict, allowed: list) -> list[str]:
    p = []
    if not lora.REV_RE.fullmatch(m["revision"]):
        p.append(f"{sec}.revision must be a 40-hex commit hash")
    if m["id"] not in allowed:
        p.append(f"{sec}.id {m['id']!r} is not in job.allowed_models")
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*TOKEN", m["token_env"], re.ASCII):
        p.append(f"{sec}.token_env must be an upper-case variable name ending in TOKEN")
    if m["dtype"] != "bfloat16":
        p.append(f"{sec}.dtype must be bfloat16")
    if m["gated"] or m["terms_accepted"]:
        p.append(f"{sec}.gated must be false and terms_accepted empty: the teacher is an ungated Apache-2.0 model")
    if m["licence_name"] != "Apache-2.0":
        p.append(f"{sec}.licence_name must be Apache-2.0: only an open-weights teacher may write training data "
                 "(data rule 2)")
    if not m["licence_url"].startswith(f"https://huggingface.co/{m['id']}/blob/{m['revision']}/"):
        p.append(f"{sec}.licence_url must be the licence file at the pinned revision")
    if m["attn_implementation"] not in eval_job.ATTN:
        p.append(f"{sec}.attn_implementation must be {' or '.join(eval_job.ATTN)}")
    if m["weight_bytes"] <= 0:
        p.append(f"{sec}.weight_bytes must be positive")
    return p


def validate(raw: dict, dry: bool = False) -> list[str]:
    """Every problem with a teacher config, empty when it may run. A placeholder is named; a dry run tolerates one
    only where it brings its own value (DRY_FILLS)."""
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
                     if k in tbl and not eval_job._typed(tbl[k], t)]
    if problems:
        return problems
    for path, marker in eval_job.placeholder_fields(raw):
        if dry and path[:2] in DRY_FILLS:
            continue
        problems.append(f"{'.'.join(path)} is {marker}: the maintainer fills it")
    j, m, fb, pr, sn, te = (raw[k] for k in ("job", "model", "fallback", "prompts", "snapshot", "teacher"))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", j["name"], re.ASCII):
        problems.append("job.name must be a plain name")
    problems += _model_problems("model", m, j["allowed_models"]) + _model_problems("fallback", fb, j["allowed_models"])
    if m["quantization"] != "gptq":
        problems.append("model.quantization must be gptq: [model] is the loading probe's first path")
    if fb["quantization"] != "nf4":
        problems.append("fallback.quantization must be nf4: [fallback] is the bitsandbytes path")
    if m["id"] == fb["id"]:
        problems.append("model.id and fallback.id must be the two checkpoints, quantized and bf16")
    if pr["repo_type"] not in lora.DATA_REPO_TYPES or "/" not in pr["id"]:
        problems.append("prompts.repo_type must be dataset or model and prompts.id an org/name repo")
    if not eval_job.held(pr["revision"]) and not lora.REV_RE.fullmatch(pr["revision"]):
        problems.append("prompts.revision must be a 40-hex commit hash")
    if not eval_job.held(pr["file"]) and not (eval_job.PATH_RE.fullmatch(pr["file"]) and pr["file"].endswith(".jsonl")
                                              and ".." not in pr["file"].split("/")):
        problems.append("prompts.file must be a .jsonl path in the repo")
    if not eval_job.held(pr["sha256"]) and not SHA256_RE.fullmatch(pr["sha256"]):
        problems.append("prompts.sha256 must be the file's 64-hex sha256")
    if not pr["licence_url"].startswith("https://"):
        problems.append("prompts.licence_url must be https")
    lic = pr["allowed_licences"]
    if not lic or not all(isinstance(x, str) and x.strip() for x in lic):
        problems.append("prompts.allowed_licences must be a non-empty list of licence ids")
    fams = pr["families"]
    if not fams or not all(isinstance(f, str) and re.fullmatch(r"[a-z_]+", f) for f in fams) \
            or len(set(fams)) != len(fams):
        problems.append("prompts.families must name each family once")
    for f in fams:
        if f in UNJUDGED:
            problems.append(f"prompts.families: {f} is refused ({UNJUDGED[f]})")
    if pr["max_prompts"] < 0:
        problems.append("prompts.max_prompts must be 0 (every prompt) or positive")
    if sn["source"] not in eval_job.SNAPSHOT_SOURCES:
        problems.append(f"snapshot.source must be {' or '.join(eval_job.SNAPSHOT_SOURCES)}")
    if (sn["source"] == "repo") != ("prefix" in sn):
        problems.append("snapshot.prefix is required with source repo and refused with urls")
    if "revision" in sn and (sn["source"] != "repo" or not lora.REV_RE.fullmatch(sn["revision"])):
        problems.append("snapshot.revision must be a 40-hex commit hash, with source repo only")
    for k in ("manifest", "vdem_manifest"):
        if not eval_job.PATH_RE.fullmatch(sn[k]) or not sn[k].endswith(".json") or ".." in sn[k].split("/"):
            problems.append(f"snapshot.{k} must be a .json path in evalpack/")
    if te["format"] != "qwen35-it":
        problems.append("teacher.format must be qwen35-it: the teacher is a Qwen3.5 model")
    if te["enums"] not in ("scope", "none"):
        problems.append("teacher.enums must be scope or none")
    if te["thinking"]:
        problems.append("teacher.thinking must be false: training rows close an empty think block")
    for k in ("max_turns", "max_new_tokens", "max_context_tokens", "n_samples", "checkpoint_prompts"):
        if te[k] < 1:
            problems.append(f"teacher.{k} must be positive")
    if te["max_new_tokens"] >= te["max_context_tokens"]:
        problems.append("teacher.max_new_tokens must be below max_context_tokens")
    if not 0 < te["temperature"] <= 2 or not 0 < te["top_p"] <= 1 or te["top_k"] < 0:
        problems.append("teacher.temperature in (0, 2], top_p in (0, 1] and top_k >= 0")
    if te["checkpoint_minutes"] <= 0:
        problems.append("teacher.checkpoint_minutes must be positive")
    c = raw["checkpoint"]
    if c["chunk_minutes"] <= 0 or c["keep_local"] < 1 or "/" not in c["hub_repo"]:
        problems.append("checkpoint.chunk_minutes and keep_local must be positive and hub_repo an org/name repo")
    mem = raw["memory"]
    if min(mem["limit_gib"], mem["kv_bytes_per_token"], mem["state_bytes"], mem["activation_gib"],
           mem["context_gib"]) <= 0:
        problems.append("memory values must be positive")
    if not problems:
        for loader in LOADERS:
            est = memory_estimate(raw, loader)
            if est["total_gib"] > mem["limit_gib"]:
                problems.append(f"the {loader} path's memory estimate {est['total_gib']:.2f} GiB is over "
                                f"memory.limit_gib {mem['limit_gib']}")
    d = raw["dry_run"]
    if min(d.values()) < 1:
        problems.append("dry_run values must be positive")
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


def model_table(cfg: dict, loader: str) -> dict:
    """The checkpoint a loading path reads: [model] for gptq, [fallback] for bnb-nf4."""
    return cfg["model"] if loader == "gptq" else cfg["fallback"]


def memory_estimate(cfg: dict, loader: str) -> dict:
    """GPU bytes at batch 1 and max_context_tokens: the path's weights, the KV cache of the full-attention layers, the
    Gated DeltaNet layers' fixed recurrent and conv states, prefill activations and the CUDA context ([memory] gives
    how each was derived)."""
    mem, te = cfg["memory"], cfg["teacher"]
    parts = {"weights": model_table(cfg, loader)["weight_bytes"],
             "kv_cache": mem["kv_bytes_per_token"] * te["max_context_tokens"],
             "linear_state": mem["state_bytes"],
             "activations": int(mem["activation_gib"] * GIB),
             "context": int(mem["context_gib"] * GIB)}
    total = sum(parts.values())
    return {"loader": loader, "parts": parts, "total": total, "total_gib": total / GIB}


# --- the loading probe -----------------------------------------------------------------------------------------------

def _older(v: str, minimum: str) -> bool:
    from packaging.version import InvalidVersion, Version

    try:
        return Version(v) < Version(minimum)
    except InvalidVersion:
        return True


def probe(cuda: bool, importer=importlib.import_module, version_of=importlib.metadata.version) -> dict:
    """Which loading path this interpreter can take: the first of LOADERS whose packages import at transformers'
    minimum versions on a CUDA device, else None. Every step is a line of evidence (module, version, seconds to
    import, or the exception's type: never its text, which may hold a path)."""
    evidence, chosen = [], None
    if not cuda:
        evidence.append("cuda: no CUDA device")
    for loader in LOADERS:
        ok = cuda
        for module, dist, minimum in NEEDS[loader]:
            t0 = time.monotonic()
            try:
                importer(module)
            except Exception as e:  # noqa: BLE001 - ImportError, or a compiled extension that fails to load
                evidence.append(f"{loader}: import {module} failed ({type(e).__name__})")
                ok = False
                continue
            try:
                v = version_of(dist)
            except Exception:  # noqa: BLE001 - PackageNotFoundError
                evidence.append(f"{loader}: {dist} imports but has no distribution metadata")
                ok = False
                continue
            if _older(v, minimum):
                evidence.append(f"{loader}: {dist} {v} is below transformers' minimum {minimum}")
                ok = False
                continue
            evidence.append(f"{loader}: {dist} {v} imports in {time.monotonic() - t0:.2f} s")
        if ok:
            chosen = loader
            evidence.append(f"{loader}: chosen")
            break
        evidence.append(f"{loader}: unavailable")
    return {"path": chosen, "cuda": cuda, "evidence": evidence}


# --- prompts ---------------------------------------------------------------------------------------------------------

def order_key(seed: int, item_id: str) -> str:
    return hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()


def select_prompts(rows: list[dict], families: list[str], cap: int, seed: int) -> tuple[list[dict], dict[str, int]]:
    """(the prompts in run order, {family: rows not selected}). Rows of `families` only; with `cap`, eval_job's
    stratified sample over family x lang; then ordered by sha256(f"{seed}:{id}"), so a resumed run walks the same
    order and every chunk holds a mix of families."""
    want = set(families)
    keep = [r for r in rows if r.get("family") in want]
    skipped = dict(sorted(Counter(str(r.get("family")) for r in rows if r.get("family") not in want).items()))
    if cap:
        keep = eval_job.stratified_sample(keep, cap, seed, "train")
    return sorted(keep, key=lambda r: (order_key(seed, r["id"]), r["id"])), skipped


def fetch_prompts(cfg: dict, token: str | None) -> Path:
    pr = cfg["prompts"]
    shim = {"items": {"id": pr["id"], "repo_type": pr["repo_type"]}}
    return eval_job.fetch_file(shim, pr["file"], pr["sha256"], pr["revision"], "prompts.file", token)


def dry_prompts(cfg: dict, work: Path) -> tuple[Path, Path, Path, int, Path]:
    """(train file, manifest, V-Dem manifest, snapshot seed, templates dir): training/'s build on its committed
    fixture snapshot, as eval_job's dry run builds its splits, and the Qwen3.5 template fixtures. A checkout only."""
    fx = HERE.parent / "training" / "tests" / "fixtures"
    if not fx.is_dir():
        raise ConfigError("a dry run without --dry-prompts needs a checkout: training/tests/fixtures is not here")
    from clara_train.build import build

    out = work / "dry-prompts"
    build(fx / "manifest.json", out, seed=7, n_train=cfg["dry_run"]["prompts"], n_dev=2, n_held=1,
          vdem_manifest=fx / "vdem" / "manifest.json")
    return out / "train.jsonl", fx / "manifest.json", fx / "vdem" / "manifest.json", 7, fx / "qwen35"


# --- the keep rule and the output rows -------------------------------------------------------------------------------

def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def trajectory_sha256(messages: list[dict]) -> str:
    return hashlib.sha256(canonical(messages).encode()).hexdigest()


def keep_decision(item: dict, row: dict) -> tuple[bool, str]:
    """(kept, why). `row` is a scored trajectory (outcome, total, accuracy, detail). Kept only when the outcome is the
    item's `expect`, accuracy is 1, the reward total is 1.0 and, for abstain and clarify items, the tag's reason is
    the item's own."""
    from clara_train.reward import expected

    want = expected(item)
    if row["outcome"] != want:
        return False, f"outcome {row['outcome']}, expected {want}"
    if row["accuracy"] != 1:
        return False, "accuracy 0"
    if not math.isclose(row["total"], 1.0, rel_tol=0.0, abs_tol=TOTAL_TOL):
        return False, "total below 1"
    reason = (row.get("detail") or {}).get("reason")
    if want == "abstain" and reason != item.get("abstain_reason"):
        return False, "abstain reason"
    if want == "clarify" and reason != item.get("clarify"):
        return False, "clarify reason"
    return True, "kept"


def teacher_row(raw: dict, messages: list[dict], provenance: dict) -> dict:
    """A kept trajectory as a training item: the prompt's train.jsonl row with the teacher's messages and the plan
    they called, `source` teacher, and its provenance. The id is the prompt's with the trajectory digest, so two
    distinct trajectories of one prompt never share one."""
    sha = trajectory_sha256(messages)
    plan = [{"name": c["name"], "arguments": c["arguments"]}
            for m in messages if m["role"] == "assistant" for c in m.get("tool_calls") or []]
    row = dict(raw, id=f"{raw['id']}-teacher-{sha[:12]}", messages=messages, plan=plan, split="train",
               source="teacher")
    row["provenance"] = dict(provenance, prompt_id=raw["id"], prompt_sha256=hashlib.sha256(
        canonical(raw).encode()).hexdigest(), trajectory_sha256=sha)
    return row


PROVENANCE_KEYS = {"kind", "job", "teacher", "loader", "decoding", "sample", "seed", "prompt_id", "prompt_sha256",
                   "trajectory_sha256", "licence_note"}


def row_problems(row: dict, raw: dict) -> list[str]:
    """Why `row` is not a training item of `raw`'s schema carrying its provenance, empty when it is: the prompt row's
    keys plus source and provenance, the same system and user turns, every tool call answered by its own result,
    one final answer, and the plan its calls."""
    p = []
    want = set(raw) | {"source", "provenance"}
    if set(row) != want:
        p.append(f"keys differ from the prompt row's: {sorted(set(row) ^ want)}")
        return p
    if row["source"] != "teacher" or row["split"] != "train":
        p.append("source must be teacher and split train")
    for k in raw:
        if k not in ("id", "messages", "plan", "split") and row[k] != raw[k]:
            p.append(f"{k} differs from the prompt row's")
    msgs = row["messages"]
    if not isinstance(msgs, list) or len(msgs) < 3 or msgs[:2] != raw["messages"][:2]:
        return p + ["messages must open with the prompt's system and user turns"]
    open_calls, calls = [], []
    for m in msgs[2:-1]:
        if m.get("role") == "assistant" and m.get("tool_calls") and m.get("content") == "":
            for c in m["tool_calls"]:
                if set(c) != {"id", "name", "arguments"} or not isinstance(c["arguments"], dict):
                    p.append("a tool call is not {id, name, arguments}")
                open_calls.append(c["id"])
                calls.append({"name": c["name"], "arguments": c["arguments"]})
        elif m.get("role") == "tool":
            if not open_calls or m.get("tool_call_id") != open_calls.pop(0):
                p.append("a tool result answers no open call")
            try:
                json.loads(m["content"])
            except (KeyError, TypeError, ValueError):
                p.append("a tool result is not JSON")
        else:
            p.append(f"an unexpected {m.get('role')} turn before the answer")
    if open_calls:
        p.append("a tool call without a result")
    last = msgs[-1]
    if last.get("role") != "assistant" or last.get("tool_calls") or not str(last.get("content", "")).startswith(
            ("[answer]", "[abstain:", "[clarify:")):
        p.append("the last turn must be the tagged final answer")
    if row["plan"] != calls:
        p.append("plan is not the calls the trajectory made")
    prov = row["provenance"]
    if not isinstance(prov, dict) or set(prov) != PROVENANCE_KEYS:
        p.append("provenance keys differ")
    elif prov["prompt_id"] != raw["id"] or prov["trajectory_sha256"] != trajectory_sha256(msgs) \
            or not row["id"].startswith(raw["id"] + "-teacher-"):
        p.append("provenance does not name this prompt and trajectory")
    elif not (isinstance(prov["teacher"], dict) and prov["teacher"].get("repo") and
              lora.REV_RE.fullmatch(str(prov["teacher"].get("revision"))) or prov["loader"] == "dry"):
        p.append("provenance must name the teacher repo and its 40-hex revision")
    return p


# --- generation ------------------------------------------------------------------------------------------------------

def turn_seed(seed: int, item_id: str, sample: int, turn: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{item_id}:{sample}:{turn}".encode()).digest()[:8], "big") >> 1


class SamplingBackend:
    """A text backend for agent.loop: the format's prompt to raw text, sampled from the loaded teacher. Each call is
    seeded by (seed, prompt, sample, turn). A prompt over max_context_tokens, or a stop request, ends the trajectory
    with empty text (no_action) and says why in `cut`."""

    kind = "text"
    name = "hf-teacher"

    def __init__(self, model, tok, te: dict, device, stop_tokens: tuple[str, ...], label: str, revision: str | None,
                 max_new_tokens: int):
        self.model, self.tok, self.te, self.device = model, tok, te, device
        self.label, self.revision, self.max_new_tokens = label, revision, max_new_tokens
        self.stop_tokens = tuple(stop_tokens)
        self.sample = 0
        self.cut: str | None = None
        self.gen_tokens = self.prompt_tokens = 0
        self.gen_seconds = 0.0
        self._eos: list[int] | None = None
        self._stop_crit = None

    def admit(self, item: dict) -> None:
        if item.get("private"):
            raise PrivatePrompts(f"{item['id']}: a private prompt")

    def eos_ids(self) -> list[int]:
        if self._eos is None:
            unk = getattr(self.tok, "unk_token_id", None)
            raw = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
            eos = [] if raw is None else [raw] if isinstance(raw, int) else [int(x) for x in raw]
            for t in self.stop_tokens:
                i = self.tok.convert_tokens_to_ids(t)
                if not isinstance(i, int) or isinstance(i, bool) or (unk is not None and i == unk):
                    raise ConfigError(f"stop token {t!r} maps to unk")
                if i not in eos:
                    eos.append(i)
            self._eos = eos
        return self._eos

    def stopping(self):
        if self._stop_crit is None:
            from transformers import StoppingCriteria, StoppingCriteriaList

            class _Stop(StoppingCriteria):
                def __call__(self, input_ids, scores, **kw):
                    return torch.full((input_ids.shape[0],), bool(STOP), dtype=torch.bool, device=input_ids.device)

            self._stop_crit = StoppingCriteriaList([_Stop()])
        return self._stop_crit

    def generate(self, item: dict, prompt, turn: int) -> str:
        if STOP:
            self.cut = "stopped"
            return ""
        ids = self.tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids
        if ids.shape[1] + self.max_new_tokens > self.te["max_context_tokens"]:
            self.cut = "context"
            return ""
        s = turn_seed(self.te["seed"], item["id"], self.sample, turn)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
        ids = ids.to(self.device)
        pad = getattr(self.tok, "pad_token_id", None)
        t0 = time.monotonic()
        with torch.no_grad():
            out = self.model.generate(ids, do_sample=True, temperature=float(self.te["temperature"]),
                                      top_p=float(self.te["top_p"]), top_k=int(self.te["top_k"]),
                                      max_new_tokens=self.max_new_tokens, eos_token_id=self.eos_ids(),
                                      pad_token_id=pad if pad is not None else self.eos_ids()[0],
                                      stopping_criteria=self.stopping())
        self.gen_seconds += time.monotonic() - t0
        new = out[0, ids.shape[1]:]
        self.gen_tokens += int(new.shape[0])
        self.prompt_tokens += int(ids.shape[1])
        if STOP:
            self.cut = "stopped"
            return ""
        return self.tok.decode(new, skip_special_tokens=False)

    def decoding(self) -> dict:
        te = self.te
        return {"do_sample": True, "temperature": te["temperature"], "top_p": te["top_p"], "top_k": te["top_k"],
                "max_new_tokens": self.max_new_tokens, "max_context_tokens": te["max_context_tokens"],
                "thinking": te["thinking"], "stop_tokens": list(self.stop_tokens)}

    def record(self) -> dict:
        return {"backend": self.name, "model_id": self.label, "model_revision": self.revision, "adapter_sha256": None,
                "decoding": self.decoding()}


class OracleBackend(SamplingBackend):
    """Dry runs only: each prompt's own gold turns, as agent.systems writes them for the format, through the same
    loop, so the keep path runs end to end on a CPU. Never data."""

    name = "oracle (dry run)"

    def __init__(self, turns: dict, te: dict, max_new_tokens: int):
        super().__init__(None, None, te, torch.device("cpu"), (), "oracle (dry run)", None, max_new_tokens)
        self.turns = turns

    def generate(self, item: dict, prompt, turn: int) -> str:
        if STOP:
            self.cut = "stopped"
            return ""
        got = self.turns.get(item["id"], [])
        return got[turn] if turn < len(got) else ""


def dry_model(cfg: dict):
    """A tiny random Qwen3.5 text model in the pinned config.json's layer pattern (3 Gated DeltaNet layers per full
    attention layer, gated attention output, partial rotary), sized by [dry_run], over eval_job.DryTokenizer's ids."""
    from transformers import AutoModelForCausalLM, Qwen3_5Config

    d = cfg["dry_run"]
    n = d["num_hidden_layers"]
    tok = eval_job.DryTokenizer
    text = {"vocab_size": 300, "hidden_size": d["hidden_size"], "intermediate_size": d["intermediate_size"],
            "num_hidden_layers": n, "layer_types": ["full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                                                    for i in range(n)],
            "num_attention_heads": d["num_attention_heads"], "num_key_value_heads": d["num_key_value_heads"],
            "head_dim": d["head_dim"], "linear_num_key_heads": d["linear_num_key_heads"],
            "linear_num_value_heads": d["linear_num_value_heads"], "linear_key_head_dim": d["linear_key_head_dim"],
            "linear_value_head_dim": d["linear_value_head_dim"], "linear_conv_kernel_dim": 4, "attn_output_gate": True,
            "max_position_embeddings": 32768, "eos_token_id": tok.eos_token_id, "pad_token_id": tok.pad_token_id,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                                "mrope_interleaved": True, "mrope_section": [1, 1, 0]}}
    vision = {"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2,
              "out_hidden_size": d["hidden_size"], "patch_size": 4, "spatial_merge_size": 2, "temporal_patch_size": 2,
              "num_position_embeddings": 16}
    torch.manual_seed(cfg["teacher"]["seed"])
    m = AutoModelForCausalLM.from_config(Qwen3_5Config(text_config=text, vision_config=vision,
                                                       tie_word_embeddings=False))
    m.generation_config.eos_token_id = tok.eos_token_id
    m.generation_config.pad_token_id = tok.pad_token_id
    return m.eval()


def load_teacher(cfg: dict, loader: str, token: str | None, device) -> tuple[object, object, str, str]:
    """(model, tokenizer, snapshot dir, load line) for a probed path: the pinned checkpoint's MODEL_FILES over HTTP
    under page-cache drops, its text model straight to the GPU, GPTQ kernels or NF4 quantization at load."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    m = model_table(cfg, loader)
    mcfg = dict(cfg, model=m)
    kw = {"dtype": torch.bfloat16, "attn_implementation": m["attn_implementation"],
          "device_map": {"": device.index if device.index is not None else torch.cuda.current_device()}}
    if loader == "bnb-nf4":
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=cfg["fallback"]["double_quant"],
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    with lora.model_dropper(mcfg, token) as drop:
        snap = lora.download_model(mcfg, token)
        tok = AutoTokenizer.from_pretrained(snap)
        model = AutoModelForCausalLM.from_pretrained(snap, **kw)
    if type(model).__name__ != "Qwen3_5ForCausalLM":
        raise ConfigError(f"the teacher loaded as {type(model).__name__}, not the Qwen3.5 text model")
    line = (f"teacher: {m['id']} at {m['revision'][:12]} over HTTP, {drop.dropped} page-cache drops, loaded ({loader}; "
            f"linear attention on {lora.linear_attention_path(model.config)})")
    return model.eval(), tok, snap, line


# --- the job ---------------------------------------------------------------------------------------------------------

class TeacherUploads(eval_job.Uploads):
    def status_line(self) -> str:
        return "teacher" + super().status_line()[len("eval"):]


def import_harness(root: Path, prov: dict) -> SimpleNamespace:
    """eval_job's harness, plus the loop, scoring, env and scripted systems this job runs, all from `root`."""
    h = eval_job.import_harness(root, prov)
    from agent import env as env_mod
    from agent import loop, scoring, systems
    from clara_train import reward

    for mod in (env_mod, loop, scoring, systems, reward):
        if not Path(mod.__file__).resolve().is_relative_to(root.resolve()):
            raise ConfigError(f"harness module {mod.__name__} imported from outside the evalpack")
    h.env_mod, h.loop, h.scoring, h.systems, h.reward = env_mod, loop, scoring, systems, reward
    return h


def fingerprint(cfg: dict, dry: bool, pack: dict, prompts: dict, loader: str, backend: str) -> str:
    """Everything that shapes a kept row: the config but [checkpoint] and the snapshot's transport, the harness code,
    the prompt set, the loading path and the backend."""
    body = {k: v for k, v in cfg.items() if not k.startswith("_") and k != "checkpoint"}
    body["snapshot"] = {**{k: v for k, v in body["snapshot"].items() if k not in ("prefix", "revision")},
                        "source": "urls"}
    body.update(dry=dry, evalpack=pack.get("sha256"), loader=loader, backend=backend,
                prompt_set={k: prompts[k] for k in ("file_sha256", "ids_sha256", "n")})
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def summarise(done: list[dict], kept: list[dict], seconds: float, tokens: int) -> dict:
    fam: dict[str, dict] = {}
    why: Counter = Counter()
    outcomes: Counter = Counter()
    n_traj = 0
    for r in done:
        f = fam.setdefault(r["family"], {"prompts": 0, "trajectories": 0, "kept": 0, "kept_distinct": 0,
                                         "prompts_with_a_kept": 0})
        f["prompts"] += 1
        f["trajectories"] += len(r["samples"])
        f["kept"] += sum(s["kept"] for s in r["samples"])
        f["kept_distinct"] += len(r["kept"])
        f["prompts_with_a_kept"] += bool(r["kept"])
        n_traj += len(r["samples"])
        for s in r["samples"]:
            why[s["why"]] += 1
            outcomes[s["outcome"]] += 1
    for f in fam.values():
        f["kept_share"] = f["kept"] / f["trajectories"] if f["trajectories"] else 0.0
    tot = {"prompts": len(done), "trajectories": n_traj, "kept": sum(f["kept"] for f in fam.values()),
           "kept_distinct": len(kept)}
    return {"families": dict(sorted(fam.items())), "total": tot, "drop_reasons": dict(sorted(why.items())),
            "outcomes": dict(sorted(outcomes.items())), "generated_tokens": tokens,
            "generation_seconds": round(seconds, 3),
            "tokens_per_second": round(tokens / seconds, 3) if seconds else None,
            "seconds_per_trajectory": round(seconds / n_traj, 3) if n_traj else None,
            "kept_sha256": [r["provenance"]["trajectory_sha256"] for r in kept]}


def dumps_rows(rows: list[dict]) -> str:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)


def run_job(args, cfg: dict, vault: Vault, store, token: str | None, hb, t_start: float, found: dict) -> int:
    dry, te, job = args.dry_run, cfg["teacher"], cfg["job"]["name"]
    prefix = f"runs/{job}/"
    out = vault.out
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not dry else "cpu")
    loader = "dry" if dry else found["path"]
    backend_kind = args.dry_backend if dry else "model"

    hb.update(phase="setup")
    root, pack = eval_job.harness_root(dry)
    h = import_harness(root, pack)
    if why := eval_job.template_key_problem(h, te["format"], te["template_key"]):
        raise ConfigError(why)
    stops = eval_job.format_stops(h, te["format"])
    work = vault.scratch

    hb.update(phase="download")
    allowed = set(cfg["prompts"]["allowed_licences"])
    if dry:
        allowed |= {"synthetic"}
        if args.dry_prompts is not None:
            fx = HERE.parent / "training" / "tests" / "fixtures"
            pfile, manifest_p, vdem_p, snap_seed, templates_dir = (args.dry_prompts, fx / "manifest.json",
                                                                   fx / "vdem" / "manifest.json",
                                                                   args.dry_snapshot_seed, fx / "qwen35")
        else:
            pfile, manifest_p, vdem_p, snap_seed, templates_dir = dry_prompts(cfg, work)
    else:
        pfile, templates_dir = fetch_prompts(cfg, token), None
    try:
        n_rows = eval_job.check_rows(pfile, "train", allowed)
    except eval_job.PrivateItems as e:
        raise PrivatePrompts(str(e)) from None
    raw_rows = [json.loads(ln) for ln in Path(pfile).read_text(encoding="utf-8").splitlines() if ln.strip()]
    _, items = h.items.load(pfile)
    pr = cfg["prompts"]
    chosen, skipped = select_prompts(items, pr["families"], pr["max_prompts"], pr["sample_seed"])
    if not chosen:
        raise ConfigError("no prompt of prompts.families in the prompt file")
    raw_by_id = {r["id"]: r for r in raw_rows}
    ids = [it["id"] for it in chosen]
    prompts = {"file": Path(pfile).name if dry else pr["file"], "revision": None if dry else pr["revision"],
               "file_sha256": hub.sha256_file(pfile), "rows_in_file": n_rows, "n": len(chosen),
               "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
               "families": dict(sorted(Counter(it["family"] for it in chosen).items())), "not_selected": skipped}
    say(f"teacher: {len(chosen)} of {n_rows} train prompts over {len(prompts['families'])} families"
        + (f"; not selected: {', '.join(f'{f} {n}' for f, n in skipped.items())}" if skipped else ""))
    if not dry:
        shim = {"snapshot": cfg["snapshot"], "items": {"id": pr["id"], "repo_type": pr["repo_type"],
                                                       "revision": pr["revision"]}}
        cache = Path(os.environ.get("CLARA_CACHE") or Path.home() / ".cache" / "clara") / "teacher" / job
        manifest_p, vdem_p = eval_job.restore_snapshot(shim, h, token, cache)
        snap_seed = cfg["snapshot"]["seed"]
    verticals = h.env_mod.verticals_for(chosen, None)
    env = h.Env.training(manifest_p, snap_seed, vdem_p, verticals=verticals)
    env.check(chosen)
    say(f"teacher: snapshot roots match; verticals {', '.join(verticals) or 'none'}")

    fp = fingerprint(cfg, dry, pack, prompts, loader, backend_kind)
    listing = lora.hub_names(store)
    record = lora.load_record(vault, store, prefix, listing)
    if record is not None and record.get("fingerprint") != fp:
        raise Fingerprint("the run record was written under another config, code, prompt set or loading path")
    if record is None:
        record = {"version": 1, "kind": "teacher", "job": job, "fingerprint": fp, "checkpoints": {},
                  "conditions": {COND: {"n_done": 0, "complete": False}}, "sessions": []}
    tm = model_table(cfg, loader) if not dry else None
    record.update({"config": {"file": cfg["_name"], "sha256": cfg["_sha256"]}, "code": lora.code_identity(),
                   "evalpack": pack, "prompts": prompts, "probe": found, "loader": loader,
                   "memory_estimate": memory_estimate(cfg, loader) if not dry else None,
                   "model": {k: tm[k] for k in ("id", "revision", "url", "licence", "licence_url", "quantization")}
                   if tm else {"id": f"tiny random Qwen3.5 (dry run, {backend_kind})"},
                   "snapshot": env.roots(), "verticals": list(verticals),
                   "licences": sorted({x for it in chosen for x in it["licences"]})})
    cp = {"n": 0, "total_s": 0.0, "max_s": 0.0}
    session = {"started_utc": lora.utc(), "command": " ".join(sys.argv), "resumed_at": None, "exit": None,
               "checkpoints": cp, "upload_failed": None}
    record["sessions"].append(session)
    st = record["conditions"][COND]
    up = TeacherUploads(store, prefix, record, vault=vault,
                        on_hub={n[len(prefix):] for n in listing if n.startswith(prefix)})
    hb.uploads = up

    def write_record() -> Path:
        with up.lock:
            text = up.text = json.dumps(record, indent=1, sort_keys=True) + "\n"
        return vault.write_text(RECORD, text)

    up.on_reseal = write_record

    def finish(rc: int, wait: float, outputs: tuple[Path, ...] = ()) -> int:
        hb.update(phase="upload")
        retry = rc != SIGNAL_EXIT
        ok = up.drain(wait)
        up.close()
        ok = all([up.upload_now(p, retry, reseal=True) for p in [*up.take_deferred(), *outputs]]) and ok
        if not ok and rc in (0, CHUNK_EXIT):
            rc = HUB_EXIT
        session.update({"exit": rc, "ended_utc": lora.utc(), "upload_failed": up.failed or up.held,
                        "upload_skipped": list(up.skipped)})
        if not up.upload_now(write_record(), retry) and rc in (0, CHUNK_EXIT):
            rc = HUB_EXIT
            session["exit"] = rc
            write_record()
        if rc == HUB_EXIT:
            say(f"teacher: not every file reached the checkpoint repo ({up.failed or up.held or 'see above'}); the "
                "local copies stand; rerun the same command to resume and upload them (refuse:teacher-upload)",
                err=True)
        return rc

    def fetched(name: str) -> Path | None:
        ent, local = record["checkpoints"].get(name), out / name
        if local.exists() and lora.verified(local, ent) is None:
            return local
        if prefix + name in listing:
            got = out / f"fetched-{name}"
            if lora.fetch(store, prefix + name, got, vault.scratch) and lora.verified(got, ent) is None:
                os.replace(got, local)
                return local
            got.unlink(missing_ok=True)
        return None

    def done_rows() -> list[dict]:
        """Finished prompts from the parts the record lists, in order, each held to its recorded sha256; the first
        missing or mismatched part ends the list and its prompts run again."""
        rows: list[dict] = []
        for name, ent in sorted(record["checkpoints"].items(), key=lambda kv: kv[1]["items"][1]):
            if ent["items"][0] != len(rows):
                break
            path = fetched(name)
            if path is None:
                say(f"teacher: {name} missing or not matching the record; its prompts run again")
                break
            got = [json.loads(ln) for ln in vault.read_text(path).splitlines() if ln.strip()]
            if len(got) != ent["items"][1] - ent["items"][0]:
                raise Fingerprint(f"{name} holds another number of rows than the record")
            rows += got
        if [r["id"] for r in rows] != ids[:len(rows)]:
            raise Fingerprint("the progress parts hold other prompts than this prompt set")
        return rows

    def write_part(start: int, rows: list[dict]) -> None:
        if not rows:
            return
        t0 = time.monotonic()
        hb.update(phase="checkpoint")
        end = start + len(rows)
        path = vault.write_text(f"part-{COND}-{end:06d}.age", dumps_rows(rows))
        with up.lock:
            record["checkpoints"][path.name] = {"step": end, "condition": COND, "items": [start, end],
                                                "sha256": hub.sha256_file(path), "bytes": path.stat().st_size,
                                                "status": "local-only", "written_utc": lora.utc()}
        st["n_done"] = end
        write_record()
        up.put(path)
        dt = time.monotonic() - t0
        cp.update(n=cp["n"] + 1, total_s=round(cp["total_s"] + dt, 3), max_s=round(max(cp["max_s"], dt), 3))
        hb.update(phase="eval")

    for name, ent in sorted(record["checkpoints"].items(), key=lambda kv: kv[1].get("written_utc", "")):
        if ent.get("status") == "local-only" and (out / name).exists() and lora.verified(out / name, ent) is None:
            up.put(out / name, quick="upload_skipped" in ent)

    done = done_rows()
    if done and record["sessions"][:-1]:
        session["resumed_at"] = {"prompt": len(done)}
        say(f"teacher: resuming at prompt {len(done) + 1} of {len(chosen)}")
    st.update(n_done=len(done), complete=False)

    fmt = None
    backend = None
    if len(done) < len(chosen):
        hb.update(phase="load")
        if dry and backend_kind == "model":
            model, tok, line = dry_model(cfg), eval_job.DryTokenizer(), "teacher: tiny random Qwen3.5 (dry run)"
        elif not dry:
            model, tok, snap, line = load_teacher(cfg, loader, token, device)
            templates_dir = eval_job.model_templates(snap, te["template_key"], work)
        say(line if backend_kind == "model" else "teacher: oracle backend (dry run): the prompts' own gold turns")
        fmt = h.run.make_format(te["format"], env, templates_dir, te["template_key"], te["enums"])
        max_new = cfg["dry_run"]["max_new_tokens"] if dry else te["max_new_tokens"]
        if backend_kind == "oracle":
            backend = OracleBackend({it["id"]: h.systems.oracle_turns(it, fmt) for it in chosen}, te, max_new)
        else:
            backend = SamplingBackend(model, tok, te, device, stops, model_table(cfg, loader)["id"] if not dry
                                      else "tiny random Qwen3.5 (dry run)",
                                      None if dry else model_table(cfg, loader)["revision"], max_new)
        record["decoding"] = backend.decoding()
        record["format"] = fmt.record()
        for it in chosen:
            backend.admit(it)
    executor = env.executor()
    tm_prov = {"repo": tm["id"], "revision": tm["revision"], "licence": tm["licence_name"],
               "licence_url": tm["licence_url"], "quantization": tm["quantization"]} if tm else \
        {"repo": None, "revision": None, "licence": None, "licence_url": None, "quantization": None}
    pending, start, t_part = [], len(done), time.monotonic()
    gen_s0 = float(record.get("generation_seconds", 0.0))
    gen_t0 = int(record.get("generated_tokens", 0))
    n_traj = sum(len(r["samples"]) for r in done)

    def account() -> None:
        if backend is not None:
            record["generation_seconds"] = round(gen_s0 + backend.gen_seconds, 3)
            record["generated_tokens"] = gen_t0 + backend.gen_tokens

    hb.update(phase="eval", step=n_traj)
    for it in chosen[len(done):]:
        if up.failed:
            account()
            write_part(start, pending)
            say(f"teacher: stopped after prompt {len(done)}: an upload failed", err=True)
            return finish(HUB_EXIT, args.upload_wait)
        if STOP:
            account()
            write_part(start, pending)
            say(f"teacher: stopped after prompt {len(done)}; rerun the same command to resume (refuse:stopped)",
                err=True)
            return finish(SIGNAL_EXIT, 50.0 - (time.monotonic() - (STOP.at or time.monotonic())))
        raw = raw_by_id[it["id"]]
        samples, kept, seen = [], [], set()
        for k in range(te["n_samples"]):
            backend.sample, backend.cut = k, None
            executor.begin_trajectory()
            t0 = time.monotonic()
            tok0 = backend.gen_tokens
            t = h.loop.run_item(it, backend, fmt, executor, env.schemas, max_turns=te["max_turns"])
            if backend.cut == "stopped":
                break
            s = h.scoring.score(it, t["completion"], executor)
            scored = {"outcome": t["outcome"], "total": s["total"], "accuracy": s["accuracy"], "detail": s["detail"]}
            ok, why = keep_decision(it, scored)
            if backend.cut == "context":
                ok, why = False, "over max_context_tokens"
            sha = trajectory_sha256(t["messages"])
            row = None
            if ok:
                row = teacher_row(raw, t["messages"], {
                    "kind": "teacher", "job": job, "teacher": tm_prov, "loader": loader,
                    "decoding": backend.decoding(), "sample": k, "seed": te["seed"],
                    "licence_note": "trajectory sampled from an Apache-2.0 open-weights model run by this job "
                                    "(data rule 2); item text under the prompt row's licences"})
                try:
                    h.q35.render(row, fmt.tool_schemas, fmt.template, fmt.tools)
                except h.q35.TemplateRefusal:
                    ok, why, row = False, "the qwen35-it template refuses it", None
            if ok and sha in seen:
                ok, why = True, "kept, repeat of a kept trajectory"
            elif ok:
                seen.add(sha)
                kept.append(row)
            samples.append({"sample": k, "outcome": t["outcome"], "n_turns": t["n_turns"], "total": s["total"],
                            "accuracy": s["accuracy"], "kept": ok, "why": why, "sha256": sha,
                            "gen_tokens": backend.gen_tokens - tok0, "seconds": round(time.monotonic() - t0, 3)})
            n_traj += 1
        if STOP and len(samples) < te["n_samples"]:
            account()
            write_part(start, pending)
            say(f"teacher: stopped in prompt {len(done) + 1}; it runs again on resume (refuse:stopped)", err=True)
            return finish(SIGNAL_EXIT, 50.0 - (time.monotonic() - (STOP.at or time.monotonic())))
        prow = {"id": it["id"], "family": it["family"], "lang": it["lang"], "expect": h.reward.expected(it),
                "samples": samples, "kept": kept}
        done.append(prow)
        pending.append(prow)
        account()
        rate = backend.gen_tokens / backend.gen_seconds if backend.gen_seconds else None
        hb.update(phase="eval", step=n_traj, tok_s=rate)
        if len(done) == 1 or len(done) % 10 == 0 or len(done) == len(chosen):
            say(f"teacher: prompt {len(done)}/{len(chosen)} {it['family']} kept {sum(s['kept'] for s in samples)}"
                f"/{len(samples)}")
        if args.kill_after_prompts == len(done):
            os.kill(os.getpid(), signal.SIGTERM)
        if args.throttle:
            time.sleep(args.throttle)
        chunk_over = time.monotonic() - t_start >= args.max_minutes * 60
        if chunk_over or len(pending) >= te["checkpoint_prompts"] or \
                time.monotonic() - t_part >= te["checkpoint_minutes"] * 60:
            write_part(start, pending)
            start, pending, t_part = len(done), [], time.monotonic()
            if chunk_over and len(done) < len(chosen):
                say(f"teacher: chunk of {args.max_minutes:g} min done at prompt {len(done)}; rerun the same command "
                    "to continue")
                return finish(CHUNK_EXIT, args.upload_wait)
    write_part(start, pending)

    hb.update(phase="report")
    kept_rows = [r for p in done for r in p["kept"]]
    for r in kept_rows:
        if problems := row_problems(r, raw_by_id[r["provenance"]["prompt_id"]]):
            raise ConfigError(f"a kept row is not a training item: {problems[0]}")
    summary = summarise(done, kept_rows, float(record.get("generation_seconds", 0.0)),
                        int(record.get("generated_tokens", 0)))
    summary.update(job=job, loader=loader, model=record["model"], prompts=prompts, probe=found)
    hb.update(phase="encrypt")
    kp = vault.write_text(KEPT, dumps_rows(kept_rows))
    sp = vault.write_text(SUMMARY, json.dumps(summary, indent=1, sort_keys=True) + "\n")
    labels = {"licences": record["licences"], "licence": eval_job.SHARE_ALIKE
              if eval_job.SHARE_ALIKE in record["licences"] else record["licences"][0]}
    record["outputs"] = [{"path": p.name, "sha256": hub.sha256_file(p), **labels} for p in (kp, sp)]
    st.update(complete=True, n_done=len(done))
    tot = summary["total"]
    say(f"teacher: done, {tot['prompts']} prompts, {tot['trajectories']} trajectories, {tot['kept_distinct']} kept "
        f"({tot['kept']} perfect); kept.jsonl.age written")
    return finish(0, args.upload_wait, (kp, sp))


def parser() -> argparse.ArgumentParser:
    """The job's arguments; run.sh's lora stage passes its own (--max-minutes, --resume-from, --hub, --throttle,
    --kill-at-step) through lora_smoke.py."""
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
    ap.add_argument("--throttle", type=float, default=0.0, help="sleep per prompt, for kill drills")
    # --kill-at-step: run.sh's dry `all` drill passes it to whichever job the lora stage runs.
    ap.add_argument("--kill-after-prompts", "--kill-at-step", dest="kill_after_prompts", type=int, default=None,
                    help="SIGTERM ourselves after the N-th prompt")
    ap.add_argument("--dry-prompts", type=Path, default=None, help="dry run: a train.jsonl of fixture items")
    ap.add_argument("--dry-snapshot-seed", type=int, default=7)
    ap.add_argument("--dry-backend", choices=DRY_BACKENDS, default="model",
                    help="dry run: the tiny random model, or the prompts' own gold turns")
    ap.add_argument("--dry-steps", type=int, default=None, help=argparse.SUPPRESS)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = parser()
    args = ap.parse_args(argv)
    if not args.dry_run and (args.dry_prompts is not None or args.dry_backend != "model"):
        ap.error("--dry-prompts and --dry-backend are dry-run options")
    if args.dry_steps is not None:
        ap.error("--dry-steps is lora.py's; the teacher job has no steps to shorten")

    STOP.install()
    lora.quiet_libraries()
    try:
        cfg = load_config(args.config, args.dry_run)
    except ConfigError as e:
        say(f"teacher: {e} (refuse:teacher-config)", err=True)
        return CONFIG_EXIT
    found = probe(torch.cuda.is_available())
    for ln in found["evidence"]:
        say(f"teacher: probe {ln}")
    if not args.dry_run and found["path"] is None:
        say("teacher: no loading path on this node: " + "; ".join(found["evidence"]) + " (refuse:teacher-loader)",
            err=True)
        return REFUSED
    model = model_table(cfg, found["path"] or "gptq")
    try:
        token = hub.take_token(model["token_env"])
    except hub.MalformedToken as e:
        say(f"teacher: {e} (refuse:lora-token)", err=True)
        return REFUSED
    if token:
        lora._SECRETS.append(token)
    if not args.dry_run:
        gate.consume_token("teacher")
        import precheck

        rc, msg = precheck.check(model, token, write_repo=cfg["checkpoint"]["hub_repo"])
        say(msg, err=bool(rc))
        if rc:
            return rc
        if why := lora.bound_recipient_problem(cfg):
            say(f"teacher: {why} (refuse:lora-bound-key)", err=True)
            return KEY_EXIT
        gpu = lora.gpu_total_bytes(torch.device("cuda"))
        est = memory_estimate(cfg, found["path"])
        if gpu is not None and est["total"] > gpu - lora.GATE_HEADROOM:
            say(f"teacher: the {found['path']} estimate {est['total_gib']:.2f} GiB does not fit this GPU's "
                f"{gpu / GIB:.2f} GiB less 2 GiB (refuse:memory)", err=True)
            return CONFIG_EXIT
    else:
        say("teacher: precheck skipped (dry run: tiny random model, fixture prompts, nothing downloaded)")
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
        say("teacher: the job keys did not load (crypto.py check) (refuse:lora-keys)", err=True)
        return KEY_EXIT
    try:
        store = lora.open_store(args, cfg, token)
        with eval_job.EvalHeartbeat("teacher", args.heartbeat_interval) as hb:
            return run_job(args, cfg, vault, store, token, hb, t_start, found)
    except PrivatePrompts as e:
        say(f"teacher: {e} (refuse:teacher-private)", err=True)
        return REFUSED
    except Fingerprint as e:
        say(f"teacher: {e}; move the output dir aside to start over (refuse:teacher-fingerprint)", err=True)
        return CONFIG_EXIT
    except ConfigError as e:
        say(f"teacher: {e} (refuse:teacher-config)", err=True)
        return CONFIG_EXIT
    except Exception as e:  # noqa: BLE001 - the text may quote a prompt or a request; it goes encrypted
        if type(e).__name__ in ("ItemError", "PrivacyError", "LicenceError", "SnapshotError", "TemplateFileError"):
            say(f"teacher: the harness refused the prompts or snapshot ({type(e).__name__}) (refuse:teacher-config)",
                err=True)
            code = CONFIG_EXIT
        else:
            code = 1
        try:
            vault.write_text("crash.txt.age", lora.mask("".join(traceback.format_exception(e))))
            if code == 1:
                say(f"teacher: crashed ({type(e).__name__}); traceback in crash.txt.age (refuse:teacher-crash)",
                    err=True)
        except Exception:  # noqa: BLE001
            if code == 1:
                say(f"teacher: crashed ({type(e).__name__}) (refuse:teacher-crash)", err=True)
        return code
    finally:
        vault.close()


if __name__ == "__main__":
    sys.exit(main())
