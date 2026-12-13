"""Governance eval job for the BELLA II A100 (bella/jobs/eval-*.toml): the agent harness of evals/agent/ with its hf
backend over the pinned base model, optionally with an SFT job's LoRA adapter, on training/'s held-out splits.

    bash bella/run.sh lora --config bella/jobs/eval-gemma-4-e4b-gov.toml --max-minutes 270 --assistant-disabled-confirmed
    python bella/eval_job.py --config bella/jobs/eval-gemma-4-e4b-gov.toml --dry-run --out DIR   # CPU drill

run.sh's lora stage runs lora_smoke.py, which hands a config with an [eval] section here instead of to lora.py, so the
stage token, the HF token pipe, the launch receipt and the launcher are lora's. The harness is imported from the
bundle's evalpack/ (manifest.py), held to BUNDLE.json's record (gate.evalpack_problems) before the first import; a
development checkout imports the repo's own trees, for dry runs only.

A real run, in order: stage token, hub precheck, bound job key; the item files from the private checkpoint repo at the
pinned revision, each held to its sha256, every row checked (a held-out split of its own name, licences on the
allowlist, never `private`), and with a k-shot condition the [items.shots] train file at its own revision, held and
row-checked the same way (split train); the snapshot restored from its manifest's pinned URLs (or the repo) into the
local cache, each file written only when its bytes hash to the pin, and the items' roots held to it; the model files
over HTTP under lora.py's page-cache drops and the weights straight to the GPU; the chat template (gemma4-it or
qwen35-it) from the model's own files, held to training/'s pins (sources/gemma4_it.json, sources/qwen35.json); a
qwen35-it run stops generation on the template's turn end, `<|im_end|>`, as well as on the model's eos. Each k-shot
condition's in-context shots are drawn by agent.shots.select from the pool against every evaluated item (no shared
id, params or cell), seeded by [eval] seed, and go into the run record and the fingerprint; pool rows of a family the
eval does not score are dropped first and counted in the record. The conditions then run in order. The adapter,
needed by the first condition that names it, is the SFT run's checkpoint runs/<run>/step-<step>.age, held to [adapter]
sha256 as ciphertext, decrypted with this job's key into the job's tmpfs scratch, loaded, and wiped there at once; its
tensors go to the GPU only.
When no later condition runs the base without it, the adapter is merged into the base weights (merge_and_unload)
and generation runs the plain model; the record and the fingerprint say so.
With [adapter.grpo] (a GRPO run of grpo_job.py on that SFT checkpoint) every adapter condition runs the GRPO policy:
the GRPO checkpoint, runs/<grpo run>/step-<step>.age, is fetched, held to its sha256 as ciphertext and decrypted
before the fingerprint is taken, since its run, step and both digests are part of it; the SFT adapter is then merged
whatever merges_adapter says, and the GRPO tensors go into one new LoRA of the GRPO config's [lora] shape, its exact
parameter set, merged in turn. A condition without the adapter after an adapter condition is refused: the base it
would run is the SFT-merged one. A job without [adapter.grpo] fingerprints exactly as before.

Every output is age-encrypted under $CLARA_OUT/lora/<job>/ (launch_receipt.py reads the record there): progress
parts every [eval] checkpoint_items items or checkpoint_minutes (part-<condition>-<NNNNNN>.age, the harness's
transcript rows since the condition's previous part), the run record (record.json.age), a per-item log
(log.jsonl.age), then per finished condition its transcript file as agent.run writes it
(transcript-<condition>.jsonl.age: a meta line, one row per item), and when all are done REPORT.md.age and
summary.json.age (agent.report). Parts and transcripts are uploaded to [checkpoint] hub_repo under runs/<job>/ by one
background thread (Uploads), one at a time, so generation never waits on the hub; after each the same thread uploads
the run record, listing only what the hub holds, so a kill with no handler resumes from the hub. The report, the
summary and the full record are uploaded from the main thread at the end, after the queue has drained. A file that
fails its attempts with a transient error stays first in the queue and is tried again when the next file is put and at
the end, while the eval goes on. A part that fails that second pass too is skipped (local-only in the record, with
upload_skipped) and the files behind it go ahead; a transcript is handed to the end, where it and the report and
summary, if still refused, are encrypted again (new bytes) and tried once more. A file still not on the hub after
that, the record after the end's drain, or one refused outright (401, 403, 404, a full repo, a hub.py refusal), ends
the job with exit 12; the local copies stand and a rerun uploads them first (a part skipped before gets one attempt).
A kill resumes: finished conditions are skipped untouched, the running one restarts after its last part whose ciphertext
matches the record (local copy first, then the hub). A condition in progress whose attn_implementation changed since
its parts were written restarts alone from its first item (restart_changed); a finished one that changed is refused.
Greedy decoding makes a recomputed item the same item. After each item the CUDA caching allocator is emptied and the
condition's peak allocation goes into the record (max_memory_allocated); an OutOfMemoryError's crash line names the
condition, item, turn, prompt token count and peak allocation, in numbers only. Exits:
0 done, 75 chunk over (rerun), 143 signal (rerun), 12 an upload failed (rerun).

--dry-run: the tiny random Gemma-2 of lora.py's dry runs with hashed-word tokens, items built by training/ from its
committed test fixture snapshot (2 per held-out split) unless --dry-items names a directory of <split>.jsonl files, a
random adapter written here for the SFT config's dry shape unless --dry-adapter names one, and the build's train.jsonl
beside the item files as the shot pool unless --dry-shots names one. Nothing is downloaded. --kill-after-items N sends
SIGTERM to itself after the N-th item of the run.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import io
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
import tomllib
import traceback
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

# Before any bella import: no bytecode beside the unpacked bundle (preflight.py --after-wipe).
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "jobs"))

import torch  # noqa: E402

import gate  # noqa: E402
import hub  # noqa: E402
import lora  # noqa: E402
from crypto import CryptoError, StopFlag, Vault, wipe_file  # noqa: E402
from heartbeat import INTERVAL, Heartbeat  # noqa: E402

LONG_JOB = True
HEARTBEAT = True

CHUNK_EXIT, SIGNAL_EXIT, REFUSED, CONFIG_EXIT, KEY_EXIT, HUB_EXIT = 75, 143, 5, 2, 8, 12
STOP = StopFlag()
say = lora.say
TODO = lora.TODO
SHA256_RE = lora.SHA256_RE
NAME_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,47}", re.ASCII)
PATH_RE = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", re.ASCII)
RECORD, LOG = lora.RECORD, "log.jsonl.age"
PART_RE = re.compile(r"part-(?P<cond>[a-z0-9-]+)-(?P<end>\d{6})\.age", re.ASCII)
TRANSCRIPT_RE = re.compile(r"transcript-(?P<cond>[a-z0-9-]+)\.jsonl\.age", re.ASCII)
HELD_OUT = ("test-template", "test-country", "test-year")
FORMATS = ("gemma4-it", "json-tools/1", "qwen35-it")
# The formats rendered by a pinned chat template: the clara_train module that loads it, and its manifest.
NATIVE = {"gemma4-it": ("gemma4", "gemma4_it.json"), "qwen35-it": ("qwen35", "qwen35.json")}
# Placeholders a config may carry until the maintainer pins the value: refused by name, like TODO.
PLACEHOLDERS = (lora.TODO, lora.PIN)
SNAPSHOT_SOURCES = ("urls", "repo")
SHARE_ALIKE = "CC-BY-SA-4.0"
SAMPLES = ("stratified",)
ATTN = ("eager", "sdpa")
# Seconds between the attempts of one pass of a background upload: six attempts over 560 s. Only hub.retryable
# failures (400, 408, 409, 425, 429, 5xx, network errors) are retried; a refusal (401, 403, 404, other 4xx, a full
# repo, hub.HubError) or a vanished local copy is not. A file that fails a whole pass stays first in the queue for the
# next; a part or transcript that fails the next too leaves the queue (Uploads).
UPLOAD_RETRY = (5.0, 15.0, 60.0, 180.0, 300.0)
# The same for upload_now at the end of a run, from the main thread, which waits on it, and for passes of parts and
# transcripts that start after the end's drain() began. A pass of a part or transcript already waiting when drain()
# begins is woken and ends on this schedule too: a 560 s pass would outlast --upload-wait.
FINAL_RETRY = (5.0, 15.0)


def pause(wake: threading.Event, seconds: float) -> bool:
    """Wait `seconds`, or less if `wake` is set meanwhile; True if it is. A seam: tests replace it as time.sleep."""
    return wake.wait(seconds)


class ConfigError(Exception):
    pass


class PrivateItems(ConfigError):
    """An item file holds a row flagged private: it never runs on the testbed (data rules 1 and 4)."""


class AdapterRefusal(ConfigError):
    """The adapter checkpoint is not the pinned ciphertext or does not open with this job's key."""


class Fingerprint(ConfigError):
    """The run record or a progress part belongs to another config or code."""


# --- config --------------------------------------------------------------------------------------------------------

SCHEMA: dict[str, dict[str, type | tuple]] = {
    "job": {"name": str, "allowed_models": list, "bound_recipient": bool},
    "model": {"id": str, "revision": str, "url": str, "licence": str, "licence_name": str, "licence_url": str,
              "prohibited_use_url": str, "terms_accepted": str, "gated": bool, "token_env": str, "dtype": str,
              "attn_implementation": str},
    "adapter": {"config": str, "run": str, "step": (int, str), "sha256": str},
    "items": {"repo_type": str, "id": str, "revision": str, "url": str, "licence": str, "licence_url": str,
              "provenance": str, "allowed_licences": list, "max_items_per_split": int, "sample": str,
              "sample_seed": int, "split": dict},
    "snapshot": {"manifest": str, "vdem_manifest": str, "source": str, "seed": int},
    "eval": {"format": str, "template_key": str, "enums": str, "max_turns": int, "max_new_tokens": int, "seed": int,
             "checkpoint_items": int, "checkpoint_minutes": (int, float), "n_boot": int, "report_seed": int,
             "condition": list},
    "checkpoint": {"chunk_minutes": (int, float), "hub_repo": str, "keep_local": int},
    "memory": {"limit_gib": (int, float)},
    "dry_run": {"max_new_tokens": int, "items_per_split": int},
}
OPTIONAL = {"snapshot": {"prefix": str, "revision": str}, "items": {"shots": dict}, "adapter": {"grpo": dict}}
GRPO_KEYS = {"config": str, "run": str, "step": int, "sha256": str}
# What [adapter.grpo] carries until the maintainer copies step and sha256 from the GRPO run's record. It is a
# well-formed value, so the config loads in tests and dry runs; a real run refuses it before the stage token.
GRPO_UNSET = (0, "0" * 64)
# Values a dry run replaces with its own (fixture items, a random adapter): a placeholder there does not stop a drill.
DRY_FILLS = {("adapter", "step"), ("adapter", "sha256"), ("items", "revision")}


def is_eval_config(path: Path) -> bool:
    """Whether a job config is this job's (an [eval] section) rather than lora.py's. Unreadable: lora.py decides."""
    try:
        return isinstance(tomllib.loads(Path(path).read_text()).get("eval"), dict)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return False


def _typed(v, types) -> bool:
    types = types if isinstance(types, tuple) else (types,)
    return not (isinstance(v, bool) and bool not in types) and isinstance(v, types)


def held(v) -> str | None:
    """The placeholder a value carries, or None."""
    return next((m for m in PLACEHOLDERS if m in str(v)), None)


def todo_fields(raw: dict) -> list[tuple[str, ...]]:
    return [path for path, _ in placeholder_fields(raw)]


def placeholder_fields(raw: dict) -> list[tuple[tuple[str, ...], str]]:
    out = []

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, path + (k,))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, path + (str(i),))
        elif isinstance(node, str) and held(node):
            out.append((path, held(node)))

    walk(raw, ())
    return out


def validate(raw: dict, dry: bool = False) -> list[str]:
    """Every problem with an eval config, empty when it may run. A TODO-maintainer value is named; a dry run
    tolerates one only where it brings its own value (DRY_FILLS and the split files)."""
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
                     if k in tbl and not _typed(tbl[k], t)]
    if problems:
        return problems
    for path, marker in placeholder_fields(raw):
        dotted = ".".join(path)
        if dry and (path[:2] in DRY_FILLS or path[:2] in (("items", "split"), ("items", "shots"))):
            continue
        problems.append(f"{dotted} is {marker}: the maintainer fills it")
    j, m, a, it, sn, ev = (raw[k] for k in ("job", "model", "adapter", "items", "snapshot", "eval"))
    if not lora.REV_RE.fullmatch(m["revision"]):
        problems.append("model.revision must be a 40-hex commit hash")
    if m["id"] not in j["allowed_models"]:
        problems.append(f"model.id {m['id']!r} is not in job.allowed_models")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", j["name"], re.ASCII):
        problems.append("job.name must be a plain name")
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*TOKEN", m["token_env"], re.ASCII):
        problems.append("model.token_env must be an upper-case variable name ending in TOKEN")
    if m["dtype"] != "bfloat16":
        problems.append("model.dtype must be bfloat16")
    if m["gated"] or m["terms_accepted"]:
        problems.append("model.gated must be false and terms_accepted empty: the eval job runs ungated models only")
    if not m["licence_url"].startswith("https://") or not it["licence_url"].startswith("https://"):
        problems.append("model.licence_url and items.licence_url must be https")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.toml", a["config"], re.ASCII):
        problems.append("adapter.config must be a jobs/ file name")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", a["run"], re.ASCII):
        problems.append("adapter.run must be a job name")
    if not held(str(a["step"])) and not (isinstance(a["step"], int) and 0 < a["step"] < 10 ** 6):
        problems.append("adapter.step must be a positive int below 1,000,000")
    if not held(a["sha256"]) and not SHA256_RE.fullmatch(a["sha256"]):
        problems.append("adapter.sha256 must be the checkpoint ciphertext's 64-hex sha256")
    if "grpo" in a:
        problems += grpo_problems(a["grpo"], ev["condition"])
    if it["repo_type"] not in lora.DATA_REPO_TYPES or "/" not in it["id"]:
        problems.append("items.repo_type must be dataset or model and items.id an org/name repo")
    if not held(it["revision"]) and not lora.REV_RE.fullmatch(it["revision"]):
        problems.append("items.revision must be a 40-hex commit hash")
    lic = it["allowed_licences"]
    if not lic or not all(isinstance(x, str) and x.strip() for x in lic):
        problems.append("items.allowed_licences must be a non-empty list of licence ids")
    if it["max_items_per_split"] < 1:
        problems.append("items.max_items_per_split must be positive")
    if it["sample"] not in SAMPLES:
        problems.append(f"items.sample must be {' or '.join(SAMPLES)}")
    splits = it["split"]
    if not splits or any(s not in HELD_OUT for s in splits):
        problems.append(f"items.split must name held-out splits only ({', '.join(HELD_OUT)})")
    for s, ent in splits.items():
        if not isinstance(ent, dict) or set(ent) != {"file", "sha256"} or not all(isinstance(v, str)
                                                                                    for v in ent.values()):
            problems.append(f"items.split.{s} must hold exactly file and sha256")
            continue
        if not held(ent["file"]) and not (PATH_RE.fullmatch(ent["file"]) and ent["file"].endswith(".jsonl")
                                            and ".." not in ent["file"].split("/")):
            problems.append(f"items.split.{s}.file must be a .jsonl path in the repo")
        if not held(ent["sha256"]) and not SHA256_RE.fullmatch(ent["sha256"]):
            problems.append(f"items.split.{s}.sha256 must be the file's 64-hex sha256")
    pool = it.get("shots")
    if pool is not None:
        if set(pool) != {"file", "sha256", "revision"} or not all(isinstance(v, str) for v in pool.values()):
            problems.append("items.shots must hold exactly file, sha256 and revision")
        else:
            if not held(pool["file"]) and not (PATH_RE.fullmatch(pool["file"]) and pool["file"].endswith(".jsonl")
                                                 and ".." not in pool["file"].split("/")):
                problems.append("items.shots.file must be a .jsonl path in the repo")
            if not held(pool["sha256"]) and not SHA256_RE.fullmatch(pool["sha256"]):
                problems.append("items.shots.sha256 must be the file's 64-hex sha256")
            if not held(pool["revision"]) and not lora.REV_RE.fullmatch(pool["revision"]):
                problems.append("items.shots.revision must be a 40-hex commit hash")
    if sn["source"] not in SNAPSHOT_SOURCES:
        problems.append(f"snapshot.source must be {' or '.join(SNAPSHOT_SOURCES)}")
    if (sn["source"] == "repo") != ("prefix" in sn):
        problems.append("snapshot.prefix is required with source repo and refused with urls")
    if "revision" in sn:
        if sn["source"] != "repo":
            problems.append("snapshot.revision is refused with source urls")
        elif not lora.REV_RE.fullmatch(sn["revision"]):
            problems.append("snapshot.revision must be a 40-hex commit hash")
    for k in ("manifest", "vdem_manifest"):
        if not PATH_RE.fullmatch(sn[k]) or not sn[k].endswith(".json") or ".." in sn[k].split("/"):
            problems.append(f"snapshot.{k} must be a .json path in evalpack/")
    if ev["format"] not in FORMATS:
        problems.append(f"eval.format must be one of {', '.join(FORMATS)}")
    if ev["enums"] not in ("scope", "none"):
        problems.append("eval.enums must be scope or none")
    for k in ("max_turns", "max_new_tokens", "checkpoint_items", "n_boot"):
        if ev[k] < 1:
            problems.append(f"eval.{k} must be positive")
    if ev["checkpoint_minutes"] <= 0:
        problems.append("eval.checkpoint_minutes must be positive")
    names = []
    need = {"name", "tools", "adapter"}
    opt = {"shots", "attn_implementation"}
    for i, c in enumerate(ev["condition"]):
        if not isinstance(c, dict) or not need <= set(c) <= need | opt or not isinstance(c.get("name"), str) \
                or not all(isinstance(c.get(k), bool) for k in ("tools", "adapter")):
            problems.append(f"eval.condition[{i}] must hold name, tools and adapter, and optionally shots and "
                            "attn_implementation")
            continue
        if not NAME_RE.fullmatch(c["name"]):
            problems.append(f"eval.condition[{i}].name must be lower-case words joined by -")
        if "shots" in c:
            if not _typed(c["shots"], int) or c["shots"] < 1:
                problems.append(f"eval.condition[{i}].shots must be a positive int (omit it for zero-shot)")
            elif c["adapter"]:
                problems.append(f"eval.condition[{i}].shots with adapter = true is refused for now: the adapter "
                                "conditions run zero-shot")
            elif pool is None:
                problems.append(f"eval.condition[{i}].shots needs an [items.shots] pool")
        if "attn_implementation" in c and c["attn_implementation"] not in ATTN:
            problems.append(f"eval.condition[{i}].attn_implementation must be {' or '.join(ATTN)}")
        names.append(c["name"])
    if m["attn_implementation"] not in ATTN:
        problems.append(f"model.attn_implementation must be {' or '.join(ATTN)}")
    if not names or len(set(names)) != len(names):
        problems.append("eval.condition must name at least one condition, each once")
    c = raw["checkpoint"]
    if c["chunk_minutes"] <= 0 or c["keep_local"] < 1 or "/" not in c["hub_repo"]:
        problems.append("checkpoint.chunk_minutes and keep_local must be positive and hub_repo an org/name repo")
    if raw["dry_run"]["max_new_tokens"] < 1 or raw["dry_run"]["items_per_split"] < 1:
        problems.append("dry_run.max_new_tokens and items_per_split must be positive")
    return problems


def grpo_problems(g: dict, conditions) -> list[str]:
    """What is wrong with an [adapter.grpo] table. Step 0 and an all-zero sha256 pass here (GRPO_UNSET)."""
    if set(g) != set(GRPO_KEYS) or not all(_typed(g[k], t) for k, t in GRPO_KEYS.items()):
        return ["adapter.grpo must hold exactly config, run, step (an int) and sha256"]
    problems = []
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.toml", g["config"], re.ASCII):
        problems.append("adapter.grpo.config must be a jobs/ file name")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", g["run"], re.ASCII):
        problems.append("adapter.grpo.run must be a job name")
    if not 0 <= g["step"] < 10 ** 6:
        problems.append("adapter.grpo.step must be an int below 1,000,000")
    if not SHA256_RE.fullmatch(g["sha256"]):
        problems.append("adapter.grpo.sha256 must be the checkpoint ciphertext's 64-hex sha256")
    if isinstance(conditions, list) and all(isinstance(c, dict) and isinstance(c.get("adapter"), bool)
                                            for c in conditions) and not merges_adapter(conditions):
        problems.append("adapter.grpo needs an adapter condition and none without the adapter after the first: "
                        "the SFT adapter is merged into the base weights")
    return problems


def grpo_unset(cfg: dict) -> str | None:
    """Why a real run cannot take [adapter.grpo] as it stands, or None (no table, or step and sha256 filled)."""
    g = cfg["adapter"].get("grpo")
    if g is not None and (g["step"] == GRPO_UNSET[0] or g["sha256"] == GRPO_UNSET[1]):
        return "adapter.grpo step and sha256 are unset: the maintainer fills them from the GRPO run's record"
    return None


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


def sft_config(cfg: dict) -> dict:
    """The adapter's SFT job config, from this bundle's jobs/, validated by lora.py."""
    try:
        sft = lora.load_config(HERE / "jobs" / cfg["adapter"]["config"])
    except lora.ConfigError as e:
        raise ConfigError(f"adapter.config: {e}") from None
    if sft["job"]["name"] != cfg["adapter"]["run"] or sft["model"]["id"] != cfg["model"]["id"] \
            or sft["model"]["revision"] != cfg["model"]["revision"]:
        raise ConfigError("adapter.config must be the run's own job config, on this job's model at its revision")
    return sft


def grpo_config(cfg: dict, sft: dict) -> dict | None:
    """The GRPO job config [adapter.grpo] names, from this bundle's jobs/, validated by grpo_job.py: that run's own
    config, on this job's model at its revision, trained on [adapter]'s SFT checkpoint. None without the table."""
    g = cfg["adapter"].get("grpo")
    if g is None:
        return None
    import grpo_job  # imports this module: only once eval_job is loaded

    try:
        grpo = grpo_job.load_config(HERE / "jobs" / g["config"])
    except grpo_job.ConfigError as e:
        raise ConfigError(f"adapter.grpo.config: {e}") from None
    a, ga = cfg["adapter"], grpo["adapter"]
    same_sft = ga["config"] == a["config"] and ga["run"] == a["run"] and sft["job"]["name"] == ga["run"]
    pinned = all(held(str(a[k])) or ga[k] == a[k] for k in ("step", "sha256"))
    if grpo["job"]["name"] != g["run"] or grpo["model"]["id"] != cfg["model"]["id"] \
            or grpo["model"]["revision"] != cfg["model"]["revision"] or not same_sft or not pinned:
        raise ConfigError("adapter.grpo.config must be the GRPO run's own job config, on this job's model at its "
                          "revision, trained on the SFT checkpoint [adapter] pins")
    return grpo


# --- the harness, from the evalpack ----------------------------------------------------------------------------------

def harness_root(dry: bool) -> tuple[Path, dict]:
    """(the tree the harness is imported from, its provenance). A cut imports from evalpack/, held to BUNDLE.json's
    record first; a development checkout (dry runs only) from the repo's own trees."""
    if (HERE / gate.BUNDLE_JSON).is_file():
        info = json.loads((HERE / gate.BUNDLE_JSON).read_bytes())
        if info.get("evalpack") is None:
            raise ConfigError("this bundle carries no evalpack; cut it again from a commit that holds evals/")
        if problems := gate.evalpack_problems(HERE, info):
            raise ConfigError(f"the evalpack does not match BUNDLE.json: {problems[0]}")
        p = info["evalpack"]
        return HERE / gate.EVALPACK, {"source": "evalpack", "commit": p["commit"], "sha256": p["sha256"]}
    if not dry:
        raise ConfigError("a real run imports the harness from a cut's evalpack/; this is a checkout")
    import manifest

    top = HERE.parent
    recs = []
    for d, pattern in manifest.EVALPACK_SOURCES:
        for f in sorted((top / d).rglob("*")):
            rel = f.relative_to(top / d).as_posix()
            if f.is_file() and "__pycache__" not in rel and manifest.evalpack_takes(d, rel, pattern):
                recs.append({"path": f"{d}/{rel}", "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    return top, {"source": "checkout", **manifest.git_commit(top), "sha256": gate.evalpack_digest(recs)}


# The evalpack's import roots, in sys.path insertion order (evals ends up first).
HARNESS_DIRS = ("receipts", "core", "training", "evals")


def import_harness(root: Path, prov: dict) -> SimpleNamespace:
    """The harness modules, imported from `root` and nowhere else. In a cut, agent.run's code_commit (git on its own
    dir: on the node that is the home repo) gives the evalpack's source commit instead."""
    for sub in HARNESS_DIRS:
        sys.path.insert(0, str(root / sub))
    try:
        from agent import env as env_mod
        from agent import formats as formats_mod
        from agent import items as it_mod
        from agent import report, run
        from agent import shots as shot_mod
        from agent.backends import HF, PrivacyError
        from agent.env import Env
        from clara_train import gemma4 as g4
        from clara_train import qwen35 as q35
    except ModuleNotFoundError as e:
        # A third-party module the harness imports (jsonschema, jinja2, highspy, numpy) is not in the session venv.
        raise ConfigError(f"the harness needs {e.name}, which this interpreter does not have") from None

    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if f and name.split(".")[0] in ("agent", "clara_evals", "clara_train", "clara_core", "clara_receipts") \
                and not Path(f).resolve().is_relative_to(root.resolve()):
            raise ConfigError(f"harness module {name} imported from outside the evalpack")
    if prov["source"] == "evalpack":
        run.code_commit = lambda path=None: prov["commit"]
    return SimpleNamespace(run=run, report=report, items=it_mod, shots=shot_mod, Env=Env, env_mod=env_mod, HF=HF,
                           PrivacyError=PrivacyError, g4=g4, q35=q35, formats=formats_mod, root=root)


def eval_env(h: SimpleNamespace, manifest: Path, seed: int, vdem: Path, items: list[dict]):
    """The training environment the items were built on, declaring the verticals they contain: training rendered
    every row with those tools in its system turn and the local harness (agent.run) declares them the same way, so an
    eval without them would score appraisal and fiscal items on a prompt that lacks their tools. Items of no vertical
    family declare none, and their prompt is the one it always was. `appraise_projects` is declared in the form the
    items' gold calls use (flows for gov-sft-v3, lists for v2 and for items without an appraisal call), and
    `fiscal_scenarios` likewise (units for gov-sft-v4, core for v2, v3 and items without a fiscal call), as the build
    declared them in their system turn."""
    try:
        form = h.env_mod.appraisal_form_for(items)
        fiscal_form = h.env_mod.fiscal_form_for(items)
    except ValueError as e:
        raise ConfigError(str(e)) from None
    env = h.Env.training(manifest, seed, vdem, verticals=h.env_mod.verticals_for(items, None), appraisal_form=form,
                         fiscal_form=fiscal_form)
    env.check(items)
    return env


def declared(env) -> dict:
    """The run record's account of what the environment declared: the verticals, the appraisal form when it is flows
    and the fiscal form when it is units (lists and core are what every eval declared before the forms existed, so a
    v1, v2 or v3 record keeps its bytes)."""
    return {"verticals": list(env.verticals), **env.declaration()}


def format_stops(h: SimpleNamespace, fmt: str) -> tuple[str, ...]:
    """The stop tokens the harness's HF backend adds to the model's eos for `fmt`: Qwen35.STOPS for qwen35-it, whose
    template ends a turn on <|im_end|> while config.json's eos is <|endoftext|>; none otherwise (Gemma's eos is its
    turn end). A harness without qwen35-it support (evals/agent/formats.Qwen35, HF stop_tokens) is refused before the
    model is fetched: it would render the Qwen template with the Gemma format."""
    if fmt != "qwen35-it":
        return ()
    cls = getattr(h.formats, "Qwen35", None)
    if cls is None or "stop_tokens" not in inspect.signature(h.HF.__init__).parameters:
        raise ConfigError("eval.format qwen35-it needs a harness with agent.formats.Qwen35 and HF stop_tokens; "
                          "this evalpack lacks one or both")
    return tuple(cls.STOPS)


def template_key_problem(h: SimpleNamespace, fmt: str, key: str) -> str | None:
    """Why [eval] template_key is not a model pinned in the format's training/sources manifest, or None. The manifest
    travels in the evalpack only if manifest.py's EVALPACK_SOURCES lists it."""
    if fmt not in NATIVE:
        return None
    mod = h.g4 if fmt == "gemma4-it" else h.q35
    if not Path(mod.MANIFEST).is_file():
        return f"eval.format {fmt} needs training/sources/{NATIVE[fmt][1]}, which this evalpack does not carry"
    keys = mod.model_keys()
    if key not in keys:
        return f"eval.template_key {key!r} is not pinned in training/sources/{NATIVE[fmt][1]} ({', '.join(keys)})"
    return None


# --- items and snapshot ----------------------------------------------------------------------------------------------

def check_rows(path: Path, split: str, allowed: set[str]) -> int:
    """Rows of one item file before the harness reads it: every row a JSON object of `split` (a held-out split, or
    train for the shot pool), licences on the allowlist, and none flagged private (any value but absent or false
    refuses the whole job)."""
    n = 0
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise ConfigError(f"{split} line {lineno}: not JSON") from None
        if not isinstance(row, dict):
            raise ConfigError(f"{split} line {lineno}: not an item object")
        if row.get("private", False) is not False:
            raise PrivateItems(f"{split} line {lineno}: an item flagged private; private items never run here")
        if row.get("split") != split:
            raise ConfigError(f"{split} line {lineno}: an item of split {row.get('split')!r}")
        lic = row.get("licences")
        if not isinstance(lic, list) or not lic or not set(lic) <= allowed:
            raise ConfigError(f"{split} line {lineno}: licences outside items.allowed_licences")
        n += 1
    if not n:
        raise ConfigError(f"{split}: no items")
    return n


def stratum(item: dict) -> str:
    fam, lang = item.get("family"), item.get("lang")
    if not (isinstance(fam, str) and fam and isinstance(lang, str) and lang):
        raise ConfigError(f"item {item.get('id')!r} has no family and lang to sample by")
    return f"{fam}/{lang}"


def stratified_sample(rows: list[dict], n: int, seed: int, split: str) -> list[dict]:
    """`n` of a split's `rows`, every family x lang stratum at its share of n (largest remainder, exact), and each
    stratum at least 1 when n is at least the number of strata. Within a stratum the rows with the smallest
    sha256(f"{seed}:{split}:{id}") are kept; the result is in file order. training's --max-items rule, per split.

    The split files are grouped by family, so their first n rows held 3 of ~10 families (testbed, Nov 2026)."""
    if n >= len(rows):
        return list(rows)
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(stratum(r), []).append(r)
    keys = sorted(groups)
    raw = {k: Fraction(n * len(groups[k]), len(rows)) for k in keys}
    take = {k: int(raw[k]) for k in keys}
    for k in sorted(keys, key=lambda k: (-(raw[k] - take[k]), k))[:n - sum(take.values())]:
        take[k] += 1
    if n >= len(keys):
        # A stratum present in the file but rounded to 0 takes one from the stratum most over its share.
        for k in sorted((k for k in keys if take[k] == 0), key=lambda k: (-raw[k], k)):
            donor = min((d for d in keys if take[d] > 1), key=lambda d: (-(take[d] - raw[d]), d))
            take[donor] -= 1
            take[k] = 1
    keep = set()
    for k in keys:
        ranked = sorted(groups[k], key=lambda r: (hashlib.sha256(f"{seed}:{split}:{r['id']}".encode()).hexdigest(),
                                                   r["id"]))
        keep.update(r["id"] for r in ranked[:take[k]])
    return [r for r in rows if r["id"] in keep]


def sample_record(rows: list[dict], cfg: dict) -> dict:
    """What a split's sample is, for the run record and the fingerprint: method, seed, the ids in run order, their
    digest and the count per stratum."""
    ids = [r["id"] for r in rows]
    strata: dict[str, int] = {}
    for r in rows:
        strata[stratum(r)] = strata.get(stratum(r), 0) + 1
    return {"method": cfg["items"]["sample"], "seed": cfg["items"]["sample_seed"], "ids": ids,
            "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(), "strata": dict(sorted(strata.items()))}


def fetch_file(cfg: dict, file: str, sha256: str, revision: str, what: str, token: str | None) -> Path:
    """One file of [items] repo at `revision`, held to its sha256."""
    from huggingface_hub import hf_hub_download

    it = cfg["items"]
    got = Path(hf_hub_download(it["id"], file, repo_type=it["repo_type"], revision=revision, token=token or False))
    if hub.sha256_file(got) != sha256:
        raise ConfigError(f"{what}: the downloaded file does not match its sha256")
    return got


def fetch_items(cfg: dict, token: str | None) -> dict[str, Path]:
    it = cfg["items"]
    return {split: fetch_file(cfg, ent["file"], ent["sha256"], it["revision"], f"items.split.{split}", token)
            for split, ent in it["split"].items()}


def fetch_shots(cfg: dict, token: str | None) -> Path:
    pool = cfg["items"]["shots"]
    return fetch_file(cfg, pool["file"], pool["sha256"], pool["revision"], "items.shots", token)


def shot_conditions(cfg: dict) -> list[dict]:
    return [c for c in cfg["eval"]["condition"] if c.get("shots")]


def choose_shots(cfg: dict, h: SimpleNamespace, pool_path: Path, n_rows: int, ordered: list[dict], env,
                 dry: bool) -> tuple[dict[str, tuple[list[dict], int]], dict | None]:
    """({condition: (shots, k)}, the run record's `shots`) from a pool check_rows has passed (train split, allowed
    licences, none private): agent.shots.select draws each condition's shots against every evaluated item, so no
    shot shares an id, params or cell with one. Seeded by [eval] seed.

    A pool row of a family the eval does not score (training's `health`) can never be a shot, since select draws one
    per family in FAMILY_ORDER: it is dropped before selection and counted per family in `pool_skipped_families`.
    A row without a family string stays in and select refuses it."""
    conds = shot_conditions(cfg)
    if not conds:
        return {}, None
    seed = cfg["eval"]["seed"]
    chosen, recs = {}, {}
    try:
        pool, skipped = pool_candidates(h.shots.load_pool(pool_path), h.shots.FAMILY_ORDER)
        if skipped:
            say(f"eval: shot pool rows of unscored families dropped: "
                + ", ".join(f"{f} {n}" for f, n in skipped.items()))
        for c in conds:
            k = c["shots"]
            if k > len(h.shots.FAMILY_ORDER):
                raise ConfigError(f"condition {c['name']}: shots = {k}, more than one per family "
                                  f"({len(h.shots.FAMILY_ORDER)})")
            sel = h.shots.select(pool, ordered, k, seed)
            if not sel:
                raise ConfigError(f"condition {c['name']}: no shot in the pool is clear of the evaluated items")
            env.check(sel)
            h.shots.check(sel, ordered)
            chosen[c["name"]] = (sel, k)
            recs[c["name"]] = {**h.shots.record(sel, ordered, k, seed), "pool_skipped_families": skipped}
    except h.shots.ShotError as e:
        raise ConfigError(f"items.shots: {e}") from None
    ent = cfg["items"]["shots"]
    rec = {"file": pool_path.name if dry else ent["file"], "revision": None if dry else ent["revision"],
           "file_sha256": hub.sha256_file(pool_path), "rows_in_file": n_rows, "pool_skipped_families": skipped,
           "conditions": recs}
    return chosen, rec


def pool_candidates(pool: list[dict], families: tuple[str, ...]) -> tuple[list[dict], dict[str, int]]:
    """(the pool rows whose family is scored, {family: rows dropped}). Only a non-empty family string outside
    `families` is dropped; a missing or malformed family is left for agent.shots to refuse."""
    keep, skipped = [], {}
    for s in pool:
        fam = s.get("family")
        if isinstance(fam, str) and fam and fam not in families:
            skipped[fam] = skipped.get(fam, 0) + 1
        else:
            keep.append(s)
    return keep, dict(sorted(skipped.items()))


def dry_items(cfg: dict, h: SimpleNamespace, work: Path) -> tuple[dict[str, Path], Path, Path, int, Path]:
    """(split files, manifest, V-Dem manifest, snapshot seed, templates dir): training/'s committed fixture snapshot
    and the items its own build writes on it, as evals/tests builds them. A checkout only (the cut has no fixtures)."""
    fx = HERE.parent / "training" / "tests" / "fixtures"
    if not fx.is_dir():
        raise ConfigError("a dry run without --dry-items needs a checkout: training/tests/fixtures is not here")
    from clara_train.build import build

    n = cfg["dry_run"]["items_per_split"]
    out = work / "dry-items"
    build(fx / "manifest.json", out, seed=7, n_train=10, n_dev=2 * n, n_held=n, vdem_manifest=fx / "vdem" / "manifest.json")
    return ({s: out / f"{s}.jsonl" for s in cfg["items"]["split"]}, fx / "manifest.json",
            fx / "vdem" / "manifest.json", 7, dry_templates(cfg, fx))


def dry_templates(cfg: dict, fx: Path) -> Path:
    """training/'s committed template fixtures for the config's format: the pinned files, same sha256. The format is
    [eval] format here and [fidelity] format in fidelity_job, which shares dry_items."""
    fmt_ = (cfg.get("eval") or cfg.get("fidelity") or {}).get("format")
    return fx / ("qwen35" if fmt_ == "qwen35-it" else "gemma4-it")


def restore_snapshot(cfg: dict, h: SimpleNamespace, token: str | None, cache: Path) -> tuple[Path, Path]:
    """The snapshot's two manifests copied from evalpack/ into the local cache, and their files restored beside
    them: from the manifests' pinned URLs (training's own fetch.restore) or from [items] repo under
    data/<prefix>/ at [snapshot] revision when set, else [items] revision. A file is kept only when its bytes
    hash to the pin; a short restore refuses."""
    from clara_train import fetch as tfetch
    from clara_evals.fetch import Fetcher

    sn = cfg["snapshot"]
    paths = []
    for key, sub in (("manifest", "wb"), ("vdem_manifest", "vdem")):
        dst = cache / sub / Path(sn[key]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(h.root / sn[key], dst)
        m = json.loads(dst.read_text(encoding="utf-8"))
        if sn["source"] == "urls":
            sink = io.StringIO()
            bad = tfetch.restore(dst, Fetcher(), sink)
            if bad:
                raise ConfigError(f"snapshot: {bad} of the {sub} files did not restore at their pinned sha256")
        else:
            from huggingface_hub import hf_hub_download

            it, base = cfg["items"], (dst.parent / m["snapshot_dir"]).resolve()
            rev = sn.get("revision") or it["revision"]
            for f in m["files"]:
                want = base / f["path"]
                if f.get("kind") == "archive":
                    continue  # the derived file is pinned; the V-Dem archive is only its source
                if want.is_file() and hub.sha256_file(want) == f["sha256"]:
                    continue
                got = Path(hf_hub_download(it["id"], f"data/{sn['prefix']}/{sub}/{m['snapshot_dir']}/{f['path']}",
                                           repo_type=it["repo_type"], revision=rev, token=token or False))
                if hub.sha256_file(got) != f["sha256"]:
                    raise ConfigError(f"snapshot: a {sub} file from the repo does not match its pin")
                want.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(got, want)
        paths.append(dst)
    return paths[0], paths[1]


def model_templates(snap: str, key: str, scratch: Path) -> Path:
    """A templates dir for clara_train.gemma4.Template.load or clara_train.qwen35.Template.load from the model's own
    files at its pin: the chat template and tokenizer config, which Template.load holds to the sha256 in
    training/sources/gemma4_it.json or qwen35.json."""
    d = scratch / "templates" / key
    d.mkdir(parents=True, exist_ok=True)
    for name in ("chat_template.jinja", "tokenizer_config.json"):
        shutil.copyfile(Path(snap) / name, d / name)
    return d.parent


# --- model and adapter -----------------------------------------------------------------------------------------------

class DryTokenizer:
    """Whitespace words to ids below 256 by hash, for the dry run's byte-vocabulary Gemma-2: prompts of a few
    thousand words stay a few thousand tokens. Decoded ids are words `wN`, which parse as text outside any call."""

    bos_token_id, eos_token_id, pad_token_id = 256, 257, 258

    def __call__(self, text, add_special_tokens: bool = False, return_tensors: str = "pt"):
        ids = [int.from_bytes(hashlib.sha256(w.encode()).digest()[:2], "big") % 256 for w in str(text).split()]
        return SimpleNamespace(input_ids=torch.tensor([ids or [self.bos_token_id]]))

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return " ".join(f"w{int(i)}" for i in ids)

    unk_token_id = None

    def convert_tokens_to_ids(self, token: str) -> int:
        """A stop token (qwen35-it's <|im_end|>) as the word id it hashes to."""
        return int(self(token).input_ids[0, 0])


def dry_base(sft: dict):
    from transformers import AutoModelForCausalLM

    mc = lora.dry_model_config(sft)
    mc.max_position_embeddings = 16384
    torch.manual_seed(sft["train"]["seed"])
    return AutoModelForCausalLM.from_config(mc).eval()


def lora_wrap(model, sft: dict, dry: bool):
    from peft import LoraConfig, get_peft_model

    lc = sft["lora"]
    targets = lora.peft_targets(lc["target_modules"], lora.target_within(sft, dry))
    return get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                            target_modules=targets, task_type="CAUSAL_LM"))


def adapter_params(peft) -> dict:
    return {n: p for n, p in peft.named_parameters() if "lora_" in n}


def write_dry_adapter(sft: dict, vault: Vault, dest: str | Path) -> Path:
    """A random adapter for the dry base, written as lora.py writes a checkpoint (its `adapter` and `fingerprint`)."""
    peft = lora_wrap(dry_base(sft), sft, True)
    g = torch.Generator().manual_seed(4321)
    with torch.no_grad():
        for p in adapter_params(peft).values():
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    state = {"step": 1, "fingerprint": lora.fingerprint(sft, True),
             "adapter": {n: p.detach().cpu() for n, p in adapter_params(peft).items()}}
    return vault.save_torch(dest, state)


def open_adapter(vault: Vault, ciphertext: Path) -> tuple[dict, str]:
    """(checkpoint state, plaintext sha256). Decrypted with the job key into the job's tmpfs scratch only, loaded, and
    wiped there before this returns, whatever happens."""
    name = f"adapter-{hashlib.sha256(os.urandom(16)).hexdigest()[:12]}.pt"
    try:
        plain = vault.decrypt_to_scratch(ciphertext, name)
    except Exception as e:  # noqa: BLE001  pyrage.DecryptError and friends: the text is never shown
        wipe_file(vault.scratch / name)  # a failed decryption may have written part of the plaintext
        raise AdapterRefusal(f"the adapter checkpoint does not open with this job's key ({type(e).__name__})") from None
    try:
        sha = hub.sha256_file(plain)
        # Our own file, authenticated by age under the job key; pickle is acceptable here (lora.py's load_torch).
        state = torch.load(plain, map_location="cpu", weights_only=False)
    finally:
        wipe_file(plain)
    return state, sha


def apply_adapter(model, state: dict, sft: dict, dry: bool, device):
    if state.get("fingerprint") != lora.fingerprint(sft, dry):
        raise AdapterRefusal("the adapter checkpoint was written under another config than adapter.config")
    peft = lora_wrap(model, sft, dry)
    params = adapter_params(peft)
    if set(params) != set(state.get("adapter", {})):
        raise AdapterRefusal("the adapter checkpoint's tensors are not the LoRA parameters of adapter.config")
    with torch.no_grad():
        for n, v in state["adapter"].items():
            params[n].copy_(v.to(device=params[n].device, dtype=params[n].dtype))
    return peft.eval()


def write_dry_grpo(sft: dict, grpo: dict, vault: Vault, dest: str | Path) -> Path:
    """A random GRPO checkpoint for the dry base, with the fields grpo_job.py's save() writes that this job reads (its
    `step`, `fingerprint` and `adapter`): the LoRA of the GRPO config's shape over the dry base."""
    peft = lora_wrap(dry_base(sft), grpo, True)
    g = torch.Generator().manual_seed(8765)
    with torch.no_grad():
        for p in adapter_params(peft).values():
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    state = {"step": 1, "fingerprint": lora.fingerprint(grpo, True),
             "adapter": {n: p.detach().cpu().contiguous() for n, p in adapter_params(peft).items()}}
    return vault.save_torch(dest, state)


def open_grpo(args, cfg: dict, grpo: dict, sft: dict, vault: Vault, store, dry: bool) -> tuple[dict, dict]:
    """(the GRPO checkpoint's step, fingerprint and adapter tensors; its record entry). The ciphertext is held to
    [adapter.grpo] sha256 before decryption (a dry run makes or takes its own and holds it to itself); the checkpoint
    must carry the GRPO config's fingerprint and, on a real run, the pinned step. Optimizer state is dropped here."""
    g, out = cfg["adapter"]["grpo"], vault.out
    if dry:
        ct = args.dry_grpo_adapter or out / "dry-grpo-adapter.age"
        if not Path(ct).exists():
            ct = write_dry_grpo(sft, grpo, vault, "dry-grpo-adapter.age")
        want = hub.sha256_file(ct)
    else:
        want = g["sha256"]
        ct = out / f"adapter-{g['run']}-step-{g['step']:06d}.age"
        if not (ct.exists() and hub.sha256_file(ct) == want):
            ct.unlink(missing_ok=True)
            if store is None or not lora.fetch(store, f"runs/{g['run']}/step-{g['step']:06d}.age", ct, vault.scratch):
                raise AdapterRefusal("the GRPO checkpoint could not be fetched from the checkpoint repo")
    if hub.sha256_file(ct) != want:
        raise AdapterRefusal("the GRPO checkpoint's ciphertext does not match adapter.grpo.sha256")
    state, plain_sha = open_adapter(vault, Path(ct))
    if state.get("fingerprint") != lora.fingerprint(grpo, dry):
        raise AdapterRefusal("the GRPO checkpoint was written under another config than adapter.grpo.config")
    step = state.get("step")
    if not isinstance(step, int) or (not dry and step != g["step"]):
        raise AdapterRefusal("the GRPO checkpoint is not the step adapter.grpo.step pins")
    if not isinstance(state.get("adapter"), dict):
        raise AdapterRefusal("the GRPO checkpoint holds no adapter tensors")
    kept = {"step": step, "fingerprint": state["fingerprint"], "adapter": state["adapter"]}
    del state
    return kept, {"run": g["run"], "step": step, "ciphertext_sha256": want, "plaintext_sha256": plain_sha}


def apply_grpo(model, state: dict, grpo: dict, dry: bool, device):
    """The GRPO LoRA on `model` (the SFT-merged base): a fresh LoRA of the GRPO config's [lora] shape, as
    grpo_job.wrap_policy builds it, filled from the checkpoint. Any parameter the checkpoint lacks, or a tensor it
    holds that the LoRA has not, refuses."""
    peft = lora_wrap(model, grpo, dry)
    params = adapter_params(peft)
    missing, extra = set(params) - set(state["adapter"]), set(state["adapter"]) - set(params)
    if missing or extra:
        raise AdapterRefusal(f"the GRPO checkpoint's tensors are not the LoRA of adapter.grpo.config "
                             f"({len(missing)} missing, {len(extra)} unexpected)")
    with torch.no_grad():
        for n, v in state["adapter"].items():
            if tuple(v.shape) != tuple(params[n].shape):
                raise AdapterRefusal("the GRPO checkpoint's tensors are not the LoRA of adapter.grpo.config "
                                     "(a shape differs)")
            params[n].copy_(v.to(device=params[n].device, dtype=params[n].dtype))
    return peft.eval()


def adapter_md(adapter: dict) -> str:
    """REPORT.md's adapter section for a GRPO job: agent.report prints one adapter_sha256 per condition (the GRPO
    adapter's), this names both checkpoints."""
    lines = ["## Adapters", ""]
    for what, a in (("sft", adapter), ("grpo", adapter.get("grpo"))):
        if a and "run" in a:
            lines.append(f"- {what}: run `{a['run']}`, step {a['step']}, ciphertext sha256 `{a['ciphertext_sha256']}`, "
                         f"plaintext sha256 `{a['plaintext_sha256']}`")
    if "merged" in adapter:
        lines.append(f"- merged into the base weights: {str(adapter['merged']).lower()}")
    return "\n".join(lines) + "\n"


def merge_adapter(peft):
    """The base model with the LoRA folded into its weights and the PEFT wrapper gone, so generation runs the plain
    model (testbed, Nov 2026: the wrapped model generated at under a third of the base's items per minute). In place:
    the unmerged base is gone. safe_merge refuses a merge that yields non-finite weights."""
    return peft.merge_and_unload(safe_merge=True).eval()


def merges_adapter(conditions: list[dict]) -> bool:
    """Whether the job merges the adapter when it loads it, at the first adapter condition: only when no condition
    after that one runs the base without it, since the merge rewrites the base weights. In the fingerprint: in bf16 a
    merged and an unmerged adapter can break a rare argmax tie differently (RUN_CONTRACT.md)."""
    first = next((i for i, c in enumerate(conditions) if c["adapter"]), None)
    return first is not None and all(c["adapter"] for c in conditions[first:])


def condition_attn(condition: dict, model_attn: str) -> str:
    """A condition's attention implementation: its own key, else the [model] value."""
    return condition["attn_implementation"] if "attn_implementation" in condition else model_attn


def condition_sha(attn: str) -> str:
    """Per-condition digest covering the attention implementation the global fingerprint omits."""
    return hashlib.sha256(json.dumps({"attn_implementation": attn}, sort_keys=True).encode()).hexdigest()


def set_attn(model, attn: str) -> None:
    """Switch a loaded model (or PeftModel) to `attn` via transformers' set_attn_implementation when supported."""
    current = getattr(getattr(model, "config", None), "_attn_implementation", None)
    if current == attn:
        return
    if not hasattr(model, "set_attn_implementation"):
        raise ConfigError(f"model cannot switch attn_implementation to {attn!r}: no set_attn_implementation")
    can = model._can_set_attn_implementation() if hasattr(model, "_can_set_attn_implementation") else False
    if not can:
        raise ConfigError(f"model cannot switch attn_implementation to {attn!r}: set_attn_implementation unsupported")
    model.set_attn_implementation(attn)


def stamp_attn(meta: dict, attn: str) -> dict:
    """A transcript meta for the report, with the condition's attention where a transcript written before the key
    lacks it. The transcript file itself stays as written; only the report's copy of its meta gains the field."""
    meta = dict(meta)
    meta.setdefault("attn_implementation", attn)
    if isinstance(meta.get("decoding"), dict):
        meta["decoding"] = {**meta["decoding"]}
        meta["decoding"].setdefault("attn_implementation", attn)
    else:
        meta["decoding"] = {"attn_implementation": attn}
    return meta


def recorded_sha(st: dict, model_attn: str) -> str | None:
    """The condition_sha256 a condition's finished or in-progress rows were written under; a record without the key
    (hub runs before it) is taken as the [model] default. None when the condition has no rows yet."""
    got = st.get("condition_sha256")
    if got is None and (st.get("complete") or st.get("n_done")):
        got = condition_sha(model_attn)
    return got


def restart_changed(record: dict, conditions: list[dict], model_attn: str) -> list[dict]:
    """Conditions in progress whose effective attention changed since their rows were written restart alone, from
    their first item: their state and their parts' record entries are dropped, so done_rows finds nothing to resume.
    Finished conditions are not touched here (check_condition_attn still refuses one that changed), nor are other
    conditions. Returns what was dropped, for the session record."""
    restarted = []
    for c in conditions:
        st = record["conditions"].get(c["name"])
        if st is None or st.get("complete"):
            continue
        parts = [n for n, e in record["checkpoints"].items() if e.get("condition") == c["name"]]
        got = recorded_sha(st, model_attn)
        if got is None and parts:
            got = condition_sha(model_attn)
        if got is None or got == condition_sha(condition_attn(c, model_attn)):
            continue
        restarted.append({"condition": c["name"], "n_done": st.get("n_done", 0), "parts": len(parts),
                          "attn_implementation": st.get("attn_implementation", model_attn),
                          "condition_sha256": got})
        for n in parts:
            del record["checkpoints"][n]
        record["conditions"][c["name"]] = {"n_done": 0, "complete": False}
    return restarted


def n_tokens(ids) -> int:
    """Token count of an encoded prompt: a (1, n) tensor or a BatchEncoding holding one."""
    x = ids if hasattr(ids, "shape") else ids["input_ids"]
    return int(x.shape[-1])


def cuda_peak(device) -> int | None:
    """torch.cuda.max_memory_allocated on `device` in bytes; None off CUDA."""
    return int(torch.cuda.max_memory_allocated(device)) if torch.device(device).type == "cuda" else None


def oom_line(oom: dict) -> str:
    """The crash line's numbers for an OutOfMemoryError: no item text, no prompt, no exception message."""
    peak = oom["max_memory_allocated"]
    return (f" in {oom['condition']} item {oom['item']} turn {oom['turn']}, prompt {oom['prompt_tokens']} tokens, "
            f"max_memory_allocated {peak if peak is not None else 'n/a'} bytes")


class JobBackend:
    """agent.backends.HF's text backend over a model loaded here: its prompt encoding, greedy generate and decode run
    unchanged on the model this job placed on the GPU (direct load, page drops), with or without the adapter."""

    def __init__(self, h, model, tok, label: str, revision: str, max_new_tokens: int, device, adapter: dict | None,
                 base_ctx=None, attn_implementation: str = "eager", stop_tokens: tuple[str, ...] = ()):
        hf = h.HF.__new__(h.HF)
        hf.model_id, hf.revision, hf.adapter = label, revision, None
        # HF.__init__'s stop state (format_stops checked the harness has it): empty keeps the model's own eos only.
        hf.stop_tokens, hf._stop_ids = tuple(stop_tokens), None
        # With a GRPO adapter on top, the GRPO checkpoint's: its fingerprint pins the SFT checkpoint it trained on.
        hf.adapter_sha256 = (adapter.get("grpo") or adapter)["plaintext_sha256"] if adapter else None
        hf.max_new_tokens, hf.device, hf._model, hf._tok = max_new_tokens, str(device), model, tok
        self.hf, self.adapter, self.base_ctx = hf, adapter, base_ctx
        self.attn_implementation = attn_implementation
        self.kind, self.name = hf.kind, hf.name
        # The last prompt sent to generate, for the OutOfMemoryError line: its length and turn, never its text.
        self.prompt_tokens: int | None = None
        self.turn: int | None = None

    def admit(self, item: dict) -> None:
        self.hf.admit(item)

    def generate(self, item: dict, prompt, turn: int) -> str:
        self.turn, self.prompt_tokens = turn, None
        with contextlib.suppress(Exception):  # a count that fails never stops generation
            self.prompt_tokens = n_tokens(self.hf._ids(prompt))
        with self.base_ctx() if self.base_ctx else contextlib.nullcontext():
            return self.hf.generate(item, prompt, turn)

    def record(self) -> dict:
        r = self.hf.record()
        r["attn_implementation"] = self.attn_implementation
        # agent.report's META_KEYS prints decoding: keep attention visible in REPORT.md without a harness change.
        r["decoding"] = {**r.get("decoding", {}), "attn_implementation": self.attn_implementation}
        if self.adapter:
            r["adapter"] = {k: self.adapter[k] for k in ("run", "step", "ciphertext_sha256", "plaintext_sha256")}
            if self.adapter.get("grpo"):
                r["adapter"]["grpo"] = dict(self.adapter["grpo"])
        return r


# --- uploads ---------------------------------------------------------------------------------------------------------

class _Entry:
    """A file waiting in the upload queue (path None: the run record), with the passes it has failed so far."""

    __slots__ = ("path", "checkpoint", "quick", "passes")

    def __init__(self, path: Path | None, checkpoint: bool = False, quick: bool = False) -> None:
        self.path, self.checkpoint, self.quick, self.passes = path, checkpoint, quick, 0

    @property
    def kind(self) -> str:
        if self.path is None:
            return "record"
        if self.checkpoint and PART_RE.fullmatch(self.path.name):
            return "part"
        if TRANSCRIPT_RE.fullmatch(self.path.name):
            return "transcript"
        return "other"


class Uploads:
    """Uploads on one background thread, so generation never waits on the hub. One file uploads at a time; files put
    meanwhile wait on disk, in put order, and go next. A file whose pass of attempts (UPLOAD_RETRY) ends in a transient
    failure stays first in the queue, `held` says why, and the next pass starts when a file is put after the failed
    pass began, or when drain() asks; the eval goes on and nothing behind the held file uploads before it, so the hub
    never holds a record naming a file it lacks. A refusal (hub.retryable false) stops the thread: it and every later
    file stay local-only, `failed` says why, and the job stops at its next item. A full repo (hub.storage_full) is
    such a refusal, said once, and no upload is tried after it, upload_now's included. upload_now is the synchronous
    path for the end of a run.

    Some bytes the hub refuses with 400 on every attempt while other files land (testbed, Nov 2026): a part whose second
    pass fails too is dropped from the queue (`skipped`), local-only in the record with `upload_skipped`, and the files
    behind it go ahead; resume never needs it on the hub. A transcript is handed to the end of the run instead
    (`deferred`), where upload_now re-encrypts it if it is still refused. A part already skipped by an earlier session,
    or a transcript an earlier session left local-only, gets one attempt (`quick`) before the same. The record and any
    other file are held as above. Passes of parts and transcripts that start after drain() use FINAL_RETRY, and one
    in its waits when drain() begins is woken and ends on FINAL_RETRY, so the end of a run settles them inside
    --upload-wait.

    A part's record entry goes from local-only to uploaded here, under `lock`, the lock the main thread serializes the
    record under.

    Every file that reaches the store is followed on this thread by the run record, so a kill with no handler leaves a
    hub record that lists every part on the hub and verifies it (before this, only finish() uploaded the record and a
    killed eval restarted from item 1 in a new session). Record uploads coalesce: at most one waits, and it serializes
    the newest record when it runs, from the newest text the main thread wrote (`text`) with this session's confirmed
    uploads applied, listing only parts and transcripts already on the hub. After close() none starts: finish()
    uploads the full local record itself. close() does not wait for one already in flight (a signal's grace has no
    room), so when the drain timed out that one may land after finish()'s: a record consistent with the hub that lacks
    only what finish() added."""

    def __init__(self, store, prefix: str, record: dict, retry: tuple[float, ...] | None = None,
                 vault: Vault | None = None, on_hub: set[str] = frozenset()) -> None:
        self.store, self.prefix, self.record, self.vault = store, prefix, record, vault
        self.retry = UPLOAD_RETRY if retry is None else retry
        self.lock = threading.Lock()
        self.failed: str | None = None  # a refusal: the thread has stopped
        self.full: str | None = None  # the storage-full label once the hub said so: no upload is tried after it
        self.held: str | None = None  # the first file in the queue failed its last pass and waits for the next
        self.skipped: list[str] = []  # parts dropped from the queue after their failed passes (under _cv)
        self.deferred: list[Path] = []  # transcripts dropped from the queue for upload_now at the end (under _cv)
        self.on_reseal = None  # called after upload_now re-encrypts a file and updates the record
        self.n_uploaded = 0
        self.text = json.dumps(record, indent=1, sort_keys=True) + "\n"
        self.on_hub = set(on_hub)  # file names in the store: listed at start or uploaded since (under lock)
        self.confirmed: dict[str, str] = {}  # part name -> uploaded_utc, this session (under lock)
        self._cv = threading.Condition()
        self._waiting: list[_Entry] = []
        self._record_waiting = False
        self._current: float | None = None  # monotonic start of the upload in flight
        self._closed = False
        self._final = False  # drain() has been called: later passes of parts and transcripts are short
        self._wake = threading.Event()  # set with _final: a pass of a part or transcript in its waits cuts them short
        self._kick = False  # a file was put, or drain() asked, since the last pass started
        self._last: str | None = None  # the upload that asked for the next record
        if store is not None:
            threading.Thread(target=self._run, name="eval-upload", daemon=True).start()

    def put(self, path: Path, checkpoint: bool = True, quick: bool = False) -> None:
        """Queue `path`; `quick`: one attempt, then skipped (a part) or deferred (a transcript) on a transient failure."""
        if self.store is None:
            return
        with self._cv:
            self._waiting.append(_Entry(path, checkpoint, quick))
            self._kick = True
            self._cv.notify_all()

    def put_record(self) -> None:
        """Queue a record upload behind the files already waiting, unless one is waiting already."""
        if self.store is None or self.vault is None:
            return
        with self._cv:
            if self._record_waiting or self._closed:
                return
            self._record_waiting = True
            self._waiting.append(_Entry(None))
            self._cv.notify_all()

    def hub_record(self) -> str:
        """The record as the hub may hold it now: parts not yet in the store left out, and a condition whose
        transcript is not in the store not complete, its n_done what its parts in the store cover. Caller holds
        `lock`."""
        rec = json.loads(self.text)
        for name, at in self.confirmed.items():
            ent = rec["checkpoints"].get(name)
            if ent is not None:
                ent["status"], ent["uploaded_utc"] = "uploaded", at
        rec["checkpoints"] = {n: e for n, e in rec["checkpoints"].items() if e.get("status") == "uploaded"}
        for cond, st in rec["conditions"].items():
            if st.get("complete") and f"transcript-{cond}.jsonl.age" in self.on_hub:
                continue
            covered = 0
            for e in sorted((e for e in rec["checkpoints"].values() if e.get("condition") == cond),
                            key=lambda e: e["items"][0]):
                if e["items"][0] == covered:
                    covered = e["items"][1]
            for k in ("file_entry", "written_utc"):
                st.pop(k, None)
            st.update(complete=False, n_done=min(st.get("n_done", 0), covered))
        return json.dumps(rec, indent=1, sort_keys=True) + "\n"

    def _record_attempts(self) -> tuple[str | None, bool]:
        """Upload the hub's record; as _attempts."""
        with self.lock:
            text = self.hub_record()
        path = self.vault.write_text(self.vault.scratch / "hub" / RECORD, text)
        try:
            return self._attempts(path, self.retry)
        finally:
            path.unlink(missing_ok=True)

    def state(self) -> tuple[str, float, int]:
        """(idle, uploading, retrying or failed; seconds in the upload in flight; files waiting on disk)."""
        with self._cv:
            cur, n, held = self._current, sum(e.path is not None for e in self._waiting), self.held
        if self.failed:
            return "failed", 0.0, n
        if cur is not None:
            return "uploading", time.monotonic() - cur, n
        return ("retrying" if held else "idle"), 0.0, n

    def status_line(self) -> str:
        st, secs, n = self.state()
        return f"eval: upload {st}" + (f" {secs:.0f}s" if st == "uploading" else "") + f", {n} waiting"

    def _attempts(self, path: Path, delays: tuple[float, ...], then: str = "",
                  shorten: bool = False) -> tuple[str | None, bool]:
        """(None, False) once `path` is in the store, else (why it is not, whether it was refused: another pass would
        fail the same way). With `shorten`, drain() wakes the wait in progress and the pass ends on FINAL_RETRY."""
        delays, i = list(delays), 0
        while True:
            if self.full is not None:
                return self.full, True
            try:
                self.store.upload(path, self.prefix + path.name)
                return None, False
            except FileNotFoundError:
                return "local copy gone", True
            except Exception as e:  # noqa: BLE001 - labelled by hub.reason, never shown
                why = hub.reason(e)
                if hub.storage_full(e):
                    self.full = why
                    say(f"hub: upload of {path.name} refused: repo storage full; checkpoints stay local-only until "
                        "space is freed", err=True)
                    return why, True
                if not hub.retryable(e):
                    return why, True
            nxt = f", next in {delays[i]:g} s" if i < len(delays) else then
            say(f"hub: upload of {path.name} failed ({why}), attempt {i + 1} of {len(delays) + 1}{nxt}")
            if i == len(delays):
                return why, False
            if not shorten:
                time.sleep(delays[i])
            elif pause(self._wake, delays[i]):
                shorten = False
                delays[i + 1:] = FINAL_RETRY
                say(f"hub: end of run; {path.name} gets {len(FINAL_RETRY) + 1} more attempt(s) in this pass")
            i += 1

    def _ready(self) -> bool:
        return bool(self._waiting) and (self.held is None or self._kick)

    def _delays(self, entry: _Entry) -> tuple[float, ...]:
        if entry.quick:
            return ()
        if self._final and entry.kind in ("part", "transcript"):
            return FINAL_RETRY
        return self.retry

    def _drop(self, entry: _Entry, why: str) -> None:
        """A part or transcript out of the queue after a failed pass (caller holds _cv, not `lock`)."""
        name = entry.path.name
        if entry.kind == "part":
            with self.lock:
                ent = self.record["checkpoints"].get(name)
                if ent is not None:
                    ent["upload_skipped"] = why
            self.skipped.append(name)
        else:
            self.deferred.append(entry.path)

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._closed and not self._ready():
                    self._cv.wait()
                if not self._ready():
                    return  # closed, and nothing left or only a held file nobody asks for again
                self._kick = False
                entry = self._waiting.pop(0)
                path = entry.path
                if path is None:
                    self._record_waiting = False
                    if self._closed:
                        self.held = None
                        self._cv.notify_all()
                        continue
                self._current = time.monotonic()
                delays = self._delays(entry) if path is not None else self.retry
                shorten = path is not None and not entry.quick and not self._final and \
                    entry.kind in ("part", "transcript")
            name = RECORD if path is None else path.name
            last = entry.kind in ("part", "transcript") and (entry.quick or entry.passes >= 1)
            then = "" if last else ", next with the next file or at the end"
            why, refused = self._record_attempts() if path is None else self._attempts(path, delays, then, shorten)
            if why is None and path is not None:
                with self.lock:
                    self.on_hub.add(path.name)
                    if entry.checkpoint:
                        at = lora.utc()
                        self.confirmed[path.name] = at
                        ent = self.record["checkpoints"].get(path.name)
                        if ent is not None:
                            ent["status"], ent["uploaded_utc"] = "uploaded", at
            was_held = self.held
            dropped = False
            with self._cv:
                self._current = None
                if why is None:
                    self.n_uploaded += path is not None
                    self.held = None
                elif refused:
                    self.failed = f"{name} ({why})"
                elif path is None and self._closed:
                    self.held = None  # finish() uploads the full record itself
                else:
                    entry.passes += 1
                    if last:
                        self._drop(entry, why)
                        self.held, dropped = None, True
                    else:
                        self._waiting.insert(0, entry)
                        self._record_waiting |= path is None
                        self.held = f"{name} ({why})"
                self._cv.notify_all()
            if why is not None and refused:
                if self.full is None:  # a full repo was said once, in _attempts
                    say(f"hub: upload of {name} failed ({why}); it and later files stay local-only", err=True)
                return
            if dropped:
                n = entry.passes
                passes = f"{n} failed pass" + ("es" if n != 1 else "")
                if entry.kind == "part":
                    say(f"hub: {name} skipped after {passes} ({why}); later files go ahead", err=True)
                else:
                    say(f"hub: {name} left for the end of the run after {passes} ({why}); later files go ahead",
                        err=True)
                continue
            if why is not None:
                say(f"hub: upload of {name} failed ({why}); kept first in the queue, later files wait behind it",
                    err=True)
                continue
            if was_held:
                say(f"hub: {name} uploaded after an earlier failed pass ({was_held})")
            if path is None:
                say(f"hub: uploaded {RECORD}" + (f" (after {self._last})" if self._last else ""))
            else:
                self._last = path.name
                say(f"hub: uploaded {path.name}")
                self.put_record()  # after the file: the hub never holds a record naming one it lacks

    def drain(self, timeout: float) -> bool:
        """Start one more pass for a held file, then wait until every file put is in the store (or dropped from the
        queue), an upload was refused, a pass failed again, or `timeout`; True only in the first case."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cv:
            self._kick = self._final = True
            self._wake.set()
            self._cv.notify_all()
            while (self._waiting or self._current is not None) and not self.failed and \
                    not (self.held and not self._kick and self._current is None):
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._cv.wait(left)
            n = len(self._waiting) + (self._current is not None)
            stuck = self.failed or self.held
        if n and not stuck:
            say(f"hub: {n} upload(s) still pending after {timeout:.0f} s; left local-only")
        elif n and self.held:
            say(f"hub: {n} upload(s) left local-only behind {self.held}", err=True)
        return not n and not stuck

    def take_deferred(self) -> list[Path]:
        """The transcripts the queue handed to the end of the run, once."""
        with self._cv:
            out, self.deferred = self.deferred, []
        return out

    def reseal(self, path: Path) -> str:
        """Encrypt `path`'s plaintext again (a fresh age file key and nonce, so new bytes), in memory: the plaintext
        never touches disk. The record's sha256 for the file follows. Returns the new sha256."""
        self.vault.write_bytes(path, self.vault.read_bytes(path))
        sha = hub.sha256_file(path)
        name = path.name
        with self.lock:
            if (ent := self.record["checkpoints"].get(name)) is not None:
                ent.update(sha256=sha, bytes=path.stat().st_size)
            elif (m := TRANSCRIPT_RE.fullmatch(name)) and \
                    (fe := self.record["conditions"].get(m["cond"], {}).get("file_entry")) is not None:
                fe["sha256"] = sha
        if self.on_reseal is not None:
            self.on_reseal()
        return sha

    def upload_now(self, path: Path, retry: bool = True, reseal: bool = False) -> bool:
        """Upload `path` from the calling thread; True once it is in the store (or there is no store). Without
        `retry`, one attempt: a signal's grace has no room for the waits. With `reseal`, a file still refused with a
        retryable status after its attempts is encrypted again and tried once more on the same schedule: the hub has
        refused one ciphertext on every attempt while accepting any other bytes (testbed, Nov 2026)."""
        if self.store is None:
            return True
        why, refused = self._attempts(path, FINAL_RETRY if retry else ())
        if why is not None and not refused and retry and reseal and self.vault is not None:
            sha = self.reseal(path)
            say(f"hub: {path.name} re-encrypted after {why}; new sha256 {sha[:12]}")
            why, refused = self._attempts(path, FINAL_RETRY)
        if why is not None:
            say(f"hub: upload of {path.name} failed ({why}); left local-only", err=True)
        else:
            with self.lock:
                self.on_hub.add(path.name)
        return why is None

    def close(self) -> None:
        """No record upload starts after this."""
        with self._cv:
            self._closed = True
            if self.held and self._waiting and self._waiting[0].path is None:
                self.held = None
            self._waiting = [e for e in self._waiting if e.path is not None]
            self._record_waiting = False
            self._cv.notify_all()


class EvalHeartbeat(Heartbeat):
    """The heartbeat line, then the upload state on a log line of its own: the heartbeat line is the cell's fixed
    vocabulary (heartbeat.PROGRESS_RE), so the upload state goes to the run log beside it, where a stalled upload shows
    next to the step it stalls."""

    uploads: Uploads | None = None

    def beat(self) -> None:
        super().beat()
        if self.uploads is not None:
            say(self.uploads.status_line())


# --- the job ---------------------------------------------------------------------------------------------------------

def fingerprint(cfg: dict, dry: bool, pack: dict, items: dict, shots: dict | None = None,
                grpo: dict | None = None) -> str:
    """Everything that shapes a transcript: the config but [checkpoint], the harness code, the items and the sample
    that chose them, whether the adapter runs merged, and each k-shot condition's shots.

    Per-condition `attn_implementation` is omitted here (whether set or unset): a hub record started before the key
    existed must resume finished conditions when only a later condition gains it. The record's per-condition
    `condition_sha256` covers the effective attention; a mismatch refuses that condition.

    `[snapshot]` enters in its `source = "urls"` form (source "urls", no prefix, no revision) whatever the config
    says: those three are transport only, and every restored file is held to the manifest's sha256 either way. A urls
    config therefore hashes exactly as before the repo transport existed, so a hub record started under urls resumes
    its finished conditions after a switch to repo; the manifests, seed and the record's snapshot roots stay in.

    `grpo`, the GRPO checkpoint's record entry (run, step, ciphertext and plaintext sha256), enters only when the
    config has [adapter.grpo]; without it the body is what it always was."""
    body = {k: v for k, v in cfg.items() if not k.startswith("_") and k != "checkpoint"}
    # Strip optional per-condition attn so an unset key fingerprints as today's runs; the value lives in the record.
    ev = dict(body["eval"])
    ev["condition"] = [{k: v for k, v in c.items() if k != "attn_implementation"} for c in ev["condition"]]
    body["eval"] = ev
    # Snapshot transport is not identity (see docstring). Normalise to the urls form rather than dropping `source`:
    # records written before this rule hashed source = "urls", and dropping the key would refuse them.
    body["snapshot"] = {**{k: v for k, v in body["snapshot"].items() if k not in ("prefix", "revision")},
                        "source": "urls"}
    # item_set, not items: that key is the config's [items] section, which stays in.
    body.update(dry=dry, evalpack=pack.get("sha256"), adapter_merged=merges_adapter(cfg["eval"]["condition"]),
                item_set={s: {"items_sha256": v["items_sha256"], "ids_sha256": v["sample"]["ids_sha256"],
                           "strata": v["sample"]["strata"]} for s, v in items.items()})
    if shots:
        body["shots"] = {"file_sha256": shots["file_sha256"],
                         "conditions": {c: {"ids": r["ids"], "by_lang": r["by_lang"], "sha256": r["sha256"]}
                                        for c, r in shots["conditions"].items()}}
    if grpo is not None:
        body["adapter_grpo"] = {k: grpo[k] for k in ("run", "step", "ciphertext_sha256", "plaintext_sha256")}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def dumps_rows(rows: list[dict]) -> str:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)


def run_job(args, cfg: dict, vault: Vault, store, token: str | None, hb: Heartbeat, t_start: float) -> int:
    dry, ev, job = args.dry_run, cfg["eval"], cfg["job"]["name"]
    prefix = f"runs/{job}/"
    out = vault.out
    out.mkdir(parents=True, exist_ok=True)
    command = " ".join(sys.argv)
    device = torch.device("cuda" if torch.cuda.is_available() and not dry else "cpu")

    hb.update(phase="setup")
    root, pack = harness_root(dry)
    h = import_harness(root, pack)
    if why := template_key_problem(h, ev["format"], ev["template_key"]):
        raise ConfigError(why)
    stops = format_stops(h, ev["format"])
    sft = sft_config(cfg)
    grpo = grpo_config(cfg, sft)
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
            manifest_p, vdem_p, snap_seed, templates_dir = (args.dry_manifest or fx / "manifest.json",
                                                             args.dry_vdem_manifest or fx / "vdem" / "manifest.json",
                                                             args.dry_snapshot_seed,
                                                             args.dry_templates or dry_templates(cfg, fx))
        else:
            files, manifest_p, vdem_p, snap_seed, templates_dir = dry_items(cfg, h, work)
        # The dry pool is the build's own train split, beside the held-out files.
        pool_path = args.dry_shots or next(iter(files.values())).parent / "train.jsonl"
    else:
        files = fetch_items(cfg, token)
        pool_path = fetch_shots(cfg, token) if shot_conditions(cfg) else None
    items, all_items = {}, {}
    cap = cfg["items"]["max_items_per_split"]
    for split, f in files.items():
        n = check_rows(f, split, allowed)
        _, rows = h.items.load(f)
        rows = stratified_sample(rows, cap, cfg["items"]["sample_seed"], split)
        items[split] = {"file": f.name if dry else cfg["items"]["split"][split]["file"],
                        "file_sha256": hub.sha256_file(f), "rows_in_file": n, "n": len(rows),
                        "items_sha256": h.items.items_sha256(rows), "sample": sample_record(rows, cfg)}
        all_items[split] = rows
        say(f"eval: {split} {len(rows)} of {n} items, {len(items[split]['sample']['strata'])} family x lang strata")
    ordered = [it for s in cfg["items"]["split"] for it in all_items[s]]
    pool_rows = 0
    if shot_conditions(cfg):
        # Row-checked before the snapshot or any model: a test-split or private row in the pool refuses here.
        if not Path(pool_path).is_file():
            raise ConfigError(f"the shot pool {Path(pool_path).name} is not there (--dry-shots names another)")
        pool_rows = check_rows(pool_path, h.shots.SHOT_SPLIT, allowed)
    if not dry:
        cache = Path(os.environ.get("CLARA_CACHE") or Path.home() / ".cache" / "clara") / "eval" / job
        manifest_p, vdem_p = restore_snapshot(cfg, h, token, cache)
        snap_seed = cfg["snapshot"]["seed"]
    env = eval_env(h, manifest_p, snap_seed, vdem_p, ordered)
    say(f"eval: {len(ordered)} items over {len(items)} splits; snapshot roots match; "
        f"verticals {', '.join(env.verticals) or 'none'}"
        + "".join(f"; {k} {v}" for k, v in env.declaration().items()))
    shots, shots_rec = choose_shots(cfg, h, pool_path, pool_rows, ordered, env, dry)
    for name, (sel, k) in shots.items():
        say(f"eval: {name} {len(sel)} shots (k={k}) from the train pool, clear of every evaluated item")

    grpo_state = grpo_rec = None
    if grpo is not None:
        # Before the fingerprint, which holds both digests: the items and the shot pool have already passed.
        hb.update(phase="download")
        grpo_state, grpo_rec = open_grpo(args, cfg, grpo, sft, vault, store, dry)
        say(f"eval: GRPO checkpoint {grpo_rec['run']} step {grpo_rec['step']} held to its sha256 and opened")
    # A job without [adapter.grpo] calls fingerprint exactly as before (tests swap in frozen five-argument versions).
    fp = fingerprint(cfg, dry, pack, items, shots_rec) if grpo_rec is None else \
        fingerprint(cfg, dry, pack, items, shots_rec, grpo=grpo_rec)
    listing = lora.hub_names(store)
    record = lora.load_record(vault, store, prefix, listing)
    if record is not None and record.get("fingerprint") != fp:
        raise Fingerprint("the run record was written under another config, code or item set")
    if record is None:
        record = {"version": 1, "kind": "eval", "job": job, "fingerprint": fp, "checkpoints": {}, "conditions": {},
                  "sessions": []}
    record.update({"config": {"file": cfg["_name"], "sha256": cfg["_sha256"]}, "code": lora.code_identity(),
                   "evalpack": pack, "items": items,
                   "model": {k: cfg["model"][k] for k in ("id", "revision", "url", "licence", "licence_url")}
                   if not dry else {"id": "tiny random Gemma-2 (dry run)"},
                   "snapshot": env.roots(), **declared(env),
                   "licences": sorted({x for it in ordered + [s for sel, _ in shots.values() for s in sel]
                                       for x in it["licences"]})})
    if shots_rec is not None:
        record["shots"] = shots_rec
    # checkpoints: what writing parts cost the generating thread (encrypt, hash, record); uploads run beside it.
    cp = {"n": 0, "total_s": 0.0, "max_s": 0.0}
    session = {"started_utc": lora.utc(), "command": command, "resumed_at": None, "exit": None, "checkpoints": cp,
               "upload_failed": None}
    record["sessions"].append(session)
    # Before upload_earlier: a restarted condition's old parts are out of the record, so none of them is re-queued.
    if restarted := restart_changed(record, ev["condition"], cfg["model"]["attn_implementation"]):
        session["restarted"] = restarted
        for x in restarted:
            say(f"eval: {x['condition']} ran {x['n_done']} items under another attn_implementation "
                f"({x['attn_implementation']}); it restarts at item 1, finished conditions are kept")
    up = Uploads(store, prefix, record, vault=vault,
                 on_hub={n[len(prefix):] for n in listing if n.startswith(prefix)})
    hb.uploads = up
    log = [json.loads(ln) for ln in vault.read_text(LOG).splitlines() if ln.strip()] if (out / LOG).exists() else []
    prior = any(c.get("n_done") for c in record["conditions"].values())

    def write_record() -> Path:
        with up.lock:
            text = up.text = json.dumps(record, indent=1, sort_keys=True) + "\n"
        path = vault.write_text(RECORD, text)
        vault.write_text(LOG, "".join(json.dumps(r) + "\n" for r in log))
        return path

    up.on_reseal = write_record  # the local record follows a re-encrypted file's sha256 at once

    def finish(rc: int, wait: float, outputs: tuple[Path, ...] = ()) -> int:
        """Wait for the background uploads, then upload the transcripts the queue handed over, `outputs` and the run
        record from this thread, re-encrypting a transcript or output the hub keeps refusing. Any file that did not
        reach the store turns exit 0 or 75 into HUB_EXIT (a part the queue skipped does not); a signal keeps 143."""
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
            write_record()  # the local copy says what happened; the hub keeps the one before
        if rc == HUB_EXIT:
            why = up.failed or up.held or "see the hub lines above"
            say(f"eval: not every file reached the checkpoint repo ({why}); the local copies stand; rerun the same "
                "command to resume and upload them (refuse:eval-upload)", err=True)
        return rc

    def fetched(name: str) -> Path | None:
        """A recorded file, local copy first, then the hub's, held to its recorded sha256; None if neither."""
        ent = record["checkpoints"].get(name) or record["conditions"].get(name[len("transcript-"):-len(".jsonl.age")],
                                                                         {}).get("file_entry")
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

    def done_rows(cond: str, n_items: int) -> list[dict]:
        parts = sorted(((n, e) for n, e in record["checkpoints"].items() if e.get("condition") == cond),
                       key=lambda kv: kv[1]["items"][1])
        rows: list[dict] = []
        for name, ent in parts:
            if ent["items"][0] != len(rows):
                break
            path = fetched(name)
            if path is None:
                say(f"eval: {name} missing or not matching the record; its items run again")
                break
            got = [json.loads(ln) for ln in vault.read_text(path).splitlines() if ln.strip()]
            if len(got) != ent["items"][1] - ent["items"][0]:
                raise Fingerprint(f"{name} holds another number of rows than the record")
            rows += got
        if [r["id"] for r in rows] != [it["id"] for it in ordered[:len(rows)]]:
            raise Fingerprint(f"the progress parts of {cond} hold other items than this item set")
        return rows[:n_items]

    def write_part(cond: str, start: int, rows: list[dict]) -> None:
        """The rows since the last part, encrypted, in the record, and queued for upload: the generating thread
        never waits on the hub."""
        if not rows:
            return
        t0 = time.monotonic()
        hb.update(phase="checkpoint")
        end = start + len(rows)
        path = vault.write_text(f"part-{cond}-{end:06d}.age", dumps_rows(rows))
        with up.lock:
            record["checkpoints"][path.name] = {"step": n_done[0], "condition": cond, "items": [start, end],
                                                "sha256": hub.sha256_file(path), "bytes": path.stat().st_size,
                                                "status": "local-only", "written_utc": lora.utc()}
        write_record()
        up.put(path)
        dt = time.monotonic() - t0
        cp.update(n=cp["n"] + 1, total_s=round(cp["total_s"] + dt, 3), max_s=round(max(cp["max_s"], dt), 3))
        hb.update(phase="eval")

    def upload_earlier() -> None:
        """Files an earlier session wrote but did not get into the store, whose local ciphertext still matches the
        record, are queued first, in the order they were written. A part that session skipped, and a transcript, get
        one attempt before the queue skips the part or hands the transcript to finish()."""
        names = [n for n, e in sorted(record["checkpoints"].items(), key=lambda kv: kv[1].get("written_utc", ""))
                 if e.get("status") == "local-only"]
        names += [f"transcript-{n}.jsonl.age" for n, st in record["conditions"].items()
                  if st.get("complete") and prefix + f"transcript-{n}.jsonl.age" not in listing]
        todo = [out / n for n in names if (out / n).exists()
                and lora.verified(out / n, record["checkpoints"].get(n) or record["conditions"].get(
                    n[len("transcript-"):-len(".jsonl.age")], {}).get("file_entry")) is None]
        if todo and store is not None:
            say(f"hub: uploading {len(todo)} local-only file(s) from an earlier session")
            for p in todo:
                part = p.name.startswith("part-")
                up.put(p, checkpoint=part,
                       quick=not part or "upload_skipped" in record["checkpoints"].get(p.name, {}))

    upload_earlier()

    model = tok = peft = None
    adapter_rec = None
    merge = merges_adapter(ev["condition"])
    model_attn = cfg["model"]["attn_implementation"]
    loaded_attn = [model_attn]  # tracks the attention currently set on the loaded model

    def load_model():
        nonlocal tok, templates_dir
        hb.update(phase="load")
        if dry:
            return dry_base(sft), DryTokenizer()
        from transformers import AutoTokenizer

        with lora.model_dropper(cfg, token) as drop:
            snap = lora.download_model(cfg, token)
            tok = AutoTokenizer.from_pretrained(snap)
            m, how = lora.load_model(snap, None, False, model_attn, device)
        say(f"eval: model files at {cfg['model']['revision'][:12]} over HTTP, {drop.dropped} page-cache drops, "
            f"loaded ({how})")
        if ev["format"] in NATIVE:
            templates_dir = model_templates(snap, ev["template_key"], work)
        return m.eval(), tok

    def load_adapter(base):
        nonlocal adapter_rec, grpo_state
        hb.update(phase="download")
        a = cfg["adapter"]
        if dry:
            ct = args.dry_adapter or out / "dry-adapter.age"
            if not ct.exists():
                ct = write_dry_adapter(sft, vault, "dry-adapter.age")
            want, step = hub.sha256_file(ct), 1
        else:
            step, want = a["step"], a["sha256"]
            ct = out / f"adapter-{a['run']}-step-{step:06d}.age"
            if not (ct.exists() and hub.sha256_file(ct) == want):
                ct.unlink(missing_ok=True)
                if store is None or not lora.fetch(store, f"runs/{a['run']}/step-{step:06d}.age", ct, vault.scratch):
                    raise AdapterRefusal("the adapter checkpoint could not be fetched from the checkpoint repo")
        if hub.sha256_file(ct) != want:
            raise AdapterRefusal("the adapter checkpoint's ciphertext does not match adapter.sha256")
        hb.update(phase="load")
        state, plain_sha = open_adapter(vault, Path(ct))
        peft_model = apply_adapter(base, state, sft, dry, device)
        del state
        adapter_rec = {"run": a["run"], "step": step, "ciphertext_sha256": want, "plaintext_sha256": plain_sha}
        if grpo is not None:
            # The GRPO policy is the SFT-merged base plus its own LoRA (grpo_job.wrap_policy).
            peft_model = apply_grpo(merge_adapter(peft_model), grpo_state, grpo, dry, device)
            grpo_state = None
            adapter_rec["grpo"] = grpo_rec
        record["adapter"] = {**adapter_rec, "merged": merge}
        if merge:
            peft_model = merge_adapter(peft_model)
        say(f"eval: adapter {a['run']} step {step} loaded"
            + (f", GRPO {grpo_rec['run']} step {grpo_rec['step']} on it" if grpo is not None else "")
            + (", merged into the base weights" if merge else ""))
        return peft_model

    def check_condition_attn(st: dict, name: str, want: str, want_sha: str) -> None:
        """Refuse a resume whose finished or in-progress parts were written under another attention implementation.
        A record without condition_sha256 (hub runs before the key) is treated as the [model] default."""
        got = recorded_sha(st, model_attn)
        if got is not None and got != want_sha:
            raise Fingerprint(f"condition {name} was run under another attn_implementation")

    n_total = len(ordered) * len(ev["condition"])
    n_done = [sum(min(c.get("n_done", 0), len(ordered)) for c in record["conditions"].values())]
    t_part = time.monotonic()
    rows_all: dict[str, tuple[dict, list[dict]]] = {}
    for ci, c in enumerate(ev["condition"]):
        name = c["name"]
        want_attn = condition_attn(c, model_attn)
        want_sha = condition_sha(want_attn)
        st = record["conditions"].setdefault(name, {"n_done": 0, "complete": False})
        check_condition_attn(st, name, want_attn, want_sha)
        tfile = f"transcript-{name}.jsonl.age"
        if st.get("complete") and fetched(tfile) is not None:
            # Legacy complete rows: stamp the inferred attention so the record and report carry it.
            stamped = ("attn_implementation" not in st) or ("condition_sha256" not in st)
            st.setdefault("attn_implementation", want_attn)
            st.setdefault("condition_sha256", want_sha)
            if stamped:
                write_record()
            text = vault.read_text(out / tfile)
            lines = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
            rows_all[name] = (stamp_attn(lines[0], st["attn_implementation"]), lines[1:])
            say(f"eval: {name} already done ({len(lines) - 1} items), left as written")
            continue
        if STOP:
            say(f"eval: stopped before {name}; rerun the same command to resume (refuse:stopped)", err=True)
            return finish(SIGNAL_EXIT, 50.0 - (time.monotonic() - STOP.at))
        if up.failed:
            say(f"eval: stopped before {name}: an upload failed", err=True)
            return finish(HUB_EXIT, args.upload_wait)
        rows = done_rows(name, len(ordered))
        if prior and session["resumed_at"] is None:
            session["resumed_at"] = {"condition": name, "item": len(rows)}
            say(f"eval: resuming at {name}, item {len(rows) + 1} of {len(ordered)}")
        n_done[0] = sum(record["conditions"][x["name"]].get("n_done", 0) for x in ev["condition"][:ci]) + len(rows)
        if model is None:
            model, tok = load_model()
            loaded_attn[0] = model_attn
            if dry:
                model.generation_config.pad_token_id = DryTokenizer.eos_token_id
        if c["adapter"] and peft is None:
            peft = load_adapter(model)
            if merge:
                model = peft  # the base weights now hold the adapter; no condition after this one runs without it
        net = peft if c["adapter"] else (peft or model)
        if loaded_attn[0] != want_attn:
            set_attn(net, want_attn)
            loaded_attn[0] = want_attn
            say(f"eval: {name} attn_implementation={want_attn}")
        st.update(attn_implementation=want_attn, condition_sha256=want_sha)
        base_ctx = peft.disable_adapter if (peft is not None and not merge and not c["adapter"]) else None
        label = cfg["model"]["id"] if not dry else "tiny random Gemma-2 (dry run)"
        backend = JobBackend(h, net, tok, label, cfg["model"]["revision"],
                             cfg["dry_run"]["max_new_tokens"] if dry else ev["max_new_tokens"], device,
                             adapter_rec if c["adapter"] else None, base_ctx, attn_implementation=want_attn,
                             stop_tokens=stops)
        fmt = h.run.make_format(ev["format"], env, templates_dir, ev["template_key"], ev["enums"])
        for item in ordered:
            backend.admit(item)
        sel, k = shots.get(name, (None, None))
        shot_kw = {"shots": sel, "k": k} if sel else {}
        hb.update(phase="eval", step=n_done[0])
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        pending, start, meta = [], len(rows), None
        for item in ordered[len(rows):]:
            if up.failed:
                write_part(name, start, pending)
                st["n_done"] = len(rows)
                say(f"eval: stopped in {name} after item {len(rows)}: an upload failed", err=True)
                return finish(HUB_EXIT, args.upload_wait)
            if STOP:
                write_part(name, start, pending)
                st["n_done"] = len(rows)
                say(f"eval: stopped in {name} after item {len(rows)}; rerun the same command to resume "
                    "(refuse:stopped)", err=True)
                return finish(SIGNAL_EXIT, 50.0 - (time.monotonic() - (STOP.at or time.monotonic())))
            t0 = time.monotonic()
            try:
                meta, [row] = h.run.run_condition(name, [item], env, backend, fmt, seed=ev["seed"],
                                                   max_turns=ev["max_turns"], closed_book=not c["tools"], **shot_kw)
            except torch.OutOfMemoryError as e:
                e.clara_oom = {"condition": name, "item": len(rows) + 1, "turn": backend.turn,
                               "prompt_tokens": backend.prompt_tokens, "max_memory_allocated": cuda_peak(device)}
                raise
            # The item's KV cache and logits are garbage once generate returns; hand the blocks back to the driver
            # so the next item's prefill starts from the weights alone. Peak per condition, across sessions.
            peak = cuda_peak(device)
            if peak is not None:
                torch.cuda.empty_cache()
            prev = st.get("max_memory_allocated")
            st["max_memory_allocated"] = peak if prev is None else max(prev, peak or 0)
            rows.append(row)
            pending.append(row)
            n_done[0] += 1
            st["n_done"] = len(rows)
            log.append({"step": n_done[0], "condition": name, "item": len(rows), "outcome": row["outcome"],
                        "n_turns": row["n_turns"], "total": row["total"], "accuracy": row["accuracy"],
                        "s_item": round(time.monotonic() - t0, 3)})
            hb.update(phase="eval", step=n_done[0])
            if len(rows) == 1 or len(rows) % 10 == 0 or len(rows) == len(ordered):
                say(f"eval: {name} item {len(rows)}/{len(ordered)} ({n_done[0]}/{n_total}) outcome {row['outcome']} "
                    f"total {row['total']:.3f}")
            if args.kill_after_items == n_done[0]:
                os.kill(os.getpid(), signal.SIGTERM)
            if args.throttle:
                time.sleep(args.throttle)
            chunk_over = time.monotonic() - t_start >= args.max_minutes * 60
            if chunk_over or len(pending) >= ev["checkpoint_items"] or \
                    time.monotonic() - t_part >= ev["checkpoint_minutes"] * 60:
                write_part(name, start, pending)
                start, pending, t_part = len(rows), [], time.monotonic()
                if chunk_over and len(rows) < len(ordered):
                    say(f"eval: chunk of {args.max_minutes:g} min done at {name} item {len(rows)}; rerun the same "
                        "command to continue")
                    return finish(CHUNK_EXIT, args.upload_wait)
        write_part(name, start, pending)
        # The condition's file as agent.run writes it: its meta line with the whole item set, then the rows.
        meta = dict(meta or h.run.run_condition(name, ordered[:1], env, backend, fmt, seed=ev["seed"],
                                                max_turns=ev["max_turns"], closed_book=not c["tools"], **shot_kw)[0])
        meta.update(items_file=None, items_file_sha256=None, items_sha256=h.items.items_sha256(ordered),
                    n_items=len(ordered), splits=items, attn_implementation=want_attn)
        if sel:
            # The per-item meta accounts for one item's language; the file's covers the whole item set.
            meta["shots"] = shots_rec["conditions"][name]
        hb.update(phase="encrypt")
        path = vault.write_text(tfile, dumps_rows([meta] + rows))
        st.update(complete=True, n_done=len(rows), file_entry={"sha256": hub.sha256_file(path)},
                  written_utc=lora.utc(), attn_implementation=want_attn, condition_sha256=want_sha)
        write_record()
        up.put(path, checkpoint=False)
        rows_all[name] = (meta, rows)
        say(f"eval: {name} done, {len(rows)} items, mean total {sum(r['total'] for r in rows) / len(rows):.3f}")
        if loaded_attn[0] != model_attn and (peft or model) is not None:
            set_attn(peft or model, model_attn)
            loaded_attn[0] = model_attn

    hb.update(phase="report")
    summaries = [h.report.summary(meta, rows, n_boot=ev["n_boot"], seed=ev["report_seed"])
                 for meta, rows in (rows_all[c["name"]] for c in ev["condition"])]
    labels = {"licences": record["licences"],
              "licence": SHARE_ALIKE if SHARE_ALIKE in record["licences"] else record["licences"][0]}
    md = h.report.markdown(summaries) + "\n"
    if grpo_rec is not None:
        md += "\n" + adapter_md({**record.get("adapter", {}), "grpo": grpo_rec})
    report = vault.write_text("REPORT.md.age", md)
    summary = vault.write_text("summary.json.age", json.dumps(summaries, indent=1, sort_keys=True) + "\n")
    record["outputs"] = [{"path": p.name, **labels} for p in
                         [out / f"transcript-{c['name']}.jsonl.age" for c in ev["condition"]] + [report, summary]]
    say(f"eval: done, {len(ev['condition'])} conditions over {len(ordered)} items; REPORT.md.age written")
    return finish(0, args.upload_wait, (report, summary))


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
                    help="SIGTERM ourselves after the N-th item of the run")
    ap.add_argument("--dry-items", type=Path, default=None, help="dry run: a dir of <split>.jsonl item files")
    ap.add_argument("--dry-manifest", type=Path, default=None)
    ap.add_argument("--dry-vdem-manifest", type=Path, default=None)
    ap.add_argument("--dry-snapshot-seed", type=int, default=7)
    ap.add_argument("--dry-templates", type=Path, default=None)
    ap.add_argument("--dry-adapter", type=Path, default=None, help="dry run: an adapter checkpoint (age) to load")
    ap.add_argument("--dry-grpo-adapter", type=Path, default=None,
                    help="dry run: a GRPO checkpoint (age) to load with [adapter.grpo]")
    ap.add_argument("--dry-shots", type=Path, default=None,
                    help="dry run: the shot pool (default train.jsonl beside the dry item files)")
    ap.add_argument("--dry-steps", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    dry_only = (args.dry_items, args.dry_manifest, args.dry_vdem_manifest, args.dry_templates, args.dry_adapter,
                args.dry_shots, args.dry_grpo_adapter)
    if not args.dry_run and any(x is not None for x in dry_only):
        ap.error("--dry-items, --dry-manifest, --dry-vdem-manifest, --dry-templates, --dry-adapter, --dry-shots and "
                 "--dry-grpo-adapter are dry-run options")
    if args.dry_steps is not None:
        ap.error("--dry-steps is lora.py's; the eval job has no steps to shorten")

    STOP.install()
    lora.quiet_libraries()
    try:
        cfg = load_config(args.config, args.dry_run)
    except ConfigError as e:
        say(f"eval: {e} (refuse:eval-config)", err=True)
        return CONFIG_EXIT
    if not args.dry_run and (why := grpo_unset(cfg)):
        say(f"eval: {why} (refuse:eval-config)", err=True)
        return CONFIG_EXIT
    try:
        token = hub.take_token(cfg["model"]["token_env"])
    except hub.MalformedToken as e:
        say(f"eval: {e} (refuse:lora-token)", err=True)
        return REFUSED
    if token:
        lora._SECRETS.append(token)
    if not args.dry_run:
        gate.consume_token("eval")
        import precheck

        rc, msg = precheck.check(cfg["model"], token, write_repo=cfg["checkpoint"]["hub_repo"])
        say(msg, err=bool(rc))
        if rc:
            return rc
        if why := lora.bound_recipient_problem(cfg):
            say(f"eval: {why} (refuse:lora-bound-key)", err=True)
            return KEY_EXIT
    else:
        say("eval: precheck skipped (dry run: tiny random model, fixture items, nothing downloaded)")
    if args.max_minutes is None:
        args.max_minutes = float(cfg["checkpoint"]["chunk_minutes"])
    if args.out is None:
        if "CLARA_OUT" not in os.environ:
            ap.error("CLARA_OUT is not set: source bella/env.sh first, or pass --out")
        args.out = Path(os.environ["CLARA_OUT"]) / "lora" / cfg["job"]["name"]
    args.out = args.out.resolve()
    if args.dry_run:
        try:
            torch.set_num_threads(torch_threads(True))
        except ValueError as e:
            ap.error(str(e))
    t_start = time.monotonic()
    try:
        vault = Vault(args.out)
    except CryptoError:
        say("eval: the job keys did not load (crypto.py check) (refuse:lora-keys)", err=True)
        return KEY_EXIT
    try:
        store = lora.open_store(args, cfg, token)
        with EvalHeartbeat("eval", args.heartbeat_interval) as hb:
            return run_job(args, cfg, vault, store, token, hb, t_start)
    except PrivateItems as e:
        say(f"eval: {e} (refuse:eval-private)", err=True)
        return REFUSED
    except AdapterRefusal as e:
        say(f"eval: {e} (refuse:eval-adapter)", err=True)
        return KEY_EXIT
    except Fingerprint as e:
        say(f"eval: {e}; move the output dir aside to start over (refuse:eval-fingerprint)", err=True)
        return CONFIG_EXIT
    except ConfigError as e:
        say(f"eval: {e} (refuse:eval-config)", err=True)
        return CONFIG_EXIT
    except Exception as e:  # noqa: BLE001 - the text may quote an item or a request; it goes encrypted
        if type(e).__name__ in ("ItemError", "PrivacyError", "LicenceError", "SnapshotError", "TemplateFileError"):
            say(f"eval: the harness refused the items or snapshot ({type(e).__name__}) (refuse:eval-config)", err=True)
            code = CONFIG_EXIT
        else:
            code = 1
        # An OutOfMemoryError names where it hit in numbers, so the next one is diagnosable without crash.txt.age.
        where = oom_line(e.clara_oom) if isinstance(getattr(e, "clara_oom", None), dict) else ""
        try:
            vault.write_text("crash.txt.age", lora.mask("".join(traceback.format_exception(e))))
            if code == 1:
                say(f"eval: crashed ({type(e).__name__}){where}; traceback in crash.txt.age (refuse:eval-crash)",
                    err=True)
        except Exception:  # noqa: BLE001
            if code == 1:
                say(f"eval: crashed ({type(e).__name__}){where} (refuse:eval-crash)", err=True)
        return code
    finally:
        vault.close()


if __name__ == "__main__":
    sys.exit(main())
