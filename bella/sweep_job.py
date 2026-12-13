"""LoRA sweep for the BELLA II A100 (bella/jobs/sweep-*.toml): a list of small LoRA runs on one proxy base, trained back
to back in one attended session, each scored on a fixed held-out set, ranked in one encrypted results file.

    bash bella/run.sh lora --config bella/jobs/sweep-qwen35-gov.toml --max-minutes 450 --assistant-disabled-confirmed
    python bella/sweep_job.py --config bella/jobs/sweep-qwen35-gov.toml --dry-run --out DIR   # CPU drill

A sweep config is a whole lora.py config, the recipe every run starts from, plus [sweep], [items], [snapshot] and
[eval]. A [[sweep.run]] row names the run (`id`) and may set the knobs lora.py reads (`lr`, `r`, `alpha`, `epochs`,
`max_seq_len`) and `family_weights`. Each run, in config order:

1. Its lora config: the base with the row's knobs, job name <sweep>-<id>, and a `sweep_run` table (the row's family
   weights, the budget, the seed) that lora.fingerprint covers, so a checkpoint resumes only under its own row.
2. Training by lora.run_job itself, into <out>/runs/<id>/ and the hub's runs/<sweep>-<id>/: the SFT job's memory gate,
   checkpoints, resume, SIGTERM handling, chunk end and uploads. Its train rows are the pinned train file resampled
   (resample): rows drawn with replacement, each with odds proportional to its family's weight (1 when the row does
   not name the family, 0 drops it), seeded by [sweep] seed alone, until the drawn rows hold [sweep] tokens // epochs
   input tokens after the max_seq_len cut, rounded up to whole optimizer steps. Rows lora.py would drop are never
   drawn. Every run thus trains on the same number of tokens, and runs with the same weights and max_seq_len train
   on the same rows. The dev loss is lora.py's, on every row of the dev file ([data] eval_items is above its length),
   before and after training, binned by family in the same forward pass (run_rows, dev_loss_by_family). The before
   pass is the base model's: computed once, by the first run, kept in the sweep record and reused by every later
   run and session.
3. Scoring: the run's final checkpoint, held to the sha256 in its run record, decrypted into tmpfs, applied to the
   base and merged (eval_job.open_adapter, apply_adapter, merge_adapter); then eval_job's generation (JobBackend) and
   the harness's scripted scoring (agent.run.run_condition, agent.report.summarise) on a fixed subset of training/'s
   json-tools/1 dev split: [items] per_family items of each family, the smallest sha256("<sample_seed>:dev:<id>"),
   with tools, zero-shot, greedy.

The sweep record (record.json.age, uploaded to runs/<sweep>/) holds each run's state: `trained` (the final checkpoint
and lora's metrics), its scored rows as they finish, then `done`. A new session skips done runs, scores a trained run
from its checkpoint without training it again, resumes scoring after the last scored item, and hands an unfinished
run back to lora.run_job, which resumes it from its newest checkpoint. A run already trained under another
fingerprint, or rows scored on another item set or harness, refuse the job: move the output dir aside to start over.

results.json.age, rewritten after each run: per run its knobs, steps, tokens, dev loss overall and per family,
accuracy and reward components per family, tokens/s, wall time and peak memory, and the ranking (rank_key: the macro
mean of the per-family dev loss after training, then macro accuracy, then id). Every file is age-encrypted to the operator host and the job recipient; run.sh seals the run dir (pack.py)
on exit. Printed lines carry run ids, counts, losses and times only.

Exits: 0 done, 75 the chunk ran out (rerun), 143 signal (rerun), 2 config, 5 refused, 8 keys, 1 crash.

--dry-run: lora.py's tiny random model, synthetic span records with the families in turn ([sweep.dry_run] records),
the [sweep.dry_run] token budget, scored on the dev items training/'s build writes from its committed fixture snapshot
([sweep.dry_run] dev_items of them). Nothing is downloaded. --kill-after-run N sends SIGTERM to itself once the N-th
run of the session is done.
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import copy
import gc
import hashlib
import json
import os
import random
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

import torch  # noqa: E402

import eval_job  # noqa: E402
import gate  # noqa: E402
import hub  # noqa: E402
import lora  # noqa: E402
from crypto import CryptoError, Vault, hf_token_var  # noqa: E402
from heartbeat import INTERVAL, Heartbeat  # noqa: E402

LONG_JOB = True
HEARTBEAT = True

CHUNK_EXIT, SIGNAL_EXIT, REFUSED, CONFIG_EXIT, KEY_EXIT = 75, 143, 5, 2, 8
# One flag for the whole process: lora.run_job checks it between steps, the sweep between runs and scored items.
STOP = lora.STOP
say = lora.say
RECORD, RESULTS = lora.RECORD, "results.json.age"
PLACEHOLDERS = (lora.TODO, lora.PIN)
RUN_ID_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,23}", re.ASCII)
CONDITION = "tools-lora"
# Every family training/'s build writes (clara_train/build.py MIX and VERTICAL_MIX, compose_items.py MIX);
# tests/test_sweep_job.py holds the two equal. A family weight naming anything else is refused.
FAMILIES = ("abstention", "appraisal", "budget", "change", "clarify", "comparison", "composite", "compute", "fiscal",
            "health", "lookup", "memo", "planning", "policy", "summary")
# The lora.py knobs a [[sweep.run]] row may set: row key -> (section, key, type).
KNOBS = {"lr": ("train", "lr", float), "r": ("lora", "r", int), "alpha": ("lora", "alpha", int),
         "epochs": ("train", "epochs", int), "max_seq_len": ("train", "max_seq_len", int)}
RUN_KEYS = ("id", "note", "family_weights", *KNOBS)
# section -> key -> type, the sections lora.py does not read. Every key is required, any other refused.
EXTRA: dict[str, dict[str, type | tuple]] = {
    "sweep": {"tokens": int, "seed": int, "run": list, "dry_run": dict},
    "items": {"repo_type": str, "id": str, "revision": str, "url": str, "file": str, "sha256": str, "licence": str,
              "licence_url": str, "provenance": str, "allowed_licences": list, "per_family": int, "sample_seed": int},
    "snapshot": {"manifest": str, "vdem_manifest": str, "source": str, "prefix": str, "revision": str,
                 "seed": (int, str)},
    "eval": {"format": str, "template_key": str, "enums": str, "max_turns": int, "max_new_tokens": int, "seed": int,
             "n_boot": int, "report_seed": int},
}
DRY_KEYS = {"tokens": int, "records": int, "dev_items": int, "per_family": int, "max_new_tokens": int}
# What a dry run never reads (it builds its own items on training/'s fixture snapshot): placeholders allowed there.
DRY_FILLS = {("items", "revision"), ("items", "file"), ("items", "sha256"), ("snapshot", "seed")}


class ConfigError(lora.ConfigError):
    pass


class Fingerprint(ConfigError):
    """Work already done under another config, item set or harness: refused, never redone silently."""


# --- config ----------------------------------------------------------------------------------------------------------

def _typed(v, types) -> bool:
    types = types if isinstance(types, tuple) else (types,)
    return isinstance(v, types) and not (isinstance(v, bool) and bool not in types)


def _tname(types) -> str:
    return " or ".join(t.__name__ for t in (types if isinstance(types, tuple) else (types,)))


def base_config(raw: dict) -> dict:
    """The lora.py config every run starts from: the sections lora.py reads, copied."""
    return {k: copy.deepcopy(v) for k, v in raw.items() if k in lora.SCHEMA}


def placeholder_fields(raw: dict) -> list[tuple[str, str]]:
    return [(sec, k) for sec in EXTRA for k, v in (raw.get(sec) or {}).items()
            if isinstance(v, str) and any(p in v for p in PLACEHOLDERS)]


def run_problems(row, n: int, ids: set[str]) -> list[str]:
    """Why [[sweep.run]] row n is refused; adds its id to `ids`."""
    if not isinstance(row, dict):
        return [f"sweep.run {n}: not a table"]
    where = f"sweep.run {row.get('id', n)!s}"
    problems = []
    for k in row:
        if k in ("tokens", "steps"):
            problems.append(f"{where}: {k} is not a run knob; every run trains on [sweep] tokens")
        elif k not in RUN_KEYS:
            problems.append(f"{where}: unknown key {k}")
    rid = row.get("id")
    if not isinstance(rid, str) or not RUN_ID_RE.fullmatch(rid):
        problems.append(f"sweep.run {n}: id must be a short lower-case name ([a-z0-9-], at most 24)")
    elif rid in ids:
        problems.append(f"{where}: duplicate id")
    else:
        ids.add(rid)
    if "note" in row and not isinstance(row["note"], str):
        problems.append(f"{where}: note must be str")
    for k, (_, _, typ) in KNOBS.items():
        if k in row and (not _typed(row[k], typ) or row[k] <= 0):
            problems.append(f"{where}: {k} must be a positive {typ.__name__}")
    fw = row.get("family_weights", {})
    if not isinstance(fw, dict):
        problems.append(f"{where}: family_weights must be a table")
    else:
        for fam, w in fw.items():
            if fam not in FAMILIES:
                problems.append(f"{where}: family_weights names {fam!r}, not a family training/ builds")
            elif not _typed(w, (int, float)) or w < 0 or w != w or w == float("inf"):
                problems.append(f"{where}: family_weights.{fam} must be a finite number >= 0")
        if set(FAMILIES) <= set(fw) and not any(_typed(w, (int, float)) and w > 0 for w in fw.values()):
            problems.append(f"{where}: family_weights drop every family")
    return problems


def validate(raw: dict, dry: bool = False) -> list[str]:
    problems = [f"unknown section [{s}]" for s in raw if s not in lora.SCHEMA and s not in EXTRA]
    problems += lora.validate(base_config(raw))
    for sec, keys in EXTRA.items():
        tbl = raw.get(sec)
        if not isinstance(tbl, dict):
            problems.append(f"missing section [{sec}]")
            continue
        problems += [f"unknown key {sec}.{k}" for k in tbl if k not in keys]
        for k, typ in keys.items():
            if k not in tbl:
                problems.append(f"missing key {sec}.{k}")
            elif not _typed(tbl[k], typ):
                problems.append(f"{sec}.{k} must be {_tname(typ)}")
    if problems:
        return problems
    for sec, k in placeholder_fields(raw):
        if not (dry and (sec, k) in DRY_FILLS):
            problems.append(f"{sec}.{k} is a placeholder: the maintainer pins it after building and uploading the "
                            "data")
    held = {f for f in placeholder_fields(raw)}
    sw, it, sn, ev, d = raw["sweep"], raw["items"], raw["snapshot"], raw["eval"], raw["data"]
    if not lora.is_spans(d):
        problems.append(f"data.format must be one of {', '.join(lora.SPANS_FORMATS)}: the sweep weights rows by family")
    elif d["format"] != f"{ev['format']}-spans":
        problems.append(f"eval.format {ev['format']} must be the template data.format {d['format']} was rendered in")
    if ev["format"] not in eval_job.NATIVE:
        problems.append(f"eval.format must be one of {', '.join(eval_job.NATIVE)}")
    if sw["tokens"] < 1:
        problems.append("sweep.tokens must be positive")
    if raw["train"]["micro_batch"] != 1:
        problems.append("train.micro_batch must be 1: the per-family dev loss reads each dev row's own forward pass")
    dr = sw["dry_run"]
    problems += [f"unknown key sweep.dry_run.{k}" for k in dr if k not in DRY_KEYS]
    for k, typ in DRY_KEYS.items():
        if not _typed(dr.get(k), typ) or dr[k] < 1:
            problems.append(f"sweep.dry_run.{k} must be a positive {typ.__name__}")
    runs = sw["run"]
    if not runs:
        problems.append("sweep.run: no runs")
    ids: set[str] = set()
    for n, row in enumerate(runs):
        problems += run_problems(row, n, ids)
    if ("items", "revision") not in held and not lora.REV_RE.fullmatch(it["revision"]):
        problems.append("items.revision must be a 40-hex commit hash")
    if ("items", "sha256") not in held and not lora.SHA256_RE.fullmatch(it["sha256"]):
        problems.append("items.sha256 must be the file's 64-hex sha256")
    if ("items", "file") not in held and (not eval_job.PATH_RE.fullmatch(it["file"]) or ".." in it["file"]
                                          or not it["file"].endswith(".jsonl")):
        problems.append("items.file must be a .jsonl path in the items repo")
    if it["file"] in (d["file"], d["dev_file"]):
        problems.append("items.file must be the json-tools/1 dev split, not a rendered training file")
    if it["repo_type"] not in lora.DATA_REPO_TYPES or not it["url"].startswith("https://") \
            or not it["licence_url"].startswith("https://"):
        problems.append("items.repo_type must be dataset or model, items.url and items.licence_url https")
    lic = it["allowed_licences"]
    if not lic or not all(isinstance(x, str) and x.strip() for x in lic):
        problems.append("items.allowed_licences must be a non-empty list of licence ids")
    if it["per_family"] < 1:
        problems.append("items.per_family must be positive")
    if sn["source"] not in eval_job.SNAPSHOT_SOURCES:
        problems.append(f"snapshot.source must be one of {', '.join(eval_job.SNAPSHOT_SOURCES)}")
    if sn["source"] == "repo" and not lora.REV_RE.fullmatch(sn["revision"]):
        problems.append("snapshot.revision must be a 40-hex commit hash")
    if isinstance(sn["seed"], str) and ("snapshot", "seed") not in held:
        problems.append("snapshot.seed must be int")
    for k in ("max_turns", "max_new_tokens", "n_boot"):
        if ev[k] < 1:
            problems.append(f"eval.{k} must be positive")
    if problems:
        return problems
    # Each run's own lora config must stand as a lora.py config: its knobs and its job name.
    for row in runs:
        rc = run_config(raw, row, dry)
        problems += [f"sweep.run {row['id']}: {p}" for p in lora.validate({k: v for k, v in rc.items()
                                                                          if k in lora.SCHEMA})]
    return problems


def load_config(path: Path, dry: bool = False) -> dict:
    path = Path(path)
    try:
        data = path.read_bytes()
        raw = tomllib.loads(data.decode())
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"config {path.name} unreadable ({type(e).__name__})") from None
    problems = validate(raw, dry)
    if problems:
        raise ConfigError(f"config {path.name} refused: " + "; ".join(problems))
    raw["_sha256"] = hashlib.sha256(data).hexdigest()
    raw["_name"] = path.name
    return raw


def is_sweep_config(path: Path) -> bool:
    """Whether a config is a sweep's ([sweep] section): lora_smoke.py hands those here."""
    try:
        return "sweep" in tomllib.loads(Path(path).read_text())
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return False


def budget(cfg: dict, dry: bool) -> int:
    return cfg["sweep"]["dry_run"]["tokens"] if dry else cfg["sweep"]["tokens"]


def run_config(cfg: dict, row: dict, dry: bool = False) -> dict:
    """Run `row`'s lora config: the base with its knobs, its own job name, and the `sweep_run` table that puts the
    row's data plan into lora.fingerprint. lora.run_job and eval_job.apply_adapter read it as any lora config."""
    rc = base_config(cfg)
    for k, (sec, key, _) in KNOBS.items():
        if k in row:
            rc[sec][key] = row[k]
    rc["job"]["name"] = f"{cfg['job']['name']}-{row['id']}"
    rc["sweep_run"] = {"id": row["id"], "tokens": budget(cfg, dry), "seed": cfg["sweep"]["seed"],
                       "family_weights": {f: float(w) for f, w in sorted(row.get("family_weights", {}).items())}}
    rc["_name"], rc["_sha256"] = cfg.get("_name", ""), cfg.get("_sha256", "")
    return rc


def knobs(cfg: dict, row: dict) -> dict:
    """The lora.py knob values a run trains with, the base's where the row sets none."""
    return {k: row.get(k, cfg[sec][key]) for k, (sec, key, _) in KNOBS.items()}


# --- train rows ------------------------------------------------------------------------------------------------------

def family_weight(weights: dict, family: str) -> float:
    return float(weights.get(family, 1.0))


def resample(families: list[str], lengths: list[int | None], weights: dict, tokens: int, seed: int,
             per_step: int) -> list[int]:
    """Indices into the train rows, drawn with replacement: row i has odds family_weight(families[i]) when
    lengths[i] is set (None: a row lora.py drops at this max_seq_len), 0 otherwise. Draws until the drawn rows hold at
    least `tokens` input tokens and fill whole optimizer steps of `per_step` rows. Same inputs, same indices: the
    stream is random.Random(seed), one random() per draw, mapped through the cumulative weights in row order."""
    pool = [i for i, (f, n) in enumerate(zip(families, lengths)) if n and family_weight(weights, f) > 0]
    if not pool:
        raise ConfigError("family_weights and max_seq_len leave no train row to draw")
    cum, acc = [], 0.0
    for i in pool:
        acc += family_weight(weights, families[i])
        cum.append(acc)
    rng = random.Random(seed)
    out, total = [], 0
    while total < tokens or len(out) % per_step:
        out.append(pool[min(bisect.bisect_right(cum, rng.random() * acc), len(pool) - 1)])
        total += lengths[out[-1]]
    return out


_LENGTHS: dict[tuple, list[tuple[int, int] | None]] = {}


def token_lengths(tok, rows: list[dict], seq: int, key: tuple | None = None) -> list[tuple[int, int] | None]:
    """Each row's (input tokens, trained tokens) as lora.encode_spans cuts and labels it at `seq`, None for a row it
    drops. One row at a time, so only the counts are ever held; cached per `key` (the train file's pin and seq) for
    the session's later runs."""
    if key is not None and key in _LENGTHS:
        return _LENGTHS[key]
    out = []
    for r in rows:
        (enc,) = lora.encode_spans(tok, [r], seq)
        out.append(None if enc is None else (len(enc[0]), sum(1 for y in enc[1][1:] if y != -100)))
    if key is not None:
        _LENGTHS[key] = out
    return out


def plan_rows(train: list[dict], rc: dict, tok, dry: bool) -> tuple[list[int], dict]:
    """(the run's draw of train row indices, what it holds), from rc's sweep_run table."""
    t, sr = rc["train"], rc["sweep_run"]
    fams = []
    for n, r in enumerate(train):
        if not isinstance(r.get("family"), str) or not r["family"]:
            raise ConfigError(f"train item {n}: no family to weight it by")
        fams.append(r["family"])
    seq = rc["dry_run"]["max_seq_len"] if dry else t["max_seq_len"]
    counts = token_lengths(tok, train, seq, (dry, rc["data"].get("sha256"), len(train), seq))
    lengths = [None if c is None else c[0] for c in counts]
    per_step = t["micro_batch"] * t["grad_accum"]
    idx = resample(fams, lengths, sr["family_weights"], sr["tokens"] // t["epochs"], sr["seed"], per_step)
    drawn: dict[str, int] = {}
    for i in idx:
        drawn[fams[i]] = drawn.get(fams[i], 0) + 1
    pool: dict[str, int] = {}
    for f in fams:
        pool[f] = pool.get(f, 0) + 1
    return idx, {"rows": len(idx), "steps": t["epochs"] * len(idx) // per_step, "epochs": t["epochs"],
                 "input_tokens": t["epochs"] * sum(lengths[i] for i in idx),
                 "trained_tokens": t["epochs"] * sum(counts[i][1] for i in idx), "budget_tokens": sr["tokens"],
                 "rows_dropped_by_max_seq_len": sum(n is None for n in lengths),
                 "families_drawn": dict(sorted(drawn.items())), "families_in_file": dict(sorted(pool.items())),
                 "rows_sha256": hashlib.sha256(",".join(map(str, idx)).encode()).hexdigest()}


@torch.no_grad()
def dev_loss_by_family(model, enc: list, ids: list[int], micro: int, pad: int, device, chunk: int | None,
                       family_of: dict[int, str]) -> tuple[float, dict]:
    """lora.evaluate's loop, the same batches and arithmetic, its token-weighted mean binned by family as well:
    (lora.evaluate's value, {family: {"loss", "tokens", "rows"}}). validate holds micro_batch to 1, so each batch is
    one row of one family."""
    model.eval()
    tot, n, fams = 0.0, 0, {}
    for i in range(0, len(ids), micro):
        part = ids[i: i + micro]
        b = lora.collate([enc[j] for j in part], pad)
        k = int((b["labels"][:, 1:] != -100).sum())
        loss = lora.lm_loss(model, {key: v.to(device) for key, v in b.items()}, chunk).float().item()
        tot, n = tot + loss * k, n + k
        (fam,) = {family_of[j] for j in part}
        f = fams.setdefault(fam, {"sum": 0.0, "tokens": 0, "rows": 0})
        f["sum"], f["tokens"], f["rows"] = f["sum"] + loss * k, f["tokens"] + k, f["rows"] + len(part)
    model.train()
    per = {fam: {"loss": f["sum"] / max(f["tokens"], 1), "tokens": f["tokens"], "rows": f["rows"]}
           for fam, f in sorted(fams.items())}
    return tot / max(n, 1), per


def macro(per: dict | None) -> float | None:
    """The unweighted mean over families: each family counts once, whatever its share of the dev file."""
    return sum(v["loss"] for v in per.values()) / len(per) if per else None


def untrained(model) -> bool:
    """Whether the adapter is as PEFT made it: every lora_B zero, so the model computes the base's outputs. lora.run_job
    evaluates such a model only before its first step (a resumed run loads its trained adapter first)."""
    bs = [p for n, p in model.named_parameters() if "lora_B" in n]
    return bool(bs) and all(not bool(p.detach().ne(0).any()) for p in bs)


def base_key(rc: dict, dry: bool, enc: list, ids: list[int], family_of: dict[int, str]) -> str:
    """What the base model's dev pass depends on: the base (a dry run's tiny model is drawn from [dry_run] and the
    train seed) and every dev row as encoded and labelled at this run's max_seq_len, with its family."""
    m = rc["model"]
    who = ({"dry_run": rc["dry_run"], "seed": rc["train"]["seed"]} if dry else
           {k: m[k] for k in ("id", "revision", "dtype", "attn_implementation")})
    h = hashlib.sha256(json.dumps({"base": who, "dry": dry, "loss_chunk_tokens": rc["train"]["loss_chunk_tokens"]},
                                  sort_keys=True).encode())
    for i in ids:
        x, y = enc[i]
        h.update(json.dumps([family_of[i], list(x), list(y)]).encode())
    return h.hexdigest()


@contextlib.contextmanager
def run_rows(rc: dict, tok, dry: bool, plan: dict, on_eval=None, base: dict | None = None):
    """lora.run_job, for one call, reads the run's resampled train rows: lora.load_span_records (pinned files, sha256,
    row and licence checks) runs unchanged, its train rows are replaced by the draw, its dev rows kept whole. `plan`
    gets what the draw holds. lora.evaluate becomes dev_loss_by_family on the dev rows: it returns the same loss and
    hands on_eval(loss, per-family losses) the families' share of the same forward pass. The base model's pass (an
    untrained adapter) is the same for every run on the same dev rows, so it is looked up in `base` (the sweep
    record's base_dev_loss, by base_key) and computed only when absent, then kept there. lora.py's own functions are
    back in place when the call returns or raises."""
    orig_load, orig_eval = lora.load_span_records, lora.evaluate
    seen: dict = {}

    def load(cfg: dict, dry_: bool, dry_data, token):
        train, dev = orig_load(cfg, dry_, dry_data, token)
        idx, plan_ = plan_rows(train, rc, tok, dry)
        for n, r in enumerate(dev):
            if not isinstance(r.get("family"), str) or not r["family"]:
                raise ConfigError(f"dev item {n}: no family to bin its loss by")
        seen.update(n_train=len(idx), dev_families=[r["family"] for r in dev])
        plan.update(plan_, dev_rows=len(dev))
        return [train[i] for i in idx], dev

    def evaluate(model, enc, ids, micro, pad, device, chunk=None):
        if "n_train" not in seen:
            return orig_eval(model, enc, ids, micro, pad, device, chunk)
        family_of = {i: seen["dev_families"][i - seen["n_train"]] for i in ids}
        key = base_key(rc, dry, enc, ids, family_of) if base is not None and untrained(model) else None
        if key is not None and key in base:
            loss, per = base[key]["loss"], base[key]["families"]
            plan["base_dev_loss"] = "reused"
            say(f"sweep: base dev loss {loss:.4f} reused from the record ({len(ids)} rows)")
        else:
            t0 = time.monotonic()
            loss, per = dev_loss_by_family(model, enc, ids, micro, pad, device, chunk, family_of)
            if key is not None:
                base[key] = {"loss": loss, "families": per, "rows": len(ids), "run": rc["sweep_run"]["id"],
                             "seconds": round(time.monotonic() - t0, 2)}
                plan["base_dev_loss"] = "computed"
                say(f"sweep: base dev loss {loss:.4f} computed on {len(ids)} rows, kept for every run")
        if on_eval is not None:
            on_eval(loss, per)
        return loss

    lora.load_span_records, lora.evaluate = load, evaluate
    try:
        yield
    finally:
        lora.load_span_records, lora.evaluate = orig_load, orig_eval


def dry_train_rows(n: int, seed: int) -> list[dict]:
    """lora.py's synthetic span records, the families in turn."""
    rows = lora.synthetic_span_records(n, seed)
    for i, r in enumerate(rows):
        r["family"] = FAMILIES[i % len(FAMILIES)]
    return rows


# --- scoring set -----------------------------------------------------------------------------------------------------

def pick_items(rows: list[dict], per_family: int, seed: int) -> list[dict]:
    """`per_family` items of each family (all of a smaller one): the smallest sha256("<seed>:dev:<id>"), file order."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        fam = r.get("family")
        if not isinstance(fam, str) or not fam:
            raise ConfigError(f"dev item {r.get('id')!r} has no family")
        groups.setdefault(fam, []).append(r)
    keep = set()
    for g in groups.values():
        ranked = sorted(g, key=lambda r: (hashlib.sha256(f"{seed}:dev:{r['id']}".encode()).hexdigest(), r["id"]))
        keep.update(r["id"] for r in ranked[:per_family])
    return [r for r in rows if r["id"] in keep]


def dry_dev_items(cfg: dict, work: Path) -> tuple[Path, Path, Path, int, Path]:
    """(dev file, manifest, V-Dem manifest, snapshot seed, templates dir): the dev split training/'s build writes on its
    committed fixture snapshot, as eval_job.dry_items builds the held-out splits. A checkout only."""
    fx = HERE.parent / "training" / "tests" / "fixtures"
    if not fx.is_dir():
        raise ConfigError("a dry run needs a checkout: training/tests/fixtures is not here")
    from clara_train.build import build

    out = work / "dry-items"
    build(fx / "manifest.json", out, seed=7, n_train=10, n_dev=cfg["sweep"]["dry_run"]["dev_items"], n_held=1,
          vdem_manifest=fx / "vdem" / "manifest.json")
    return out / "dev.jsonl", fx / "manifest.json", fx / "vdem" / "manifest.json", 7, eval_job.dry_templates(cfg, fx)


def score_set(args, cfg: dict, vault: Vault, token: str | None, snap: str | None) -> SimpleNamespace:
    """The harness, the items and the snapshot, once per session, before any run: a refused file costs nothing."""
    dry, ev, it = args.dry_run, cfg["eval"], cfg["items"]
    root, pack = eval_job.harness_root(dry)
    h = eval_job.import_harness(root, pack)
    if why := eval_job.template_key_problem(h, ev["format"], ev["template_key"]):
        raise ConfigError(why)
    stops = eval_job.format_stops(h, ev["format"])
    allowed = set(it["allowed_licences"])
    if dry:
        allowed |= {"synthetic"}
        path, manifest_p, vdem_p, snap_seed, templates = dry_dev_items(cfg, vault.scratch)
        per_family = cfg["sweep"]["dry_run"]["per_family"]
    else:
        path = eval_job.fetch_file(cfg, it["file"], it["sha256"], it["revision"], "items", token)
        cache = Path(os.environ.get("CLARA_CACHE") or Path.home() / ".cache" / "clara") / "eval" / cfg["job"]["name"]
        manifest_p, vdem_p = eval_job.restore_snapshot(cfg, h, token, cache)
        snap_seed, templates = cfg["snapshot"]["seed"], eval_job.model_templates(snap, ev["template_key"],
                                                                                 vault.scratch)
        per_family = it["per_family"]
    n = eval_job.check_rows(path, "dev", allowed)
    _, rows = h.items.load(path)
    items = pick_items(rows, per_family, it["sample_seed"])
    env = h.Env.training(manifest_p, snap_seed, vdem_p)
    env.check(items)
    fams: dict[str, int] = {}
    for x in items:
        fams[x["family"]] = fams.get(x["family"], 0) + 1
    rec = {"file": path.name if dry else it["file"], "file_sha256": hub.sha256_file(path), "rows_in_file": n,
           "per_family": per_family, "sample_seed": it["sample_seed"], "ids": [x["id"] for x in items],
           "items_sha256": h.items.items_sha256(items), "families": dict(sorted(fams.items())),
           "snapshot": env.roots(), "evalpack": pack}
    # What makes a scored row this set's: the items, the harness, the scoring knobs and the base.
    body = {"items_sha256": rec["items_sha256"], "evalpack": pack.get("sha256"), "eval": ev, "dry": dry,
            "model": [cfg["model"]["id"], cfg["model"]["revision"]], "snapshot": rec["snapshot"]}
    fp = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    say(f"sweep: scoring set {len(items)} dev items over {len(fams)} families, {per_family} per family")
    return SimpleNamespace(h=h, env=env, items=items, stops=stops, templates=templates, record=rec, fingerprint=fp,
                           licences=sorted({x for i in items for x in i["licences"]}))


# --- results ---------------------------------------------------------------------------------------------------------

def score_summary(h, rows: list[dict], ev: dict) -> dict:
    """agent.report's statistics of a run's scored rows, overall and per family: accuracy, total reward and each
    reward component, bootstrap CIs at [eval] n_boot and report_seed."""
    every = h.report.summarise(rows, CONDITION, (), ev["n_boot"], ev["report_seed"])["all"]
    fams = h.report.summarise(rows, CONDITION, ("family",), ev["n_boot"], ev["report_seed"])
    per = {k.split("=", 1)[1]: v for k, v in fams.items()}
    accs = [v["accuracy"]["mean"] for v in per.values() if v["accuracy"]["mean"] is not None]
    return {"n_items": len(rows), "macro_accuracy": sum(accs) / len(accs) if accs else None, "all": every,
            "families": per}


RANK_KEY = ("macro mean over families of the per-family dev loss after training (lower first), then macro scripted "
            "accuracy (higher first), then id")


def rank_key(run: dict) -> tuple:
    """Lower macro per-family dev loss first; a run without one last. Scripted accuracy breaks ties only: on a few
    items per family it is too coarse to order runs by itself, and it is reported beside the loss."""
    loss, acc = run["macro_dev_loss_after"], run["macro_accuracy"]
    return (loss is None, loss if loss is not None else 0.0, -(acc if acc is not None else -1.0), run["id"])


def results(cfg: dict, record: dict, dry: bool) -> dict:
    runs = []
    for row in cfg["sweep"]["run"]:
        st = record["runs"].get(row["id"])
        if not st or st.get("status") != "done":
            continue
        tr = st["train"]
        fl = tr.get("dev_loss_families") or {}
        runs.append({"id": row["id"], "note": row.get("note", ""), "knobs": knobs(cfg, row),
                     "family_weights": dict(sorted(row.get("family_weights", {}).items())), "data": st["data"],
                     "steps": tr["steps"], "dev_loss_before": tr["eval_before"], "dev_loss_after": tr["eval_after"],
                     "dev_loss_families_before": fl.get("before"), "dev_loss_families_after": fl.get("after"),
                     "macro_dev_loss_before": macro(fl.get("before")), "macro_dev_loss_after": macro(fl.get("after")),
                     "macro_accuracy": st["score"]["macro_accuracy"],
                     "tok_s_median": tr["tok_s_median"],
                     "train_seconds": tr["train_seconds"], "peak_memory_bytes": tr["peak_memory_bytes"],
                     "score_peak_memory_bytes": st.get("score_peak_memory_bytes"), "wall_seconds": st["wall_seconds"],
                     "checkpoint": tr["checkpoint"], "score": st["score"]})
    ranked = sorted(runs, key=rank_key)
    return {"version": 1, "job": cfg["job"]["name"], "config": {"file": cfg["_name"], "sha256": cfg["_sha256"]},
            "dry": dry, "model": {k: cfg["model"][k] for k in ("id", "revision", "url", "licence", "licence_url")},
            "data": {k: cfg["data"][k] for k in ("id", "revision", "file", "sha256", "dev_file", "dev_sha256")},
            "budget_tokens": budget(cfg, dry), "scoring": record.get("scoring"),
            "ranking": [r["id"] for r in ranked], "rank_key": RANK_KEY,
            "runs": runs, "pending": [r["id"] for r in cfg["sweep"]["run"]
                                      if record["runs"].get(r["id"], {}).get("status") != "done"],
            "licences": record.get("licences", [])}


# --- the job ---------------------------------------------------------------------------------------------------------

def run_fingerprint(rc: dict, dry: bool) -> str:
    return lora.fingerprint(rc, dry)


def free_device() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_sweep(args, cfg: dict, vault: Vault, store, token: str | None, hb: Heartbeat, t_start: float) -> int:
    dry, job, ev = args.dry_run, cfg["job"]["name"], cfg["eval"]
    prefix = f"runs/{job}/"
    vault.out.mkdir(parents=True, exist_ok=True)
    device = lora.pick_device(dry)
    rows_cfg = cfg["sweep"]["run"]
    run_cfgs = {r["id"]: run_config(cfg, r, dry) for r in rows_cfg}

    hb.update(phase="setup")
    # Every run's memory estimate and gate before anything large is fetched (lora.run_job gates each run again).
    for rc in run_cfgs.values():
        lora.plan_memory(rc, dry, device, token)
    snap = tok = None
    hb.update(phase="download")
    if dry:
        tok = lora.ByteTokenizer()
        dry_data = vault.scratch / "dry-train.jsonl"
        dr = cfg["sweep"]["dry_run"]
        dry_data.write_text("".join(json.dumps(r) + "\n" for r in dry_train_rows(dr["records"], cfg["train"]["seed"])))
    else:
        from transformers import AutoTokenizer

        dry_data = None
        with lora.model_dropper(cfg, token) as drop:
            snap = lora.download_model(cfg, token)
        tok = AutoTokenizer.from_pretrained(snap)
        say(f"sweep: model files at {cfg['model']['revision'][:12]} over HTTP, {drop.dropped} page-cache drops")
    ss = score_set(args, cfg, vault, token, snap)

    listing = lora.hub_names(store)
    record = lora.load_record(vault, store, prefix, listing)
    if record is None:
        record = {"version": 1, "kind": "sweep", "job": job, "checkpoints": {}, "runs": {}, "sessions": []}
    if record.get("scoring_fingerprint") not in (None, ss.fingerprint) and any(
            st.get("scored") for st in record["runs"].values()):
        raise Fingerprint("rows were scored on another item set, harness or scoring config; move the output dir "
                          "aside to start over")
    for rid, st in record["runs"].items():
        if rid in run_cfgs and st.get("status") in ("trained", "done") \
                and st.get("fingerprint") != run_fingerprint(run_cfgs[rid], dry):
            raise Fingerprint(f"run {rid} was trained under another config; move the output dir aside to start over")
    record.update({"config": {"file": cfg["_name"], "sha256": cfg["_sha256"]}, "code": lora.code_identity(),
                   "scoring": ss.record, "scoring_fingerprint": ss.fingerprint, "dry": dry,
                   "model": {k: cfg["model"][k] for k in ("id", "revision", "url", "licence", "licence_url")}
                   if not dry else {"id": "tiny random Gemma-2 (dry run)"}})
    session = {"started_utc": lora.utc(), "command": " ".join(sys.argv), "exit": None, "runs": []}
    record["sessions"].append(session)
    up = lora.Uploader(store, prefix, record, vault)
    done_this_session = [0]

    def write_record(final: bool = False) -> Path:
        with up.lock:
            text = up.text = lora.record_text(record)
        path = vault.write_text(RECORD, text)
        up.put_record(final)
        return path

    def write_results() -> Path:
        res = results(cfg, record, dry)
        path = vault.write_text(RESULTS, json.dumps(res, indent=1, sort_keys=True) + "\n")
        up.put(path, checkpoint=False)
        return path

    def finish(rc: int, wait: float) -> int:
        hb.update(phase="upload")
        session.update(exit=rc, ended_utc=lora.utc())
        if any(st.get("status") == "done" for st in record["runs"].values()):
            write_results()
        write_record(final=True)
        up.drain(max(wait, 1.0))
        return rc

    def stop_wait() -> float:
        return 50.0 - (time.monotonic() - (STOP.at or time.monotonic()))

    def chunk_over() -> bool:
        return time.monotonic() - t_start >= args.max_minutes * 60

    write_record()
    for row in rows_cfg:
        rid, rc_ = row["id"], run_cfgs[row["id"]]
        st = record["runs"].setdefault(rid, {"id": rid, "status": "new", "wall_seconds": {"train": 0.0,
                                                                                           "score": 0.0}})
        if st["status"] == "done":
            say(f"sweep: run {rid} already done, skipped")
            continue
        if STOP:
            say(f"sweep: stopped before run {rid}; rerun the same command to resume (refuse:stopped)", err=True)
            return finish(SIGNAL_EXIT, stop_wait())
        if chunk_over():
            say(f"sweep: chunk of {args.max_minutes:g} min done before run {rid}; rerun the same command to continue")
            return finish(CHUNK_EXIT, args.upload_wait)
        run_vault = Vault(vault.out / "runs" / rid, job=vault.job, identity=vault.identity,
                          recipients=vault.recipients)
        session["runs"].append(rid)
        if st["status"] != "trained":
            say(f"sweep: run {rid} training ({', '.join(f'{k} {v:g}' for k, v in knobs(cfg, row).items())})")
            sub = argparse.Namespace(dry_run=dry, dry_steps=None, dry_data=dry_data, max_minutes=args.max_minutes,
                                     upload_wait=args.upload_wait, throttle=args.throttle, pause_in_step=None)
            plan: dict = {}
            calls = st.setdefault("dev_loss_calls", [])

            def on_eval(loss: float, per: dict, calls=calls) -> None:
                # In the record before lora.py goes on, so a later session can tell before from after.
                calls.append({"loss": loss, "families": per})
                write_record()

            t0 = time.monotonic()
            with run_rows(rc_, tok, dry, plan, on_eval, record.setdefault("base_dev_loss", {})):
                rc = lora.run_job(sub, rc_, run_vault, store, token, hb, t_start, None)
            st["wall_seconds"]["train"] = round(st["wall_seconds"]["train"] + time.monotonic() - t0, 2)
            st["data"] = plan
            free_device()
            if rc != 0:
                write_record()
                if rc == SIGNAL_EXIT:
                    say(f"sweep: stopped in run {rid}; rerun the same command to resume (refuse:stopped)", err=True)
                    return finish(rc, stop_wait())
                if rc == CHUNK_EXIT:
                    say(f"sweep: chunk of {args.max_minutes:g} min done in run {rid}; rerun the same command to "
                        "continue")
                return finish(rc, args.upload_wait)
            lrec = json.loads(run_vault.read_text(RECORD))
            steps = lrec["steps_per_epoch"]
            name = f"step-{steps:06d}.age"
            ent = lrec["checkpoints"].get(name)
            if ent is None:
                raise ConfigError(f"run {rid}: lora.py finished without its final checkpoint {name}")
            fam_loss = {"before": loss_families(calls, lrec["eval_before"]),
                        "after": loss_families(calls, lrec["eval_after"])}
            st.pop("dev_loss_calls", None)
            st.update(status="trained", fingerprint=run_fingerprint(rc_, dry), scored=None, train={
                "steps": steps, "eval_before": lrec["eval_before"], "eval_after": lrec["eval_after"],
                "dev_loss_families": fam_loss,
                "tok_s_median": lrec["tok_s_median"],
                "train_seconds": lrec["train_seconds"], "peak_memory_bytes": lrec.get("peak_memory_bytes"),
                "trained_licences": lrec["split"].get("trained_licences"),
                "checkpoint": {"name": name, "sha256": ent["sha256"], "hub": f"runs/{rc_['job']['name']}/{name}"}})
            write_record()
            say(f"sweep: run {rid} trained, {steps} steps, {plan['input_tokens']:,} input tokens, dev loss "
                f"{lrec['eval_before']:.4f} -> {lrec['eval_after']:.4f}")
        t0 = time.monotonic()
        rows: list[dict] = []
        rc = score_run(args, cfg, rc_, st, ss, rows, vault, run_vault, store, token, snap, device, hb, write_record,
                       chunk_over)
        st["wall_seconds"]["score"] = round(st["wall_seconds"]["score"] + time.monotonic() - t0, 2)
        free_device()
        if rc is not None:
            write_record()
            return finish(rc, stop_wait() if rc == SIGNAL_EXIT else args.upload_wait)
        st["score"] = score_summary(ss.h, rows, ev)
        st["status"] = "done"
        up.put(vault.out / scored_name(rid), checkpoint=False)
        record["licences"] = sorted(set(record.get("licences", [])) | set(ss.licences)
                                    | set(st["train"].get("trained_licences") or []))
        write_record()
        write_results()
        acc = st["score"]["macro_accuracy"]
        say(f"sweep: run {rid} done, macro accuracy " + ("n/a" if acc is None else f"{acc:.3f}")
            + f" over {len(rows)} items")
        done_this_session[0] += 1
        if args.kill_after_run == done_this_session[0]:
            os.kill(os.getpid(), signal.SIGTERM)
    say(f"sweep: done, {len(rows_cfg)} runs; {RESULTS} written")
    return finish(0, args.upload_wait)


def loss_families(calls: list[dict], loss: float) -> dict | None:
    """The per-family losses of the dev pass lora.py recorded as `loss` (its value is the very float returned), or
    None when no pass of this run's sessions gave it."""
    return next((c["families"] for c in reversed(calls) if c["loss"] == loss), None)


def final_checkpoint(st: dict, run_vault: Vault, store) -> Path:
    """The run's final checkpoint, local copy first, then the hub's, held to the sha256 its run record gave."""
    ck = st["train"]["checkpoint"]
    local = run_vault.out / "ckpt" / ck["name"]
    if local.exists() and lora.verified(local, ck) is None:
        return local
    got = run_vault.out / "ckpt" / f"fetched-{ck['name']}"
    got.parent.mkdir(parents=True, exist_ok=True)
    if store is not None and lora.fetch(store, ck["hub"], got, run_vault.scratch) and lora.verified(got, ck) is None:
        os.replace(got, local)
        return local
    got.unlink(missing_ok=True)
    raise eval_job.AdapterRefusal(f"the final checkpoint {ck['name']} is neither here nor on the hub at its sha256")


def scored_name(rid: str) -> str:
    return f"scored-{rid}.jsonl.age"


def scored_rows(vault: Vault, st: dict) -> list[dict]:
    """The rows an earlier session scored, from the local file when its ciphertext matches the record, else none (the
    run is scored again from its first item: greedy decoding gives the same rows)."""
    ent, path = st.get("scored"), vault.out / scored_name(st["id"])
    if not ent or not path.exists() or lora.verified(path, ent) is not None:
        if ent:
            say(f"sweep: run {st['id']} scored rows not here at their sha256; scoring again from item 1")
        return []
    rows = [json.loads(ln) for ln in vault.read_text(path).splitlines() if ln.strip()]
    if len(rows) != ent["n"]:
        raise Fingerprint(f"run {st['id']}: {scored_name(st['id'])} holds another number of rows than the record")
    return rows


def score_run(args, cfg: dict, rc_: dict, st: dict, ss: SimpleNamespace, rows: list[dict], vault: Vault,
              run_vault: Vault, store, token, snap, device, hb: Heartbeat, write_record, chunk_over) -> int | None:
    """Score a trained run on the scoring set into `rows`, after the rows already scored; None when every item is
    scored, else the exit code (signal, chunk end). Each row is in scored-<id>.jsonl.age, and its sha256 in the
    record, before the next item starts."""
    dry, ev = args.dry_run, cfg["eval"]
    rid = rc_["sweep_run"]["id"]
    rows += scored_rows(vault, st)
    if [r["id"] for r in rows] != [x["id"] for x in ss.items[:len(rows)]]:
        raise Fingerprint(f"run {rid}: its scored rows are not this scoring set's items")
    if len(rows) == len(ss.items):
        return None
    hb.update(phase="load")
    if dry:
        model, tok = eval_job.dry_base(rc_), eval_job.DryTokenizer()
        model.generation_config.pad_token_id = eval_job.DryTokenizer.eos_token_id
    else:
        from transformers import AutoTokenizer

        with lora.model_dropper(cfg, token):
            tok = AutoTokenizer.from_pretrained(snap)
            model, _ = lora.load_model(snap, None, False, cfg["model"]["attn_implementation"], device)
        model.eval()
    ck = final_checkpoint(st, run_vault, store)
    state, plain = eval_job.open_adapter(run_vault, ck)
    net = eval_job.merge_adapter(eval_job.apply_adapter(model, state, rc_, dry, device))
    del state, model
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    adapter = {"run": rc_["job"]["name"], "step": st["train"]["steps"],
               "ciphertext_sha256": st["train"]["checkpoint"]["sha256"], "plaintext_sha256": plain}
    label = cfg["model"]["id"] if not dry else "tiny random Gemma-2 (dry run)"
    backend = eval_job.JobBackend(ss.h, net, tok, label, cfg["model"]["revision"],
                                  cfg["sweep"]["dry_run"]["max_new_tokens"] if dry else ev["max_new_tokens"], device,
                                  adapter, None, attn_implementation=cfg["model"]["attn_implementation"],
                                  stop_tokens=ss.stops)
    fmt = ss.h.run.make_format(ev["format"], ss.env, ss.templates, ev["template_key"], ev["enums"])
    for item in ss.items:
        backend.admit(item)
    say(f"sweep: run {rid} scoring from item {len(rows) + 1} of {len(ss.items)}")
    hb.update(phase="eval", step=len(rows))
    for item in ss.items[len(rows):]:
        if STOP:
            say(f"sweep: stopped in run {rid} after item {len(rows)}; rerun the same command to resume "
                "(refuse:stopped)", err=True)
            return SIGNAL_EXIT
        if chunk_over():
            say(f"sweep: chunk of {args.max_minutes:g} min done in run {rid} at item {len(rows)}; rerun the same "
                "command to continue")
            return CHUNK_EXIT
        meta, [row] = ss.h.run.run_condition(CONDITION, [item], ss.env, backend, fmt, seed=ev["seed"],
                                             max_turns=ev["max_turns"], closed_book=False)
        rows.append(row)
        path = vault.write_text(scored_name(rid), eval_job.dumps_rows(rows))
        st.update(meta=meta, scored={"n": len(rows), "sha256": hub.sha256_file(path)},
                  score_peak_memory_bytes=lora.peak_memory(device) if device.type == "cuda" else None)
        write_record()
        hb.update(phase="eval", step=len(rows))
        if len(rows) == 1 or len(rows) % 10 == 0 or len(rows) == len(ss.items):
            say(f"sweep: run {rid} item {len(rows)}/{len(ss.items)} outcome {row['outcome']} total {row['total']:.3f}")
    del net, backend
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="default $CLARA_OUT/lora/<job name>")
    ap.add_argument("--max-minutes", type=float, default=None, help="session chunk; default [checkpoint] chunk_minutes")
    ap.add_argument("--resume-from", choices=["local", "hf"], default="local",
                    help="accepted for run.sh; resume always tries the local copy first, then the hub")
    ap.add_argument("--hub", default=None, help="checkpoint store override (hub.py spec); real runs use the config's")
    ap.add_argument("--upload-wait", type=float, default=300.0)
    ap.add_argument("--heartbeat-interval", type=float, default=INTERVAL)
    ap.add_argument("--throttle", type=float, default=0.0, help="sleep per training step, for kill drills")
    ap.add_argument("--kill-after-run", type=int, default=None,
                    help="SIGTERM ourselves once the N-th run of this session is done")
    ap.add_argument("--dry-steps", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.dry_steps is not None:
        ap.error("--dry-steps is lora.py's; a sweep's runs are sized by [sweep.dry_run] tokens")

    STOP.install()
    lora.quiet_libraries()
    try:
        cfg = load_config(args.config, args.dry_run)
    except lora.ConfigError as e:
        say(f"sweep: {e} (refuse:lora-config)", err=True)
        return CONFIG_EXIT
    if cfg["model"]["token_env"] != hf_token_var():
        say(f"sweep: config {cfg['_name']} reads the hub token from model.token_env = {cfg['model']['token_env']}, "
            f"but CLARA_HF_TOKEN_ENV delivers it in {hf_token_var()}; make the two agree (refuse:lora-config)",
            err=True)
        return CONFIG_EXIT
    try:
        token = hub.take_token(cfg["model"]["token_env"])
    except hub.MalformedToken as e:
        say(f"sweep: {e} (refuse:lora-token)", err=True)
        return REFUSED
    if token:
        lora._SECRETS.append(token)
    if not args.dry_run:
        gate.consume_token("sweep")
        import precheck

        rc, msg = precheck.check(cfg["model"], token, write_repo=cfg["checkpoint"]["hub_repo"])
        say(msg, err=bool(rc))
        if rc:
            return rc
        if why := lora.bound_recipient_problem(cfg):
            say(f"sweep: {why} (refuse:lora-bound-key)", err=True)
            return KEY_EXIT
    else:
        say("sweep: precheck skipped (dry run: tiny random model, nothing downloaded)")
    if args.max_minutes is None:
        args.max_minutes = float(cfg["checkpoint"]["chunk_minutes"])
    if args.out is None:
        if "CLARA_OUT" not in os.environ:
            ap.error("CLARA_OUT is not set: source bella/env.sh first, or pass --out")
        args.out = Path(os.environ["CLARA_OUT"]) / "lora" / cfg["job"]["name"]
    if args.dry_run:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    t_start = time.monotonic()
    try:
        vault = Vault(args.out)
    except CryptoError:
        say("sweep: the job keys did not load (crypto.py check) (refuse:lora-keys)", err=True)
        return KEY_EXIT
    try:
        store = lora.open_store(args, cfg, token)
        with Heartbeat("sweep", args.heartbeat_interval) as hb:
            return run_sweep(args, cfg, vault, store, token, hb, t_start)
    except lora.MemoryRefusal as e:
        say(f"sweep: {e} (refuse:memory)", err=True)
        return CONFIG_EXIT
    except eval_job.PrivateItems as e:
        say(f"sweep: {e} (refuse:eval-private)", err=True)
        return REFUSED
    except eval_job.AdapterRefusal as e:
        say(f"sweep: {e} (refuse:eval-adapter)", err=True)
        return KEY_EXIT
    except Fingerprint as e:
        say(f"sweep: {e} (refuse:lora-fingerprint)", err=True)
        return CONFIG_EXIT
    except (lora.ConfigError, eval_job.ConfigError) as e:
        say(f"sweep: {e} (refuse:lora-config)", err=True)
        return CONFIG_EXIT
    except Exception as e:  # noqa: BLE001 - the text may quote data or a request; it goes encrypted
        try:
            vault.write_text("crash.txt.age", lora.mask("".join(traceback.format_exception(e))))
            say(f"sweep: crashed ({type(e).__name__}); traceback in crash.txt.age (refuse:lora-crash)", err=True)
        except Exception:  # noqa: BLE001
            say(f"sweep: crashed ({type(e).__name__}) (refuse:lora-crash)", err=True)
        return 1
    finally:
        vault.close()


if __name__ == "__main__":
    sys.exit(main())
