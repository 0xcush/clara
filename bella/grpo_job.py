"""GRPO on the Gemma 4 E4B governance SFT adapter, one A100, inside bella/RUN_CONTRACT.md.

    bash bella/run.sh lora --config bella/jobs/grpo-gemma-4-e4b-gov.toml --max-minutes 270 --assistant-disabled-confirmed
    python bella/grpo_job.py --config bella/jobs/grpo-gemma-4-e4b-gov.toml --dry-run --out DIR

run.sh's lora stage runs lora_smoke.py, which hands a config with a [grpo] section here. The policy is the base
with the SFT adapter merged and one new LoRA on top (dropout 0, so the sampling policy and the logprob policy
are the same module). The reference is that module with the new adapter disabled. Generate stays unmerged.
Rollouts are one group member at a time. The loss mask is the generated assistant tokens only.

The train file is the E4B eval job's shot pool (split train). A held-out path in the config, or a row whose
split is not train, refuses before the model loads. The snapshot is read once before the loop; a rollout does
not touch the network. Checkpoints match lora.py's (adapter, AdamW, scheduler, RNG, step, log), age-encrypted.
A step still in flight when the signal arrives is redone.

Not shipped, though the plan floated it: a greedy reward on a dev slice every 50 steps. That slice is not in
the task's training loop, and a number from it would be a second protocol.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import signal
import sys
import time
import tomllib
import traceback
from pathlib import Path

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
from crypto import CryptoError, Vault  # noqa: E402
from heartbeat import INTERVAL, Heartbeat  # noqa: E402

LONG_JOB = True
HEARTBEAT = True

# Names that are held-out splits in this build. A config that names one is training on the test.
HELD_OUT = ("test-template", "test-country", "test-year")
# R2: one generate is the region that cannot be interrupted. Warn well inside that.
GENERATE_BOUND_S = 60.0

SCHEMA: dict[str, dict[str, type | tuple]] = {
    "job": {"name": str, "allowed_models": list, "bound_recipient": bool},
    "model": {"id": str, "revision": str, "url": str, "licence": str, "licence_name": str, "licence_url": str,
              "prohibited_use_url": str, "terms_accepted": str, "gated": bool, "token_env": str, "dtype": str,
              "attn_implementation": str},
    "adapter": {"config": str, "run": str, "step": int, "sha256": str},
    "items": {"repo_type": str, "id": str, "revision": str, "url": str, "licence": str, "licence_url": str,
              "provenance": str, "allowed_licences": list, "file": str, "sha256": str},
    "snapshot": {"manifest": str, "vdem_manifest": str, "source": str, "prefix": str, "revision": str, "seed": int},
    "grpo": {"steps": int, "group_size": int, "max_new_tokens": int, "temperature": (int, float), "max_turns": int,
             "max_prompt_tokens": int, "ppo_epochs": int, "kl_beta": (int, float), "clip_eps": (int, float),
             "format": str, "template_key": str, "enums": str},
    "lora": {"r": int, "alpha": int, "dropout": (int, float), "target_modules": list, "target_within": str},
    "train": {"max_seq_len": int, "micro_batch": int, "grad_accum": int, "gradient_checkpointing": bool,
              "optimizer": str, "lr": (int, float), "weight_decay": (int, float), "schedule": str,
              "warmup_ratio": (int, float), "epochs": int, "max_grad_norm": (int, float), "seed": int,
              "deterministic": bool, "cublas_workspace_config": str, "loss_chunk_tokens": int},
    "checkpoint": {"every_steps": int, "every_minutes": (int, float), "chunk_minutes": (int, float),
                   "keep_local": int, "hub_repo": str},
    "memory": {"limit_gib": (int, float)},
    "dry_run": {"hidden_size": int, "intermediate_size": int, "num_hidden_layers": int, "num_attention_heads": int,
                "num_key_value_heads": int, "head_dim": int, "max_seq_len": int, "max_new_tokens": int,
                "group_size": int, "steps": int, "items_per_split": int},
}


class ConfigError(Exception):
    pass


class PrivateItems(ConfigError):
    pass


class AdapterRefusal(ConfigError):
    pass


class Fingerprint(ConfigError):
    pass


def is_grpo_config(path: Path) -> bool:
    """True when the file has a [grpo] table. Unreadable is False, so lora_smoke can fall through."""
    try:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError):
        return False
    return isinstance(raw.get("grpo"), dict)


def _held_out(obj, where: str) -> list[str]:
    found = []
    if isinstance(obj, str):
        for name in HELD_OUT:
            if name in obj:
                found.append(f"{where} names a held-out split ({name})")
    elif isinstance(obj, dict):
        for key, val in obj.items():
            found += _held_out(key, where)
            found += _held_out(val, f"{where}.{key}" if where else str(key))
    elif isinstance(obj, list):
        for i, val in enumerate(obj):
            found += _held_out(val, f"{where}[{i}]")
    return found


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
        for key in tbl:
            if key not in keys:
                problems.append(f"unknown key {sec}.{key}")
        for key, typ in keys.items():
            if key not in tbl:
                problems.append(f"missing key {sec}.{key}")
                continue
            val, types = tbl[key], typ if isinstance(typ, tuple) else (typ,)
            # bool is an int, so an int field has to reject it on its own.
            if (isinstance(val, bool) and bool not in types) or not isinstance(val, types):
                problems.append(f"{sec}.{key} must be {' or '.join(t.__name__ for t in types)}")
    problems += _held_out(raw, "")
    if problems:
        return problems
    j, m, it, sn = raw["job"], raw["model"], raw["items"], raw["snapshot"]
    g, lc, t, c = raw["grpo"], raw["lora"], raw["train"], raw["checkpoint"]
    if not all(isinstance(x, str) for x in j["allowed_models"]) or m["id"] not in j["allowed_models"]:
        problems.append(f"model.id {m['id']!r} is not in job.allowed_models")
    for sec in ("model", "items", "snapshot"):
        if not lora.REV_RE.fullmatch(raw[sec]["revision"]):
            problems.append(f"{sec}.revision must be a 40-hex commit")
    for sec, key in (("adapter", "sha256"), ("items", "sha256")):
        if not isinstance(raw[sec][key], str) or len(raw[sec][key]) != 64 or any(ch not in "0123456789abcdef"
                                                                                  for ch in raw[sec][key]):
            problems.append(f"{sec}.sha256 must be 64 lowercase hex digits")
    if sn["source"] != "repo" or not sn["prefix"]:
        problems.append("snapshot.source must be repo, with a prefix (no network inside a rollout)")
    if it["repo_type"] != "model":
        problems.append("items.repo_type must be model")
    if not it["allowed_licences"] or not all(isinstance(x, str) and x for x in it["allowed_licences"]):
        problems.append("items.allowed_licences must be a non-empty list of licence ids")
    if not m["licence_url"].startswith("https://") or not it["licence_url"].startswith("https://"):
        problems.append("model.licence_url and items.licence_url must be https")
    if m["dtype"] != "bfloat16":
        problems.append("model.dtype must be bfloat16")
    if lc["dropout"] != 0:
        problems.append("lora.dropout must be 0 so the sampled policy and the logprob policy match")
    if not lc["target_modules"] or not all(isinstance(x, str) for x in lc["target_modules"]):
        problems.append("lora.target_modules must be a non-empty list of names")
    if g["temperature"] != 1 or g["group_size"] < 1 or g["max_new_tokens"] < 1 or g["max_turns"] < 1:
        problems.append("grpo.temperature must be 1 and group_size, max_new_tokens, max_turns positive")
    if g["max_prompt_tokens"] < 1 or g["ppo_epochs"] < 1 or g["steps"] < 1 or g["kl_beta"] < 0:
        problems.append("grpo max_prompt_tokens, ppo_epochs, steps must be positive and kl_beta non-negative")
    if not 0 < g["clip_eps"] < 1:
        problems.append("grpo.clip_eps must be in (0, 1)")
    if t["optimizer"] != "adamw" or t["schedule"] != "constant":
        problems.append("train.optimizer must be adamw and train.schedule constant")
    if t["micro_batch"] != 1 or t["grad_accum"] != 1:
        problems.append("train.micro_batch and grad_accum must be 1 (one group, one sequence at a time)")
    for key in ("max_seq_len", "epochs", "loss_chunk_tokens"):
        if t[key] < 1:
            problems.append(f"train.{key} must be positive")
    if c["every_steps"] < 1 or c["keep_local"] < 1 or c["chunk_minutes"] <= 0 or c["every_minutes"] <= 0:
        problems.append("checkpoint every_steps, every_minutes, keep_local and chunk_minutes must be positive")
    if "/" not in c["hub_repo"]:
        problems.append("checkpoint.hub_repo must be an org/name repo id")
    d = raw["dry_run"]
    if d["steps"] < 1 or d["group_size"] < 1 or d["max_new_tokens"] < 1 or d["items_per_split"] < 1:
        problems.append("dry_run steps, group_size, max_new_tokens and items_per_split must be positive")
    try:
        eval_job.sft_config(raw)
    except eval_job.ConfigError as e:
        problems.append(str(e))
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


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def check_train_file(path: Path, allowed: set[str]) -> list[dict]:
    """Every row is split train, licensed, and not private. Raises before any model is built."""
    try:
        eval_job.check_rows(path, "train", allowed)
    except eval_job.PrivateItems as e:
        raise PrivateItems(str(e)) from None
    except eval_job.ConfigError as e:
        raise ConfigError(str(e)) from None
    return _read_jsonl(path)


def _mix(*parts: int) -> int:
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _decode(tok, ids: list[int]) -> str:
    if isinstance(tok, eval_job.DryTokenizer):
        return tok.decode(ids)
    return tok.decode(ids, skip_special_tokens=False)


def _encode(tok, text: str) -> list[int]:
    if isinstance(tok, eval_job.DryTokenizer):
        return [int(i) for i in tok(text).input_ids[0].tolist()]
    return [int(i) for i in tok(text, add_special_tokens=False)["input_ids"]]


def _chunk_logp(head, cap, hidden, target):
    """Log-prob of `target` under `head(hidden)`, fp32, one chunk. No full-sequence logit tensor."""
    logits = head(hidden)
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    picked = torch.log_softmax(logits.float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return picked


def token_logprobs(model, ids: list[int], prompt_len: int, chunk: int):
    """Next-token log-probs of the generated span only (ids[prompt_len:]), and a mask of ones over it.

    Prompt positions are not scored: the loss mask is the assistant tokens this turn generated. The head runs
    `chunk` positions at a time so a [tokens, vocab] fp32 tensor is never materialised whole, and lora.lm_loss is
    not used (it returns a mean; the clip needs each token).
    """
    from functools import partial

    if prompt_len < 1 or prompt_len >= len(ids):
        return None, None
    device = next(model.parameters()).device
    ids_t = torch.tensor([ids], dtype=torch.long, device=device)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    was = base.config.use_cache
    base.config.use_cache = False
    try:
        hidden = base.model(input_ids=ids_t, use_cache=False).last_hidden_state
    finally:
        base.config.use_cache = was
    # Position t predicts token t+1. The first generated token is index prompt_len.
    span = hidden[:, prompt_len - 1: -1]
    target = torch.tensor([ids[prompt_len:]], dtype=torch.long, device=device)
    head = base.get_output_embeddings()
    cap = base.config.get_text_config().final_logit_softcapping
    fn = partial(_chunk_logp, head, cap)
    parts = []
    grad = torch.is_grad_enabled()
    for i in range(0, span.size(1), chunk):
        h_i, y_i = span[:, i: i + chunk], target[:, i: i + chunk]
        if grad:
            from torch.utils.checkpoint import checkpoint

            part = checkpoint(fn, h_i, y_i, use_reentrant=False, preserve_rng_state=False)
        else:
            part = fn(h_i, y_i)
        parts.append(part.squeeze(0))
    logp = torch.cat(parts)
    return logp, torch.ones(logp.shape[0], dtype=torch.bool, device=logp.device)


def sequence_loss(logp_new, logp_old, logp_ref, adv: float, mask, eps: float, beta: float):
    """token_loss in torch, so the pure function stays the definition and this one can backprop."""
    d = logp_ref - logp_new
    kl = torch.exp(d) - d - 1.0
    ratio = torch.exp(logp_new - logp_old)
    clipped = ratio.clamp(1.0 - eps, 1.0 + eps)
    chosen = torch.minimum(ratio * adv, clipped * adv)
    per = -(chosen - beta * kl)
    m = mask.to(dtype=per.dtype)
    return (per * m).sum() / m.sum()


@contextlib.contextmanager
def _generating(model):
    """use_cache on, and gradient checkpointing off, for one generate. The update turns both back."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    was_train = model.training
    cached = base.config.use_cache
    gc = getattr(model, "is_gradient_checkpointing", False)
    if gc:
        model.gradient_checkpointing_disable()
    model.eval()
    base.config.use_cache = True
    model.config.use_cache = True
    try:
        yield
    finally:
        base.config.use_cache = cached
        model.config.use_cache = False
        if was_train:
            model.train()
        if gc:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def generate_turn(model, tok, ids: list[int], max_new: int, temperature: float, seed: int, stops: tuple[str, ...]):
    """One sampled completion. The process generator is reseeded from `seed`, so a redone step draws the same tokens."""
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            new = input_ids[0, len(ids):].tolist()
            return bool(new) and any(s and s in _decode(tok, new) for s in stops)

    device = next(model.parameters()).device
    ids_t = torch.tensor([ids], dtype=torch.long, device=device)
    # This transformers build rejects a `generator` argument. Reseed the process generator instead;
    # dropout is 0, so the draw is the only consumer and a redone step matches.
    torch.manual_seed(seed)
    with _generating(model), torch.no_grad():
        out = model.generate(
            ids_t, attention_mask=torch.ones_like(ids_t), max_new_tokens=max_new, do_sample=True,
            temperature=temperature, top_p=1.0, top_k=0, pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id, stopping_criteria=StoppingCriteriaList([_Stop()]))
    return [int(i) for i in out[0, len(ids):].tolist()][:max_new]


def wrap_policy(model, cfg: dict, dry: bool, device):
    """The new LoRA only. The SFT adapter is already merged into `model`; this one is not merged for generate."""
    from peft import LoraConfig, get_peft_model

    lc = cfg["lora"]
    # A fresh seed so the new LoRA does not depend on how many RNG draws the base init consumed.
    torch.manual_seed(cfg["train"]["seed"])
    targets = lora.peft_targets(lc["target_modules"], lora.target_within(cfg, dry))
    peft = get_peft_model(model, LoraConfig(
        r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=float(lc["dropout"]),
        target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    peft = peft.to(device)
    base = peft.get_base_model()
    base.config.use_cache = False
    peft.config.use_cache = False
    if hasattr(peft, "enable_input_require_grads"):
        peft.enable_input_require_grads()
    if cfg["train"]["gradient_checkpointing"]:
        peft.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return peft.train()


def _pop_mean_std(xs: list[float]) -> tuple[float, float]:
    """Population std, the one advantages() uses, so a zero-std group is the same group here and there."""
    if not xs:
        return 0.0, 0.0
    mean = sum(xs) / len(xs)
    var = sum((x - mean) ** 2 for x in xs) / len(xs)
    return mean, math.sqrt(var)


def train_entry(rec: dict) -> dict:
    """One record["train_log"] row from one log row. A row from before these fields (the first real run's 51 steps)
    still gives its reward curve: one group per step, so its group carried no signal exactly when reward_std is 0."""
    n = rec.get("n", 0)
    zero = rec.get("frac_zero_std")
    if zero is None and "reward_std" in rec:
        zero = 1.0 if not n or rec["reward_std"] == 0.0 else 0.0
    return {"step": rec["step"], "n": n,
            "reward_mean": rec.get("reward_mean") if n else None,
            "reward_std": rec.get("reward_std") if n else None,
            "reward_terms": rec.get("reward_terms"), "frac_zero_std": zero, "loss": rec.get("loss"),
            "kl": rec.get("kl_mean") if n else None,
            "completion_tokens_mean": rec.get("completion_tokens_mean"), "seconds": rec.get("seconds")}


def put_step(log: list[dict], rec: dict) -> None:
    """Append, or replace the row a redone step left: one row per step, in step order."""
    log[:] = [r for r in log if r["step"] != rec["step"]]
    log.append(rec)
    log.sort(key=lambda r: r["step"])


def run_job(args, cfg: dict, vault: Vault, store, token: str | None, hb: Heartbeat, t_start: float,
            kill_at: int | None) -> int:
    dry = args.dry_run
    job = cfg["job"]["name"]
    gspec, train, ckpt = cfg["grpo"], cfg["train"], cfg["checkpoint"]
    steps = cfg["dry_run"]["steps"] if dry else gspec["steps"]
    group = cfg["dry_run"]["group_size"] if dry else gspec["group_size"]
    max_new = cfg["dry_run"]["max_new_tokens"] if dry else gspec["max_new_tokens"]
    chunk_tokens = train["loss_chunk_tokens"]
    device = lora.pick_device(dry)
    prefix = f"runs/{job}/"
    out, ckdir = vault.out, vault.out / "ckpt"
    ckdir.mkdir(parents=True, exist_ok=True)
    allowed = set(cfg["items"]["allowed_licences"])
    if dry:
        allowed |= {"synthetic"}
        # One thread: a dry resume is compared with torch.equal, and a multi-thread CPU gemm can break that.
        torch.set_num_threads(1)

    # The row check is first on a supplied file, before the harness import and any model.
    early = None
    if dry and args.dry_items is not None:
        early = check_train_file(Path(args.dry_items) / "train.jsonl", allowed)

    root, prov = eval_job.harness_root(dry)
    h = eval_job.import_harness(root, prov)
    import lora_smoke
    from agent.loop import execute, opening
    from clara_evals.canonical import dumps
    from clara_train import grpo as grpo_math
    from clara_train import sample
    from clara_train.reward import GRPO_WEIGHTS, grpo_total, score
    from clara_train.sample import check_train_only

    if dry:
        probe = {**cfg, "items": {**cfg["items"], "split": {"train": {}}}}
        files, manifest_p, vdem_p, snap_seed, templates_dir = eval_job.dry_items(probe, h, vault.scratch)
        rows = early if early is not None else check_train_file(files["train"], allowed)
    else:
        hb.update(phase="download")
        got = eval_job.fetch_file(cfg, cfg["items"]["file"], cfg["items"]["sha256"], cfg["items"]["revision"],
                                  "items.file", token)
        rows = check_train_file(got, allowed)
        manifest_p = vdem_p = templates_dir = None
        snap_seed = cfg["snapshot"]["seed"]
    try:
        check_train_only(rows)
    except ValueError as e:
        raise ConfigError(str(e)) from None
    # The train file does not carry source; the harness stamps it when it loads a training split.
    rows = [dict(r, source="train") for r in rows]
    lora.say(f"grpo: items checked, {len(rows)} train")

    # plan_memory fetches config.json only. Weights come after the rows have been refused or kept.
    hb.update(phase="load")
    _mc, est, total, lora_n = lora.plan_memory(cfg, dry, device, token)
    det_cfg = {**cfg, "data": {"split_seed": train["seed"]}}
    determinism = lora.setup_determinism(det_cfg)
    lora.bind_determinism(determinism, device, {})

    if dry:
        env = h.Env.training(manifest_p, snap_seed, vdem_p)
    else:
        hb.update(phase="download")
        manifest_p, vdem_p = eval_job.restore_snapshot(cfg, h, token, vault.scratch / "snapshot")
        env = h.Env.training(manifest_p, cfg["snapshot"]["seed"], vdem_p)
        snap_seed = cfg["snapshot"]["seed"]
    env.check(rows)
    # Loaded once. The rollout below does not restore or download the snapshot again.
    executor = env.executor()

    sft = eval_job.sft_config(cfg)
    # A real run has no templates until the model's own files are down; the format waits for them, as in eval_job.
    if dry:
        fmt = h.run.make_format(gspec["format"], env, templates_dir, gspec["template_key"], gspec["enums"])
        stops = tuple(getattr(fmt, "STOPS", ()))
        tok = eval_job.DryTokenizer()
        base = eval_job.dry_base(sft)
        ct = args.dry_adapter or (out / "dry-adapter.age")
        if not ct.exists():
            ct = eval_job.write_dry_adapter(sft, vault, "dry-adapter.age")
        state, _plain = eval_job.open_adapter(vault, Path(ct))
        merged = eval_job.merge_adapter(eval_job.apply_adapter(base, state, sft, True, device))
        del state, base
    else:
        from transformers import AutoTokenizer

        hb.update(phase="load")
        with lora.model_dropper(cfg, token) as drop:
            snap = lora.download_model(cfg, token)
            tok = AutoTokenizer.from_pretrained(snap)
            base, how = lora.load_model(snap, None, False, cfg["model"]["attn_implementation"], device)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        lora.say(f"grpo: model files at {cfg['model']['revision'][:12]} over HTTP, {drop.dropped} page-cache drops, "
                 f"loaded ({how})")
        templates_dir = eval_job.model_templates(snap, gspec["template_key"], vault.scratch)
        fmt = h.run.make_format(gspec["format"], env, templates_dir, gspec["template_key"], gspec["enums"])
        stops = tuple(getattr(fmt, "STOPS", ()))
        a = cfg["adapter"]
        ct = out / f"adapter-{a['run']}-step-{a['step']:06d}.age"
        if not (ct.exists() and hub.sha256_file(ct) == a["sha256"]):
            ct.unlink(missing_ok=True)
            if store is None or not lora.fetch(store, f"runs/{a['run']}/step-{a['step']:06d}.age", ct, vault.scratch):
                raise AdapterRefusal("the SFT adapter could not be fetched from the checkpoint repo")
        if hub.sha256_file(ct) != a["sha256"]:
            raise AdapterRefusal("the SFT adapter ciphertext does not match adapter.sha256")
        state, _plain = eval_job.open_adapter(vault, ct)
        merged = eval_job.merge_adapter(eval_job.apply_adapter(base, state, sft, False, device))
        del state, base
    model = wrap_policy(merged, cfg, dry, device)
    del merged
    lora.say("grpo: model loaded")

    by_id = {row["id"]: row for row in rows}
    fp = lora.fingerprint(cfg, dry)
    listing = lora.hub_names(store) if store is not None else set()
    record = lora.load_record(vault, store, prefix, listing) or {}
    record.setdefault("checkpoints", {})
    record.setdefault("sessions", [])
    if record.get("fingerprint") not in (None, fp):
        raise Fingerprint("the run record was written under another config")
    record.update({
        "fingerprint": fp, "config": {"file": cfg["_name"], "sha256": cfg["_sha256"]},
        "job": job, "dry": dry, "steps": steps, "group_size": group, "max_new_tokens": max_new,
        "params": {"total": total, "lora": lora_n}, "memory_estimate_bytes": est,
        "code": lora.code_identity(), "seeds": determinism["seeds"], "determinism": determinism,
        "snapshot_seed": snap_seed,
    })
    up = lora.Uploader(store, prefix, record, vault)
    session = {"started_utc": lora.utc(), "resumed_from": None, "exit": None}
    record["sessions"].append(session)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    # foreach off: the dry resume compares adapter tensors with torch.equal.
    opt = torch.optim.AdamW([p for _, p in trainable], lr=train["lr"], weight_decay=train["weight_decay"],
                            foreach=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _s: 1.0)
    ck = lora.pick_checkpoint(vault, ckdir, record, store, prefix, listing)
    lora.upload_pending(record, ckdir, up, args.upload_wait)

    def write_record() -> None:
        # Rebuilt from the checkpointed log, so it holds exactly the steps the adapter has seen.
        record["train_log"] = [train_entry(r) for r in log]
        text = lora.record_text(record)
        vault.write_text(lora.RECORD, text)
        vault.write_text("log.jsonl.age", "".join(json.dumps(r) + "\n" for r in log))
        up.text = text

    def save(step: int):
        hb.update(phase="checkpoint")
        now = time.monotonic()
        meta["train_seconds"] += now - clock["run"]
        clock["run"] = now
        state_ = {"step": step, "samples_seen": step * group, "fingerprint": fp,
                  "adapter": {n: p.detach().cpu().contiguous() for n, p in trainable},
                  "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "rng": lora.rng_state(),
                  "meta": meta, "log": log}
        path = vault.save_torch(ckdir / f"step-{step:06d}.age", state_)
        with up.lock:
            record["checkpoints"][path.name] = {"step": step, "sha256": hub.sha256_file(path),
                                                "bytes": path.stat().st_size, "status": "local-only",
                                                "written_utc": lora.utc()}
        write_record()
        saved["step"] = step
        saved["at"] = time.monotonic()
        for old in sorted(ckdir.glob("step-*.age"))[:-ckpt["keep_local"]]:
            if old.name not in up.pending:
                old.unlink(missing_ok=True)
        hb.update(phase="upload")
        up.put(path)
        return path

    def finish(rc: int, wait: float) -> int:
        hb.update(phase="upload")
        up.drain(wait)
        session.update({"exit": rc, "ended_utc": lora.utc(), "last_step": saved["step"]})
        record.setdefault("chunks", []).append(
            lora.chunk_metrics(device, step_times, start + 1, saved["step"], rc))
        record["peak_memory_bytes"] = max(record.get("peak_memory_bytes", 0), lora.peak_memory(device))
        write_record()
        up.put_record(final=True)
        up.drain(max(wait, 1.0))
        return rc

    def halt(step: int) -> int:
        if saved["step"] != step and step > start:
            path = save(step)
            lora.say(f"grpo: checkpoint {path.name} written {time.monotonic() - lora.STOP.at:.2f} s after the signal")
        elif step > 0:
            lora.say(f"grpo: checkpoint step-{step:06d}.age already written, "
                     f"{time.monotonic() - lora.STOP.at:.2f} s after the signal")
        lora.say(f"grpo: stopped after step {step}; rerun the same command to resume (refuse:stopped)", err=True)
        return finish(lora.SIGNAL_EXIT, 50.0 - (time.monotonic() - lora.STOP.at))

    if ck is not None:
        st = vault.load_torch(ck)
        if st.get("fingerprint") != fp:
            lora.say(f"grpo: {ck.name} was written under another config; move the output dir aside "
                     "(refuse:lora-fingerprint)", err=True)
            return lora.CONFIG_EXIT
        params = dict(trainable)
        with torch.no_grad():
            missing = [n for n in st["adapter"] if n not in params]
            if missing or set(st["adapter"]) != set(params):
                raise Fingerprint("the checkpoint's tensors are not this LoRA's")
            for n, v in st["adapter"].items():
                params[n].copy_(v.to(device=params[n].device, dtype=params[n].dtype))
        lora_smoke.load_optimizer_state(opt, st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        lora.set_rng_state(st["rng"])
        start, meta, log = st["step"], st["meta"], st["log"]
        session["resumed_from"] = start
        lora.say(f"grpo: resumed from step {start} ({ck.name})")
    else:
        start, meta, log = 0, {"train_seconds": 0.0}, []
        lora.say(f"grpo: fresh start, {steps} steps, group {group}")
    saved = {"step": start if ck is not None else None, "at": time.monotonic()}
    clock = {"run": time.monotonic()}
    step_times: list[float] = []
    licences = sorted({x for row in rows for x in row.get("licences", []) if isinstance(x, str)})

    def rollout(item: dict, step: int, member: int):
        messages = opening(item)
        segments, turns, n_calls = [], [], 0
        gen_s, gen_max = 0.0, 0.0
        for _k in range(gspec["max_turns"]):
            if lora.STOP:
                return "halt", gen_s, gen_max
            ids = _encode(tok, fmt.prompt(messages, False))
            if len(ids) > gspec["max_prompt_tokens"]:
                return None, gen_s, gen_max
            t0 = time.perf_counter()
            # Unmerged on purpose: the new LoRA stays in the forward. One generate is the uninterruptible region.
            new = generate_turn(model, tok, ids, max_new, float(gspec["temperature"]),
                                _mix(train["seed"], step, member), stops)
            dt = time.perf_counter() - t0
            gen_s += dt
            gen_max = max(gen_max, dt)
            if dt > lora_smoke.STEP_WARN_S:
                lora.say(f"grpo: one generate took {dt:.1f}s, over {lora_smoke.STEP_WARN_S:.0f}s; "
                         f"R2 bounds one generate under {GENERATE_BOUND_S:.0f}s")
            if not new:
                break
            reply = fmt.parse(_decode(tok, new))
            turns.append((ids + new, len(ids)))
            if reply.segment:
                segments.append(reply.segment)
            if reply.answer is not None or not reply.calls:
                break
            calls = []
            for name, call_args in reply.calls:
                calls.append({"id": f"call_{n_calls}", "name": name, "arguments": call_args})
                n_calls += 1
            messages.append({"role": "assistant", "content": "", "tool_calls": calls})
            for call in calls:
                result = execute(executor, call["name"], call["arguments"])
                messages.append({"role": "tool", "tool_call_id": call["id"], "name": call["name"],
                                 "content": dumps(result)})
            if lora.STOP:
                return "halt", gen_s, gen_max
        completion = "\n".join(segments)
        comp = score(item, completion, executor)["components"]
        reward = float(grpo_total(comp))
        terms = {k: float(comp[k]) for k in GRPO_WEIGHTS}
        return {"item": item["id"], "turns": turns, "reward": reward, "terms": terms}, gen_s, gen_max

    if lora.STOP:
        return halt(start)
    hb.update(phase="train")
    for step in range(start + 1, steps + 1):
        if lora.STOP:
            return halt(step - 1)
        # Reseed after any restore, so step N matches whether or not step N-1's RNG was reloaded.
        torch.manual_seed(_mix(train["seed"], step))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(_mix(train["seed"], step))
        t0 = time.perf_counter()
        members, skipped = [], 0
        gen_s = gen_max = 0.0
        for member in range(group):
            if lora.STOP:
                return halt(step - 1)
            item = by_id[sample.draw(rows, train["seed"], step, member)]
            got, gs, gm = rollout(item, step, member)
            gen_s += gs
            gen_max = max(gen_max, gm)
            if got == "halt":
                return halt(step - 1)
            if got is None:
                skipped += 1
                continue
            if got["turns"]:
                members.append(got)
        upd0 = time.perf_counter()
        loss_v = None
        if members:
            with torch.no_grad():
                for m in members:
                    old, ref = [], []
                    for ids, plen in m["turns"]:
                        lp, _mask = token_logprobs(model, ids, plen, chunk_tokens)
                        old.append(lp)
                    with model.disable_adapter():
                        for ids, plen in m["turns"]:
                            lp, _mask = token_logprobs(model, ids, plen, chunk_tokens)
                            ref.append(lp)
                    m["old"] = torch.cat(old).detach()
                    m["ref"] = torch.cat(ref).detach()
                    m["mask"] = torch.ones(m["old"].shape[0], dtype=torch.bool, device=m["old"].device)
            rewards = [m["reward"] for m in members]
            advs = grpo_math.advantages(rewards)
            old_l = [m["old"].tolist() for m in members]
            ref_l = [m["ref"].tolist() for m in members]
            masks = [[1] * len(m["old"]) for m in members]
            kl_tokens = []
            for old_i, ref_i in zip(old_l, ref_l):
                kl_tokens.extend(grpo_math.kl(old_i, ref_i))
            kl_mean = sum(kl_tokens) / len(kl_tokens) if kl_tokens else 0.0
            pure = None
            for _epoch in range(gspec["ppo_epochs"]):
                opt.zero_grad(set_to_none=True)
                losses, new_l = [], []
                for m, adv in zip(members, advs):
                    parts = []
                    for ids, plen in m["turns"]:
                        lp, _mask = token_logprobs(model, ids, plen, chunk_tokens)
                        parts.append(lp)
                    new = torch.cat(parts)
                    losses.append(sequence_loss(new, m["old"], m["ref"], adv, m["mask"],
                                                float(gspec["clip_eps"]), float(gspec["kl_beta"])))
                    new_l.append(new.detach().tolist())
                loss = torch.stack(losses).mean()
                if not loss.requires_grad:
                    raise ConfigError(f"step {step} loss is not connected to the new LoRA")
                if not math.isfinite(float(loss.detach())):
                    raise ConfigError(f"step {step} loss is not finite")
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for _, p in trainable], train["max_grad_norm"])
                opt.step()
                sched.step()
                pure = grpo_math.group_loss(new_l, old_l, ref_l, rewards, masks,
                                            float(gspec["clip_eps"]), float(gspec["kl_beta"]))
                if abs(pure - float(loss.detach())) > 1e-3:
                    lora.say(f"grpo: step {step} torch loss {float(loss.detach()):.6f} and group_loss {pure:.6f} differ")
            loss_v = pure
        else:
            rewards, kl_mean = [], 0.0
        if device.type == "cuda":
            torch.cuda.synchronize()
        upd_s = time.perf_counter() - upd0
        mean, std = _pop_mean_std(rewards)
        # The step's members are one advantage group; advantages() zeroes it exactly when std is 0.
        zero = 1.0 if std == 0.0 else 0.0
        terms = {k: sum(m["terms"][k] for m in members) / len(members) for k in GRPO_WEIGHTS} if members else None
        gen_tok = [sum(len(ids) - plen for ids, plen in m["turns"]) for m in members]
        step_s = time.perf_counter() - t0
        rec = {"step": step, "generate_s": round(gen_s, 4), "generate_max_s": round(gen_max, 4),
               "update_s": round(upd_s, 4), "reward_mean": mean, "reward_std": std, "kl_mean": kl_mean,
               "skipped_long": skipped, "loss": loss_v, "n": len(members),
               "items": [m["item"] for m in members], "reward_terms": terms, "frac_zero_std": zero,
               "completion_tokens_mean": sum(gen_tok) / len(gen_tok) if gen_tok else None,
               "seconds": round(step_s, 4)}
        put_step(log, rec)
        step_times.append(step_s)
        hb.update(phase="train", step=step, loss=loss_v if loss_v is not None else 0.0)
        lora.say(f"grpo: step {step}/{steps} generate_s {gen_s:.3f} update_s {upd_s:.3f} "
                 f"reward_mean {mean:.4f} reward_std {std:.4f} frac_zero_std {zero:.2f} kl_mean {kl_mean:.4f} "
                 f"skipped_long {skipped}")
        if kill_at == step:
            os.kill(os.getpid(), signal.SIGTERM)
        if args.throttle:
            time.sleep(args.throttle)
        if lora.STOP:
            return halt(step)
        chunk_over = time.monotonic() - t_start >= args.max_minutes * 60
        due = lora.checkpoint_due(step, ckpt["every_steps"], time.monotonic() - saved["at"], ckpt["every_minutes"])
        if chunk_over or step == steps or due:
            path = save(step)
            lora.say(f"grpo: checkpoint {path.name}")
            if lora.STOP:
                return halt(step)
            if chunk_over and step < steps:
                lora.say(f"grpo: chunk of {args.max_minutes:g} min done at step {step}; "
                         "rerun the same command to continue")
                return finish(lora.CHUNK_EXIT, args.upload_wait)
            hb.update(phase="train")
    if lora.STOP:
        return halt(steps)

    hb.update(phase="encrypt")
    adapter = vault.scratch / "adapter"
    model.save_pretrained(adapter)
    labels = lora.output_labels({"model": cfg["model"], "data": cfg["items"]}, dry, licences)
    (adapter / "LICENCE.json").write_text(json.dumps(labels, indent=1, sort_keys=True) + "\n")
    record["outputs"] = []
    for f in sorted(adapter.iterdir()):
        vault.write_file(f"adapter/{f.name}.age", f)
        record["outputs"].append({"path": f"adapter/{f.name}.age", **labels})
    record["train_seconds"] = round(meta["train_seconds"], 2)
    vault.write_text("summary.json.age", json.dumps(
        {"job": job, "dry": dry, "steps": steps, "last": log[-1] if log else None,
         "train_seconds": record["train_seconds"]}, indent=1, sort_keys=True) + "\n")
    lora.say(f"grpo: done, {steps} steps")
    return finish(0, args.upload_wait)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--resume-from", default="local")
    ap.add_argument("--hub", default=None)
    ap.add_argument("--upload-wait", type=float, default=180.0)
    ap.add_argument("--heartbeat-interval", type=float, default=INTERVAL)
    ap.add_argument("--throttle", type=float, default=0.0)
    ap.add_argument("--kill-at-step", type=int, default=None)
    ap.add_argument("--dry-items", type=Path, default=None)
    ap.add_argument("--dry-adapter", type=Path, default=None)
    ap.add_argument("--dry-steps", type=int, default=None)
    args = ap.parse_args(argv)
    if args.dry_steps is not None:
        ap.error("--dry-steps is lora.py's; this job takes its step count from the config")
    if not args.dry_run and (args.dry_items is not None or args.dry_adapter is not None):
        ap.error("--dry-items and --dry-adapter are dry-run options")
    lora.STOP.install()
    lora.quiet_libraries()
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        lora.say(f"grpo: {e} (refuse:lora-config)", err=True)
        return lora.CONFIG_EXIT
    if args.hub:
        cfg["checkpoint"]["hub_repo"] = args.hub
    try:
        token = hub.take_token(cfg["model"]["token_env"])
    except hub.MalformedToken as e:
        lora.say(f"grpo: {e} (refuse:lora-token)", err=True)
        return lora.REFUSED
    if token:
        lora._SECRETS.append(token)
    if not args.dry_run:
        gate.consume_token("lora")
        import precheck

        rc, msg = precheck.check(cfg["model"], token, write_repo=cfg["checkpoint"]["hub_repo"])
        lora.say(msg, err=bool(rc))
        if rc:
            return rc
        if why := lora.bound_recipient_problem(cfg):
            lora.say(f"grpo: {why} (refuse:lora-bound-key)", err=True)
            return lora.KEY_EXIT
    else:
        lora.say("grpo: precheck skipped (dry run)")
    if args.max_minutes is None:
        args.max_minutes = float(cfg["checkpoint"]["chunk_minutes"])
    if args.out is None:
        if "CLARA_OUT" not in os.environ:
            ap.error("CLARA_OUT is not set: source bella/env.sh first, or pass --out")
        args.out = Path(os.environ["CLARA_OUT"]) / "lora" / cfg["job"]["name"]
    args.out = args.out.resolve()
    vault = None
    try:
        vault = Vault(args.out)
    except CryptoError:
        lora.say("grpo: the job keys did not load (crypto.py check) (refuse:lora-keys)", err=True)
        return lora.KEY_EXIT
    try:
        store = lora.open_store(args, cfg, token)
        with Heartbeat("grpo", args.heartbeat_interval) as hb:
            return run_job(args, cfg, vault, store, token, hb, time.monotonic(), args.kill_at_step)
    except PrivateItems as e:
        lora.say(f"grpo: {e} (refuse:eval-private)", err=True)
        return lora.REFUSED
    except AdapterRefusal as e:
        lora.say(f"grpo: {e} (refuse:eval-adapter)", err=True)
        return lora.KEY_EXIT
    except Fingerprint as e:
        lora.say(f"grpo: {e}; move the output dir aside to start over (refuse:lora-fingerprint)", err=True)
        return lora.CONFIG_EXIT
    except (ConfigError, lora.ConfigError, eval_job.ConfigError) as e:
        tag = "memory" if isinstance(e, lora.MemoryRefusal) else "lora-config"
        lora.say(f"grpo: {e} (refuse:{tag})", err=True)
        return lora.CONFIG_EXIT
    except Exception as e:  # noqa: BLE001 - the text may quote an item; it goes encrypted
        if type(e).__name__ in ("ItemError", "PrivacyError", "LicenceError", "SnapshotError", "TemplateFileError"):
            lora.say(f"grpo: the harness refused the items or snapshot ({type(e).__name__}) (refuse:eval-config)",
                     err=True)
            code = lora.CONFIG_EXIT
        else:
            code = 1
        try:
            vault.write_text("crash.txt.age", lora.mask("".join(traceback.format_exception(e))))
            if code == 1:
                lora.say(f"grpo: crashed ({type(e).__name__}); traceback in crash.txt.age (refuse:lora-crash)",
                         err=True)
        except Exception:  # noqa: BLE001
            if code == 1:
                lora.say(f"grpo: crashed ({type(e).__name__}) (refuse:lora-crash)", err=True)
        return code
    finally:
        if vault is not None:
            vault.close()


if __name__ == "__main__":
    sys.exit(main())
