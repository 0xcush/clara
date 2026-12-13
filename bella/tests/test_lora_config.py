"""Job configs (bella/jobs/*.toml): the shipped one pins what the spec fixes; the validator refuses
unknown keys, an unpinned revision, a dataset without a licence and a model off the config's own
allowlist; the memory estimate refuses over the limit."""

import hashlib
import json
import re
import tomllib
import types

import pytest

import bella_testlib as lib
import lora
from test_lora_resume import SHIPPED, run_cfg, small_config

GEMMA_REV = "c5ebcd40d208330abc697524c919956e692655cf"
DOLLY_REV = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"


def edited(tmp_path, pattern, repl, count=1):
    text, n = re.subn(pattern, repl, SHIPPED.read_text(), flags=re.M)
    assert n == count, pattern
    p = tmp_path / "edited.toml"
    p.write_text(text)
    return p


@pytest.mark.contract
def test_config_shipped_pins_model_data_and_training():
    cfg = lora.load_config(SHIPPED)
    m, d, lc, t, c = cfg["model"], cfg["data"], cfg["lora"], cfg["train"], cfg["checkpoint"]
    assert (m["id"], m["revision"]) == ("google/gemma-2-2b", GEMMA_REV)
    assert cfg["job"]["allowed_models"] == ["google/gemma-2-2b"]
    assert m["licence_url"] == "https://ai.google.dev/gemma/terms"
    assert m["prohibited_use_url"] == "https://ai.google.dev/gemma/prohibited_use_policy"
    assert "Model Derivative" in m["licence"] and "not OSI" in m["licence"] and m["terms_accepted"] == "2026-10-31"
    assert m["gated"] is True and m["token_env"] == "HF_TOKEN" and m["attn_implementation"] == "eager"
    assert (d["id"], d["revision"], d["licence"]) == ("databricks/databricks-dolly-15k", DOLLY_REV, "CC-BY-SA-3.0")
    assert d["eval_fraction"] == 0.1
    assert (lc["r"], lc["alpha"], lc["dropout"]) == (16, 32, 0.05)
    assert lc["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    assert (t["max_seq_len"], t["micro_batch"], t["grad_accum"], t["epochs"]) == (1024, 4, 4, 1)
    assert (t["lr"], t["warmup_ratio"], t["schedule"], t["optimizer"]) == (2e-4, 0.03, "cosine", "adamw")
    assert t["gradient_checkpointing"] and t["deterministic"] and t["cublas_workspace_config"] == ":4096:8"
    assert (c["every_steps"], c["every_minutes"], c["chunk_minutes"], c["hub_repo"]) == (100, 10, 40, "futuros/clara")
    assert cfg["memory"]["limit_gib"] == 36.0 and cfg["dry_run"]["interrupt_at_step"] == 150


# Model families a job file may name: a config only its own [model].id's, anything else in jobs/ only Gemma's.
FAMILIES = {"gemma": r"gemma", "qwen": r"qwen", "llama": r"llama", "mistral": r"mistral", "phi": r"phi-",
            "nemotron": r"nemotron"}


def job_family(f) -> str:
    """The family of a job config's [model].id, gemma for a jobs/ file with no [model] (precheck.py, README.md)."""
    if f.suffix != ".toml":
        return "gemma"
    model_id = tomllib.loads(f.read_text())["model"]["id"]
    [fam] = [k for k, pat in FAMILIES.items() if re.search(pat, model_id, re.I)]
    return fam


def test_config_no_model_id_in_code_and_each_job_names_its_own_family_only():
    """The base model comes from the config only; a job's files name no model family but their own."""
    for f in ("lora.py", "jobs/precheck.py"):
        text = (lib.BELLA / f).read_text()
        assert "google/" not in text and "Qwen/" not in text, f
    seen = set()
    for f in sorted((lib.BELLA / "jobs").iterdir()):
        if f.is_file():
            own = job_family(f)
            seen.add(own)
            others = "|".join(pat for k, pat in FAMILIES.items() if k != own)
            assert not re.search(others, f.read_text(), re.I), f.name
    assert {"gemma", "qwen"} <= seen


@pytest.mark.contract
@pytest.mark.parametrize("pattern, repl, why", [
    (r"^lr = 2e-4$", "lr = 2e-4\nlearning_rate = 1e-3", "unknown key train.learning_rate"),
    (r"^\[memory\]$", "[extras]\nx = 1\n\n[memory]", "unknown section [extras]"),
])
def test_config_refuses_unknown_keys(tmp_path, pattern, repl, why):
    with pytest.raises(lora.ConfigError, match=re.escape(why)):
        lora.load_config(edited(tmp_path, pattern, repl))


@pytest.mark.contract
@pytest.mark.parametrize("pattern, repl, why", [
    (rf'^revision = "{GEMMA_REV}"$', "", "missing key model.revision"),
    (rf'^revision = "{GEMMA_REV}"$', 'revision = "main"', "model.revision must be a 40-hex commit hash"),
    (rf'^revision = "{DOLLY_REV}"$', 'revision = "v1.0"', "data.revision must be a 40-hex commit hash"),
    (rf'^revision = "{DOLLY_REV}"$', "", "missing key data.revision"),
])
def test_config_refuses_missing_or_unpinned_revision(tmp_path, pattern, repl, why):
    with pytest.raises(lora.ConfigError, match=re.escape(why)):
        lora.load_config(edited(tmp_path, pattern, repl))


@pytest.mark.contract
@pytest.mark.parametrize("pattern, repl, why", [
    (r'^licence = "CC-BY-SA-3.0"$', "", "missing key data.licence"),
    (r'^licence = "CC-BY-SA-3.0"$', 'licence = " "', "data.licence and data.licence_url (https) are required"),
])
def test_config_refuses_dataset_without_licence(tmp_path, pattern, repl, why):
    with pytest.raises(lora.ConfigError, match=re.escape(why)):
        lora.load_config(edited(tmp_path, pattern, repl))


@pytest.mark.contract
def test_config_refuses_model_off_its_allowlist(tmp_path):
    p = edited(tmp_path, r'^allowed_models = \["google/gemma-2-2b"\]$', 'allowed_models = ["google/gemma-2-9b"]')
    with pytest.raises(lora.ConfigError, match="not in job.allowed_models"):
        lora.load_config(p)


@pytest.mark.contract
def test_config_refused_run_exits_2_before_anything(keys, tmp_path):
    p = edited(tmp_path, r"^epochs = 1$", "epochs = 1\nbatch = 8")
    out = tmp_path / "out"
    r = run_cfg(lib.make_env(keys), p, out)
    assert r.returncode == 2 and "unknown key train.batch" in r.stderr, r.stdout + r.stderr
    assert not out.exists()


def test_config_memory_estimate_terms():
    mc = types.SimpleNamespace(hidden_size=8, num_hidden_layers=2, intermediate_size=16, num_attention_heads=2,
                               vocab_size=100)
    est = lora.memory_estimate(mc, total=1000, lora=10, micro=4, seq=32, weight_bytes=2)
    assert est["weights"] == 2000 and est["lora_adamw"] == 160
    assert est["logits"] == 4 * 32 * 100 * 10 and est["checkpointed_inputs"] == 2 * 128 * 8 * 2
    assert est["total"] == sum(v for k, v in est.items() if k != "total")


@pytest.mark.contract
def test_config_memory_estimate_printed_and_refused_over_limit(keys, tmp_path):
    env = lib.make_env(keys)
    ok = run_cfg(env, small_config(tmp_path / "ok.toml"), tmp_path / "ok", "--drill-step", "0", "--max-minutes", "0")
    assert ok.returncode == 75, ok.stdout + ok.stderr
    assert re.search(r"^lora: memory estimate [\d.]+ GiB of 36 GiB allowed: params [\d,]+, LoRA params [\d,]+;",
                     ok.stdout, re.M)
    low = small_config(tmp_path / "low.toml", limit_gib="0.0001")
    r = run_cfg(env, low, tmp_path / "low")
    assert r.returncode == 2 and "exceeds the 0.0001 GiB limit" in r.stderr, r.stdout + r.stderr
    assert "fresh start" not in r.stdout and not list((tmp_path / "low" / "ckpt").glob("*.age"))


@pytest.mark.contract
def test_config_lora_smoke_hands_run_sh_argv_to_lora(monkeypatch):
    """`run.sh lora --config FILE` reaches lora.py through lora_smoke.py, with the options run.sh
    adds for every lora stage."""
    import lora_smoke

    seen = []
    monkeypatch.setattr(lora, "main", lambda argv: seen.append(argv) or 0)
    argv = ["--dry-run", "--throttle", "0.25", "--max-minutes", "60", "--resume-from", "local",
            "--config", str(SHIPPED)]
    assert lora_smoke.main(argv) == 0 and seen == [argv]
    assert lora_smoke.main([f"--config={SHIPPED}", "--dry-run"]) == 0 and len(seen) == 2


def test_checkpoint_due_every_steps_or_every_minutes_whichever_first():
    """A fake clock: the step count and the wall clock since the last save each trigger alone."""
    from lora import checkpoint_due

    assert checkpoint_due(100, 100, 5.0, 10)
    assert not checkpoint_due(99, 100, 599.9, 10)
    assert checkpoint_due(37, 100, 600.0, 10)
    assert checkpoint_due(37, 100, 3600.0, 10) and not checkpoint_due(37, 100, 0.0, 10)


def test_wall_clock_checkpoint_in_a_dry_run(keys, tmp_path):
    """every_minutes so small that each step is due by the clock, every_steps never: a checkpoint
    lands at every step, the clock alone driving it."""
    from test_lora_resume import run_cfg, small_config

    cfg = small_config(tmp_path / "small.toml", every_steps=100000, every_minutes=0.00001)
    r = run_cfg(lib.make_env(keys), cfg, tmp_path / "out", "--drill-step", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "checkpoint step-000003.age" in r.stdout and "checkpoint step-000004.age" in r.stdout


def test_chunk_metrics_header_and_licence_labels_after_a_dry_run(keys, tmp_path):
    """Every chunk (here a 0-min chunk, exit 75, then the rest, exit 0) records its peaks and mean
    s/step under a header of the config it ran with; on CPU the CUDA peaks are null with the device
    named. Every adapter output, in the record and in the adapter's LICENCE.json, is labelled with
    the base model's terms and the dataset's licence."""
    from test_lora_resume import run_cfg, run_record, small_config

    cfg, out, env = small_config(tmp_path / "small.toml"), tmp_path / "out", lib.make_env(keys)
    assert run_cfg(env, cfg, out, "--drill-step", "0", "--max-minutes", "0").returncode == 75
    r = run_cfg(env, cfg, out, "--drill-step", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert re.search(r"lora: step \d+/\d+ loss \S+ tok/s \d+ s_step \d+\.\d{2}", r.stdout)
    rec = run_record(keys, out)
    assert rec["metrics_header"] == {"max_seq_len": 64, "micro_batch": 4, "grad_accum": 4,
                                     "gradient_checkpointing": True, "optimizer": "adamw",
                                     "param_dtype": "bfloat16", "master_dtype": "float32"}
    assert [c["exit"] for c in rec["chunks"]] == [75, 0]
    det = rec["determinism"]
    assert det["deterministic_algorithms"] and det["cudnn_deterministic"] and not det["cudnn_benchmark"]
    assert not det["matmul_allow_tf32"] and not det["cudnn_allow_tf32"] and det["torch"] and det["threads"] >= 1
    for c in rec["chunks"]:
        assert c["device"] == "cpu" and c["max_memory_reserved"] is None and c["max_memory_allocated"] is None
        assert c["mean_s_per_step"] > 0 and c["first_step"] <= c["last_step"]
        assert isinstance(c["host_max_rss_bytes"], int) and c["host_max_rss_bytes"] > 50 * 2**20
        # Read once the model is loaded and at the chunk's end: the process peak only grows.
        assert 50 * 2**20 < c["host_max_rss_after_load_bytes"] <= c["host_max_rss_after_train_bytes"]
        assert c["host_max_rss_after_train_bytes"] == c["host_max_rss_bytes"]
        # The current RSS (VmRSS) right after the load and, on a real run, the page drop. Not compared with the
        # ru_maxrss fields: the kernel accounts the two differently and VmRSS can lead ru_maxrss by pages.
        assert isinstance(c["host_rss_after_load_bytes"], int) and c["host_rss_after_load_bytes"] > 50 * 2**20
    rows = lib.read_log(keys, out)
    assert all("s_step" in row and "tok_s" in row for row in rows)
    assert [r["step"] for r in rows if "max_memory_reserved" in r] == [r["step"] for r in rows if r["step"] % 25 == 0]
    assert all(r["max_memory_reserved"] is None for r in rows if "max_memory_reserved" in r)
    assert rec["determinism"]["label"] == "bitwise resume measured on CPU"
    outs = rec["outputs"]
    assert outs and all(o["path"].startswith("adapter/") for o in outs)
    m, d = lora.load_config(cfg)["model"], lora.load_config(cfg)["data"]
    for o in outs:
        assert o["base_model"] == f"{m['id']}@{m['revision']}" and o["base_licence_url"] == m["licence_url"]
        assert o["prohibited_use_url"] == m["prohibited_use_url"]
        assert o["trained_on"] == f"{d['id']}@{d['revision']}" and o["data_licence"] == "CC-BY-SA-3.0"
    notice = json.loads(keys.decrypt(out / "adapter" / "LICENCE.json.age"))
    assert notice == {k: v for k, v in outs[0].items() if k != "path"}


def test_cuda_determinism_sets_cublas_workspace_and_warns_only(monkeypatch):
    """With CUDA present (mocked), CUBLAS_WORKSPACE_CONFIG is set before any cuBLAS call and the
    deterministic mode warns instead of raising; the record names any op torch warned about."""
    import os
    import torch

    cfg = lora.load_config(SHIPPED)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    try:
        det = lora.setup_determinism(cfg)
        lora.bind_determinism(det, torch.device("cuda"), {})
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8" == det["CUBLAS_WORKSPACE_CONFIG"]
        assert det["deterministic_algorithms"] and det["warn_only"] and not det["matmul_allow_tf32"]
        lora.quiet_libraries()
        import warnings

        warnings.warn("index_add_cuda_ does not have a deterministic implementation")
        assert any("index_add_cuda_" in op for op in det["nondeterministic_ops"])
    finally:
        torch.use_deterministic_algorithms(False)
        lora.NONDETERMINISTIC.clear()


def test_bound_recipient_refuses_a_missing_record_and_another_jobs_key(tmp_path):
    """[job] bound_recipient = true: the bundle must carry keys/jobs/<job>.recipient and the job key must be that
    job's. A missing file fails closed; a key for another job is refused naming key ids, never the key."""
    from pyrage import x25519
    from keys import blob

    cfg = lora.load_config(SHIPPED)
    assert cfg["job"]["bound_recipient"] is True
    mine, other = x25519.Identity.generate(), x25519.Identity.generate()
    rec = tmp_path / "jobs"
    rec.mkdir()
    why = lora.bound_recipient_problem(cfg, identity=mine, recipients=rec)
    assert why and "lora-gemma-2-2b-dolly.recipient is missing" in why
    (rec / "lora-gemma-2-2b-dolly.recipient").write_text(f"# make_blob.py new-job\n{other.to_public()}\n")
    why = lora.bound_recipient_problem(cfg, identity=mine, recipients=rec)
    assert why and blob.key_id(str(mine.to_public())) in why and blob.key_id(str(other.to_public())) in why
    assert str(mine) not in why and str(other) not in why
    (rec / "lora-gemma-2-2b-dolly.recipient").write_text(f"{mine.to_public()}\n")
    assert lora.bound_recipient_problem(cfg, identity=mine, recipients=rec) is None
    cfg["job"]["bound_recipient"] = False
    (rec / "lora-gemma-2-2b-dolly.recipient").unlink()
    assert lora.bound_recipient_problem(cfg, identity=mine, recipients=rec) is None


def test_bound_recipient_accepts_a_recased_record_of_the_same_key(tmp_path):
    """The record and the identity are compared as decoded keys, as crypto.check_job_recipient does: an upper-cased
    record of the job's own key passes, another key upper-cased is still refused."""
    from pyrage import x25519

    cfg = lora.load_config(SHIPPED)
    mine, other = x25519.Identity.generate(), x25519.Identity.generate()
    rec = tmp_path / "jobs"
    rec.mkdir()
    (rec / "lora-gemma-2-2b-dolly.recipient").write_text(f"{str(mine.to_public()).upper()}\n")
    assert lora.bound_recipient_problem(cfg, identity=mine, recipients=rec) is None
    (rec / "lora-gemma-2-2b-dolly.recipient").write_text(f"{str(other.to_public()).upper()}\n")
    why = lora.bound_recipient_problem(cfg, identity=mine, recipients=rec)
    assert why and "not this job's" in why


def test_bound_recipient_without_a_job_key_is_a_refusal_not_a_crash(tmp_path, monkeypatch):
    """No job identity in reach: the binding check names the missing key (main exits 8), it does not raise."""
    monkeypatch.delenv("BELLA_AGE_KEY", raising=False)
    monkeypatch.setenv("BELLA_AGE_KEYFILE", str(tmp_path / "absent" / "job.key"))
    why = lora.bound_recipient_problem(lora.load_config(SHIPPED))
    assert why and "no job identity" in why


@pytest.mark.parametrize("content", ["AGE-SECRET-KEY-1", "two", "comment-only"])
def test_a_recipient_record_holding_anything_but_one_public_recipient_is_refused(tmp_path, content):
    from pyrage import x25519

    cfg = lora.load_config(SHIPPED)
    rec = tmp_path / "jobs"
    rec.mkdir()
    a, b = x25519.Identity.generate(), x25519.Identity.generate()
    body = {"AGE-SECRET-KEY-1": f"{a}\n", "two": f"{a.to_public()}\n{b.to_public()}\n", "comment-only": "# nothing\n"}
    (rec / "lora-gemma-2-2b-dolly.recipient").write_text(body[content])
    why = lora.bound_recipient_problem(cfg, identity=a, recipients=rec)
    assert why and str(a) not in why


def test_the_shipped_job_recipient_is_the_recorded_one():
    """The committed record is exactly one age recipient line, and its key id is the recorded one for
    the identity made with make_blob.py new-job: a swapped or edited file fails here loudly."""
    from pyrage import x25519

    from keys import blob

    raw = (lib.BELLA / "keys" / "jobs" / "lora-gemma-2-2b-dolly.recipient").read_text()
    assert raw.endswith("\n") and raw.count("\n") == 1
    rec = raw.strip()
    assert len(blob.parse_recipient(rec)) == 32
    assert blob.key_id(rec) == "6d2e802e171917cf"
    cfg = lora.load_config(lib.BELLA / "jobs" / "lora-gemma-2-2b-dolly.toml")
    other = x25519.Identity.generate()
    why = lora.bound_recipient_problem(cfg, identity=other)
    assert why and "6d2e802e171917cf" in why and str(other) not in why


@pytest.mark.parametrize("rel,body", [
    ("keys/jobs/j.recipient", "IDENTITY\n"),
    ("keys/jobs/j.recipient", "RECIPIENT\nRECIPIENT\n"),
    ("keys/jobs/j.recipient", "RECIPIENT"),
    ("keys/j.recipient", "RECIPIENT\n"),
    ("keys/jobs/sub/j.recipient", "RECIPIENT\n"),
])
def test_manifest_refuses_a_recipient_file_that_is_not_one_public_line_under_keys_jobs(tmp_path, rel, body):
    """The .recipient suffix is allowed for exactly one thing: one age X25519 recipient line directly under
    keys/jobs/. An identity in it, a second line, no newline, or another place is refused (ids are paths only)."""
    from pyrage import x25519

    import manifest

    ident = x25519.Identity.generate()
    root = lib.copy_bundle(tmp_path / "b")
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body.replace("IDENTITY", str(ident)).replace("RECIPIENT", str(ident.to_public())))
    problems = manifest.check(root)
    assert any(pr.startswith(rel) for pr in problems), problems
    assert str(ident) not in " ".join(problems)


def test_manifest_accepts_the_shipped_job_recipient():
    import manifest

    assert not [p for p in manifest.check(lib.BELLA) if ".recipient" in p]


# --- second job: google/gemma-4-12B ----------------------------------------------------------------

SECOND = lib.BELLA / "jobs" / "lora-gemma-4-12b-dolly.toml"
GEMMA4_REV = "1a2c7729392586f5ecddae8807ee2ef741eabb9a"


def edited_second(tmp_path, pattern, repl, count=1):
    text, n = re.subn(pattern, repl, SECOND.read_text(), flags=re.M)
    assert n == count, pattern
    p = tmp_path / "second.toml"
    p.write_text(text)
    return p


def test_second_job_pins_gemma4_and_keeps_the_first_jobs_data_split_seeds_and_targets():
    first, cfg = lora.load_config(SHIPPED), lora.load_config(SECOND)
    m, t = cfg["model"], cfg["train"]
    assert (m["id"], m["revision"]) == ("google/gemma-4-12B", GEMMA4_REV)
    assert cfg["job"] == {"name": "lora-gemma-4-12b-dolly", "allowed_models": ["google/gemma-4-12B"],
                          "bound_recipient": True}
    assert m["gated"] is False and m["terms_accepted"] == "" and m["prohibited_use_url"] == ""
    assert m["licence_name"] == "Apache-2.0" and m["licence"].startswith("Apache-2.0")
    assert m["licence_url"] == "https://ai.google.dev/gemma/docs/gemma_4_license"
    assert m["token_env"] == "HF_TOKEN" and m["dtype"] == "bfloat16" and m["attn_implementation"] == "eager"
    assert cfg["data"] == first["data"] and cfg["lora"] == first["lora"] and cfg["dry_run"] == first["dry_run"]
    # One launch runs the 12B epoch (270 min); a kill still loses at most every_minutes (10) of work.
    assert cfg["checkpoint"] == {**first["checkpoint"], "chunk_minutes": 270} and cfg["memory"] == first["memory"]
    assert cfg["checkpoint"]["every_minutes"] == 10
    assert (t["micro_batch"], t["grad_accum"], t["max_seq_len"], t["loss_chunk_tokens"]) == (1, 16, 1024, 1024)
    assert t["micro_batch"] * t["grad_accum"] == first["train"]["micro_batch"] * first["train"]["grad_accum"]
    same = {k: v for k, v in t.items() if k not in ("micro_batch", "grad_accum", "loss_chunk_tokens")}
    assert same == {k: v for k, v in first["train"].items() if k not in ("micro_batch", "grad_accum")}
    assert "loss_chunk_tokens" not in first["train"]


def test_second_job_is_bound_to_its_committed_recipient(tmp_path):
    """The job key was made on the operator host (make_blob.py new-job, 2026-11-07) and only its public line committed: any
    other key refuses by key id, and without the file the job refuses before any download."""
    from pyrage import x25519

    why = lora.bound_recipient_problem(lora.load_config(SECOND), identity=x25519.Identity.generate())
    assert why and "this bundle is bound to b5be8ff0ab7ecbcf (lora-gemma-4-12b-dolly)" in why
    (tmp_path / "jobs").mkdir()
    why = lora.bound_recipient_problem(lora.load_config(SECOND), identity=x25519.Identity.generate(),
                                       recipients=tmp_path / "jobs")
    assert why and "lora-gemma-4-12b-dolly.recipient is missing" in why


@pytest.mark.parametrize("pattern, repl, why", [
    (rf'^revision = "{GEMMA4_REV}"$', 'revision = "main"', "model.revision must be a 40-hex commit hash"),
    (rf'^revision = "{GEMMA4_REV}"$', "", "missing key model.revision"),
    (r'^allowed_models = \["google/gemma-4-12B"\]$', 'allowed_models = ["google/gemma-2-2b"]',
     "not in job.allowed_models"),
    (r'^terms_accepted = ""$', 'terms_accepted = "2026-11-07"', "model.terms_accepted must be empty for an ungated"),
    (r'^gated = false$', "gated = true", "model.terms_accepted must be a YYYY-MM-DD date"),
    (r'^prohibited_use_url = ""$', 'prohibited_use_url = "http://example.org"', "prohibited_use_url must be https"),
    (r"^loss_chunk_tokens = 1024$", "loss_chunk_tokens = 0", "train.loss_chunk_tokens must be positive"),
    (r"^loss_chunk_tokens = 1024$", "loss_chunk_tokens = -5", "train.loss_chunk_tokens must be positive"),
    (r"^loss_chunk_tokens = 1024$", "loss_chunk_tokens = true", "train.loss_chunk_tokens must be int"),
    (r"^loss_chunk_tokens = 1024$", 'loss_chunk_tokens = "1024"', "train.loss_chunk_tokens must be int"),
    (r"^loss_chunk_tokens = 1024$", "loss_chunk_tokens = 1024.0", "train.loss_chunk_tokens must be int"),
    (r"^loss_chunk_tokens = 1024$", "loss_chunk_tokens = 1024\nloss_chunk = 8", "unknown key train.loss_chunk"),
])
def test_second_job_refuses_unpinned_off_list_or_malformed(tmp_path, pattern, repl, why):
    with pytest.raises(lora.ConfigError, match=re.escape(why)):
        lora.load_config(edited_second(tmp_path, pattern, repl))


def test_second_job_adapter_is_labelled_apache_derivative_work():
    labels = lora.output_labels(lora.load_config(SECOND), dry=False)
    assert labels["kind"] == "Derivative Work" and labels["base_licence"].startswith("Apache-2.0")
    assert labels["base_model"] == f"google/gemma-4-12B@{GEMMA4_REV}" and labels["prohibited_use_url"] == ""
    assert lora.output_labels(lora.load_config(SHIPPED), dry=False)["kind"] == "Model Derivative"


def test_second_job_downloads_without_the_token_and_the_first_with_it():
    assert lora.download_token(lora.load_config(SECOND), "hf_x") is False
    assert lora.download_token(lora.load_config(SHIPPED), "hf_x") == "hf_x"


def test_fingerprint_of_the_first_job_ignores_the_optional_key_it_does_not_have():
    """loss_chunk_tokens is optional: a config without it fingerprints as it always did, one with it differs."""
    cfg = lora.load_config(SHIPPED)
    before = lora.fingerprint(cfg, dry=False)
    body = {k: v for k, v in cfg.items() if not k.startswith("_") and k != "checkpoint"}
    body["dry"] = False
    assert before == hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    cfg["train"]["loss_chunk_tokens"] = 7
    assert lora.fingerprint(cfg, dry=False) != before


# --- governance SFT jobs: gemma4-it-spans data on google/gemma-4-E4B-it and google/gemma-4-12B-it -------------------

GOV = {"sft-gemma-4-e4b-gov": ("google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"),
       "sft-gemma-4-12b-gov": ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d")}
TODO_KEYS = ["dev_file", "dev_sha256", "file", "id", "revision", "sha256", "url"]
# The pinned build the maintainer uploaded and hashed on 2026-11-08 (training/ at main 2851082, 5,000 train items,
# 2,000 dev): both jobs read the same data.
GOV_DATA_REV = "77a450e39d85fc6cc49ba2602f0e850968530477"
GOV_DATA = {"id": "futuros/clara", "revision": GOV_DATA_REV, "file": "data/gov-sft-v1/train.gemma4-it.jsonl",
            "sha256": "e7f125f71f4047381bb6180622a3625c83d84a50414ff9a39f915c980e8582ea",
            "dev_file": "data/gov-sft-v1/dev.gemma4-it.jsonl",
            "dev_sha256": "7c7414b863455ee64914e99d8173b3e8a637180c016ca61227e478aae1e7e855",
            "url": f"https://huggingface.co/futuros/clara/tree/{GOV_DATA_REV}/data/gov-sft-v1"}
GOV_KEY_IDS = {"sft-gemma-4-e4b-gov": "463f89d4418cccb1", "sft-gemma-4-12b-gov": "086537ff4dec78a7"}


def gov_path(job):
    return lib.BELLA / "jobs" / f"{job}.toml"


def unfilled(job, dst):
    """The job's config with its pinned data values put back to TODO-maintainer, as it was before the upload."""
    text = gov_path(job).read_text()
    for k, v in GOV_DATA.items():
        text, n = re.subn(rf'(?m)^{k} = "{re.escape(v)}"$', f'{k} = "{lora.TODO}"', text)
        assert n == 1, k
    dst.write_text(text)
    return dst


@pytest.mark.parametrize("job", sorted(GOV))
def test_gov_config_validates_with_the_pinned_build(job):
    cfg = lora.load_config(gov_path(job))
    assert {k: cfg["data"][k] for k in GOV_DATA} == GOV_DATA and cfg["data"]["repo_type"] == "model"
    assert lora.TODO not in gov_path(job).read_text()


@pytest.mark.parametrize("job", sorted(GOV))
def test_a_gov_config_with_todo_data_fields_refuses_them_by_name(job, tmp_path):
    with pytest.raises(lora.ConfigError) as e:
        lora.load_config(unfilled(job, tmp_path / f"{job}.toml"))
    problems = str(e.value).split(" refused: ", 1)[1].split("; ")
    assert problems == [f"data.{k} is TODO-maintainer: the maintainer fills it after uploading the pinned build"
                        for k in TODO_KEYS]


@pytest.mark.parametrize("job", sorted(GOV))
def test_gov_config_pins_its_instruct_model_the_spans_data_and_the_schedule(job, tmp_path):
    cfg = lora.load_config(gov_path(job))
    m, d, lc, t, c = cfg["model"], cfg["data"], cfg["lora"], cfg["train"], cfg["checkpoint"]
    assert cfg["job"] == {"name": job, "allowed_models": [GOV[job][0]], "bound_recipient": True}
    assert (m["id"], m["revision"]) == GOV[job] and m["url"] == f"https://huggingface.co/{GOV[job][0]}"
    assert (m["licence_name"], m["licence_url"]) == ("Apache-2.0", "https://ai.google.dev/gemma/docs/gemma_4_license")
    assert m["licence"].startswith("Apache-2.0") and "Derivative Work" in m["licence"]
    assert m["gated"] is False and m["terms_accepted"] == "" and m["prohibited_use_url"] == ""
    assert (m["dtype"], m["attn_implementation"], m["token_env"]) == ("bfloat16", "eager", "HF_TOKEN")
    assert d["format"] == "gemma4-it-spans" and d["allowed_licences"] == ["CC-BY-4.0", "CC-BY-SA-4.0"]
    assert d["eval_items"] == 200 and "eval_fraction" not in d and "split_seed" not in d
    assert d["repo_type"] == "model"
    assert "CC-BY-SA-4.0" in d["licence"] and "CC-BY-4.0" in d["licence"] and "not model output" in d["provenance"]
    assert (lc["r"], lc["alpha"], lc["target_within"]) == (16, 32, "model.language_model")
    assert lc["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    assert (t["lr"], t["schedule"], t["warmup_ratio"], t["epochs"]) == (1e-4, "cosine", 0.03, 1)
    assert (t["micro_batch"], t["grad_accum"], t["max_seq_len"], t["loss_chunk_tokens"]) == (1, 16, 3584, 1024)
    assert t["gradient_checkpointing"] and t["deterministic"] and t["optimizer"] == "adamw"
    assert (c["every_minutes"], c["chunk_minutes"], c["hub_repo"]) == (10, 270, "futuros/clara")
    assert cfg["memory"]["limit_gib"] == 36.0
    # The job is bound to its own recorded key: another key refuses by key id, and without the file the job refuses
    # before any download.
    from pyrage import x25519

    why = lora.bound_recipient_problem(cfg, identity=x25519.Identity.generate())
    assert why and f"this bundle is bound to {GOV_KEY_IDS[job]} ({job})" in why
    (tmp_path / "jobs").mkdir()
    why = lora.bound_recipient_problem(cfg, identity=x25519.Identity.generate(), recipients=tmp_path / "jobs")
    assert why == f"[job] bound_recipient is set, but keys/jobs/{job}.recipient is missing from the bundle"


def test_the_two_gov_jobs_differ_only_in_their_job_and_model():
    a, b = (lora.load_config(gov_path(j)) for j in sorted(GOV))
    for sec in ("data", "lora", "train", "checkpoint", "memory", "dry_run"):
        assert a[sec] == b[sec], sec
    assert {k for k in a["model"] if a["model"][k] != b["model"][k]} == {"id", "revision", "url"}


@pytest.mark.parametrize("pattern, repl, why", [
    (r'^format = "gemma4-it-spans"$', 'format = "dolly"', "data.format must be gemma4-it-spans or absent"),
    (r'^eval_items = 200$', "eval_items = 200\neval_fraction = 0.1",
     "data.eval_fraction is a Dolly key; data.format gemma4-it-spans reads a dev file instead"),
    (r'^eval_items = 200$', "", "missing key data.eval_items (data.format gemma4-it-spans)"),
    (r'^eval_items = 200$', "eval_items = 0", "data.eval_items must be a positive int"),
    (r'^allowed_licences = .*$', "allowed_licences = []", "data.allowed_licences must be a non-empty list"),
    (r'^sha256 = .*$', 'sha256 = "abc"', "data.sha256 must be the file's 64-hex sha256"),
    (r'^dev_sha256 = .*$', f'dev_sha256 = "{"C" * 64}"', "data.dev_sha256 must be the file's 64-hex sha256"),
    (r'^dev_file = .*$', f'dev_file = "{GOV_DATA["file"]}"', "data.dev_file must differ from data.file"),
    (r'^dev_file = .*$', 'dev_file = "../dev.jsonl"', "data.dev_file must be a .jsonl path"),
    (rf'^revision = "{GOV_DATA_REV}"$', 'revision = "main"', "data.revision must be a 40-hex commit hash"),
    (r'^target_within = .*$', 'target_within = "model..x"', "lora.target_within must be a dotted module path"),
    (r'^target_within = .*$', "target_within = 3", "lora.target_within must be str"),
    (r'^repo_type = "model"$', 'repo_type = "space"', "data.repo_type must be dataset or model or absent (dataset)"),
    (r'^repo_type = "model"$', 'repo_type = "Model"', "data.repo_type must be dataset or model or absent (dataset)"),
    (r'^repo_type = "model"$', "repo_type = 1", "data.repo_type must be str"),
])
def test_gov_config_refuses_a_malformed_spans_key(tmp_path, pattern, repl, why):
    base = gov_path("sft-gemma-4-e4b-gov")
    text, n = re.subn(pattern, repl, base.read_text(), flags=re.M)
    assert n == 1, pattern
    (tmp_path / "bad.toml").write_text(text)
    with pytest.raises(lora.ConfigError, match=re.escape(why)):
        lora.load_config(tmp_path / "bad.toml")


@pytest.mark.parametrize("line", ['sha256 = "' + "a" * 64 + '"', "eval_items = 5", 'format = "gemma4-it-spans"',
                                  'allowed_licences = ["CC-BY-SA-3.0"]'])
def test_a_dolly_config_refuses_the_spans_keys(tmp_path, line):
    p = edited(tmp_path, r"^split_seed = 1234$", f"split_seed = 1234\n{line}")
    with pytest.raises(lora.ConfigError):
        lora.load_config(p)


# Computed with lora.py at main 7080242, before the spans format: the Dolly jobs resume what they wrote then.
DOLLY_FINGERPRINTS = {
    "lora-gemma-2-2b-dolly": ("1e83e65065ad198b37545e2a7a2b017f2897bec609f8f104ab2ae3f0e7dc9157",
                              "b72ca9889ebe6ae7e08a884d455b8a6f31ce4d040b86d7aaebc264be4b9896a9"),
    "lora-gemma-4-12b-dolly": ("d6464c56e17a65fa2815dae78225b26c5a88da04f82087d5dd124da707b96c85",
                               "60688eb4d500e5d1c9dbabec7be5d8911f99c5d85e6d151bd0da8ddd81910c76"),
}


@pytest.mark.parametrize("job", sorted(DOLLY_FINGERPRINTS))
def test_dolly_fingerprints_are_unchanged_by_the_spans_format(job):
    cfg = lora.load_config(lib.BELLA / "jobs" / f"{job}.toml")
    assert (lora.fingerprint(cfg, dry=False), lora.fingerprint(cfg, dry=True)) == DOLLY_FINGERPRINTS[job]
    assert "format" not in cfg["data"] and "repo_type" not in cfg["data"] and "target_within" not in cfg["lora"]


# The run record of a Dolly dry run at main 7080242 (small_config, the drill off): the same keys, split and labels.
DOLLY_RECORD_KEYS = ["checkpoints", "chunks", "code", "config", "data", "determinism", "device", "eval_after",
                     "eval_before", "final_loss", "fingerprint", "gpu", "job", "memory_estimate_bytes",
                     "metrics_header", "model", "outputs", "params", "peak_memory_bytes", "seeds", "sessions",
                     "split", "steps_per_epoch", "tok_s_median", "train_seconds", "version"]
DOLLY_LABEL_KEYS = ["base_licence", "base_licence_url", "base_model", "data_licence", "data_licence_url",
                    "distribution", "kind", "path", "prohibited_use_url", "trained_on"]


def test_dolly_run_record_is_unchanged_by_the_spans_format(keys, tmp_path):
    cfg, out = small_config(tmp_path / "small.toml"), tmp_path / "out"
    r = run_cfg(lib.make_env(keys), cfg, out, "--drill-step", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "lora: data " not in r.stdout
    from test_lora_resume import run_record

    rec = run_record(keys, out)
    assert sorted(rec) == DOLLY_RECORD_KEYS and sorted(rec["outputs"][0]) == DOLLY_LABEL_KEYS
    c = lora.load_config(cfg)
    train, held = lora.split_ids(480, c)
    assert rec["split"] == {"seed": 1234, "eval_fraction": 0.1, "train_ids": train, "eval_ids": held}
    assert rec["seeds"]["split"] == 1234 and rec["steps_per_epoch"] == 27
    assert rec["fingerprint"] == "9772f671e8b3b3849d72d8f2cbd30874a5a69e65951cd646ab7171e3e91d7188"


def test_spans_labels_carry_share_alike_only_when_trained_on_it():
    cfg = lora.load_config(gov_path("sft-gemma-4-12b-gov"))
    sa = lora.output_labels(cfg, False, ["CC-BY-4.0", "CC-BY-SA-4.0", "CC-BY-4.0"])
    assert sa["adapter_licence"] == "CC-BY-SA-4.0" and sa["trained_on_licences"] == ["CC-BY-4.0", "CC-BY-SA-4.0"]
    assert sa["kind"] == "Derivative Work" and sa["base_model"] == "google/gemma-4-12B-it@" + GOV["sft-gemma-4-12b-gov"][1]
    by = lora.output_labels(cfg, False, ["CC-BY-4.0"])
    assert by["adapter_licence"] is None and by["share_alike"] == "no share-alike item trained on"
    assert sorted(lora.output_labels(lora.load_config(SHIPPED), False)) == sorted(DOLLY_LABEL_KEYS[:7] +
                                                                                 DOLLY_LABEL_KEYS[8:])


def test_cpu_device_on_a_gpu_node_stays_strict(monkeypatch):
    """A dry run on a GPU node trains on CPU: warn_only and the label follow that device, not
    torch.cuda.is_available()."""
    import torch

    cfg = lora.load_config(SHIPPED)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    try:
        det = lora.setup_determinism(cfg)
        lora.bind_determinism(det, torch.device("cpu"), {})
        assert det["deterministic_algorithms"] and not det["warn_only"]
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
        assert det["label"] == "bitwise resume measured on CPU" and det["nondeterministic_ops"] == []
    finally:
        torch.use_deterministic_algorithms(False)
        lora.NONDETERMINISTIC.clear()


def test_earlier_nondeterministic_ops_kept_and_labelled(monkeypatch):
    import torch

    cfg = lora.load_config(SHIPPED)
    try:
        det = lora.setup_determinism(cfg)
        assert det["label"] == "bitwise resume measured on CPU"
        lora.bind_determinism(det, torch.device("cpu"),
                              {"determinism": {"nondeterministic_ops": ["index_add_cuda_", "index_add_cuda_"]}})
        assert det["nondeterministic_ops"] == ["index_add_cuda_"] and not det["warn_only"]
        assert "earlier session of this run recorded ops" in det["label"]
    finally:
        torch.use_deterministic_algorithms(False)
        lora.NONDETERMINISTIC.clear()


def test_token_env_must_match_the_delivered_variable(keys, tmp_path, monkeypatch):
    """crypto.py job puts the piped token in CLARA_HF_TOKEN_ENV's variable; a config that reads
    another one is refused at start, naming both, instead of reporting the token unset."""
    import crypto
    import hub

    env = lib.make_env(keys, CLARA_HF_TOKEN_ENV="CEDIA_HF_TOKEN")
    out = tmp_path / "out"
    r = run_cfg(env, SHIPPED, out)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "model.token_env = HF_TOKEN" in r.stderr and "delivers it in CEDIA_HF_TOKEN" in r.stderr
    assert "is not set" not in r.stdout + r.stderr and not out.exists()
    monkeypatch.delenv("CLARA_HF_TOKEN_ENV", raising=False)
    assert hub.token_env_name() == crypto.hf_token_var() == "HF_TOKEN"
    monkeypatch.setenv("CLARA_HF_TOKEN_ENV", "CEDIA_HF_TOKEN")
    assert hub.token_env_name() == crypto.hf_token_var() == "CEDIA_HF_TOKEN"
