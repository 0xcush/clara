"""The integer-replay fidelity job (fidelity_job.py) on CPU: its integer pieces against training's reference integer
model, the configs against the eval configs, and dry runs of both configs end to end on a tiny random Gemma 4,
fixture items and throwaway keys, offline.

Not contract tests: the dry run builds its items from training/tests/fixtures and imports training/'s integer model,
which only a checkout holds outside the evalpack."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest
import torch

import bella_testlib as lib
import crypto
import eval_job
import fidelity_job as fj
import hub

BELLA = lib.BELLA
CONFIGS = {"e4b": BELLA / "jobs" / "fidelity-gemma-4-e4b.toml", "12b": BELLA / "jobs" / "fidelity-gemma-4-12b.toml"}
EVALS = {"e4b": BELLA / "jobs" / "eval-gemma-4-e4b-gov.toml", "12b": BELLA / "jobs" / "eval-gemma-4-12b-gov.toml"}
JOB = "fidelity-drill"  # a job name with no committed recipient: the drills run under throwaway keys
PHASES = ["bf16", "int-w8-a12", "int-w8-a16"]
SPLITS = ["test-template", "test-country", "test-year"]
# Wall times, rates and peaks: what differs between two runs that compute the same rows.
TIMING = {"generate_seconds", "generate_tok_s", "prefill_seconds", "prefill_tok_s", "peak_gpu_bytes", "seconds",
          "quantize_seconds"}


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    """The tiny models' ops are far too small for threads; on a loaded box they only contend."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def checkout_only() -> None:
    if lib.shipped(BELLA) or not (BELLA.parent / "training" / "tests" / "fixtures").is_dir():
        pytest.skip("needs a checkout: the dry run builds its items from training/tests/fixtures")


def harness():
    checkout_only()
    h = eval_job.import_harness(*eval_job.harness_root(True))
    return h, fj.intmodel_modules(h)


def new_keys(root: Path):
    shm = lib.new_shm()
    return lib.make_keys(root, shm, job=JOB), shm


def run_job(keys, out: Path, config: Path, *extra: str, driver: str | None = None,
            timeout: float = 900) -> subprocess.CompletedProcess:
    head = [sys.executable, "-c", driver, str(BELLA)] if driver else [sys.executable, str(BELLA / "fidelity_job.py")]
    cmd = [*head, "--config", str(config), "--dry-run", "--out", str(out), *extra]
    return subprocess.run(cmd, env=lib.make_env(keys), capture_output=True, text=True, timeout=timeout)


def decrypt_json(keys, path: Path):
    return json.loads(keys.decrypt(path, keys.operator))


def rows_of(keys, path: Path) -> list[dict]:
    return [json.loads(ln) for ln in keys.decrypt(path, keys.operator).decode().splitlines() if ln.strip()]


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in TIMING}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """One uninterrupted dry run per config with no store: {pattern: (stdout, out dir, keys)}."""
    checkout_only()
    tmp = tmp_path_factory.mktemp("reference")
    shms, done = [], {}
    try:
        for pat, cfg in CONFIGS.items():
            keys, shm = new_keys(tmp / pat)
            shms.append(shm)
            out = keys.root / "out"
            r = run_job(keys, out, cfg)
            assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
            done[pat] = (r.stdout, out, keys)
        yield done
    finally:
        for shm in shms:
            shutil.rmtree(shm, ignore_errors=True)


# --- configs ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("pat", sorted(CONFIGS))
def test_each_config_is_its_eval_configs_model_items_sample_and_snapshot(pat):
    """The same pinned base, held-out splits, sample rule and seed, snapshot and rendering as the eval job of its size,
    at 34 items per split; no shot pool, no adapter, no bound key."""
    f, e = (tomllib.loads(p.read_text()) for p in (CONFIGS[pat], EVALS[pat]))
    assert fj.validate(f) == [] and fj.validate(f, dry=True) == [] and lora_todo_free(CONFIGS[pat])
    assert fj.is_fidelity_config(CONFIGS[pat]) and not eval_job.is_eval_config(CONFIGS[pat])
    assert not fj.is_fidelity_config(EVALS[pat])
    assert f["model"] == e["model"]
    assert f["snapshot"] == e["snapshot"]
    # Both sizes restore from the same hub pin (source, prefix, revision): a World Bank outage stops neither.
    assert f["snapshot"] == tomllib.loads(CONFIGS["12b"].read_text())["snapshot"]
    assert {k: v for k, v in f["items"].items() if k != "max_items_per_split"} == \
        {k: v for k, v in e["items"].items() if k not in ("max_items_per_split", "shots")}
    assert f["items"]["max_items_per_split"] == 34 and "shots" not in f["items"]
    assert (f["items"]["sample"], f["items"]["sample_seed"]) == (e["items"]["sample"], e["items"]["sample_seed"])
    for k in ("format", "template_key", "enums"):
        assert f["fidelity"][k] == e["eval"][k], k
    assert f["fidelity"]["condition"] == "tools-base" and any(c["name"] == "tools-base" and c["tools"]
                                                              and not c["adapter"] for c in e["eval"]["condition"])
    assert f["fidelity"]["widths"] == [[8, 12], [8, 16]] and f["fidelity"]["reply_tokens"] == 256
    assert f["fidelity"]["calibration_items"] == 4 and f["fidelity"]["probe_tokens"] == 64
    assert f["checkpoint"] == {**e["checkpoint"], "chunk_minutes": 270}
    assert f["job"] == {"name": CONFIGS[pat].stem, "allowed_models": [f["model"]["id"]], "bound_recipient": False}
    assert not (BELLA / "keys" / "jobs" / f"{CONFIGS[pat].stem}.recipient").exists()
    assert f["dry_run"]["pattern"] == pat


@pytest.mark.parametrize("pat", sorted(CONFIGS))
def test_the_repo_pin_fingerprints_as_the_urls_form(pat):
    """[snapshot] transport is not identity: the shipped repo pin hashes as the same config on source = urls, so a run
    started under urls resumes; a seed change still moves it."""
    cfg = tomllib.loads(CONFIGS[pat].read_text())
    pack = {"sha256": "2" * 64}
    items = {s: {"items_sha256": "0" * 64, "sample": {"ids_sha256": "1" * 64, "strata": {}}} for s in SPLITS}
    assert (cfg["snapshot"]["source"], cfg["snapshot"]["prefix"]) == ("repo", "gov-snapshot-v1")
    urls = {**cfg, "snapshot": {k: v for k, v in cfg["snapshot"].items() if k not in ("prefix", "revision")}
            | {"source": "urls"}}
    assert fj.validate(urls) == []
    assert fj.fingerprint(cfg, False, pack, items) == fj.fingerprint(urls, False, pack, items)
    seeded = {**urls, "snapshot": urls["snapshot"] | {"seed": urls["snapshot"]["seed"] + 1}}
    assert fj.fingerprint(seeded, False, pack, items) != fj.fingerprint(urls, False, pack, items)


def lora_todo_free(path: Path) -> bool:
    return fj.lora.TODO not in path.read_text()


@pytest.mark.parametrize("edit, why", [
    (lambda r: r["items"].update(shots={"file": "a.jsonl", "sha256": "0" * 64, "revision": "0" * 40}),
     "unknown key items.shots"),
    (lambda r: r["items"]["split"].update({"train": {"file": "a.jsonl", "sha256": "0" * 64}}), "held-out splits only"),
    (lambda r: r["job"].update(bound_recipient=True), "bound_recipient must be false"),
    (lambda r: r["fidelity"].update(widths=[[8, 12], [8, 12]]), "each pair once"),
    (lambda r: r["fidelity"].update(widths=[[1, 12]]), "weight_bits 2..16"),
    (lambda r: r["fidelity"].update(condition="closed-book-base"), "must be tools-base"),
    (lambda r: r["fidelity"].update(format="json-tools/1"), "must be gemma4-it"),
    (lambda r: r["model"].update(revision="main"), "40-hex"),
    (lambda r: r["model"].update(id="google/gemma-4-27B-it"), "not in job.allowed_models"),
    (lambda r: r["dry_run"].update(pattern="moe"), "pattern e4b or 12b"),
])
def test_config_refusals(edit, why):
    raw = tomllib.loads(CONFIGS["e4b"].read_text())
    edit(raw)
    assert any(why in p for p in fj.validate(raw)), fj.validate(raw)


def test_lora_smoke_hands_a_fidelity_config_to_fidelity_job_and_an_eval_config_to_eval_job(monkeypatch):
    import lora_smoke

    seen = []
    monkeypatch.setattr(fj, "main", lambda argv: seen.append(("fidelity", argv)) or 0)
    monkeypatch.setattr(eval_job, "main", lambda argv: seen.append(("eval", argv)) or 0)
    assert lora_smoke.main(["--config", str(CONFIGS["12b"]), "--dry-run"]) == 0
    assert lora_smoke.main([f"--config={EVALS['e4b']}", "--dry-run"]) == 0
    assert [s[0] for s in seen] == ["fidelity", "eval"]


# --- memory ----------------------------------------------------------------------------------------------------------

def test_the_memory_estimate_fits_both_models_under_the_limit_and_the_preflight():
    """At max_tokens 4096 and widths 8/12 and 8/16: E4B 20.03 GiB (calibration binds: bf16 weights plus the float64
    mirror's k and v), 12B 31.93 GiB (the same). Each plus a100_check's 4 GiB headroom stays under the 36 GiB limit
    and the A100's 38 GiB; a100_check computes the same figure from this file without importing it."""
    import a100_check as pf

    got = {}
    for pat, path in CONFIGS.items():
        cfg = fj.load_config(path)
        est = fj.estimate(cfg)
        job = pf.job_from_config(path)
        assert job.estimate_gib == est["total"] / fj.GIB
        assert job.estimate_gib + job.headroom_gib < min(38.0, job.limit_gib) and job.in_bundle
        assert est["total"] == est["calibrate"] and job.ckpt_bytes == pf.EVAL_CKPT_BYTES
        assert fj.MODEL_SHAPES[cfg["model"]["id"]]["bf16_bytes"] == pf.MODEL_BYTES[cfg["model"]["id"]]
        got[pat] = round(est["total"] / fj.GIB, 2)
    assert got == {"e4b": 20.03, "12b": 31.93}


def test_the_recorded_shapes_are_the_pinned_configs_counted_on_a_meta_device():
    from test_lora_memory import gemma4_12b_config, gemma4_e4b_it_config
    from transformers import AutoModelForCausalLM

    for model_id, make in (("google/gemma-4-E4B-it", gemma4_e4b_it_config),
                           ("google/gemma-4-12B-it", gemma4_12b_config)):
        mc = make()
        with torch.device("meta"):
            m = AutoModelForCausalLM.from_config(mc)
        tm = m.model.language_model
        mats = [p for p in tm.parameters() if p.ndim == 2]
        tc = mc.get_text_config()
        # k and v at int64 for every layer with its own (k = v layers keep the one projection twice)
        kv = sum(2 * 8 * ly.self_attn.k_proj.out_features for ly in tm.layers if not ly.self_attn.is_kv_shared_layer)
        s = fj.MODEL_SHAPES[model_id]
        assert s["text_params"] == sum(p.numel() for p in tm.parameters())
        assert s["rows"] == sum(p.shape[0] for p in mats)
        assert s["largest_matrix"] == max(p.numel() for n, p in tm.named_parameters() if p.ndim == 2
                                          and "embed" not in n)
        assert s["largest_tensor"] == max(p.numel() for p in mats) * 2 and s["kv_bytes_per_token"] == kv
        assert (s["hidden"], s["ff"], s["heads"], s["layers"], s["vocab"]) == \
            (tc.hidden_size, tc.intermediate_size, tc.num_attention_heads, tc.num_hidden_layers, tc.vocab_size)
        assert s["ple_dim"] == tc.num_hidden_layers * tc.hidden_size_per_layer_input


# --- the integer pieces against training's reference -----------------------------------------------------------------

class NoBeat:
    def update(self, **kw):
        pass


@pytest.fixture
def small_chunks(monkeypatch):
    """Chunks far below the tiny models' sizes, so every blocked loop runs several blocks."""
    monkeypatch.setattr(fj, "ATTN_BYTES", 4 * 7 * 40 * 8)
    monkeypatch.setattr(fj, "HEAD_VOCAB", 100)
    monkeypatch.setattr(fj, "HEAD_POS", 7)
    monkeypatch.setattr(fj, "BF16_POS", 7)
    monkeypatch.setattr(fj, "ROW_BYTES", 64 * 8 * 5)


@pytest.mark.parametrize("pattern", ["e4b", "12b"])
@pytest.mark.parametrize("w, a", [(8, 12), (16, 16)])
def test_the_job_builds_and_runs_the_reference_integer_model_bit_for_bit(pattern, w, a, small_chunks):
    """Calibration through the torch float64 mirror, quantisation in row blocks with the float weights released,
    the IntModel built around device tensors: the same sites and commitment as intmodel.quantize; the blocked prefill
    on torch and on numpy: the same greedy tokens, pre-cap and capped logits and saturation counts as
    IntModel.forward on the numpy int64 reference."""
    _, imm = harness()
    rng = np.random.default_rng(3)
    calib = [rng.integers(0, fj.DRY_VOCAB, 33).tolist(), rng.integers(0, fj.DRY_VOCAB, 21).tolist()]
    seqs = rng.integers(0, fj.DRY_VOCAB, (2, 40))
    ref = imm.mm.quantize(fj.dry_model(pattern), imm.mm.QuantConfig(weight_bits=w, act_bits=a, calib=calib))

    model = fj.dry_model(pattern)
    arch, params = fj.lazy_extract(imm, model)
    assert all(isinstance(v, (float, np.ndarray)) or v.dtype == torch.float32 for v in params.values())
    stats, kinds = fj.calibration_stats(imm, arch, params, calib, "cpu", NoBeat())
    arch64, p64 = imm.mm.extract(fj.dry_model(pattern))
    agg = {}
    for seq in calib:
        for k, v in imm.mm.float_forward(arch64, p64, np.asarray(seq)[None, :])[2].items():
            agg[k] = max(agg.get(k, 0.0), v)
    assert set(stats) == set(agg) and all(abs(stats[k] - agg[k]) <= 1e-9 * agg[k] for k in agg)
    qcfg = imm.mm.QuantConfig(weight_bits=w, act_bits=a)
    sites = fj.sites_from_stats(imm, stats, kinds, qcfg)
    assert sites == ref.sites and kinds == ref.kinds
    arrays, consts = fj.quantize_weights(imm, arch, params, [w], "cpu", NoBeat())[w]
    assert all(v.untyped_storage().nbytes() == 0 for v in params.values() if torch.is_tensor(v) and v.ndim == 2)
    im = fj.make_intmodel(imm, arch, qcfg, sites, kinds, consts, arrays)
    assert all(torch.is_tensor(v) and v.dtype == (torch.int8 if w <= 8 else torch.int16)
               for k, v in im.arrays.items() if k.endswith(".w"))
    assert im.meta == ref.meta and fj.commitment(imm, im) == ref.commitment()

    want = ref.forward(seqs, backend="numpy")
    for ops in (imm.ops.TorchOps("cpu"), imm.ops.NumpyOps()):
        got = fj.run_int(imm, im, seqs, ops, keep_logits=True)
        assert np.array_equal(got.tokens, want.tokens), ops.name
        assert np.array_equal(got.lam, want.lam) and np.array_equal(got.capped, want.logits), ops.name
        assert got.lam_exp == want.lam_exp and got.saturation == want.saturation, ops.name
    plain = fj.run_int(imm, im, seqs, imm.ops.TorchOps("cpu"))
    assert plain.lam is None and np.array_equal(plain.tokens, want.tokens)


@pytest.mark.parametrize("pattern", ["e4b", "12b"])
def test_the_chunked_bf16_head_is_the_models_own_and_the_report_is_intmodels_fidelity(pattern, small_chunks):
    """bf16_prefill (the decoder once, lm_head and soft-capping in position chunks) gives the model's own argmax and
    top-1/top-2 margins; the job's comparison over them equals intmodel.fidelity's report on the same sequences."""
    _, imm = harness()
    rng = np.random.default_rng(5)
    seqs = rng.integers(0, fj.DRY_VOCAB, (3, 30))
    model = fj.dry_model(pattern)
    im = imm.mm.quantize(fj.dry_model(pattern), imm.mm.QuantConfig(weight_bits=8, act_bits=12))
    positions = []
    for si, seq in enumerate(seqs):
        am, mg = fj.bf16_prefill(model, torch.as_tensor(seq)[None, :])
        with torch.no_grad():
            logits = model(input_ids=torch.as_tensor(seq)[None, :], use_cache=False).logits[0]
        top = torch.topk(logits.float(), 2, dim=-1).values
        assert am == logits.argmax(-1).tolist()
        assert np.allclose(mg, (top[:, 0] - top[:, 1]).tolist(), atol=1e-5)
        toks = im.forward(seq[None, :], backend="numpy").tokens[0]
        positions += [(si, t, int(toks[t]), am[t], int(toks[t]) == am[t], mg[t]) for t in range(len(seq))]
    mine = fj.report(imm, positions)
    theirs = imm.fid.fidelity(im, model, seqs).summary()
    assert (mine["positions"], mine["disagree"], mine["rate"]) == (theirs["positions"], theirs["disagree"],
                                                                   theirs["rate"])
    assert [(b["n"], b["disagree"]) for b in mine["by_margin"]] == [(b["n"], b["disagree"])
                                                                    for b in theirs["by_margin"]]


# --- dry runs --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("pat", sorted(CONFIGS))
def test_dry_run_seals_every_output_and_the_summary_holds_every_field(reference, pat):
    stdout, out, keys = reference[pat]
    names = {p.name for p in out.iterdir()}
    assert {f"transcript-{p}.jsonl.age" for p in PHASES} | {"rows.jsonl.age", "summary.json.age",
                                                             "record.json.age"} <= names
    for p in (q for q in out.rglob("*") if q.is_file()):
        assert p.suffix == ".age" and crypto.age_check(p) == (["X25519", "X25519"], None), p.name
        keys.decrypt(p)  # the job key opens it as well as the operator identity
    s = decrypt_json(keys, out / "summary.json.age")
    rec = decrypt_json(keys, out / "record.json.age")
    assert s["items"] == s["items_run"] == 6 and s["skipped"] == []
    assert set(s["widths"]) == set(PHASES[1:])
    for name, wd in s["widths"].items():
        for part in ("overall", "prompt", "reply", "excluding_calibration_items"):
            assert set(wd[part]) == {"positions", "disagree", "rate", "by_margin"}, part
            assert [b["margin"] for b in wd[part]["by_margin"]] == [[0.0, 0.1], [0.1, 0.5], [0.5, 1.0], [1.0, 2.0],
                                                                    [2.0, None]]
            assert sum(b["n"] for b in wd[part]["by_margin"]) == wd[part]["positions"]
        assert wd["overall"]["positions"] == wd["prompt"]["positions"] + wd["reply"]["positions"] == s["positions"]
        assert wd["reply"]["positions"] == s["reply_tokens_generated"] + 6  # each item's last prompt position too
        assert wd["commitment"] == rec["intmodel"][name]["commitment"] and wd["commitment"].startswith("sha256:")
        assert isinstance(wd["saturated_sites"], dict) and wd["activations"] > 0 and wd["prefill_tok_s"] > 0
        assert "peak_gpu_bytes" in wd
        assert f"fidelity: {name} integer model {wd['commitment']}" in stdout
    assert s["bf16"]["generate_tok_s"] > 0 and s["bf16"]["prefill_tok_s"] > 0 and "peak_gpu_bytes" in s["bf16"]
    assert s["bf16"]["prefill_agrees_with_generation"] == s["bf16"]["reply_decisions"]  # float32 on CPU
    p = s["determinism_probe"]
    assert p["identical"] and p["argmax_equal"] and p["sides"] == ["torch-cpu", "numpy"] and p["tokens"] == 64
    assert p["lam_sha256"]["torch-cpu"] == p["lam_sha256"]["numpy"]
    assert len(s["calibration"]["ids"]) == 4 and s["calibration"]["tokens"] > 0
    assert set(rec["calibration"]["stats"]) == set(rec["calibration"]["kinds"])
    assert [x["exit"] for x in rec["sessions"]] == [0] and rec["evalpack"]["source"] == "checkout"
    assert {o["licence"] for o in rec["outputs"]} == {"CC-BY-SA-4.0"}
    rows = rows_of(keys, out / "rows.jsonl.age")
    assert len(rows) == 6 and {r["split"] for r in rows} == set(SPLITS)
    for r in rows:
        assert len(r["tokens"]) == len(r["bf16_argmax"]) == len(r["margin"]) > r["n_prompt"]
        assert set(r["int_argmax"]) == set(PHASES[1:]) and all(len(v) == len(r["tokens"])
                                                              for v in r["int_argmax"].values())
    for split in SPLITS:
        assert f"fidelity: {split} 2 of 2 items" in stdout


def test_the_dry_run_renders_the_eval_tools_base_first_turn(reference, tmp_path):
    """The prompt ids are the eval harness's own: agent.run's gemma4-it format with tool declarations over the item's
    opening, encoded by agent.backends.HF's encoder."""
    h, _ = harness()
    _, out, keys = reference["e4b"]
    rows = rows_of(keys, out / "rows.jsonl.age")
    cfg = fj.load_config(CONFIGS["e4b"], dry=True)
    fx = BELLA.parent / "training" / "tests" / "fixtures"
    env = h.Env.training(fx / "manifest.json", 7, fx / "vdem" / "manifest.json")
    fmt = h.run.make_format("gemma4-it", env, fx / "gemma4-it", cfg["fidelity"]["template_key"], "scope")
    files = eval_job.dry_items(cfg, h, tmp_path)[0]
    items = {it["id"]: it for f in files.values() for it in h.items.load(f)[1]}
    encode = fj.encoder(h, eval_job.DryTokenizer())
    for r in rows:
        assert encode(fj.first_turn(h, fmt, items[r["id"]]))[0].tolist() == r["tokens"][: r["n_prompt"]]


def dry_files(tmp_path: Path) -> Path:
    h, _ = harness()
    cfg = fj.load_config(CONFIGS["e4b"], dry=True)
    files = eval_job.dry_items(cfg, h, tmp_path / "build")[0]
    items = tmp_path / "items"
    items.mkdir()
    for f in files.values():
        shutil.copyfile(f, items / f.name)
    return items


@pytest.mark.parametrize("edit, rc, tag", [
    ({"private": True}, fj.REFUSED, "(refuse:eval-private)"),
    ({"licences": ["proprietary"]}, fj.CONFIG_EXIT, "(refuse:eval-config)"),
])
def test_a_private_or_off_list_row_refuses_before_any_model_loads(tmp_path, edit, rc, tag):
    items = dry_files(tmp_path)
    rows = [json.loads(ln) for ln in (items / "test-country.jsonl").read_text().splitlines()]
    rows[-1].update(edit)
    (items / "test-country.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    keys, shm = new_keys(tmp_path / "run")
    try:
        out = keys.root / "out"
        r = run_job(keys, out, CONFIGS["e4b"], "--dry-items", str(items))
    finally:
        shutil.rmtree(shm, ignore_errors=True)
    assert r.returncode == rc, r.stdout[-2000:] + r.stderr[-2000:]
    assert tag in r.stderr and "test-country line 2" in r.stderr and "items over" not in r.stdout
    assert not [p for p in out.glob("*") if p.name.startswith(("part-", "transcript-", "rows", "summary"))]


# The job with probe_side's second side (numpy in a dry run, CUDA on the node) off by one in one logit.
MISMATCH = r"""
import sys
sys.path.insert(0, sys.argv[1])
import fidelity_job as fj
real = fj.probe_side
def side(im_mods, im, tokens, which):
    r = real(im_mods, im, tokens, which)
    if which != "torch-cpu":
        r.lam = r.lam.copy()
        r.lam[0, -1, 3] += 1
    return r
fj.probe_side = side
sys.exit(fj.main(sys.argv[2:]))
"""


def test_a_cpu_cuda_mismatch_is_reported_and_exits_13_after_every_output_is_sealed(tmp_path, reference):
    keys, shm = new_keys(tmp_path / "run")
    try:
        out = keys.root / "out"
        r = run_job(keys, out, CONFIGS["12b"], driver=MISMATCH)
    finally:
        shutil.rmtree(shm, ignore_errors=True)
    assert r.returncode == fj.PROBE_EXIT, r.stdout[-2000:] + r.stderr[-2000:]
    assert "determinism probe over 64 tokens: MISMATCH" in r.stdout and "(refuse:fidelity-probe)" in r.stderr
    s = decrypt_json(keys, out / "summary.json.age")
    p = s["determinism_probe"]
    assert not p["identical"] and p["positions_differing"] == 1 and p["argmax_equal"] in (True, False)
    assert p["lam_sha256"]["torch-cpu"] != p["lam_sha256"]["numpy"]
    rec = decrypt_json(keys, out / "record.json.age")
    assert [x["exit"] for x in rec["sessions"]] == [fj.PROBE_EXIT] and (out / "rows.jsonl.age").exists()
    # Everything else is the clean run's.
    ref = decrypt_json(reference["12b"][2], reference["12b"][1] / "summary.json.age")
    assert strip({**s, "determinism_probe": None}) == strip({**ref, "determinism_probe": None})


@pytest.mark.parametrize("kill_at", [3, 9], ids=["bf16-item-3", "int-w8-a12-item-3"])
def test_a_killed_run_resumes_after_its_last_part_to_the_uninterrupted_summary_and_rows(tmp_path, reference, kill_at):
    """Parts every 2 items; SIGTERM after the run's 3rd (bf16) or 9th item (the first integer phase's 3rd, after the
    probe): exit 143 with item 3's part written; the rerun reads the parts back, re-derives the integer models from the
    recorded calibration (their commitments must match the record), and ends on the uninterrupted run's summary and
    rows."""
    cfg = tmp_path / "fidelity-small.toml"
    cfg.write_text(CONFIGS["12b"].read_text().replace("checkpoint_items = 10", "checkpoint_items = 2"))
    keys, shm = new_keys(tmp_path / "run")
    try:
        out = keys.root / "out"
        r1 = run_job(keys, out, cfg, "--kill-after-items", str(kill_at))
        assert r1.returncode == fj.SIGNAL_EXIT, r1.stdout[-2000:] + r1.stderr[-2000:]
        phase = "bf16" if kill_at <= 6 else "int-w8-a12"
        assert (out / f"part-{phase}-000002.age").exists() and (out / f"part-{phase}-000003.age").exists()
        assert not (out / "summary.json.age").exists()
        r2 = run_job(keys, out, cfg)
        assert r2.returncode == 0, r2.stdout[-2000:] + r2.stderr[-2000:]
        assert f"fidelity: resuming at {phase}, item 4 of 6" in r2.stdout
        rec = decrypt_json(keys, out / "record.json.age")
        assert [x["exit"] for x in rec["sessions"]] == [fj.SIGNAL_EXIT, 0]
        assert ("calibrated on" in r2.stdout) is (kill_at <= 6)  # recorded calibration reused
        assert ("determinism probe" in r2.stdout) is (kill_at <= 6)
        got = decrypt_json(keys, out / "summary.json.age")
        ref_out, ref_keys = reference["12b"][1], reference["12b"][2]
        want = decrypt_json(ref_keys, ref_out / "summary.json.age")
        assert strip(got) == strip(want)
        assert rows_of(keys, out / "rows.jsonl.age") == rows_of(ref_keys, ref_out / "rows.jsonl.age")
    finally:
        shutil.rmtree(shm, ignore_errors=True)


def test_a_record_from_another_config_refuses_the_resume(tmp_path, reference):
    _, out, keys = reference["12b"]
    cfg = tmp_path / "fidelity-other.toml"
    cfg.write_text(CONFIGS["12b"].read_text().replace("reply_tokens = 8", "reply_tokens = 9"))
    copy = tmp_path / "out"
    shutil.copytree(out, copy)
    r = run_job(keys, copy, cfg)
    assert r.returncode == fj.CONFIG_EXIT and "(refuse:eval-fingerprint)" in r.stderr, r.stderr[-2000:]


# The part CEDIA refused with a bare 400 (2026-11-14). One attempt per pass (retry=()), so two passes are two 400s.
WHY = "The part was rejected."
BAD = "part-int-w8-a16-000010.age"
NXT = "part-int-w8-a16-000020.age"


class _Hub400(Exception):
    def __init__(self) -> None:
        super().__init__("detail that must not be logged")
        self.response = _JsonBody()


class _JsonBody:
    status_code = 400

    def json(self):
        return {"error": WHY}


class _Store:
    """Refuses `bad` while `only` is None (every ciphertext) or equals the uploaded bytes (the original only)."""

    def __init__(self, bad: str, only: bytes | None) -> None:
        self.bad, self.only = bad, only
        self.calls: list[tuple[str, bytes]] = []
        self.landed: list[str] = []

    def upload(self, path, path_in_repo: str) -> None:
        name = Path(path_in_repo).name
        data = Path(path).read_bytes()
        self.calls.append((name, data))
        if name == self.bad and (self.only is None or data == self.only):
            raise _Hub400()
        self.landed.append(name)


def _wait(cond, timeout: float = 10.0) -> None:
    tick, end = threading.Event(), time.monotonic() + lib.T(timeout)
    while not cond():
        assert time.monotonic() < end, "timed out"
        tick.wait(0.01)


def test_a_fidelity_part_refused_twice_with_400_is_reencrypted_once_and_uploaded(keys, tmp_path, capsys):
    """The original ciphertext is refused on both passes; reseal runs once and the new bytes are what lands. The
    record carries that sha256."""
    vault = keys.vault(tmp_path / "out")
    bad_path = vault.write_bytes(BAD, b'{"id": "ec-1"}\n')
    nxt_path = vault.write_bytes(NXT, b'{"id": "ec-2"}\n')
    original = bad_path.read_bytes()
    original_sha, nxt_sha = hub.sha256_file(bad_path), hub.sha256_file(nxt_path)
    record = {"checkpoints": {
        BAD: {"status": "local-only", "sha256": original_sha, "bytes": bad_path.stat().st_size},
        NXT: {"status": "local-only", "sha256": nxt_sha, "bytes": nxt_path.stat().st_size},
    }, "conditions": {}}
    store = _Store(BAD, original)
    up = fj.FidelityUploads(store, "runs/fidelity-gemma-4-12b/", record, retry=(), vault=vault)
    up.put(bad_path)
    _wait(lambda: up.held is not None)
    up.put(nxt_path)
    # Before drain(): drain marks the queue final and would shorten a pass that has not started.
    _wait(lambda: NXT in store.landed)
    assert up.drain(lib.T(10)) and up.failed is None and not up.skipped
    up.close()
    bad_calls = [d for name, d in store.calls if name == BAD]
    new_sha = hub.sha256_file(bad_path)
    assert len(bad_calls) == 3 and bad_calls[0] == bad_calls[1] == original and bad_calls[2] == bad_path.read_bytes()
    assert new_sha != original_sha and record["checkpoints"][BAD]["sha256"] == new_sha
    assert record["checkpoints"][BAD]["status"] == "uploaded" and record["checkpoints"][BAD]["bytes"] == bad_path.stat().st_size
    assert record["checkpoints"][NXT]["sha256"] == nxt_sha and record["checkpoints"][NXT]["status"] == "uploaded"
    assert keys.decrypt(bad_path) == b'{"id": "ec-1"}\n' and NXT in store.landed
    out = capsys.readouterr()
    line = f"hub: {BAD} re-encrypted after 400 - {WHY}; new sha256 {new_sha[:12]}"
    fails = [ln for ln in out.out.splitlines() if ln.startswith(f"hub: upload of {BAD} failed")]
    assert out.out.splitlines().count(line) == 1 and len(fails) == 2
    assert all(f"400 - {WHY}" in ln for ln in fails) and "detail that must not be logged" not in out.out + out.err
    vault.close()


def test_a_part_still_refused_after_reencryption_is_skipped_and_later_parts_upload(keys, tmp_path, capsys):
    """A 400 on the new ciphertext too: the part is skipped, its record keeps the new sha256, and the next part lands."""
    vault = keys.vault(tmp_path / "out")
    bad_path = vault.write_bytes(BAD, b'{"id": "ec-1"}\n')
    nxt_path = vault.write_bytes(NXT, b'{"id": "ec-2"}\n')
    original = bad_path.read_bytes()
    original_sha, nxt_sha = hub.sha256_file(bad_path), hub.sha256_file(nxt_path)
    record = {"checkpoints": {
        BAD: {"status": "local-only", "sha256": original_sha, "bytes": bad_path.stat().st_size},
        NXT: {"status": "local-only", "sha256": nxt_sha, "bytes": nxt_path.stat().st_size},
    }, "conditions": {}}
    store = _Store(BAD, None)
    up = fj.FidelityUploads(store, "runs/fidelity-gemma-4-12b/", record, retry=(), vault=vault)
    up.put(bad_path)
    _wait(lambda: up.held is not None)
    up.put(nxt_path)
    _wait(lambda: NXT in store.landed)  # before drain(), so the second pass is not the short final one
    assert up.drain(lib.T(10)) and up.failed is None and up.skipped == [BAD]
    up.close()
    bad_calls = [d for name, d in store.calls if name == BAD]
    new_sha = hub.sha256_file(bad_path)
    assert len(bad_calls) == 3 and bad_calls[0] == bad_calls[1] == original and bad_calls[2] == bad_path.read_bytes()
    assert bad_calls[2] != original and new_sha != original_sha
    assert record["checkpoints"][BAD]["sha256"] == new_sha and record["checkpoints"][BAD]["status"] == "local-only"
    assert record["checkpoints"][BAD]["upload_skipped"] == f"400 - {WHY}"
    assert record["checkpoints"][NXT]["status"] == "uploaded" and record["checkpoints"][NXT]["sha256"] == nxt_sha
    assert BAD not in store.landed and NXT in store.landed and keys.decrypt(bad_path) == b'{"id": "ec-1"}\n'
    out = capsys.readouterr()
    line = f"hub: {BAD} re-encrypted after 400 - {WHY}; new sha256 {new_sha[:12]}"
    skip = f"hub: {BAD} skipped after 2 failed passes (400 - {WHY}); later files go ahead"
    fails = [ln for ln in out.out.splitlines() if ln.startswith(f"hub: upload of {BAD} failed")]
    assert out.out.splitlines().count(line) == 1 and len(fails) == 3 and skip in out.err.splitlines()
    assert "detail that must not be logged" not in out.out + out.err
    vault.close()
