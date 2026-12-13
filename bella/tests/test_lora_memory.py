"""The memory side of the 12B job: the estimate counts one loss chunk, the chunked cross-entropy equals the model's
own loss and gradient, and the memory gate refuses (GPU estimate against the device less 2 GiB, host overhead plus
the largest tensor against MemAvailable less 2 GiB) before the checkpoint store, data, tokenizer or weights are touched.
CPU only, offline: the 12B and 2B model configs are built here from the values of their pinned config.json."""

import re
import socket
import types

import pytest
import torch

import bella_testlib as lib
import heartbeat
import lora

GIB = 1 << 30
SHIPPED = lib.BELLA / "jobs" / "lora-gemma-2-2b-dolly.toml"
SECOND = lib.BELLA / "jobs" / "lora-gemma-4-12b-dolly.toml"
EMBED_12B = 262_144 * 3_840 * 2   # the tied embedding, the 12B model's largest tensor, bf16
EMBED_2B = 256_000 * 2_304 * 2
PRESET_32GB = 32_000_000_000     # a "32 GB" preset read as 32e9 B: 29.8 GiB


def gemma4_12b_config():
    """google/gemma-4-12B's config.json at 1a2c7729 (read 2026-11-07): the text model in full, the two embedders by
    the fields that size them."""
    from transformers.models.gemma4_unified import Gemma4UnifiedConfig

    text = {"attention_bias": False, "attention_k_eq_v": True, "enable_moe_block": False,
            "final_logit_softcapping": 30.0, "global_head_dim": 512, "head_dim": 256, "hidden_size": 3840,
            "hidden_size_per_layer_input": 0, "intermediate_size": 15360,
            "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 8, "max_position_embeddings": 262144,
            "num_attention_heads": 16, "num_global_key_value_heads": 1, "num_hidden_layers": 48,
            "num_key_value_heads": 8, "num_kv_shared_layers": 0, "pad_token_id": 0, "bos_token_id": 2,
            "eos_token_id": 1, "sliding_window": 1024, "tie_word_embeddings": True, "use_double_wide_mlp": False,
            "vocab_size": 262144, "vocab_size_per_layer_input": 262144}
    return Gemma4UnifiedConfig(text_config=text, tie_word_embeddings=True,
                               vision_config={"mm_embed_dim": 3840, "output_proj_dims": 3840},
                               audio_config={"hidden_size": 640, "audio_embed_dim": 640, "output_proj_dims": 640})


def gemma2_2b_config():
    from transformers import Gemma2Config

    return Gemma2Config(vocab_size=256000, hidden_size=2304, intermediate_size=9216, num_hidden_layers=26,
                        num_attention_heads=8, num_key_value_heads=4, head_dim=256)


# --- estimate ------------------------------------------------------------------------------------


def test_estimate_counts_one_loss_chunk_not_the_full_logits():
    mc = types.SimpleNamespace(hidden_size=8, num_hidden_layers=2, intermediate_size=16, num_attention_heads=2,
                               vocab_size=100)
    full = lora.memory_estimate(mc, total=1000, lora=10, micro=4, seq=32, weight_bytes=2)
    assert full["logits"] == 4 * 32 * 100 * 10
    for chunk, tokens in ((1, 1), (7, 7), (128, 128), (10_000, 128)):
        est = lora.memory_estimate(mc, 1000, 10, 4, 32, 2, loss_chunk_tokens=chunk)
        assert est["logits"] == tokens * 100 * 10
        assert {k: v for k, v in est.items() if k not in ("logits", "total")} == \
            {k: v for k, v in full.items() if k not in ("logits", "total")}
        assert est["total"] == sum(v for k, v in est.items() if k != "total")


def test_estimate_compiles_alone_as_a100_check_does():
    """a100_check.py execs memory_estimate on its own, no module globals, with a plain namespace and positional
    arguments: the optional chunk keeps that call working and its result unchanged."""
    import a100_check

    fn = a100_check.memory_estimate_fn(lib.BELLA / "lora.py")
    mc = types.SimpleNamespace(hidden_size=8, num_hidden_layers=2, intermediate_size=16, num_attention_heads=2,
                               vocab_size=100)
    assert fn(mc, 1000, 10, 4, 32, 2) == lora.memory_estimate(mc, 1000, 10, 4, 32, 2)
    assert fn(mc, 1000, 10, 4, 32, 2, 7)["logits"] == 7 * 100 * 10


def test_estimate_reads_the_text_config_of_a_multimodal_config():
    mc = gemma4_12b_config()
    total, lora_n = lora.count_params(mc, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                           "down_proj"], 16)
    assert total == 11_959_730_176 and lora_n == 65_568_768
    est = lora.memory_estimate(mc, total, lora_n, 1, 1024, 2, loss_chunk_tokens=1024)
    assert est["logits"] == 1024 * 262144 * 10 and est["checkpointed_inputs"] == 48 * 1024 * 3840 * 2
    assert est["weights"] == total * 2


# --- memory gate ---------------------------------------------------------------------------------


class NoNetwork:
    """Any socket connect or hub call fails the test: the gate runs on the config the fake AutoConfig hands it."""

    def __init__(self, monkeypatch):
        monkeypatch.setattr(socket.socket, "connect", lambda *a: pytest.fail("network connect"))
        monkeypatch.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("network connect"))

        class Api:
            def __getattr__(self, name):
                pytest.fail(f"hub call {name} in the gate")

        import huggingface_hub
        import transformers

        monkeypatch.setattr(huggingface_hub, "HfApi", Api)
        for cls in (transformers.AutoTokenizer, transformers.AutoModelForCausalLM):
            monkeypatch.setattr(cls, "from_pretrained", lambda *a, **k: pytest.fail("a download before the gate"))


def gate_env(monkeypatch, model_config, gpu=40 * GIB, avail=32 * GIB):
    import transformers

    NoNetwork(monkeypatch)
    seen = []
    monkeypatch.setattr(transformers, "AutoConfig", types.SimpleNamespace(
        from_pretrained=lambda rid, revision=None, token=None: seen.append((rid, revision, token)) or model_config))
    monkeypatch.setattr(lora, "gpu_total_bytes", lambda device: gpu)
    monkeypatch.setattr(lora, "mem_available_bytes", lambda *a: avail)
    return seen


def edited(src, tmp_path, *subs):
    text = src.read_text()
    for pattern, repl in subs:
        text, n = re.subn(pattern, repl, text, flags=re.M)
        assert n == 1, pattern
    p = tmp_path / "edited.toml"
    p.write_text(text)
    return lora.load_config(p)


CUDA = torch.device("cuda", 0)


def test_gate_passes_both_shipped_jobs_on_a_40_gib_gpu(monkeypatch, capsys):
    """The 12B job on 40 GiB / a 32e9-B preset (29.8 GiB MemAvailable), the 2B job on 40 GiB / 16 GiB: both under both
    gates. The mmapped shard is not counted; the host holds the overhead plus one tensor in flight."""
    seen = gate_env(monkeypatch, gemma4_12b_config(), avail=PRESET_32GB)
    mc, est, total, _ = lora.plan_memory(lora.load_config(SECOND), False, CUDA, "hf_x")
    assert est["total"] < 38 * GIB
    assert seen == [("google/gemma-4-12B", "1a2c7729392586f5ecddae8807ee2ef741eabb9a", False)]
    out = capsys.readouterr().out
    assert re.search(r"^lora: memory gate: GPU 26\.4 of 38\.0 GiB; host 7\.6 of 27\.8 GiB \(overhead 5\.73 \+ "
                     r"largest tensor 1\.88\)$", out, re.M), out

    seen = gate_env(monkeypatch, gemma2_2b_config(), avail=16 * GIB)
    _, est2, total2, _ = lora.plan_memory(lora.load_config(SHIPPED), False, CUDA, "hf_x")
    assert total2 == 2_614_341_888 and est2["total"] < 38 * GIB
    assert seen[0][2] == "hf_x"  # gated: the token goes with the config request
    assert re.search(r"host 6\.8 of 14\.0 GiB \(overhead 5\.73 \+ largest tensor 1\.10\)$",
                     capsys.readouterr().out, re.M)


def test_the_host_estimate_is_the_overhead_plus_the_largest_tensor():
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    assert lora.meta_counts(gemma4_12b_config(), targets, 16)[2] * 2 == EMBED_12B
    assert lora.meta_counts(gemma2_2b_config(), targets, 16)[2] * 2 == EMBED_2B
    assert lora.HOST_OVERHEAD_BYTES + EMBED_12B < PRESET_32GB - 2 * GIB


def test_gate_refuses_over_the_gpu_less_2_gib_before_any_download(monkeypatch, tmp_path):
    """Eight sequences per micro-batch, unchunked: the full logits alone are 20 GiB; under a 80 GiB [memory]
    limit only the gate stands, and it refuses against a 40 GiB device. With the chunk the same config passes."""
    gate_env(monkeypatch, gemma4_12b_config())
    cfg = edited(SECOND, tmp_path, (r"^micro_batch = 1$", "micro_batch = 8"), (r"^limit_gib = 36.0$", "limit_gib = 80.0"),
                 (r"^loss_chunk_tokens = 1024\n", ""))
    with pytest.raises(lora.MemoryRefusal, match=r"memory gate refused: GPU estimate [\d.]+ GiB exceeds the "
                                                 r"device's 40\.0 GiB less 2 GiB"):
        lora.plan_memory(cfg, False, CUDA, None)
    cfg["train"]["loss_chunk_tokens"] = 1024
    _, est, _, _ = lora.plan_memory(cfg, False, CUDA, None)
    assert est["total"] < 38 * GIB


def test_gate_refuses_a_host_without_room_for_the_overhead_and_largest_tensor(monkeypatch):
    gate_env(monkeypatch, gemma4_12b_config(), avail=9 * GIB)
    with pytest.raises(lora.MemoryRefusal, match=r"host estimate 7\.6 GiB exceeds MemAvailable 9\.0 GiB less 2 GiB"):
        lora.plan_memory(lora.load_config(SECOND), False, CUDA, None)
    gate_env(monkeypatch, gemma4_12b_config(), avail=None)
    with pytest.raises(lora.MemoryRefusal, match="host MemAvailable unreadable"):
        lora.plan_memory(lora.load_config(SECOND), False, CUDA, None)
    gate_env(monkeypatch, gemma2_2b_config(), avail=16 * GIB)
    lora.plan_memory(lora.load_config(SHIPPED), False, CUDA, None)


def test_off_cuda_a_real_run_counts_the_whole_host_copy(monkeypatch, capsys):
    """No CUDA device: the weights load to the host as before, so the whole bf16 model is counted, and the 12B job
    refuses on the 32 GB preset."""
    gate_env(monkeypatch, gemma4_12b_config(), gpu=None, avail=PRESET_32GB)
    with pytest.raises(lora.MemoryRefusal, match=r"host estimate 28\.0 GiB exceeds MemAvailable 29\.8 GiB less 2 GiB"):
        lora.plan_memory(lora.load_config(SECOND), False, torch.device("cpu"), None)
    assert "GPU not applied (no CUDA device); host 28.0 of 27.8 GiB (overhead 5.73 + host copy 22.28)" in \
        capsys.readouterr().out


def test_gate_runs_before_the_checkpoint_store_data_tokenizer_and_weights(monkeypatch, keys, tmp_path):
    """run_job on a real (not dry) config that does not fit: MemoryRefusal out of run_job, and nothing after the
    gate (hub listing, run record, data, model build) was reached."""
    gate_env(monkeypatch, gemma4_12b_config(), gpu=24 * GIB)
    monkeypatch.setattr(lora, "pick_device", lambda dry: CUDA)
    monkeypatch.setattr(lora, "setup_determinism", lambda cfg: {})  # process-wide torch flags stay as they are
    for name in ("hub_names", "load_record", "load_records", "build"):
        monkeypatch.setattr(lora, name, lambda *a, _n=name, **k: pytest.fail(f"{_n} before the gate"))
    args = types.SimpleNamespace(dry_run=False, dry_steps=None, dry_data=None, upload_wait=1.0)
    hb = types.SimpleNamespace(update=lambda **k: None)
    with pytest.raises(lora.MemoryRefusal, match="device's 24.0 GiB"):
        lora.run_job(args, lora.load_config(SECOND), keys.vault(tmp_path / "out"), None, None, hb, 0.0, None)


def test_memory_refusal_exits_2_tagged_memory(monkeypatch, keys, tmp_path, capsys):
    def refuse(*a, **k):
        raise lora.MemoryRefusal("memory gate refused: GPU estimate 52.1 GiB exceeds the device's 40.0 GiB less 2 GiB")

    monkeypatch.setattr(lora, "run_job", refuse)
    monkeypatch.setattr(lora, "quiet_libraries", lambda: None)  # process-wide warning and log hooks stay
    monkeypatch.setattr(lora.STOP, "install", lambda: None)  # and pytest's signal handlers
    monkeypatch.setattr(lora, "Vault", keys.vault)
    rc = lora.main(["--config", str(SECOND), "--dry-run", "--out", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert rc == lora.CONFIG_EXIT == 2 == heartbeat.EXIT_REASONS["memory"][0]
    assert "lora: memory gate refused: GPU estimate 52.1 GiB" in err and err.rstrip().endswith("(refuse:memory)")


def test_mem_available_reads_proc_meminfo_format(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text("MemTotal:       32617356 kB\nMemFree:         1000000 kB\nMemAvailable:   30123456 kB\n")
    assert lora.mem_available_bytes(p) == 30123456 * 1024
    p.write_text("MemTotal: 1 kB\n")
    assert lora.mem_available_bytes(p) is None
    assert lora.mem_available_bytes(tmp_path / "absent") is None


def test_host_overhead_is_the_2b_runs_peak_less_its_shard_and_bf16_copy():
    assert lora.HOST_OVERHEAD_BYTES == 16_374_562_816 - 4_992_576_136 - 5_228_683_776 == 6_153_302_904


# --- chunked loss --------------------------------------------------------------------------------


def tiny_models():
    from transformers import AutoModelForCausalLM, Gemma2Config
    from transformers.models.gemma4_unified import Gemma4UnifiedConfig

    torch.manual_seed(3)
    g2 = Gemma2Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, final_logit_softcapping=30.0,
                      attn_implementation="eager")
    text = {"vocab_size": 300, "vocab_size_per_layer_input": 300, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "num_global_key_value_heads": 1, "head_dim": 8, "global_head_dim": 16,
            "layer_types": ["sliding_attention", "full_attention"], "sliding_window": 8,
            "hidden_size_per_layer_input": 0, "pad_token_id": 0, "bos_token_id": 2, "eos_token_id": 1}
    g4 = Gemma4UnifiedConfig(text_config=text, vision_config={"mm_embed_dim": 32, "output_proj_dims": 32},
                             audio_config={"hidden_size": 16, "audio_embed_dim": 16, "output_proj_dims": 16})
    g4._attn_implementation = "eager"
    return {"gemma2": AutoModelForCausalLM.from_config(g2).float(),
            "gemma4": AutoModelForCausalLM.from_config(g4).float()}


SEQ = 20


def batch():
    g = torch.Generator().manual_seed(5)
    x = torch.randint(3, 300, (3, SEQ), generator=g)
    m = torch.ones_like(x)
    m[1, 14:] = 0
    m[2, 6:] = 0
    return {"input_ids": x, "attention_mask": m, "labels": x.masked_fill(m == 0, -100)}


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


@pytest.fixture(scope="module")
def models():
    return tiny_models()


@pytest.mark.parametrize("arch", ["gemma2", "gemma4"])
@pytest.mark.parametrize("chunk", [1, 7, SEQ, 3 * SEQ + 5])
def test_chunked_loss_and_gradient_equal_the_models_own(models, arch, chunk):
    model = models[arch]
    model.train()
    b = batch()
    params = [p for p in model.parameters() if p.requires_grad]
    model.zero_grad(set_to_none=True)
    ref = model(**b).loss
    ref.backward()
    want = [None if p.grad is None else p.grad.clone() for p in params]
    model.zero_grad(set_to_none=True)
    got = lora.lm_loss(model, b, chunk)
    got.backward()
    assert abs(got.item() - ref.item()) <= 1e-5 * abs(ref.item()), (got.item(), ref.item())
    assert all((p.grad is None) == (w is None) for p, w in zip(params, want))
    worst = max(rel(p.grad, w) for p, w in zip(params, want) if w is not None and w.norm() > 0)
    assert worst <= 1e-5, worst


@pytest.mark.parametrize("chunk", [1, 7])
def test_chunked_loss_never_holds_more_than_a_chunk_of_logits(models, monkeypatch, chunk):
    """Every lm_head + cross-entropy call, in forward and in the backward recompute, sees at most `chunk`
    positions; together the forward calls cover every position once."""
    rows = []
    real = lora._chunk_ce
    monkeypatch.setattr(lora, "_chunk_ce", lambda head, cap, h, y: rows.append(h.shape[0]) or real(head, cap, h, y))
    model = models["gemma4"]
    model.zero_grad(set_to_none=True)
    loss = lora.lm_loss(model, batch(), chunk)
    fwd = list(rows)
    loss.backward()
    assert max(rows) <= chunk and sum(fwd) == 3 * (SEQ - 1)
    assert len(rows) == 2 * len(fwd)  # each chunk recomputed once in backward


def test_without_a_chunk_the_loss_is_the_models_own_call(models):
    b = batch()
    model = models["gemma2"]
    with torch.no_grad():
        assert torch.equal(lora.lm_loss(model, b, None), model(**b).loss)


# --- governance SFT jobs: google/gemma-4-E4B-it and google/gemma-4-12B-it at max_seq_len 3584 -----------------------

E4B_GOV = lib.BELLA / "jobs" / "sft-gemma-4-e4b-gov.toml"
G12B_GOV = lib.BELLA / "jobs" / "sft-gemma-4-12b-gov.toml"
LORA_7 = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
WITHIN = "model.language_model"


def gemma4_e4b_it_config():
    """google/gemma-4-E4B-it's config.json at 4ecc2ba6 (read 2026-11-08): the text model, the vision and audio towers
    by every field that sizes them."""
    from transformers.models.gemma4 import Gemma4Config

    text = {"attention_bias": False, "attention_k_eq_v": False, "bos_token_id": 2, "enable_moe_block": False,
            "eos_token_id": 1, "final_logit_softcapping": 30.0, "global_head_dim": 512, "head_dim": 256,
            "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 2560, "hidden_size_per_layer_input": 256,
            "intermediate_size": 10240, "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 7,
            "max_position_embeddings": 131072, "num_attention_heads": 8, "num_global_key_value_heads": None,
            "num_hidden_layers": 42, "num_key_value_heads": 2, "num_kv_shared_layers": 18, "pad_token_id": 0,
            "sliding_window": 512, "tie_word_embeddings": True, "use_double_wide_mlp": False, "vocab_size": 262144,
            "vocab_size_per_layer_input": 262144}
    vision = {"attention_bias": False, "default_output_length": 280, "global_head_dim": 64, "head_dim": 64,
              "hidden_size": 768, "intermediate_size": 3072, "num_attention_heads": 12, "num_hidden_layers": 16,
              "num_key_value_heads": 12, "patch_size": 16, "pooling_kernel_size": 3, "position_embedding_size": 10240,
              "use_clipped_linears": True}
    audio = {"attention_chunk_size": 12, "attention_context_left": 13, "attention_context_right": 0,
             "conv_kernel_size": 5, "hidden_size": 1024, "num_attention_heads": 8, "num_hidden_layers": 12,
             "output_proj_dims": 1536, "subsampling_conv_channels": [128, 32], "use_clipped_linears": True}
    return Gemma4Config(text_config=text, vision_config=vision, audio_config=audio, tie_word_embeddings=True)


GOV_CONFIGS = {"sft-gemma-4-e4b-gov": (E4B_GOV, gemma4_e4b_it_config),
               # google/gemma-4-12B-it's config.json at 43c9d014 has the base model's text config and embedders (its
               # extra vision fields, mm_posemb_size and model_patch_size, size no parameter): the same counts.
               "sft-gemma-4-12b-gov": (G12B_GOV, gemma4_12b_config)}


def test_e4b_counts_the_language_model_only_and_its_largest_tensor_is_the_per_layer_embedding():
    total, lora_n, largest = lora.meta_counts(gemma4_e4b_it_config(), LORA_7, 16, WITHIN)
    assert (total, lora_n) == (7_941_100_832, 16 * 2_180_096)
    assert largest == 262_144 * 42 * 256  # embed_tokens_per_layer
    # The towers' projections are clippable wrappers around a Linear named `linear`: never a LoRA target, with or
    # without target_within.
    assert lora.meta_counts(gemma4_e4b_it_config(), LORA_7, 16)[1] == lora_n
    t12, l12, _ = lora.meta_counts(gemma4_12b_config(), LORA_7, 16, WITHIN)
    assert (t12, l12) == (11_959_730_176, 16 * 4_098_048)


@pytest.mark.parametrize("job", sorted(GOV_CONFIGS))
def test_gov_job_fits_a_40_gib_gpu_and_a_16_gb_host_at_3584_tokens(job, tmp_path, monkeypatch, capsys):
    """plan_memory as a real run calls it on the A100 (40 GiB) of the 16 GB preset (16e9 B MemAvailable): the estimate
    at the job's 3584 tokens and 1024-token loss chunk passes the 36 GiB limit and both gates; the lines it prints
    are the ones the run prints."""
    import transformers

    from test_lora_data import filled

    path, mc_fn = GOV_CONFIGS[job]
    cfg = lora.load_config(filled(path, tmp_path / "gov.toml"))
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **k: mc_fn())
    monkeypatch.setattr(lora, "gpu_total_bytes", lambda device: 40 * GIB)
    monkeypatch.setattr(lora, "mem_available_bytes", lambda: 16_000_000_000)
    mc, est, total, lora_n = lora.plan_memory(cfg, False, torch.device("cuda", 0), None)
    lines = capsys.readouterr().out.splitlines()
    assert est == lora.memory_estimate(mc_fn(), total, lora_n, 1, 3584, 2, loss_chunk_tokens=1024)
    assert est["logits"] == 1024 * 262_144 * 10 and est["total"] < 36 * GIB - 2 * GIB
    assert lines[0].startswith("lora: memory estimate ") and lines[1].startswith("lora: memory gate: GPU ")
    print("\n".join(lines), file=__import__("sys").stderr)
