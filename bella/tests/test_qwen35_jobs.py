"""The Qwen3.5-9B governance jobs (jobs/sft-qwen3-5-9b-gov.toml, jobs/eval-qwen3-5-9b-gov.toml): the SFT config
valid with its gov-sft-v2 pins and long enough for every v2 item, the eval valid with its gov-sft-v2 json-tools/1
pins and the SFT run's final adapter; the qwen35-it-spans loader masking a template-rendered
item exactly on its spans; text-only loading, the LoRA targets in both layer types and the chunked loss on a tiny
Qwen3.5; and the eval job's qwen35-it format, pinned templates and <|im_end|> stop. CPU only, offline: tiny random
models, an in-memory tokenizer, training/'s committed template fixtures. The Gemma jobs' own tests are unchanged."""

import json
import re
import shutil
import tomllib
from types import SimpleNamespace

import pytest
import torch

import bella_testlib as lib
import eval_job
import lora
from test_lora_resume import run_cfg

SFT = lib.BELLA / "jobs" / "sft-qwen3-5-9b-gov.toml"
EVAL = lib.BELLA / "jobs" / "eval-qwen3-5-9b-gov.toml"
E4B_SFT = lib.BELLA / "jobs" / "sft-gemma-4-e4b-gov.toml"
E4B_EVAL = lib.BELLA / "jobs" / "eval-gemma-4-e4b-gov.toml"
QWEN = ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a")
TRAINING = lib.BELLA.parent / "training"
TEMPLATES = TRAINING / "tests" / "fixtures" / "qwen35"
KEY = "qwen3.5-9b"
PIN = lora.PIN
SFT_PINS = ("dev_file", "dev_sha256", "file", "revision", "sha256")
# gov-sft-v2 on futuros/clara, as the maintainer built and uploaded it on 2026-11-14.
SFT_PINNED = {"revision": "3ad7a55802c746aea49843637e6916a984e9504d",
              "file": "data/gov-sft-v2/train.qwen35-it.jsonl",
              "sha256": "ee686b171bc7a4beb0fbed6d6bfe8bb04145f51a6d5a5b601ef91187973c9749",
              "dev_file": "data/gov-sft-v2/dev.qwen35-it.jsonl",
              "dev_sha256": "de541a1609fe92c7cf94459fd477d5a593899f1da67aff5022b076dff72b35f2"}
# The longest gov-sft-v2 train item in Qwen3.5-9B tokens: data/gov-sft-v2/DATASHEET.md at that revision.
V2_MAX_TOKENS = 5141
# gov-sft-v2 json-tools/1 on futuros/clara, pinned by the maintainer on 2026-11-15 (seed 20261107).
ITEMS_REV = "57f84fd55e5e95587bf12ab0f76c639a793f432d"
EVAL_ITEMS = {"revision": ITEMS_REV,
              "url": f"https://huggingface.co/futuros/clara/tree/{ITEMS_REV}/data/gov-sft-v2",
              "shots": {"file": "data/gov-sft-v2/train.jsonl",
                        "sha256": "31f7d3dcf5fa074a70acd0fcd190737fd4447c0d7399aa7c59a1de9bdf1894a4",
                        "revision": ITEMS_REV},
              "split": {"test-template": {"file": "data/gov-sft-v2/test-template.jsonl",
                                          "sha256": "cc930f869560f4dd7acec0a17646ebff6a6e58276ec5aab676d4a612d88b670d"},
                        "test-country": {"file": "data/gov-sft-v2/test-country.jsonl",
                                         "sha256": "9cf50cefac5ca0f38f6c51c96921701c1567613d01ad95851134b1e6f3f6c452"},
                        "test-year": {"file": "data/gov-sft-v2/test-year.jsonl",
                                      "sha256": "57a4b6f47f08b5118a79856f4773fe40c59f1fcf5bfcf93407c1b3250d4e8bd2"}}}
# The SFT run's final checkpoint, runs/sft-qwen3-5-9b-gov/step-000312.age: the maintainer read step and ciphertext
# sha256 from the run's decrypted record.json on 2026-11-17 (CEDIA, code commit 8c87e2e).
ADAPTER = {"step": 312, "sha256": "121365b67d7b45296d3340b055da1de21ccd48ca8964b61d55e731d2b9106e62"}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj",
           "down_proj"]


def unpinned_sft(dst):
    """A copy of the SFT config with each [data] pin put back to the placeholder."""
    text = SFT.read_text()
    for k, v in SFT_PINNED.items():
        text, n = re.subn(rf'(?m)^{k} = "{re.escape(v)}"$', f'{k} = "{PIN}"', text)
        assert n == 1, k
    dst.write_text(text)
    return dst


# --- the SFT config ------------------------------------------------------------------------------


def test_sft_config_refuses_each_unpinned_data_field_by_name(tmp_path):
    with pytest.raises(lora.ConfigError) as e:
        lora.load_config(unpinned_sft(tmp_path / SFT.name))
    problems = str(e.value).split(" refused: ", 1)[1].split("; ")
    assert problems == [f"data.{k} is {PIN}: the maintainer pins it after building and uploading the data"
                        for k in SFT_PINS]


@pytest.mark.parametrize("key, value, why", [
    ("revision", "main", "data.revision must be a 40-hex commit hash"),
    ("sha256", "b" * 63, "data.sha256 must be the file's 64-hex sha256"),
    ("dev_sha256", "C" * 64, "data.dev_sha256 must be the file's 64-hex sha256"),
    ("file", "train.json", "data.file must be a .jsonl path"),
])
def test_sft_config_refuses_a_pin_that_is_not_a_real_value(tmp_path, key, value, why):
    p = tmp_path / "sft.toml"
    text, n = re.subn(rf'(?m)^{key} = "{re.escape(SFT_PINNED[key])}"$', f'{key} = "{value}"', SFT.read_text())
    assert n == 1
    p.write_text(text)
    with pytest.raises(lora.ConfigError, match=re.escape(why)):
        lora.load_config(p)


def test_shipped_sft_config_validates_with_its_v2_pins_and_mirrors_the_e4b_recipe():
    cfg = lora.load_config(SFT)
    e4b = lora.load_config(E4B_SFT)
    m, d, lc, t = cfg["model"], cfg["data"], cfg["lora"], cfg["train"]
    assert cfg["job"] == {"name": SFT.stem, "allowed_models": [QWEN[0]], "bound_recipient": True}
    assert (m["id"], m["revision"], m["url"]) == (*QWEN, f"https://huggingface.co/{QWEN[0]}")
    assert m["licence_name"] == "Apache-2.0" and m["licence_url"].startswith(f"https://huggingface.co/{QWEN[0]}/")
    assert m["prohibited_use_url"] == "" and m["gated"] is False and m["terms_accepted"] == ""
    assert d["format"] == "qwen35-it-spans" and {k: d[k] for k in SFT_PINNED} == SFT_PINNED
    assert d["url"] == f"https://huggingface.co/{d['id']}/tree/{SFT_PINNED['revision']}/data/gov-sft-v2"
    assert PIN not in SFT.read_text()
    for k in ("repo_type", "id", "licence", "licence_url", "provenance", "allowed_licences", "eval_items"):
        assert d[k] == e4b["data"][k], k
    assert (lc["r"], lc["alpha"], lc["dropout"]) == (e4b["lora"]["r"], e4b["lora"]["alpha"], e4b["lora"]["dropout"])
    assert lc["target_modules"] == TARGETS and lc["target_within"] == "model.layers"
    # The length is v2's own (test below); the rest of the schedule is the E4B job's.
    assert {**t, "max_seq_len": None} == {**e4b["train"], "max_seq_len": None}
    assert cfg["checkpoint"] == e4b["checkpoint"] and cfg["dry_run"] == e4b["dry_run"]
    assert cfg["memory"] == e4b["memory"] and set(cfg) == set(e4b)
    # The model pin is training/'s, the one the qwen35-it data is rendered for.
    pin = json.loads((TRAINING / "sources" / "qwen35.json").read_text())["models"][0]
    assert (pin["repo"], pin["revision"], pin["licence"], pin["gated"]) == (*QWEN, "apache-2.0", False)


def test_sft_max_seq_len_keeps_every_v2_train_item():
    """data/gov-sft-v2/DATASHEET.md: the longest train item is 5,141 Qwen3.5-9B tokens; a shorter cut drops whole
    families (at 3,584 every memo item)."""
    assert lora.load_config(SFT)["train"]["max_seq_len"] >= V2_MAX_TOKENS


def test_sft_job_refuses_before_anything_when_unpinned(keys, tmp_path):
    r = run_cfg(lib.make_env(keys), unpinned_sft(tmp_path / SFT.name), tmp_path / "out", "--dry-run")
    assert r.returncode == 2 and "refuse:lora-config" in r.stderr, r.stdout + r.stderr
    assert f"data.sha256 is {PIN}" in r.stderr and not (tmp_path / "out").exists()


def test_both_qwen_job_recipients_are_committed_and_the_same_identity():
    """The eval job uses the SFT identity, so it opens that run's checkpoint. The SFT config accepts that
    recipient and refuses another key by key id."""
    from keys import blob
    from pyrage import x25519

    paths = [lib.BELLA / "keys" / "jobs" / f"{job}.recipient" for job in (SFT.stem, EVAL.stem)]
    texts = [p.read_text() for p in paths]
    assert texts[0] == texts[1]
    assert texts[0].endswith("\n") and texts[0].count("\n") == 1
    rec = texts[0].strip()
    assert blob.key_id(rec) == "f35796d3eb34566d"

    class _Match:
        def to_public(self):
            return rec

    cfg = tomllib.loads(SFT.read_text())
    assert lora.bound_recipient_problem(cfg, identity=_Match()) is None
    other = x25519.Identity.generate()
    why = lora.bound_recipient_problem(cfg, identity=other)
    assert why and "f35796d3eb34566d" in why and blob.key_id(str(other.to_public())) in why
    assert str(other) not in why


# --- the qwen35-it-spans data path ---------------------------------------------------------------


def q35():
    """training/'s qwen35 module, imported as the eval job imports the harness (its roots on sys.path)."""
    return eval_job.import_harness(*eval_job.harness_root(True)).q35


@pytest.fixture(scope="module")
def rendered():
    """One item through training's renderer and the pinned fixture template: a tool call, its result, the answer."""
    q = q35()
    tools = [{"name": "get_indicator", "description": "One snapshot value.",
              "parameters": {"type": "object", "additionalProperties": False, "required": ["country", "year"],
                             "properties": {"country": {"type": "string", "enum": ["COL", "ECU"]},
                                            "year": {"type": "integer"}}}}]
    cite = "wb:wdi:SP.POP.TOTL:ECU:2019"
    messages = [{"role": "system", "content": "S."}, {"role": "user", "content": "¿Población de Ecuador en 2019?"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_0", "name": "get_indicator", "arguments": {"country": "ECU", "year": 2019}}]},
                {"role": "tool", "tool_call_id": "call_0", "name": "get_indicator",
                 "content": json.dumps({"cite": [{"id": cite}], "status": "ok", "value": "17.4"})},
                {"role": "assistant", "content": f"[answer] 17,4 millones [{cite}]."}]
    t = q.Template.load(TEMPLATES, KEY)
    r = q.render({"id": "lookup-es", "messages": messages}, tools, t, q.tool_list(tools, "full"))
    return {**r, "licences": ["CC-BY-4.0"], "sources": ["wb"]}


@pytest.fixture(scope="module")
def qwen_tok(rendered):
    """A character-level fast tokenizer with Qwen's special tokens and none of a BOS, as tokenizer_config.json at the
    pin has it (bos_token null, add_bos_token false, eos <|im_end|>, pad <|endoftext|>)."""
    from tokenizers import AddedToken, Regex, Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    chars = sorted(set(rendered["text"]))
    vocab = {"<unk>": 0, **{c: i + 1 for i, c in enumerate(chars)}}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    tk.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in special])
    return PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   unk_token="<unk>")


def test_the_pinned_qwen_tokenizer_config_has_no_bos():
    cfg = json.loads((TEMPLATES / KEY / "tokenizer_config.json").read_text())
    assert cfg["bos_token"] is None and cfg["add_bos_token"] is False and cfg["eos_token"] == "<|im_end|>"


def test_qwen35_item_is_trained_exactly_on_its_spans(rendered, qwen_tok):
    text, spans = rendered["text"], rendered["assistant_spans"]
    assert len(spans) == 2 and all(text[b - len("<|im_end|>"):b] == "<|im_end|>" for _, b in spans)
    assert lora.check_span_record(rendered, 0) is None
    stats = {}
    [(ids, labels)] = lora.encode_spans(qwen_tok, [rendered], 100_000, stats)
    _, offs = lora.token_offsets(qwen_tok, text)
    # No BOS put in front: the first token is the template's own <|im_start|>, never trained.
    assert qwen_tok.bos_token_id is None and ids[0] == qwen_tok.convert_tokens_to_ids("<|im_start|>")
    assert labels[0] == -100 and len(ids) == len(labels) == len(offs)
    for tid, y, (a, b) in zip(ids, labels, offs):
        inside = b > a and any(s <= a and b <= e for s, e in spans)
        assert y == (tid if inside else -100), (a, b, text[a:b])
    # Trained tokens, decoded per span, are the span characters and nothing else; <|im_end|> is one trained token.
    for s, e in spans:
        got = "".join(text[a:b] for (a, b), y in zip(offs, labels) if y != -100 and s <= a and b <= e)
        assert got == text[s:e]
    im_end = qwen_tok.convert_tokens_to_ids("<|im_end|>")
    assert sum(1 for t, y in zip(ids, labels) if t == im_end and y != -100) == 2
    assert sum(1 for t in ids if t == im_end) > 2  # the system, user and tool turns' ends stay context
    assert stats["straddling_tokens"] == 0 and stats["cut_span"] == 0
    assert stats["trained_tokens"] == sum(1 for y in labels[1:] if y != -100)


def test_qwen35_spans_records_load_under_the_qwen_format(tmp_path, rendered):
    """load_span_records on the Qwen job's config (dry, --dry-data): the same checks as gemma4-it-spans."""
    cfg = lora.load_config(SFT)
    data = tmp_path / "train.jsonl"
    data.write_text("".join(json.dumps(rendered) + "\n" for _ in range(3)))
    train, dev = lora.load_span_records(cfg, True, data, None)
    assert len(train) == 3 and dev == train[: cfg["data"]["eval_items"]]


# --- the model: text-only load, LoRA targets, chunked loss ---------------------------------------


@pytest.fixture(autouse=True)
def few_threads():
    """Tiny models on a loaded box: 16 threads made one forward and backward 24 s, 2 threads 0.3 s."""
    n = torch.get_num_threads()
    torch.set_num_threads(min(2, n))
    yield
    torch.set_num_threads(n)


def tiny_qwen35_config():
    """The pinned config.json's shape, scaled down: 4 layers in its 3:1 linear/full pattern, gated attention output,
    a vision tower, partial rotary with mrope."""
    from transformers import Qwen3_5Config

    text = {"vocab_size": 300, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"], "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
            "attn_output_gate": True, "max_position_embeddings": 256, "eos_token_id": 1, "pad_token_id": 0,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                                "mrope_interleaved": True, "mrope_section": [1, 1, 0]}}
    vision = {"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 64,
              "patch_size": 4, "spatial_merge_size": 2, "temporal_patch_size": 2, "num_position_embeddings": 16}
    return Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=False)


@pytest.fixture(scope="module")
def saved_vlm(tmp_path_factory):
    """A tiny random Qwen3_5ForConditionalGeneration saved as the hub's checkpoint is: model.language_model.*,
    model.visual.*, lm_head."""
    from transformers import Qwen3_5ForConditionalGeneration

    torch.manual_seed(0)
    full = Qwen3_5ForConditionalGeneration(tiny_qwen35_config()).eval()
    path = tmp_path_factory.mktemp("qwen35") / "snap"
    full.save_pretrained(path)
    return path, {n: p.detach().clone() for n, p in full.state_dict().items()}


def test_the_text_model_loaded_eager_switches_to_sdpa_with_the_same_greedy_tokens(saved_vlm):
    """eval_job.set_attn on Qwen3_5ForCausalLM as lora.load_model returns it: the tools conditions' switch works on
    this architecture and leaves greedy decoding unchanged on the tiny model."""
    path, _ = saved_vlm
    model, _ = lora.load_model(str(path), None, False, "eager", torch.device("cpu"), direct=False)
    model = model.float().eval()
    ids = torch.tensor([[2, 17, 41, 99, 5, 63, 7, 120]])

    def greedy():
        with torch.no_grad():
            return model.generate(ids, do_sample=False, max_new_tokens=6, pad_token_id=0)
    eager = greedy()
    eval_job.set_attn(model, "sdpa")
    assert model.config._attn_implementation == "sdpa"
    assert torch.equal(greedy(), eager)
    eval_job.set_attn(model, "eager")
    assert model.config._attn_implementation == "eager"


def test_lora_load_model_reads_the_text_model_only(saved_vlm):
    path, full = saved_vlm
    model, how = lora.load_model(str(path), None, False, "eager", torch.device("cpu"), direct=False)
    assert how == "host" and type(model).__name__ == "Qwen3_5ForCausalLM"
    assert type(model.config).__name__ == "Qwen3_5TextConfig"
    names = dict(model.state_dict())
    assert not any("visual" in n for n in names)
    assert sum("visual" in n for n in full) > 0
    lm = {n.replace("model.language_model.", "model."): p for n, p in full.items() if "visual" not in n}
    assert set(names) == set(lm)
    # load_model reads in bf16; the saved tiny model is fp32.
    assert all(names[n].dtype == torch.bfloat16 or "A_log" in n or "norm" in n for n in names)
    bad = [n for n in names if not torch.equal(names[n].float(), lm[n].to(names[n].dtype).float())]
    assert bad == []
    assert lora.linear_attention_path(model.config).startswith("the torch reference path")


def test_meta_counts_on_the_composite_config_count_the_text_model():
    total, lora_n, _ = lora.meta_counts(tiny_qwen35_config(), TARGETS, 4, "model.layers")
    from transformers import AutoModelForCausalLM

    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(tiny_qwen35_config())
    assert type(m).__name__ == "Qwen3_5ForCausalLM" and total == sum(p.numel() for p in m.parameters())
    assert lora_n > 0


def test_the_lora_targets_cover_both_layer_types_and_the_peft_count_is_meta_counts(saved_vlm):
    from peft import LoraConfig, get_peft_model

    path, _ = saved_vlm
    model, _ = lora.load_model(str(path), None, False, "eager", torch.device("cpu"), direct=False)
    pm = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=lora.peft_targets(TARGETS, "model.layers"),
                                          task_type="CAUSAL_LM"))
    wrapped = {}
    for n, mod in pm.base_model.model.named_modules():
        if hasattr(mod, "lora_A"):
            layer = int(n.split(".")[2])
            wrapped.setdefault(model.config.layer_types[layer], set()).add(n.rsplit(".", 1)[-1])
    assert wrapped == {"linear_attention": {"in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj",
                                            "down_proj"},
                       "full_attention": {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}}
    trainable = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    assert trainable == lora.meta_counts(tiny_qwen35_config(), TARGETS, 4, "model.layers")[1]


def test_the_chunked_masked_loss_runs_through_the_peft_wrapped_qwen35(saved_vlm):
    """lm_loss on the text model (no final_logit_softcapping in its config) equals the model's own loss, and the
    gradient reaches the adapters of both layer types."""
    from peft import LoraConfig, get_peft_model

    path, _ = saved_vlm
    model, _ = lora.load_model(str(path), None, False, "eager", torch.device("cpu"), direct=False)
    model = model.float()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pm = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=lora.peft_targets(TARGETS, "model.layers"),
                                          task_type="CAUSAL_LM"))
    pm.train()
    g = torch.Generator().manual_seed(1)
    ids = [torch.randint(2, 300, (n,), generator=g).tolist() for n in (70, 45)]
    seqs = [(x, [-100] * 20 + x[20:]) for x in ids]
    batch = lora.collate(seqs, 0)
    ref = pm(**batch).loss
    got = lora.lm_loss(pm, batch, 16)
    got.backward()
    assert abs(got.item() - ref.item()) <= 1e-5 * abs(ref.item())
    grads = {n.split(".")[-4] for n, p in pm.named_parameters() if "lora_B" in n and p.grad is not None
             and p.grad.abs().sum() > 0}
    assert {"in_proj_qkv", "q_proj", "down_proj"} <= grads


# --- the eval config and job ---------------------------------------------------------------------


def test_eval_config_pins_the_v2_json_tools_and_the_sft_runs_final_adapter():
    raw = tomllib.loads(EVAL.read_text())
    assert raw["items"]["revision"] == EVAL_ITEMS["revision"]
    assert raw["items"]["url"] == EVAL_ITEMS["url"]
    assert raw["items"]["shots"] == EVAL_ITEMS["shots"]
    assert raw["items"]["split"] == EVAL_ITEMS["split"]
    assert {k: raw["adapter"][k] for k in ADAPTER} == ADAPTER
    assert eval_job.validate(raw) == [] == eval_job.validate(raw, dry=True)
    cfg = eval_job.load_config(EVAL)
    assert {k: cfg["adapter"][k] for k in ADAPTER} == ADAPTER
    assert PIN not in EVAL.read_text()


def test_eval_config_mirrors_the_e4b_eval():
    raw = tomllib.loads(EVAL.read_text())
    assert (raw["items"]["revision"], raw["items"]["shots"], raw["items"]["split"]) == (
        EVAL_ITEMS["revision"], EVAL_ITEMS["shots"], EVAL_ITEMS["split"])
    e4b = tomllib.loads(E4B_EVAL.read_text())
    assert raw["job"] == {"name": EVAL.stem, "allowed_models": [QWEN[0]], "bound_recipient": True}
    assert (raw["model"]["id"], raw["model"]["revision"]) == QWEN
    # The conditions are the E4B's but for attention: the tools ones run sdpa (CEDIA OOM under eager, 2026-11-19).
    strip = [{k: v for k, v in c.items() if k != "attn_implementation"} for c in raw["eval"]["condition"]]
    assert {**raw["eval"], "condition": strip} == {**e4b["eval"], "format": "qwen35-it", "template_key": KEY}
    for sec in ("snapshot", "checkpoint", "memory", "dry_run"):
        assert raw[sec] == e4b[sec], sec
    for k in ("repo_type", "id", "allowed_licences", "max_items_per_split", "sample", "sample_seed", "licence"):
        assert raw["items"][k] == e4b["items"][k], k
    assert set(raw) == set(e4b)
    # The adapter is the Qwen SFT run on this base: its own config, job name, model and revision.
    sft = tomllib.loads((lib.BELLA / "jobs" / raw["adapter"]["config"]).read_text())
    assert sft["job"]["name"] == raw["adapter"]["run"] == SFT.stem
    assert (sft["model"]["id"], sft["model"]["revision"]) == QWEN


def test_eval_tools_conditions_run_sdpa_and_closed_book_keeps_the_eager_it_finished_under():
    """the testbed, Nov 2026 (bundle c77201b): closed-book-base finished 300/300 under eager, tools-base hit
    OutOfMemoryError at 224. closed-book-base keeps [model] eager, so its record's condition_sha256 still matches."""
    raw = tomllib.loads(EVAL.read_text())
    assert raw["model"]["attn_implementation"] == "eager"
    conds = raw["eval"]["condition"]
    attn = {c["name"]: eval_job.condition_attn(c, raw["model"]["attn_implementation"]) for c in conds}
    assert attn == {"closed-book-base": "eager", "tools-base": "sdpa", "tools-base-k9": "sdpa", "tools-lora": "sdpa"}
    assert "attn_implementation" not in conds[0]
    head = EVAL.read_text().split("[job]", 1)[0]
    assert "2026-11-19" in head and "sdpa" in head and "E4B and 12B" in head and "ran eager" in head


def test_a_hub_resume_of_the_measured_record_keeps_closed_book_and_restarts_tools_base_alone():
    """The record the OOM left on the hub, against this config: closed-book-base complete and unchanged, kept as
    written; tools-base at 224 under eager, now sdpa, restarted from item 1 with its eager parts out of the record;
    the later conditions had no rows. The global fingerprint is the eager config's."""
    raw = tomllib.loads(EVAL.read_text())
    conds = raw["eval"]["condition"]
    eager = eval_job.condition_sha("eager")
    parts = {f"part-tools-base-{e:06d}.age": {"condition": "tools-base", "items": [e - 25, min(e, 224)]}
             for e in range(25, 250, 25)}
    parts |= {f"part-closed-book-base-{e:06d}.age": {"condition": "closed-book-base", "items": [e - 25, e]}
              for e in range(25, 325, 25)}
    cb = {"n_done": 300, "complete": True, "attn_implementation": "eager", "condition_sha256": eager,
          "file_entry": {"sha256": "c" * 64}}
    rec = {"checkpoints": dict(parts), "conditions": {
        "closed-book-base": dict(cb),
        "tools-base": {"n_done": 224, "complete": False, "attn_implementation": "eager", "condition_sha256": eager}}}
    got = eval_job.restart_changed(rec, conds, raw["model"]["attn_implementation"])
    assert [(x["condition"], x["n_done"], x["parts"]) for x in got] == [("tools-base", 224, 9)]
    assert rec["conditions"] == {"closed-book-base": cb, "tools-base": {"n_done": 0, "complete": False}}
    assert sorted(rec["checkpoints"]) == sorted(n for n in parts if "closed-book" in n)
    # The finished condition passes check_condition_attn's test: its recorded digest is what this config asks for.
    want = eval_job.condition_sha(eval_job.condition_attn(conds[0], raw["model"]["attn_implementation"]))
    assert eval_job.recorded_sha(rec["conditions"]["closed-book-base"], "eager") == want
    # Per-condition attention is outside the fingerprint: the sdpa config resumes the eager run's record.
    eager_raw = json.loads(json.dumps(raw))
    for c in eager_raw["eval"]["condition"]:
        c.pop("attn_implementation", None)
    pack = {"sha256": "2" * 64}
    items = {s: {"items_sha256": "0" * 64, "sample": {"ids_sha256": "1" * 64, "strata": {}}}
             for s in ("test-template", "test-country", "test-year")}
    assert eval_job.fingerprint(raw, False, pack, items) == eval_job.fingerprint(eager_raw, False, pack, items)


def test_eval_config_template_key_is_pinned_for_its_model_at_its_revision():
    pins = {m["key"]: m for m in json.loads((TRAINING / "sources" / "qwen35.json").read_text())["models"]}
    cfg = tomllib.loads(EVAL.read_text())
    assert (pins[cfg["eval"]["template_key"]]["repo"], pins[cfg["eval"]["template_key"]]["revision"]) == QWEN


@pytest.fixture(scope="module")
def harness():
    return eval_job.import_harness(*eval_job.harness_root(True))


def test_template_key_must_be_in_the_formats_manifest(harness):
    assert eval_job.template_key_problem(harness, "qwen35-it", KEY) is None
    assert eval_job.template_key_problem(harness, "gemma4-it", "gemma-4-E4B-it") is None
    why = eval_job.template_key_problem(harness, "qwen35-it", "gemma-4-E4B-it")
    assert why and "training/sources/qwen35.json" in why
    assert eval_job.template_key_problem(harness, "json-tools/1", "anything") is None
    # A cut whose evalpack lacks the Qwen pins refuses by name instead of failing inside the template loader.
    bare = SimpleNamespace(g4=harness.g4, q35=SimpleNamespace(MANIFEST=lib.BELLA / "no-such" / "qwen35.json"))
    assert eval_job.template_key_problem(bare, "qwen35-it", KEY) == \
        "eval.format qwen35-it needs training/sources/qwen35.json, which this evalpack does not carry"


def test_model_templates_from_the_model_files_load_under_the_qwen_pin(tmp_path, harness):
    snap = tmp_path / "snap"
    snap.mkdir()
    for name in ("chat_template.jinja", "tokenizer_config.json"):
        shutil.copyfile(TEMPLATES / KEY / name, snap / name)
    d = eval_job.model_templates(str(snap), KEY, tmp_path / "scratch")
    t = harness.q35.Template.load(d, KEY)
    assert t.eos_token == "<|im_end|>"
    (snap / "chat_template.jinja").write_bytes((TEMPLATES / KEY / "chat_template.jinja").read_bytes() + b"\n")
    d = eval_job.model_templates(str(snap), KEY, tmp_path / "scratch2")
    with pytest.raises(harness.q35.TemplateFileError):
        harness.q35.Template.load(d, KEY)
    assert eval_job.dry_templates({"eval": {"format": "qwen35-it"}}, TRAINING / "tests" / "fixtures") == TEMPLATES


def test_dry_templates_reads_the_format_of_an_eval_or_a_fidelity_config():
    # fidelity_job shares dry_items and carries its format under [fidelity], with no [eval] section.
    fx = TRAINING / "tests" / "fixtures"
    for sec in ("eval", "fidelity"):
        assert eval_job.dry_templates({sec: {"format": "qwen35-it"}}, fx) == fx / "qwen35"
        assert eval_job.dry_templates({sec: {"format": "gemma4-it"}}, fx) == fx / "gemma4-it"
    fid = tomllib.loads((lib.BELLA / "jobs" / "fidelity-gemma-4-e4b.toml").read_text())
    assert "eval" not in fid and eval_job.dry_templates(fid, fx) == fx / "gemma4-it"


class FakeHF:
    """agent.backends.HF's shape after evals' qwen35-it change: a stop_tokens argument."""

    def __init__(self, model_id, revision, adapter=None, max_new_tokens=1024, device=None, stop_tokens=None):
        pass

    kind, name = "text", "hf"


class OldHF:
    def __init__(self, model_id, revision, adapter=None, max_new_tokens=1024, device=None):
        pass

    kind, name = "text", "hf"


def test_qwen35_it_stops_on_im_end_and_gemma_on_its_eos_only():
    q = SimpleNamespace(Qwen35=SimpleNamespace(STOPS=("<|im_end|>",)))
    h = SimpleNamespace(formats=q, HF=FakeHF)
    assert eval_job.format_stops(h, "qwen35-it") == ("<|im_end|>",)
    assert eval_job.format_stops(h, "gemma4-it") == () and eval_job.format_stops(h, "json-tools/1") == ()
    backend = eval_job.JobBackend(h, None, None, "label", QWEN[1], 8, "cpu", None, stop_tokens=("<|im_end|>",))
    assert backend.hf.stop_tokens == ("<|im_end|>",) and backend.hf._stop_ids is None
    assert eval_job.JobBackend(h, None, None, "label", QWEN[1], 8, "cpu", None).hf.stop_tokens == ()


@pytest.mark.parametrize("h", [SimpleNamespace(formats=SimpleNamespace(), HF=FakeHF),
                               SimpleNamespace(formats=SimpleNamespace(Qwen35=SimpleNamespace(STOPS=("<|im_end|>",))),
                                               HF=OldHF)], ids=["no-Qwen35", "no-stop_tokens"])
def test_a_harness_without_qwen35_support_refuses_the_qwen_format(h):
    with pytest.raises(eval_job.ConfigError, match="qwen35-it needs a harness"):
        eval_job.format_stops(h, "qwen35-it")
    assert eval_job.format_stops(h, "gemma4-it") == ()


def test_the_checkouts_harness_builds_qwen35_with_the_im_end_stop(harness):
    """On a harness carrying evals' qwen35-it format: the job's format and its HF backend's stop, end to end on the
    dry base with hashed-word tokens."""
    if getattr(harness.formats, "Qwen35", None) is None:
        pytest.skip("this checkout's evals/agent has no Qwen35 format yet (evals-qwen35-format-v0)")
    stops = eval_job.format_stops(harness, "qwen35-it")
    assert stops == ("<|im_end|>",) == tuple(harness.formats.Qwen35.STOPS)
    cfg = tomllib.loads(EVAL.read_text())
    fx = TRAINING / "tests" / "fixtures"
    env = harness.Env.training(fx / "manifest.json", 7, fx / "vdem" / "manifest.json")
    fmt = harness.run.make_format("qwen35-it", env, TEMPLATES, KEY, cfg["eval"]["enums"])
    assert type(fmt).__name__ == "Qwen35" and fmt.STOPS == stops
    sft = lora.load_config(E4B_SFT)  # the dry base's shape, the Qwen SFT job's [dry_run] too
    net = eval_job.dry_base(sft)
    net.generation_config.pad_token_id = eval_job.DryTokenizer.eos_token_id
    tok = eval_job.DryTokenizer()
    backend = eval_job.JobBackend(harness, net, tok, "dry", QWEN[1], 4, torch.device("cpu"), None, stop_tokens=stops)
    backend.generate({"id": "x"}, "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n", 0)
    assert backend.record()["decoding"]["stop_ids"] == [tok.convert_tokens_to_ids("<|im_end|>")]


SWEEP = lib.BELLA / "jobs" / "sweep-qwen35-gov.toml"
SWEEP_LAUNCHER = lib.BELLA / "bella-launcher-qwen35-sweep.ipynb"


def test_the_sweep_chunk_starts_in_an_8h_session_and_its_launcher_passes_it():
    """An 8 h session reaches the kernel with 7h10m to 7h20m left; on the testbed, Nov 2026, launch.py refused the
    450-min chunk at 7h14m left (need ~485m). The 360-min chunk plus the rerun margin fits 7h10m."""
    import launch

    chunk = tomllib.loads(SWEEP.read_text())["checkpoint"]["chunk_minutes"]
    assert chunk == 360
    assert launch.rerun_margin_s({}, chunk * 60) <= (7 * 60 + 10) * 60
    assert launch.rerun_margin_s({}, 450 * 60) == 485 * 60 > (7 * 60 + 14) * 60
    src = "".join(json.loads(SWEEP_LAUNCHER.read_text())["cells"][0]["source"])
    assert re.findall(r'"--max-minutes", "(\d+)"\]', src) == [str(chunk)] and f"{chunk}-min" in src
    assert "450" not in src
