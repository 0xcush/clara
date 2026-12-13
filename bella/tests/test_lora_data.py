"""The gemma4-it-spans data path (lora.py, [data] format): labels only on the characters of the assistant spans, an
item a max_seq_len cut would train in part dropped and counted, the masked loss against a hand computation, the data
files pinned by sha256 and their licences by allowlist, LoRA limited to the language model, and a dry run that resumes
across a chunk boundary to the uninterrupted run. CPU only, offline: tiny models, a byte tokenizer and an in-memory
word-level tokenizer, fixtures written here."""

import hashlib
import json
import re

import pytest
import torch

import bella_testlib as lib
import lora
from test_lora_resume import run_cfg, run_record

E4B = lib.BELLA / "jobs" / "sft-gemma-4-e4b-gov.toml"
G12B = lib.BELLA / "jobs" / "sft-gemma-4-12b-gov.toml"
FILLED = {"id": "futuros/clara", "revision": "a" * 40, "file": "train.gemma4-it.jsonl",
          "sha256": "b" * 64, "dev_file": "dev.gemma4-it.jsonl", "dev_sha256": "c" * 64,
          "url": "https://huggingface.co/futuros/clara"}


def filled(src, dst, **subs):
    """A gov job config with its [data] pins replaced by FILLED, then `subs` (fixture hashes for fixture files).
    FILLED keys are replaced inside [data] only: [model] has its own id, revision and url."""
    head, sep, rest = src.read_text().partition("\n[data]\n")
    assert sep, src
    data, sep2, tail = rest.partition("\n[")
    for key, val in {**FILLED, **subs}.items():
        v = json.dumps(val) if isinstance(val, str) else str(val).lower() if isinstance(val, bool) else str(val)
        if key in FILLED or re.search(rf"(?m)^{key} = ", data):
            data, n = re.subn(rf"(?m)^{key} = .*$", lambda _: f"{key} = {v}", data)
        else:
            tail, n = re.subn(rf"(?m)^{key} = .*$", lambda _: f"{key} = {v}", tail)
        assert n == 1, key
    dst.write_text(head + sep + data + sep2 + tail)
    return dst


def item(parts, licences=("CC-BY-4.0",)):
    """A spans record from (text, trained) parts: the trained parts are the assistant spans."""
    text, spans = "", []
    for s, trained in parts:
        if trained:
            spans.append([len(text), len(text) + len(s)])
        text += s
    return {"text": text, "assistant_spans": spans, "licences": list(licences), "sources": ["wb"]}


def chars_in(spans, a, b):
    return b > a and any(s <= a and b <= e for s, e in spans)


# --- masking -------------------------------------------------------------------------------------


def test_byte_tokens_are_trained_exactly_inside_the_spans():
    r = item([("<u>¿Cuánto creció?</u><m>", False), ("call:indicator{país:\"EC\"}", True), ("<r>3,1 %</r>", False),
              ("El PIB creció 3,1 % [wb:EC].</m>", True)])
    tok = lora.ByteTokenizer()
    [(ids, labels)] = lora.encode_spans(tok, [r], 1000)
    _, offs = lora.token_offsets(tok, r["text"])
    assert ids[0] == tok.bos_token_id and labels[0] == -100 and len(ids) == len(labels) == len(offs)
    for tid, y, (a, b) in zip(ids, labels, offs):
        assert y == (tid if chars_in(r["assistant_spans"], a, b) else -100), (a, b)
    # Every byte of every span character, the accented ones' two bytes each, and nothing else.
    want = sum(len(r["text"][s:e].encode()) for s, e in r["assistant_spans"])
    assert sum(1 for y in labels if y != -100) == want


@pytest.fixture(scope="module")
def word_tok():
    """A word-level fast tokenizer with <bos> as a special token, as the chat template writes it into the text."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = "user model asks says the gdp grew three percent in ecuador call:indicator tool result end".split()
    vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, **{w: i + 4 for i, w in enumerate(words)}}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>",
                                   unk_token="<unk>")


def test_hf_tokens_are_trained_exactly_inside_the_spans_and_the_templates_bos_is_not_doubled(word_tok):
    r = item([("<bos>user asks the gdp model ", False), ("call:indicator ecuador", True), (" tool result ", False),
              ("the gdp grew three percent", True), (" end", False)])
    [(ids, labels)] = lora.encode_spans(word_tok, [r], 100)
    _, offs = lora.token_offsets(word_tok, r["text"])
    assert ids.count(word_tok.bos_token_id) == 1 and ids[0] == word_tok.bos_token_id and offs[0] == (0, 5)
    trained = [word_tok.convert_ids_to_tokens(t) for t, y in zip(ids, labels) if y != -100]
    assert trained == "call:indicator ecuador the gdp grew three percent".split()
    for tid, y, (a, b) in zip(ids, labels, offs):
        assert y == (tid if chars_in(r["assistant_spans"], a, b) else -100)


def test_a_token_across_a_span_edge_is_not_trained_and_is_counted(word_tok):
    text = "<bos>user asks model says the gdp grew end"
    start = text.index("says") + 2  # the span starts inside "says"
    r = {"text": text, "assistant_spans": [[start, text.index(" end")]], "licences": ["CC-BY-4.0"]}
    stats = {}
    [(ids, labels)] = lora.encode_spans(word_tok, [r], 100, stats)
    assert [word_tok.convert_ids_to_tokens(t) for t, y in zip(ids, labels) if y != -100] == ["the", "gdp", "grew"]
    assert stats["straddling_tokens"] == 1 and stats["trained_tokens"] == 3


def test_a_cut_inside_a_span_drops_the_item_and_a_cut_after_the_last_span_keeps_it():
    tok, seq = lora.ByteTokenizer(), 32
    inside = item([("<u>q</u><m>", False), ("x" * 40, True)])             # the span runs past token 32
    later = item([("<u>q</u><m>", False), ("ab", True), ("<u>" + "y" * 40, False), ("cd", True)])  # a later span lost
    after = item([("<u>q</u><m>", False), ("ab</m>", True), ("<u>" + "z" * 40, False)])            # only user text cut
    fits = item([("<u>q</u><m>", False), ("ok</m>", True)])
    stats = {}
    enc = lora.encode_spans(tok, [inside, later, after, fits], seq, stats)
    assert enc[0] is None and enc[1] is None
    ids, labels = enc[2]
    assert len(ids) == seq and sum(1 for y in labels if y != -100) == len(b"ab</m>")
    assert enc[3] is not None and len(enc[3][0]) == 1 + len(fits["text"].encode())
    assert {k: stats[k] for k in ("cut_span", "untrained", "truncated")} == {"cut_span": 2, "untrained": 0,
                                                                            "truncated": 1}


def test_an_item_with_no_trained_token_is_dropped_and_counted(word_tok):
    # The span covers only the space between two words: no token lies inside it.
    text = "<bos>user asks model end"
    gap = text.index(" end")
    r = {"text": text, "assistant_spans": [[gap, gap + 1]], "licences": ["CC-BY-4.0"]}
    stats = {}
    assert lora.encode_spans(word_tok, [r], 100, stats) == [None] and stats["untrained"] == 1


@pytest.mark.parametrize("bad, why", [
    ({"text": "", "assistant_spans": [[0, 1]], "licences": ["CC-BY-4.0"]}, "no text"),
    ({"text": "abc", "assistant_spans": [], "licences": ["CC-BY-4.0"]}, "no assistant_spans"),
    ({"text": "abc", "assistant_spans": [[0, 4]], "licences": ["CC-BY-4.0"]}, "inside the text"),
    ({"text": "abcd", "assistant_spans": [[2, 3], [1, 2]], "licences": ["CC-BY-4.0"]}, "ascending, disjoint"),
    ({"text": "abcd", "assistant_spans": [[1, 1]], "licences": ["CC-BY-4.0"]}, "non-empty"),
    ({"text": "abcd", "assistant_spans": [[0, 2.0]], "licences": ["CC-BY-4.0"]}, "pair of ints"),
    ({"text": "abcd", "assistant_spans": [[0, True]], "licences": ["CC-BY-4.0"]}, "pair of ints"),
    ({"text": "abcd", "assistant_spans": [{"start": 0, "end": 2}], "licences": ["CC-BY-4.0"]}, "pair of ints"),
    ({"text": "abcd", "assistant_spans": [[0, 2]], "licences": []}, "no licences"),
])
def test_a_malformed_record_is_refused_by_index_without_its_text(bad, why):
    got = lora.check_span_record(bad, 7)
    assert got.startswith("item 7: ") and why in got and (not bad["text"] or bad["text"] not in got)


# --- the masked loss -----------------------------------------------------------------------------


def tiny_gemma4_config():
    """A tiny google/gemma-4-E4B-it: model_type gemma4 with a vision and an audio tower of clippable linears, per-layer
    inputs and KV-shared layers, as its config.json at 4ecc2ba6 has them."""
    from transformers.models.gemma4 import Gemma4Config

    text = {"vocab_size": 300, "vocab_size_per_layer_input": 300, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
            "global_head_dim": 16, "layer_types": ["sliding_attention", "full_attention"] * 2, "sliding_window": 8,
            "hidden_size_per_layer_input": 8, "num_kv_shared_layers": 2, "pad_token_id": 0, "bos_token_id": 2,
            "eos_token_id": 1, "final_logit_softcapping": 30.0}
    vision = {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
              "num_key_value_heads": 2, "head_dim": 8, "global_head_dim": 8, "use_clipped_linears": True}
    audio = {"hidden_size": 16, "num_attention_heads": 2, "num_hidden_layers": 1, "output_proj_dims": 16,
             "subsampling_conv_channels": [4, 4], "use_clipped_linears": True}
    c = Gemma4Config(text_config=text, vision_config=vision, audio_config=audio)
    c._attn_implementation = "eager"
    return c


def tiny_model(arch: str):
    from transformers import AutoModelForCausalLM, Gemma2Config

    torch.manual_seed(11)
    if arch == "gemma2":
        mc = Gemma2Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8, final_logit_softcapping=30.0,
                          attn_implementation="eager")
    else:
        mc = tiny_gemma4_config()
    return AutoModelForCausalLM.from_config(mc).float()


FIXTURE = [item([("<u>Add 2 and 3.</u><m>", False), ("5</m>", True)]),
           item([("<u>PIB de EC</u><m>", False), ("call:wb{EC}", True), ("<r>3.1</r>", False), ("3.1 % [wb]</m>", True)],
                ("CC-BY-SA-4.0",))]


def hand_loss(model, batch) -> float:
    """Mean over the labelled positions of -log softmax(logits)[next label], in float64, one position at a time."""
    with torch.no_grad():
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.double()
    tot, n = 0.0, 0
    for i in range(logits.size(0)):
        for t in range(logits.size(1) - 1):
            y = int(batch["labels"][i, t + 1])
            if y != -100:
                tot -= float(torch.log_softmax(logits[i, t], -1)[y])
                n += 1
    return tot / n


@pytest.mark.parametrize("arch", ["gemma2", "gemma4"])
def test_the_masked_loss_equals_a_hand_computed_loss_chunked_and_unchunked(arch):
    model = tiny_model(arch).eval()
    enc = lora.encode_spans(lora.ByteTokenizer(), FIXTURE, 64)
    batch = lora.collate(enc, 258)
    assert batch["labels"].shape == batch["input_ids"].shape and (batch["labels"][0, len(enc[0][0]):] == -100).all()
    want = hand_loss(model, batch)
    with torch.no_grad():
        for chunk in (None, 1, 5, 1024):
            got = float(lora.lm_loss(model, batch, chunk))
            assert abs(got - want) <= 1e-5 * abs(want), (chunk, got, want)
        # evaluate weighs each micro-batch by its labelled positions: one item at a time gives the same mean.
        got = lora.evaluate(model, enc, [0, 1], 1, 258, torch.device("cpu"), 5)
    assert abs(got - want) <= 1e-5 * abs(want)


def test_collate_keeps_dolly_labels_as_the_unpadded_ids():
    b = lora.collate([[5, 6, 7], [8, 9]], 0)
    assert b["labels"].tolist() == [[5, 6, 7], [8, 9, -100]] and b["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]


# --- LoRA on the language model only ------------------------------------------------------------


TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def test_target_within_wraps_the_language_model_only_and_counts_what_peft_wraps():
    """Gemma 4's towers name their own q_proj ... down_proj, as Gemma4ClippableLinear wrappers: a plain list of target
    names reaches them and PEFT refuses the wrapper; target_within keeps the adapter on the language model, and
    meta_counts counts the same modules."""
    from peft import LoraConfig, get_peft_model

    with pytest.raises(ValueError, match="Gemma4ClippableLinear"):
        get_peft_model(tiny_model("gemma4"), LoraConfig(r=4, target_modules=TARGETS, task_type="CAUSAL_LM"))
    within = "model.language_model"
    pm = get_peft_model(tiny_model("gemma4"), LoraConfig(r=4, lora_alpha=8, target_modules=lora.peft_targets(
        TARGETS, within), task_type="CAUSAL_LM"))
    names = [n for n, p in pm.named_parameters() if p.requires_grad]
    assert names and all(".model.language_model.layers." in n and ".lora_" in n for n in names)
    assert sum(p.numel() for p in pm.parameters() if p.requires_grad) == \
        lora.meta_counts(tiny_gemma4_config(), TARGETS, 4, within)[1]
    assert lora.peft_targets(TARGETS, None) is TARGETS  # Dolly's LoraConfig as before
    assert not lora.is_target("model.vision_tower.encoder.layers.0.self_attn.q_proj", TARGETS, within)
    assert lora.is_target("model.language_model.layers.3.mlp.down_proj", TARGETS, within)
    assert not lora.is_target("model.language_model_x.layers.3.mlp.down_proj", TARGETS, within)


def test_the_chunked_loss_runs_through_the_peft_wrapped_gemma4():
    from peft import LoraConfig, get_peft_model

    pm = get_peft_model(tiny_model("gemma4"), LoraConfig(r=4, lora_alpha=8, target_modules=lora.peft_targets(
        TARGETS, "model.language_model"), task_type="CAUSAL_LM"))
    batch = lora.collate(lora.encode_spans(lora.ByteTokenizer(), FIXTURE, 64), 258)
    ref = pm(**batch).loss
    got = lora.lm_loss(pm, batch, 7)
    got.backward()
    assert abs(got.item() - ref.item()) <= 1e-5 * abs(ref.item())
    assert all(p.grad is not None for n, p in pm.named_parameters() if p.requires_grad and "lora_A" in n)


# --- the data files ------------------------------------------------------------------------------


def write_jsonl(path, recs):
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def hub_files(tmp_path, monkeypatch):
    """hf_hub_download served from tmp_path; each call recorded with its token."""
    import huggingface_hub

    calls = []

    def fake(repo_id, filename, repo_type=None, revision=None, token=None, **kw):
        calls.append({"repo": repo_id, "file": filename, "type": repo_type, "rev": revision, "token": token})
        return str(tmp_path / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)
    return tmp_path, calls


def test_the_data_files_are_read_with_the_token_after_their_sha256_and_licences_pass(tmp_path, hub_files):
    root, calls = hub_files
    train = [item([("<u>q</u><m>", False), ("a</m>", True)], (lic,)) for lic in ("CC-BY-4.0", "CC-BY-SA-4.0")] * 3
    dev = [item([("<u>d</u><m>", False), ("b</m>", True)])] * 5
    sha_t, sha_d = write_jsonl(root / "train.gemma4-it.jsonl", train), write_jsonl(root / "dev.gemma4-it.jsonl", dev)
    cfg = lora.load_config(filled(E4B, tmp_path / "e4b.toml", sha256=sha_t, dev_sha256=sha_d, eval_items=3))
    got_train, got_dev = lora.load_span_records(cfg, False, None, "hf_x")
    assert got_train == train and got_dev == dev[:3]
    # The gov data sits in the checkpoint model repo: [data] repo_type = "model" goes with every download.
    assert cfg["data"]["repo_type"] == "model"
    assert calls == [{"repo": FILLED["id"], "file": f, "type": "model", "rev": "a" * 40, "token": "hf_x"}
                     for f in ("train.gemma4-it.jsonl", "dev.gemma4-it.jsonl")]

    bad = lora.load_config(filled(E4B, tmp_path / "bad.toml", sha256="d" * 64, dev_sha256=sha_d))
    with pytest.raises(lora.ConfigError, match="sha256 does not match"):
        lora.load_span_records(bad, False, None, "hf_x")
    sha_t = write_jsonl(root / "train.gemma4-it.jsonl", [*train, item([("x", True)], ("CC-BY-NC-4.0",))])
    nc = lora.load_config(filled(E4B, tmp_path / "nc.toml", sha256=sha_t, dev_sha256=sha_d))
    with pytest.raises(lora.ConfigError, match="train item 6: a licence outside data.allowed_licences"):
        lora.load_span_records(nc, False, None, "hf_x")


def test_spans_data_without_repo_type_downloads_from_a_dataset_repo(tmp_path, hub_files):
    root, calls = hub_files
    recs = [item([("<u>q</u><m>", False), ("a</m>", True)])] * 2
    sha = write_jsonl(root / "train.gemma4-it.jsonl", recs)
    write_jsonl(root / "dev.gemma4-it.jsonl", recs)
    p = filled(E4B, tmp_path / "e4b.toml", sha256=sha, dev_sha256=sha, eval_items=1)
    p.write_text(p.read_text().replace('repo_type = "model"\n', "", 1))
    cfg = lora.load_config(p)
    assert "repo_type" not in cfg["data"]
    lora.load_span_records(cfg, False, None, "hf_x")
    assert [c["type"] for c in calls] == ["dataset", "dataset"]


def test_dolly_records_download_from_the_dataset_repo_without_the_token(tmp_path, hub_files):
    root, calls = hub_files
    cfg = lora.load_config(lib.BELLA / "jobs" / "lora-gemma-2-2b-dolly.toml")
    d = cfg["data"]
    (root / d["file"]).parent.mkdir(parents=True, exist_ok=True)
    (root / d["file"]).write_text(json.dumps({"instruction": "i", "context": "", "response": "r"}) + "\n")
    assert "repo_type" not in d and lora.load_records(cfg, False, None) == [
        {"instruction": "i", "context": "", "response": "r"}]
    assert calls == [{"repo": d["id"], "file": d["file"], "type": "dataset", "rev": d["revision"], "token": False}]


# --- the dry run ---------------------------------------------------------------------------------


def dry_records(n: int) -> list[dict]:
    """n tool-call items (two spans each) under both licences, one whose span the 64-token cut would split, one cut
    after its last span."""
    out = []
    for i in range(n):
        a, b = (i * 7) % 50, (i * 13) % 50
        out.append(item([(f"<u>{a}+{b}</u><m>", False), (f"call:add({a},{b})", True), (f"<r>{a + b}</r>", False),
                         (f"{a + b}</m>", True)], ("CC-BY-SA-4.0",) if i % 3 == 0 else ("CC-BY-4.0",)))
    out[50] = item([("<u>long</u><m>", False), ("w" * 80 + "</m>", True)])
    out[60] = item([("<u>q</u><m>", False), ("7</m>", True), ("<u>" + "t" * 80 + "</u>", False)])
    return out


def spans_config(tmp_path):
    return filled(E4B, tmp_path / "spans.toml", eval_items=8, every_steps=2, interrupt_at_step=3)


def test_spans_dry_run_resumes_across_a_chunk_boundary_to_the_uninterrupted_run(keys, tmp_path):
    data = tmp_path / "dry.jsonl"
    write_jsonl(data, dry_records(100))
    cfg, env = spans_config(tmp_path), lib.make_env(keys)
    whole = tmp_path / "whole"
    r = run_cfg(env, cfg, whole, "--dry-data", str(data), "--drill-step", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert re.search(r"lora: data gemma4-it-spans: train 99 of 100 items, eval 8 of 8; dropped 1 cut inside a span "
                     r"by max_seq_len, 0 with no trained token; 1 cut after their last span; [\d,]+ trained tokens, "
                     r"0 across a span edge", r.stdout), r.stdout
    assert "lora: fresh start, 6 steps" in r.stdout
    chunked = tmp_path / "chunked"
    first = run_cfg(env, cfg, chunked, "--dry-data", str(data), "--drill-step", "0", "--max-minutes", "0")
    assert first.returncode == 75, first.stdout + first.stderr
    assert "chunk of 0 min done at step 1" in first.stdout
    rest = run_cfg(env, cfg, chunked, "--dry-data", str(data), "--drill-step", "0")
    assert rest.returncode == 0, rest.stdout + rest.stderr
    assert "resumed from step 1 " in rest.stdout
    a, b = lib.read_log(keys, whole), lib.read_log(keys, chunked)
    assert [x["step"] for x in b] == list(range(1, 7)) and [x["loss"] for x in a] == [x["loss"] for x in b]
    ra, rb = run_record(keys, whole), run_record(keys, chunked)
    assert ra["eval_before"] == rb["eval_before"] and ra["eval_after"] == rb["eval_after"]
    fa, fb = (lib.read_ckpt(keys, lib.ckpts(o)[-1])["adapter"] for o in (whole, chunked))
    assert fa.keys() == fb.keys() and all(torch.equal(fa[k], fb[k]) for k in fa)

    split = ra["split"]
    assert split["format"] == "gemma4-it-spans" and (split["train_items"], split["eval_items"]) == (100, 8)
    assert 50 not in split["train_ids"] and 60 in split["train_ids"] and len(split["train_ids"]) == 99 and split["eval_ids"] == list(range(8))
    assert (split["cut_span"], split["truncated"], split["untrained"]) == (1, 1, 0)
    assert split["trained_licences"] == ["CC-BY-4.0", "CC-BY-SA-4.0"]
    assert [c["exit"] for c in rb["chunks"]] == [75, 0]
    for o in ra["outputs"]:
        assert o["adapter_licence"] == "CC-BY-SA-4.0" and o["trained_on_licences"] == ["CC-BY-4.0", "CC-BY-SA-4.0"]
        assert "CC-BY-SA-4.0" in o["share_alike"]
    assert json.loads(keys.decrypt(whole / "adapter" / "LICENCE.json.age"))["adapter_licence"] == "CC-BY-SA-4.0"


def test_spans_sigterm_drill_resumes_to_the_uninterrupted_run(keys, tmp_path):
    """The drill (SIGTERM after interrupt_at_step, resume in the same process) on the synthetic spans records."""
    cfg, env = spans_config(tmp_path), lib.make_env(keys)
    whole, drill = tmp_path / "whole", tmp_path / "drill"
    a = run_cfg(env, cfg, whole, "--drill-step", "0", "--dry-steps", "6")
    b = run_cfg(env, cfg, drill, "--dry-steps", "6")
    assert a.returncode == b.returncode == 0, a.stderr + b.stderr
    assert "resumed from step 3 " in b.stdout
    assert [x["loss"] for x in lib.read_log(keys, whole)] == [x["loss"] for x in lib.read_log(keys, drill)]
    labels = run_record(keys, drill)["outputs"][0]
    assert labels["adapter_licence"] is None and labels["trained_on_licences"] == ["synthetic"]


def test_a_gov_config_with_its_todo_values_refuses_before_anything(keys, tmp_path):
    cfg = filled(E4B, tmp_path / "todo.toml", sha256=lora.TODO)
    r = run_cfg(lib.make_env(keys), cfg, tmp_path / "out")
    assert r.returncode == 2 and "refuse:lora-config" in r.stderr
    assert "data.sha256 is TODO-maintainer" in r.stderr and not (tmp_path / "out").exists()
