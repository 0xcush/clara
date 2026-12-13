"""qwen35-it: training's template, thinking off, parsed back to the json-tools/1 completion. No network."""

import json
import sys
import types
from pathlib import Path

import pytest
from clara_train import qwen35 as q

from agent.backends import HF
from agent.formats import FORMATS, Qwen35
from agent.loop import opening
from agent.run import main
from agent.systems import oracle_turns

FIXTURES = Path(__file__).resolve().parents[2] / "training" / "tests" / "fixtures" / "qwen35"
EMPTY_TAIL = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


@pytest.fixture(scope="module")
def template():
    return q.Template.load(FIXTURES, q.model_keys()[0])


@pytest.fixture(scope="module")
def fmt(gov_env, template):
    return Qwen35(gov_env.schemas, template)


@pytest.fixture(scope="module")
def pair(gov_items, gov_env, template, fmt):
    """One lookup and one budget item the pinned template can carry."""
    found = {}
    for rows in gov_items.values():
        for it in rows:
            if it["family"] in found or it["family"] not in ("lookup", "budget"):
                continue
            try:
                q.render(it, gov_env.schemas, template, fmt.tools)
            except q.TemplateRefusal:
                continue
            found[it["family"]] = it
            if len(found) == 2:
                return found
    raise AssertionError(f"need a lookup and a budget item, got {sorted(found)}")


def _span(it, env, template, fmt, n):
    rendered = q.render(it, env.schemas, template, fmt.tools)
    a, b = rendered["assistant_spans"][n]
    return rendered["text"][a:b]


def test_format_name_is_registered():
    assert q.FORMAT == "qwen35-it" and q.FORMAT in FORMATS


def test_lookup_prompt_ends_with_the_empty_think(fmt, pair):
    assert fmt.prompt(opening(pair["lookup"]), False).endswith(EMPTY_TAIL)


def test_spans_parse_back_to_the_calls_and_the_answer(fmt, pair, gov_env, template):
    for it in pair.values():
        rendered = q.render(it, gov_env.schemas, template, fmt.tools)
        steps = [m for m in it["messages"] if m["role"] == "assistant"]
        assert len(steps) == len(rendered["assistant_spans"])
        for m, (a, b) in zip(steps, rendered["assistant_spans"]):
            got = fmt.parse(rendered["text"][a:b])
            if m.get("tool_calls"):
                assert got.calls == [(c["name"], c["arguments"]) for c in m["tool_calls"]]
                assert got.answer is None
            else:
                assert got.calls == [] and got.answer == m["content"]
            assert got.errors == []
            assert "<tool_call>" not in got.segment and "<|im_end|>" not in got.segment
            assert got.thought_channels == 0


def test_tool_results_are_a_user_turn(fmt, pair):
    msgs = []
    for m in pair["lookup"]["messages"]:
        msgs.append(m)
        if m["role"] == "tool":
            break
    assert msgs[-1]["role"] == "tool"
    prompt = fmt.prompt(msgs, False)
    mark = "<|im_start|>user\n<tool_response>\n"
    assert mark in prompt and prompt.endswith(EMPTY_TAIL)
    assert prompt.rfind("<|im_start|>assistant\n", 0, prompt.index(mark)) >= 0


def test_malformed_call_stray_text_and_a_leading_think_block(fmt, pair, gov_env, template):
    call = _span(pair["lookup"], gov_env, template, fmt, 0)
    # A name with no `<parameter>` block: `parse_call` accepts zero parameters, so this is the broken shape.
    bad = "<tool_call>\n<function=get_indicator>\nnot-a-parameter\n</function>\n</tool_call>"
    malformed = fmt.parse(bad)
    assert malformed.calls == [] and malformed.answer is None
    assert len(malformed.errors) == 1
    assert malformed.errors[0].startswith("offset 0:") and "expected parameter" in malformed.errors[0]
    # A later call is still read. The broken opener is not also "text outside" at the same offset.
    followed = fmt.parse(bad + call)
    assert followed.errors == malformed.errors and followed.calls == fmt.parse(call).calls

    stray = fmt.parse("preamble\n" + call)
    assert stray.errors == ["offset 0: text outside a call or answer"]
    assert stray.calls and stray.segment.split("\n")[0] == "#preamble"

    thought = "lookup the population"
    led = fmt.parse(f"<think>\n{thought}\n</think>\n" + call)
    assert led.errors == [] and led.calls == stray.calls
    assert (led.thought_channels, led.thought_chars) == (1, len(thought))
    assert "<think>" not in led.segment and thought not in led.segment

    # An unclosed block is not a thought channel: it stays junk, and the call after it still parses.
    open_ = fmt.parse("<think>\nstill going\n" + call)
    assert open_.thought_channels == 0 and open_.calls == stray.calls
    assert any("text outside a call or answer" in e for e in open_.errors)


def test_oracle_turns_parse_with_no_errors(fmt, pair):
    for it in pair.values():
        for turn in oracle_turns(it, fmt):
            assert fmt.parse(turn).errors == []


def test_scripted_run_scores_two_items(gov_env, gov_paths, pair, template, fmt, tmp_path):
    items = [pair["lookup"], pair["budget"]]
    items_path = tmp_path / "items.jsonl"
    items_path.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")
    script = []
    for it in items:
        rendered = q.render(it, gov_env.schemas, template, fmt.tools)
        script.append({"id": it["id"], "turns": [rendered["text"][a:b] for a, b in rendered["assistant_spans"]]})
    script_path = tmp_path / "script.jsonl"
    script_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in script), encoding="utf-8")
    argv = ["--items", str(items_path), "--manifest", str(gov_paths["manifest"]),
            "--vdem-manifest", str(gov_paths["vdem"]), "--snapshot-seed", str(gov_paths["seed"]),
            "--backend", "scripted", "--script", str(script_path), "--format", "qwen35-it",
            "--templates-dir", str(FIXTURES), "--condition", "qwen-scripted", "--out", str(tmp_path)]
    assert main(argv) == 0
    lines = [json.loads(x) for x in (tmp_path / "qwen-scripted.jsonl").read_text(encoding="utf-8").splitlines()]
    meta, rows = lines[0], lines[1:]
    assert meta["format"] == "qwen35-it" and meta["template"] == template.key
    assert meta["template_sha256"] == template.sha256 == fmt.record()["template_sha256"]
    assert {r["family"] for r in rows} == {"lookup", "budget"}
    for r in rows:
        assert r["total"] == pytest.approx(1.0) and r["accuracy"] == 1, (r["id"], r["detail"])
        assert all(not t["errors"] for t in r["turns"])


class _Ids:
    shape = (1, 1)

    def to(self, device):
        return self


class _Batch:
    input_ids = _Ids()


class _Out:
    def __getitem__(self, key):
        return []


class _Model:
    def __init__(self, eos):
        self.generation_config = types.SimpleNamespace(eos_token_id=eos)
        self.kwargs = None

    def generate(self, ids, **kwargs):
        self.kwargs = kwargs
        return _Out()


class _Tok:
    def __init__(self, ids, unk=0):
        self.ids = ids
        self.unk_token_id = unk

    def __call__(self, prompt, add_special_tokens=False, return_tensors=None):
        return _Batch()

    def convert_tokens_to_ids(self, token):
        return self.ids.get(token, self.unk_token_id)

    def decode(self, ids, skip_special_tokens=False):
        return ""


def _im_end_id() -> int:
    cfg = json.loads((FIXTURES / q.model_keys()[0] / "tokenizer_config.json").read_text(encoding="utf-8"))
    return next(int(k) for k, v in cfg["added_tokens_decoder"].items() if v["content"] == "<|im_end|>")


def test_qwen_stop_is_an_eos_id_and_gemma_is_unchanged(monkeypatch):
    """No weights: a stand-in model. The id is the fixture tokenizer_config's <|im_end|>, 248046."""
    torch = types.ModuleType("torch")

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *a):
            return False

    torch.no_grad = lambda: _NoGrad()
    monkeypatch.setitem(sys.modules, "torch", torch)
    im_end = _im_end_id()
    assert im_end == 248046
    model_eos = 248044
    tok = _Tok({"<|im_end|>": im_end})

    qwen = HF("Qwen/Qwen3.5-9B", "a" * 40, stop_tokens=Qwen35.STOPS)
    qwen._model, qwen._tok, qwen.device = _Model(model_eos), tok, "cpu"
    assert qwen.generate({"id": "x"}, "prompt", 0) == ""
    assert qwen._model.kwargs["do_sample"] is False and qwen._model.kwargs["max_new_tokens"] == 1024
    assert qwen._model.kwargs["eos_token_id"] == [model_eos, im_end]
    assert qwen.record()["decoding"]["stop_ids"] == [im_end]

    gemma = HF("google/gemma-4-E4B-it", "b" * 40)
    gemma_model = _Model(model_eos)
    gemma._model, gemma._tok, gemma.device = gemma_model, tok, "cpu"
    gemma.generate({"id": "x"}, "prompt", 0)
    assert gemma_model.kwargs == {"do_sample": False, "max_new_tokens": 1024}
    assert "stop_ids" not in gemma.record()["decoding"]

    missing = HF("Qwen/Qwen3.5-9B", "c" * 40, stop_tokens=("<not-a-token>",))
    missing._model, missing._tok, missing.device = _Model(model_eos), tok, "cpu"
    with pytest.raises(ValueError, match="unk"):
        missing.generate({"id": "x"}, "prompt", 0)
