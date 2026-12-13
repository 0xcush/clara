"""Qwen3.5-9B instruct rendering from the pinned fixture template. No network: conftest blocks sockets."""

import json
import shutil
from pathlib import Path

import pytest

from clara_train import qwen35 as q
from clara_train.render import model_view

FIXTURES = Path(__file__).parent / "fixtures"
TEMPLATES = FIXTURES / "qwen35"
KEY = "qwen3.5-9b"
CITE = "wb:wdi:SP.POP.TOTL:COL:2019"

# Written from chat_template.jinja: the system tool block's literal instruction, one tojson declaration,
# `<tool_call>` / `<parameter>` lines, a role-tool `<tool_response>` inside a user turn, and the empty closed
# think the template writes when reasoning_content is unset. Not copied from a render() call.
TOOL_JSON = (
    '{"type": "function", "function": {"name": "get_indicator", "description": "One snapshot value.", '
    '"parameters": {"type": "object", "properties": {"country": {"type": "string", "enum": ["COL", "PER"]}, '
    '"series": {"type": "string", "enum": ["SP.POP.TOTL"]}, "year": {"type": "integer"}}, '
    '"required": ["country", "series", "year"]}}}'
)
TINY_CALL = (
    "<tool_call>\n<function=get_indicator>\n"
    "<parameter=country>\nCOL\n</parameter>\n"
    "<parameter=series>\nSP.POP.TOTL\n</parameter>\n"
    "<parameter=year>\n2019\n</parameter>\n"
    "</function>\n</tool_call><|im_end|>"
)
TINY_ANSWER = f"[answer] 50.3 [{CITE}].<|im_end|>"
TINY_TEXT = (
    "<|im_start|>system\n"
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    f"{TOOL_JSON}\n</tools>\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\n"
    "multiple lines\n</parameter>\n</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested "
    "within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, "
    "but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and "
    "do not tell the user about function calls\n"
    "</IMPORTANT>\n\n"
    "S.<|im_end|>\n"
    "<|im_start|>user\nQ?<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    f"{TINY_CALL}\n"
    "<|im_start|>user\n<tool_response>\n"
    f'{{"cite": [{{"id": "{CITE}"}}], "status": "ok", "value": "50.3"}}\n'
    "</tool_response><|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    f"{TINY_ANSWER}\n"
)


@pytest.fixture(scope="module")
def template():
    return q.load_templates(TEMPLATES)[0]


TINY_TOOLS = [{"name": "get_indicator", "description": "One snapshot value.",
               "parameters": {"type": "object", "additionalProperties": False,
                              "required": ["country", "series", "year"],
                              "properties": {"country": {"type": "string", "enum": ["COL", "PER"]},
                                             "series": {"type": "string", "enum": ["SP.POP.TOTL"]},
                                             "year": {"type": "integer"}}}}]
TINY_RESULT = {"cite": [{"chunk": "wb/x.json#r0", "id": CITE, "leaf_hash": "ab" * 32, "span": [0, 9]}],
               "status": "ok", "value": "50.3"}
DOC = {"schema_version": "clara.core.lp.budget/1", "budget": "10",
       "programs": [{"id": "p", "benefit": "1.50", "cost": "2"}],
       "groups": [{"id": "health", "programs": ["p"], "floor": "3"}]}


def _item(id_, calls, answer):
    """calls: list of (name, arguments, result). One assistant turn per call, then the answer."""
    messages = [{"role": "system", "content": "S."}, {"role": "user", "content": "Q?"}]
    for i, (name, arguments, result) in enumerate(calls):
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call_{i}", "name": name, "arguments": arguments}]})
        messages.append({"role": "tool", "tool_call_id": f"call_{i}", "name": name,
                         "content": json.dumps(result)})
    messages.append({"role": "assistant", "content": answer})
    return {"id": id_, "messages": messages}


def lookup_item(arguments=None):
    args = arguments or {"country": "COL", "series": "SP.POP.TOTL", "year": 2019}
    return _item("lookup-lookup-en", [("get_indicator", args, TINY_RESULT)], f"[answer] 50.3 [{CITE}].")


def budget_item():
    looked = dict(TINY_RESULT)
    solved = {"status": "optimal", "objective": "1.50", "certificate_sha256": "cd" * 32,
              "cite": [{"id": "core:" + "cd" * 32, "certificate_sha256": "cd" * 32}]}
    answer = "[answer]\nAllocation 1.50 [core:" + "cd" * 32 + "]."
    return _item("budget-feasible-en", [
        ("get_indicator", {"country": "COL", "series": "GC.XPN.TOTL.GD.ZS", "year": 2019}, looked),
        ("solve_budget", {"document": DOC}, solved),
    ], answer)


def test_lookup_item_matches_the_hand_written_rendering(template):
    tools = q.tool_list(TINY_TOOLS, "full")
    r = q.render(lookup_item(), TINY_TOOLS, template, tools)
    assert r["text"] == TINY_TEXT
    a = TINY_TEXT.index(TINY_CALL)
    b = TINY_TEXT.index(TINY_ANSWER)
    assert r["assistant_spans"] == [[a, a + len(TINY_CALL)], [b, b + len(TINY_ANSWER)]]
    assert "leaf_hash" not in r["text"] and "chunk" not in r["text"]
    assert model_view(TINY_RESULT)["cite"] == [{"id": CITE}]


def test_budget_item_rounds_trip_and_spans_cover_exactly_the_turns(template):
    it = budget_item()
    tools = q.tool_list(TINY_TOOLS + [{"name": "solve_budget", "description": "Certified allocation.",
                                       "parameters": {"type": "object", "additionalProperties": False,
                                                      "required": ["document"],
                                                      "properties": {"document": {"type": "object"}}}}], "full")
    r = q.render(it, [], template, tools)
    text, sp = r["text"], r["assistant_spans"]
    assert sp == sorted(sp) and all(a < b for a, b in sp)
    assert all(sp[i][1] <= sp[i + 1][0] for i in range(len(sp) - 1))
    # the system instruction demonstrates the same tags; only the calls inside a span are the model's
    blocks = _between(text, "<tool_call>", "</tool_call>")
    assert len([b for b in blocks if _inside(b, sp)]) == 2
    assert len([b for b in blocks if _disjoint(b, sp)]) == 2
    bodies = _between(text, "<tool_response>", "</tool_response>")
    assert len(bodies) == 2 and all(_disjoint(b, sp) for b in bodies)
    assert "certificate_sha256" not in text and "leaf_hash" not in text
    want, k = [], 0
    real = [b for b in blocks if _inside(b, sp)]
    for m in it["messages"]:
        if m["role"] != "assistant":
            continue
        if m.get("tool_calls"):
            n = len(m["tool_calls"])
            a, b = real[k][0], real[k + n - 1][1]
            assert text.startswith("<|im_end|>", b)
            want.append(text[a:b + len("<|im_end|>")])
            name, args, end = q.parse_call(text, a)
            c = m["tool_calls"][0]
            assert name == c["name"] and args == c["arguments"] and end == b
            k += n
        else:
            want.append(m["content"] + "<|im_end|>")
    assert [text[a:b] for a, b in sp] == want and k == len(real)
    # the empty think is context, immediately before each trained span
    for a, _ in sp:
        assert text[a - len(q.EMPTY_THINK):a] == q.EMPTY_THINK


def test_two_calls_in_one_turn_are_one_span(template):
    it = {"id": "two", "messages": [
        {"role": "system", "content": "S."},
        {"role": "user", "content": "Q?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_0", "name": "get_indicator", "arguments": {"country": "COL", "year": 2019}},
            {"id": "call_1", "name": "get_indicator", "arguments": {"country": "PER", "year": 2018}}]},
        {"role": "tool", "tool_call_id": "call_0", "name": "get_indicator", "content": json.dumps(TINY_RESULT)},
        {"role": "tool", "tool_call_id": "call_1", "name": "get_indicator", "content": json.dumps(TINY_RESULT)},
        {"role": "assistant", "content": "[answer] done."}]}
    r = q.render(it, TINY_TOOLS, template, q.tool_list(TINY_TOOLS, "full"))
    text, sp = r["text"], r["assistant_spans"]
    body = text[sp[0][0]:sp[0][1]]
    assert body.count("<tool_call>") == 2 and body.endswith("</tool_call><|im_end|>")
    assert "\n<tool_call>\n<function=get_indicator>\n<parameter=country>\nPER\n" in body
    assert len(sp) == 2 and text[sp[1][0]:sp[1][1]] == "[answer] done.<|im_end|>"


def test_parse_back_keeps_a_document_and_refuses_a_lossy_scalar(template):
    it = budget_item()
    r = q.render(it, [], template, q.tool_list(TINY_TOOLS, "full"))
    name, args, _ = q.parse_call(r["text"], r["text"].index("<function=solve_budget>") - len("<tool_call>\n"))
    assert name == "solve_budget" and args == {"document": DOC}
    tools = q.tool_list(TINY_TOOLS, "full")
    for arguments in ({"country": "COL", "year": True},
                      {"country": "COL", "year": None},
                      {"country": "COL", "year": "2019"},
                      {"bad-key": 1}):
        with pytest.raises(q.TemplateRefusal, match="call_0"):
            q.render(lookup_item(arguments), TINY_TOOLS, template, tools)


def test_answer_the_template_would_alter_is_refused(template):
    it = lookup_item()
    it["messages"][-1]["content"] = "[answer] 50.3.\n"
    with pytest.raises(q.TemplateRefusal, match="alters the final answer"):
        q.render(it, TINY_TOOLS, template, q.tool_list(TINY_TOOLS, "full"))


def test_thinking_is_off(template):
    tools = q.tool_list(TINY_TOOLS, "full")
    for it in (lookup_item(), budget_item()):
        assert q.generation_drift(it, TINY_TOOLS, template, "full") == []
        r = q.render(it, TINY_TOOLS, template, tools)
        assert "<|im_start|>assistant\n<think>\n" in r["text"]
        # an open think would be `<think>\n` not followed by a blank line and `</think>`
        assert "<think>\n\n</think>" in r["text"] and "<think>\nQ" not in r["text"]
        msgs = q.chat_messages(it, tools.note)
        prompt = template.render(msgs[:2], tools, add_generation_prompt=True)
        assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        assert r["text"].startswith(prompt)


def test_system_and_tools_is_the_prefix_of_a_rendered_row(template):
    item = lookup_item()
    for enums in ("full", "scope"):
        tools = q.tool_list(TINY_TOOLS, enums)
        text = q.render(item, TINY_TOOLS, template, tools)["text"]
        prefix = q.system_and_tools("S.", TINY_TOOLS, template, enums)
        assert text.startswith(prefix), enums
        assert "<|im_start|>user" not in prefix
        assert text[len(prefix):].startswith("<|im_start|>user")


def test_scope_enums_are_named_once(template):
    scope = q.tool_list(TINY_TOOLS, "scope")
    full = q.tool_list(TINY_TOOLS, "full")
    item = {"id": "note", "messages": [
        {"role": "system", "content": "S."},
        {"role": "user", "content": "Q?"},
        {"role": "assistant", "content": "A."}]}
    scoped = q.render(item, TINY_TOOLS, template, scope)["text"]
    filled = q.render(item, TINY_TOOLS, template, full)["text"]
    assert "COL" not in scoped and "SP.POP.TOTL" not in scoped and scope.note in scoped
    assert filled.count('"COL"') == 1 and filled.count('"SP.POP.TOTL"') == 1
    assert scope.note.startswith("Arguments:")


def test_template_with_other_bytes_is_refused(tmp_path):
    shutil.copytree(TEMPLATES, tmp_path / "t")
    p = tmp_path / "t" / KEY / "chat_template.jinja"
    p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(q.TemplateFileError, match="sha256"):
        q.load_templates(tmp_path / "t")


def test_fixture_templates_are_the_pinned_files():
    for name in ("chat_template.jinja", "tokenizer_config.json"):
        q.read_pinned(TEMPLATES, KEY, name)
    cfg = json.loads((TEMPLATES / KEY / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert cfg["eos_token"] == "<|im_end|>"
    eos = [i for i, t in cfg["added_tokens_decoder"].items() if t["content"] == "<|im_end|>"]
    end = [i for i, t in cfg["added_tokens_decoder"].items() if t["content"] == "<|endoftext|>"]
    assert eos == ["248046"] and end == ["248044"]


def _between(text, open_, close):
    out, i = [], 0
    while (a := text.find(open_, i)) >= 0:
        b = text.index(close, a + len(open_))
        out.append((a, b + len(close)))
        i = b + len(close)
    return out


def _inside(span, spans):
    return any(a <= span[0] and span[1] <= b for a, b in spans)


def _disjoint(span, spans):
    return all(span[1] <= a or b <= span[0] for a, b in spans)
