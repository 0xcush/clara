import io
import json
import re
import shutil
from pathlib import Path

import pytest

from clara_evals.fetch import Fetcher
from clara_train import fetch as tf
from clara_train import gemma4 as g4
from clara_train.build import SPLITS, BuildError, build
from clara_train.render import model_view
from clara_train.tools import schemas

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST, VDEM_MANIFEST = FIXTURES / "manifest.json", FIXTURES / "vdem" / "manifest.json"
SEED, N_TRAIN, N_DEV = 7, 270, 30  # conftest's, so `built` is the same build without gemma4-it
TEMPLATES = FIXTURES / "gemma4-it"
OUT_TEMPLATES = Path(__file__).resolve().parent.parent / "out" / "gemma4-it"
KEYS = g4.model_keys()
E4B, B12 = "gemma-4-E4B-it", "gemma-4-12B-it"
Q = '<|"|>'


@pytest.fixture(scope="module")
def templates():
    return {t.key: t for t in g4.load_templates(TEMPLATES)}


TINY_TOOLS = [{"name": "get_indicator", "description": "One value.",
               "parameters": {"type": "object", "additionalProperties": False, "required": ["country", "year"],
                              "properties": {"country": {"type": "string", "enum": ["COL", "PER"]},
                                             "year": {"type": "integer"}}}}]
CITE = "wb:wdi:SP.POP.TOTL:COL:2019"
TINY_RESULT = {"cite": [{"chunk": "wb/x.json#r0", "id": CITE, "leaf_hash": "ab" * 32, "span": [0, 9]}],
               "status": "ok", "value": "50.3"}


def tiny_item(arguments=None):
    return {"id": "tiny", "messages": [
        {"role": "system", "content": "S."},
        {"role": "user", "content": "Q?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_0", "name": "get_indicator", "arguments": arguments or {"country": "COL", "year": 2019}}]},
        {"role": "tool", "tool_call_id": "call_0", "name": "get_indicator", "content": json.dumps(TINY_RESULT)},
        {"role": "assistant", "content": f"[answer] 50.3 [{CITE}]."}]}


# Written by hand from chat_template.jinja (format_function_declaration, format_argument with unquoted keys,
# tool_responses rendered inside the model turn, the answer continuing that turn), not from the renderer.
TINY_CALL = f"<|tool_call>call:get_indicator{{country:{Q}COL{Q},year:2019}}<tool_call|><|tool_response>"
TINY_RESPONSE = (f"response:get_indicator{{cite:[{{id:{Q}{CITE}{Q}}}],status:{Q}ok{Q},value:{Q}50.3{Q}}}"
                 "<tool_response|>")
TINY_ANSWER = f"[answer] 50.3 [{CITE}].<turn|>"
TINY_TEXT = ("<bos><|turn>system\nS."
             f"<|tool>declaration:get_indicator{{description:{Q}One value.{Q},parameters:{{properties:{{"
             f"country:{{enum:[{Q}COL{Q},{Q}PER{Q}],type:{Q}STRING{Q}}},year:{{type:{Q}INTEGER{Q}}}}},"
             f"required:[{Q}country{Q},{Q}year{Q}],type:{Q}OBJECT{Q}}}}}<tool|><turn|>\n"
             "<|turn>user\nQ?<turn|>\n"
             "<|turn>model\n" + TINY_CALL + TINY_RESPONSE + TINY_ANSWER + "\n")


@pytest.mark.parametrize("key", KEYS)
def test_tiny_item_matches_the_hand_written_rendering(templates, key):
    r = g4.render(tiny_item(), TINY_TOOLS, templates[key], g4.tool_list(TINY_TOOLS, "full"))
    assert r["text"] == TINY_TEXT
    a = TINY_TEXT.index(TINY_CALL)
    b = TINY_TEXT.index(TINY_ANSWER)
    assert r["assistant_spans"] == [[a, a + len(TINY_CALL)], [b, b + len(TINY_ANSWER)]]


def test_tool_results_are_the_model_view(templates):
    text = g4.render(tiny_item(), TINY_TOOLS, templates[E4B], g4.tool_list(TINY_TOOLS, "full"))["text"]
    assert "leaf_hash" not in text and "chunk" not in text and model_view(TINY_RESULT)["cite"] == [{"id": CITE}]


@pytest.mark.parametrize("arguments,why", [
    ({"country": "COL", "year": 2019, "note": f"a{Q}b"}, "string holding the template's quote token"),
    ({"country": "COL", "year": 2019, "bad-key": 1}, "key the unquoted-key syntax cannot carry"),
    ({"country": "COL", "year": 2019, "x": {"a,b": 1}}, "nested key with a comma"),
    ({"country": "COL", "year": 2019, "x": float("nan")}, "number with no literal"),
])
def test_call_that_does_not_round_trip_is_refused(templates, arguments, why):
    for key in KEYS:
        with pytest.raises(g4.TemplateRefusal, match="call_0"):
            g4.render(tiny_item(arguments), TINY_TOOLS, templates[key], g4.tool_list(TINY_TOOLS, "full"))


def test_answer_the_template_would_alter_is_refused(templates):
    it = tiny_item()
    it["messages"][-1]["content"] = "[answer] 50.3.\n"
    with pytest.raises(g4.TemplateRefusal, match="alters the final answer"):
        g4.render(it, TINY_TOOLS, templates[E4B])


def test_round_trip_keeps_types(templates):
    args = {"country": "COL", "year": 2019, "f": 1.5, "i": 2, "t": True, "n": None, "l": ["a", 1], "o": {"k": "v"}}
    r = g4.render(tiny_item(args), TINY_TOOLS, templates[E4B], g4.tool_list(TINY_TOOLS, "full"))
    s = r["assistant_spans"][0][0]
    name, back, _ = g4.parse_call(r["text"], s)
    assert name == "get_indicator" and json.dumps(back, sort_keys=True) == json.dumps(args, sort_keys=True)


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


@pytest.mark.parametrize("key", KEYS)
def test_spans_cover_exactly_the_assistant_turns(items, tool_schemas, templates, key):
    tools = g4.tool_list(tool_schemas)
    for it in items:
        r = g4.render(it, tool_schemas, templates[key], tools)
        text, sp = r["text"], r["assistant_spans"]
        assert sp == sorted(sp) and all(a < b for a, b in sp)
        assert all(sp[i][1] <= sp[i + 1][0] for i in range(len(sp) - 1)), it["id"]
        sysm, user = it["messages"][0]["content"], it["messages"][1]["content"]
        s0 = text.index("<|turn>system\n" + sysm) + len("<|turn>system\n")
        u0 = text.index("<|turn>user\n" + user) + len("<|turn>user\n")
        assert _disjoint((s0, s0 + len(sysm)), sp) and _disjoint((u0, u0 + len(user)), sp)
        for blk in _between(text, "<|tool>", "<tool|>"):
            assert _disjoint(blk, sp), it["id"]
        calls = _between(text, "<|tool_call>", "<tool_call|>")
        bodies = [(a + len("<|tool_response>"), b) for a, b in _between(text, "<|tool_response>", "<tool_response|>")]
        assert len(bodies) == sum(m["role"] == "tool" for m in it["messages"])
        for body in bodies:
            assert text[body[0]:].startswith("response:") and _disjoint(body, sp), it["id"]
        for c in calls:
            assert _inside(c, sp), it["id"]
        # every assistant character is in a span and nothing else is: the span texts, concatenated, are the
        # assistant steps written out independently of the renderer's walk
        want, k = [], 0
        for m in it["messages"]:
            if m["role"] != "assistant":
                continue
            if m.get("tool_calls"):
                n = len(m["tool_calls"])
                want.append("".join(text[a:b] for a, b in calls[k:k + n]) + "<|tool_response>")
                k += n
            else:
                want.append(m["content"] + "<turn|>")
        assert [text[a:b] for a, b in sp] == want, it["id"]
        assert k == len(calls)


def test_both_templates_render_every_item_identically(items, tool_schemas, templates):
    tools = g4.tool_list(tool_schemas)
    for it in items:
        assert g4.render(it, tool_schemas, templates[E4B], tools) == g4.render(it, tool_schemas, templates[B12], tools)


def test_generation_prompts_against_the_training_text(items, tool_schemas, templates):
    """E4B's inference prompt at every step is the training text up to the span; 12B's adds an empty thought
    channel after the user turn (thinking off) and matches at every later step."""
    for it in items[::7]:
        assert g4.generation_drift(it, tool_schemas, templates[E4B]) == []
        assert g4.generation_drift(it, tool_schemas, templates[B12]) == [(0, "<|channel>thought\n<channel|>")]


def test_scope_enums_are_named_once_full_enums_everywhere(tool_schemas, snap, templates):
    scope = g4.system_and_tools("S.", tool_schemas, templates[E4B], "scope")
    full = g4.system_and_tools("S.", tool_schemas, templates[E4B], "full")
    code = f"{Q}{snap.countries[0]}{Q}"
    assert code not in scope
    assert full.count(code) == sum(json.dumps(t["parameters"]).count(f'"{snap.countries[0]}"') for t in tool_schemas)
    for t in tool_schemas:
        assert f"<|tool>declaration:{t['name']}{{" in scope
        for k in t["parameters"]["properties"]:
            assert f"{k}:{{" in scope, (t["name"], k)
    assert "comment" not in scope and "$ref" not in scope and "decimal string" in scope


def test_unknown_schema_keyword_is_refused():
    with pytest.raises(g4.TemplateRefusal, match="patternProperties"):
        g4.declaration({"type": "object", "patternProperties": {}})


def test_template_with_other_bytes_is_refused(tmp_path):
    shutil.copytree(TEMPLATES, tmp_path / "t")
    p = tmp_path / "t" / E4B / "chat_template.jinja"
    p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(g4.TemplateFileError, match="sha256"):
        g4.load_templates(tmp_path / "t")


def test_fixture_templates_are_the_pinned_files():
    for key in KEYS:
        for name in ("chat_template.jinja", "tokenizer_config.json"):
            g4.read_pinned(TEMPLATES, key, name)


@pytest.fixture(scope="module")
def native(guard, tmp_path_factory):
    out = tmp_path_factory.mktemp("native-a")
    res = build(MANIFEST, out, seed=SEED, n_train=N_TRAIN, n_dev=N_DEV, guard=guard, vdem_manifest=VDEM_MANIFEST,
                formats=("json-tools/1", g4.FORMAT), templates_dir=TEMPLATES)
    return out, res


def test_native_build_writes_one_file_per_split_and_rebuilds_byte_identically(native, built, guard, tmp_path):
    out, res = native
    assert res["native_identical"] is True
    for name in SPLITS:
        rows = [json.loads(x) for x in (out / f"{name}.{g4.FORMAT}.jsonl").read_text(encoding="utf-8").splitlines()]
        neutral = [json.loads(x) for x in (out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [r["id"] for r in rows] == [it["id"] for it in neutral]
        assert all(r["models"] == KEYS and set(r["template_sha256"]) == set(KEYS) for r in rows)
        assert all(not (out / f"{name}.{g4.FORMAT}.{k}.jsonl").exists() for k in KEYS)
        prov = json.loads((out / f"{name}.{g4.FORMAT}.jsonl.provenance.json").read_text(encoding="utf-8"))
        assert prov["format"] == g4.FORMAT and set(prov["templates"]) == set(KEYS) and prov["tool_enums"] == "scope"
    # the neutral and json-tools/1 files do not move when gemma4-it is added
    for name in SPLITS:
        for suffix in (".jsonl", ".rendered.jsonl"):
            assert (out / (name + suffix)).read_bytes() == (built[0] / (name + suffix)).read_bytes()
    build(MANIFEST, tmp_path, seed=SEED, n_train=N_TRAIN, n_dev=N_DEV, guard=guard, vdem_manifest=VDEM_MANIFEST,
          formats=("json-tools/1", g4.FORMAT), templates_dir=TEMPLATES)
    for name in sorted(p.name for p in out.iterdir()):
        assert (out / name).read_bytes() == (tmp_path / name).read_bytes(), name


def test_native_build_without_templates_names_the_make_target(guard, tmp_path):
    with pytest.raises(BuildError, match="make templates"):
        build(MANIFEST, tmp_path / "o", seed=SEED, n_train=10, n_dev=2, guard=guard,
              formats=(g4.FORMAT,), templates_dir=tmp_path / "none")


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_fetch_templates_writes_only_pinned_bytes(tmp_path):
    m = g4.manifest()
    bodies = {}
    for model in m["models"]:
        for f in model["files"]:
            src = TEMPLATES / model["key"] / f["path"]
            bodies[f["url"]] = src.read_bytes() if src.is_file() else b"not the tokenizer"
    fetcher = Fetcher(min_interval=0, retries=1, opener=lambda req, timeout=None: _Resp(bodies[req.full_url]),
                      sleep=lambda s: None)
    bad = tf.templates(g4.MANIFEST, tmp_path, fetcher, out=io.StringIO())
    assert bad == len(m["models"])
    for model in m["models"]:
        assert (tmp_path / model["key"] / "chat_template.jinja").read_bytes() == \
            (TEMPLATES / model["key"] / "chat_template.jinja").read_bytes()
        assert not (tmp_path / model["key"] / "tokenizer.json").exists()


def _tokenizers():
    missing = [k for k in KEYS if not (OUT_TEMPLATES / k / "tokenizer.json").is_file()]
    if missing:
        pytest.skip(f"Gemma 4 instruct tokenizer absent for {', '.join(missing)} in {OUT_TEMPLATES} "
                    "(run `make templates`)")
    try:
        import tokenizers  # noqa: F401
    except ImportError:
        pytest.skip("the tokenizers package is not installed")
    return {k: g4.load_tokenizer(OUT_TEMPLATES, k) for k in KEYS}


def test_markers_are_single_tokens_and_span_counts_are_consistent(items, tool_schemas, templates):
    tks = _tokenizers()
    tools = g4.tool_list(tool_schemas)
    rows = [g4.render(it, tool_schemas, templates[E4B], tools) for it in items[:40]]
    for key, tk in tks.items():
        for marker in ("<bos>", "<|turn>", "<turn|>", "<|tool_call>", "<tool_call|>", "<|tool_response>",
                       "<tool_response|>", "<|tool>", "<tool|>", Q):
            assert len(tk.encode(marker, add_special_tokens=False).ids) == 1, (key, marker)
        for r, c in zip(rows, g4.token_counts(tk, rows)):
            enc = tk.encode(r["text"], add_special_tokens=False)
            inside = sum(any(a <= s < b for a, b in r["assistant_spans"]) for s, _ in enc.offsets)
            assert c == {"total": len(enc.ids), "assistant": inside} and 0 < inside < len(enc.ids)
            last = enc.tokens[-2]
            assert last == "<turn|>", (key, last)


def test_native_template_dir_is_gitignored():
    ignore = (Path(__file__).resolve().parent.parent / ".gitignore").read_text(encoding="utf-8").split()
    assert "out/" in ignore
    assert re.fullmatch(r"out/gemma4-it", str(g4.DEFAULT_DIR.relative_to(g4.HERE)))
