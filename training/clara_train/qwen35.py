"""Neutral trajectory -> Qwen3.5 instruct text, rendered by the model's own chat template (`qwen35-it`).

The governance recipe can fine-tune `Qwen/Qwen3.5-9B` beside Gemma. The chat template, tokenizer config and
tokenizer are pinned in `sources/qwen35.json`; `make templates` puts them in out/qwen35/<key>/. An instruct model
already reads its own tool format, so the item is mapped onto the template's message shapes and the template does
the rendering. The template itself (not the Qwen2/Qwen3 habit of a JSON object inside `<tool_call>`) is:

- tools: the same declarations as `gemma4.tool_list` (`DECLS` `signature` or `schema`, `enums` `scope` or `full`,
  the same `Declarations.note` for what they leave out). The template prints each one with `tojson` inside a system
  tool block, then the system content, so the note is appended to that content;
- assistant tool calls: OpenAI-shaped `tool_calls` whose arguments are a mapping. The template writes one
  `<tool_call>` / `<function=name>` / `<parameter=k>` / value / `</parameter>` / `</function>` / `</tool_call>`
  block per call, a container value as JSON and anything else with Jinja's string filter (so `2019` stays
  `2019`, `COL` stays `COL`, `True` stays `True`);
- tool results: a role `tool` message. A mapping is not usable as content: `render_content` raises on it, so the
  result is the `model_view` JSON string. Consecutive tool messages are wrapped in one user turn as
  `<tool_response>` blocks;
- final answer: assistant `content`.

The template runs in Jinja's immutable sandbox with the options transformers 5.19 uses (`trim_blocks`,
`lstrip_blocks`, `loopcontrols`, `raise_exception`) and that version's `tojson` (``json.dumps``, ``ensure_ascii``
false, keys in insertion order, no HTML escaping). Jinja's own `tojson` would sort keys and escape `<`.

Thinking is off. `enable_thinking` is read only under `add_generation_prompt`: false closes an empty think block
(`<think>`, a blank line, `</think>`, a blank line) after `<|im_start|>assistant`; true, or leaving it unset,
writes `<think>` and leaves the block open. A stored assistant turn after the last user message always gets
`<think>`, then `reasoning_content`, then `</think>`. No reasoning is set, so the stored turn is that same empty
closed block. The inference prompt is therefore the training text up to the span (`generation_drift` is empty).
The empty think is context.

`assistant_spans` are the characters the loss trains on, as half-open [start, end) offsets into `text`: every
`<tool_call>... </tool_call>` run plus the `<|im_end|>` that ends the turn (the model emits that token to hand
over; the tool result is the next user turn), and every final answer plus its `<|im_end|>`. The repo at this
revision has no `generation_config.json` (resolve URL 404, absent from the tree). The token the template writes
is `tokenizer_config.json`'s `eos_token`, `<|im_end|>`, added-token id 248046. `config.json`'s
`text_config.eos_token_id` is 248044, which the same decoder maps to `<|endoftext|>`, and the template does not
write it. Everything else, the empty think and the `<tool_response>` bodies included, is context. An item whose
call does not parse back to the same name and arguments (a bool or null, a string that is itself valid JSON, a
key the `<parameter=name>` syntax cannot carry), or whose answer the template trims or splits on `</think>`, is
refused.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

from . import gemma4 as g4
from .render import model_view

FORMAT = "qwen35-it"
HERE = Path(__file__).resolve().parent.parent
MANIFEST = HERE / "sources" / "qwen35.json"
DEFAULT_DIR = HERE / "out" / "qwen35"

TURN_OPEN = "<|im_start|>assistant\n"
# Where every training row's user turn starts. The template refuses a render with no user query.
USER_TURN = "<|im_start|>user"
# What `enable_thinking=False` writes, and what a stored turn with no reasoning_content writes.
EMPTY_THINK = "<think>\n\n</think>\n\n"
TURN_END = "<|im_end|>"
NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CALL_HEAD = "<tool_call>\n<function="
_CALL_TAIL = "</function>\n</tool_call>"
_PARAM_END = "\n</parameter>\n"


class TemplateRefusal(Exception):
    """An item the native template cannot carry faithfully."""


class TemplateFileError(Exception):
    """A template or tokenizer config whose bytes are not the pinned ones."""


def manifest(path: Path = MANIFEST) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def model_keys(path: Path = MANIFEST) -> list[str]:
    return [m["key"] for m in manifest(path)["models"]]


def pinned(key: str, name: str, path: Path = MANIFEST) -> dict:
    model = next(m for m in manifest(path)["models"] if m["key"] == key)
    return next(f for f in model["files"] if f["path"] == name)


def read_pinned(directory: Path, key: str, name: str) -> bytes:
    """A pinned file's bytes from `directory/key/name`; a mismatched sha256 is an error, never a fallback."""
    p = Path(directory) / key / name
    data = p.read_bytes()
    want = pinned(key, name)["sha256"]
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise TemplateFileError(f"{p}: sha256 {got}, pinned {want}")
    return data


def _raise(message):
    raise jinja2.exceptions.TemplateError(message)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    """transformers 5.19's filter. Jinja's own `tojson` would sort keys and HTML-escape."""
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


@dataclass(frozen=True)
class Template:
    key: str
    sha256: str
    eos_token: str
    compiled: jinja2.Template

    @classmethod
    def load(cls, directory: Path, key: str) -> "Template":
        src = read_pinned(directory, key, "chat_template.jinja")
        cfg = json.loads(read_pinned(directory, key, "tokenizer_config.json"))
        if cfg.get("eos_token") != TURN_END:
            raise TemplateFileError(f"{key}: eos_token {cfg.get('eos_token')!r}, template writes {TURN_END}")
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=[jinja2.ext.loopcontrols])
        env.filters["tojson"] = _tojson
        env.globals["raise_exception"] = _raise
        return cls(key, hashlib.sha256(src).hexdigest(), cfg["eos_token"], env.from_string(src.decode("utf-8")))

    def render(self, messages: list[dict], tools: list[dict] | None, add_generation_prompt: bool = False) -> str:
        return self.compiled.render(messages=messages, tools=tools or None,
                                    add_generation_prompt=add_generation_prompt, enable_thinking=False)


def load_templates(directory: Path = DEFAULT_DIR) -> list[Template]:
    return [Template.load(directory, k) for k in model_keys()]


def absent_reason(directory: Path = DEFAULT_DIR, name: str = "chat_template.jinja") -> str | None:
    """Why the pinned files cannot be loaded, or None. The build refuses with this text."""
    missing = [k for k in model_keys() if not (Path(directory) / k / name).is_file()]
    return f"{', '.join(f'{directory}/{k}/{name}' for k in missing)} absent (run `make templates`)" if missing else None


def system_and_tools(system: str, tool_schemas: list[dict], template: Template, enums: str = "scope",
                     decls: str = "schema") -> str:
    """The system-and-tools prefix of every training row.

    A system turn alone raises `No user query found in messages`, so a minimal user message is
    rendered with it and the text is cut at `<|im_start|>user`.
    """
    tools = tool_list(tool_schemas, enums, decls)
    text = template.render([{"role": "system", "content": system_content(system, tools.note)},
                            {"role": "user", "content": "."}], tools)
    at = text.find(USER_TURN)
    if at < 0:
        raise TemplateRefusal("system turn rendered without a user query to cut")
    return text[:at]


def load_tokenizer(directory: Path, key: str):
    """The model's tokenizer, or None when `tokenizer.json` or the tokenizers package is absent. Wrong bytes raise."""
    p = Path(directory) / key / "tokenizer.json"
    if not p.is_file():
        return None
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    return Tokenizer.from_str(read_pinned(directory, key, "tokenizer.json").decode("utf-8"))


def tool_list(tool_schemas: list[dict], enums: str = "scope", decls: str = "schema"):
    """`gemma4.tool_list`: the same `signature`/`schema` declarations, `scope`/`full` enums and arguments note."""
    try:
        return g4.tool_list(tool_schemas, enums, decls)
    except g4.TemplateRefusal as e:
        raise TemplateRefusal(str(e).replace("Gemma 4", "qwen35-it")) from None


def _note(tools) -> str:
    return getattr(tools, "note", "")


def system_content(system: str, note: str) -> str:
    return f"{system}\n{note}" if note else system


def _tool_text(message: dict) -> str:
    try:
        result = json.loads(message["content"])
    except json.JSONDecodeError as e:
        raise TemplateRefusal(f"tool result is not JSON ({e})") from None
    return json.dumps(model_view(result), ensure_ascii=False)


def chat_messages(item: dict, note: str = "") -> list[dict]:
    """The item's neutral messages in the template's shapes (module docstring); `note` ends the system content."""
    msgs, i, src = [], 0, item["messages"]
    while i < len(src):
        m = src[i]
        if m["role"] == "system":
            msgs.append({"role": "system", "content": system_content(m["content"], note)})
        elif m["role"] == "user":
            msgs.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            if m.get("content"):
                raise TemplateRefusal(f"{item['id']}: assistant text beside tool calls")
            calls = m["tool_calls"]
            results = src[i + 1:i + 1 + len(calls)]
            if [r.get("role") for r in results] != ["tool"] * len(calls) or \
                    [r["tool_call_id"] for r in results] != [c["id"] for c in calls]:
                raise TemplateRefusal(f"{item['id']}: tool results do not follow their calls in order")
            for c in calls:
                if not isinstance(c.get("arguments"), dict):
                    raise TemplateRefusal(f"{item['id']}: call {c['id']} arguments are not a mapping")
            msgs.append({"role": "assistant", "content": "",
                         "tool_calls": [{"id": c["id"], "type": "function",
                                         "function": {"name": c["name"], "arguments": c["arguments"]}}
                                        for c in calls]})
            msgs.extend({"role": "tool", "content": _tool_text(r)} for r in results)
            i += len(calls)
        elif m["role"] == "assistant":
            msgs.append({"role": "assistant", "content": m["content"]})
        else:
            raise TemplateRefusal(f"{item['id']}: unexpected {m['role']} message at {i}")
        i += 1
    return msgs


def _recover(text: str):
    """The template's value, back as JSON when the text is JSON and as a string otherwise."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def parse_call(text: str, i: int) -> tuple[str, dict, int]:
    """`<tool_call><function=name><parameter=k>value</parameter>...</function></tool_call>` at `i`.

    A newline before the call is the separator the template writes between two calls of one turn.
    """
    if text.startswith("\n" + _CALL_HEAD, i):
        i += 1
    if not text.startswith(_CALL_HEAD, i):
        raise ValueError(f"no tool call at {i}")
    m = NAME_RE.match(text, i + len(_CALL_HEAD))
    if not m or not text.startswith(">\n", m.end()):
        raise ValueError(f"no tool name at {i}")
    args, k = {}, m.end() + 2
    while not text.startswith(_CALL_TAIL, k):
        if not text.startswith("<parameter=", k):
            raise ValueError(f"expected parameter at {k}")
        mk = NAME_RE.match(text, k + len("<parameter="))
        if not mk or not text.startswith(">\n", mk.end()):
            raise ValueError(f"expected parameter name at {k}")
        key = mk.group(0)
        if key in args:
            raise ValueError(f"duplicate key {key!r}")
        vend = text.find(_PARAM_END, mk.end() + 2)
        if vend < 0:
            raise ValueError(f"parameter {key} not closed")
        args[key] = _recover(text[mk.end() + 2:vend])
        k = vend + len(_PARAM_END)
    return m.group(0), args, k + len(_CALL_TAIL)


def _typed(x) -> str:
    return json.dumps(x, sort_keys=True, ensure_ascii=False)


def render(item: dict, tool_schemas: list[dict], template: Template, tools: list[dict] | None = None) -> dict:
    """`{text, assistant_spans}` for one item, or TemplateRefusal."""
    tools = tool_list(tool_schemas) if tools is None else tools
    msgs = chat_messages(item, _note(tools))
    text = template.render(msgs, tools)
    return {"text": text, "assistant_spans": spans(item, msgs, text)}


def spans(item: dict, msgs: list[dict], text: str) -> list[list[int]]:
    """Walk `text` through the item's assistant steps; every step must sit where the template puts it."""
    out, pos = [], 0
    head = TURN_OPEN + EMPTY_THINK
    for m in msgs:
        if m["role"] != "assistant":
            continue
        h = text.find(head, pos)
        if h < 0:
            raise TemplateRefusal(f"{item['id']}: no assistant turn after offset {pos}")
        start = h + len(head)
        if m.get("tool_calls"):
            j = start
            for c in m["tool_calls"]:
                try:
                    name, args, j = parse_call(text, j)
                except ValueError as e:
                    raise TemplateRefusal(f"{item['id']}: call {c['id']} does not parse back ({e})") from None
                f = c["function"]
                if name != f["name"] or _typed(args) != _typed(f["arguments"]):
                    raise TemplateRefusal(f"{item['id']}: call {c['id']} does not survive the template: "
                                          f"{_typed(f['arguments'])} rendered as {_typed(args)}")
            if not text.startswith(TURN_END, j):
                raise TemplateRefusal(f"{item['id']}: calls not followed by {TURN_END}")
            out.append([start, j + len(TURN_END)])
            pos = j + len(TURN_END)
        else:
            content = m["content"]
            if not text.startswith(content + TURN_END, start):
                raise TemplateRefusal(f"{item['id']}: the template alters the final answer")
            out.append([start, start + len(content) + len(TURN_END)])
            pos = start + len(content) + len(TURN_END)
    if not out:
        raise TemplateRefusal(f"{item['id']}: no assistant turn")
    return out


def generation_drift(item: dict, tool_schemas: list[dict], template: Template,
                     enums: str = "scope", decls: str = "schema") -> list[tuple[int, str]]:
    """Generation points where the inference prompt (messages so far, `add_generation_prompt`, thinking off) is
    not the training text up to the span: (span index, the prompt's extra suffix). With thinking off the empty
    think block is in both, so this is empty."""
    tools = tool_list(tool_schemas, enums, decls)
    msgs = chat_messages(item, tools.note)
    r = render(item, tool_schemas, template, tools)
    drift, n = [], 0
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        prompt = template.render(msgs[:i], tools, add_generation_prompt=True)
        head = r["text"][:r["assistant_spans"][n][0]]
        if prompt != head:
            drift.append((n, prompt[len(head):] if prompt.startswith(head) else prompt))
        n += 1
    return drift
