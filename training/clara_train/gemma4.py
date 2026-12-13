"""Neutral trajectory -> Gemma 4 instruct text, rendered by the model's own chat template (`gemma4-it`).

The governance jobs fine-tune `google/gemma-4-E4B-it` and `google/gemma-4-12B-it`, pinned with their
`chat_template.jinja`, `tokenizer_config.json` and `tokenizer.json` in `sources/gemma4_it.json`; `make templates`
puts them in out/gemma4-it/<key>/. An instruct model already reads its own tool format, so the item is mapped onto
the template's message shapes and the template does the rendering:

- tools: `{"type": "function", "function": {name, description[, parameters]}}` in one of two styles (`DECLS`).
  `signature`, which the build writes, gives no parameters: the description is the tool's arguments as the
  one-line signature json-tools/1 uses, `(country, series, year): One snapshot value.`, with the scope codes and
  years bare. `schema` gives the parameters reduced to the subset the template renders (`declaration`), every
  argument with its name, type, enum, nullability and required set, a description only where name and type leave
  the meaning open (`ARG_DESC`). Either way the tool set, argument names and types are those of `tools.schemas`,
  and what the declarations leave out is said once, in a line appended to the system content (`Declarations.note`):
  the decimal strings of the core's numbers and, with `enums="scope"`, the country and series codes of the system
  prompt's Countries and Series lists instead of every enum in every tool. The template's per-property rendering
  costs about twice a signature: on the shipped scope the E4B-it system turn is 993 tokens as signatures, 1,611 as
  schemas, against 2,053 before either was trimmed (`enums="full"`: 2,758 and 4,122);
- assistant tool calls: OpenAI-shaped `tool_calls` with the arguments as a mapping;
- tool results: the template's native `tool_responses` on the calling assistant message, `{name, response}` with
  the result as a mapping (`render.model_view`, so no proof material). A role `tool` message with a mapping as
  content is not usable: Jinja's `sequence` test is true for a dict, so the template reads it as content parts;
- final answer: assistant `content`.

The template runs in Jinja's immutable sandbox with the options transformers uses (`trim_blocks`, `lstrip_blocks`,
`loopcontrols`, `raise_exception`), `add_generation_prompt` false, thinking off.

`assistant_spans` are the characters the loss trains on, as half-open [start, end) offsets into `text`: every
`<|tool_call>...<tool_call|>` run plus the `<|tool_response>` that ends it (the model emits that marker to hand over
to the tool; it is eos id 50 in both generation_config.json), and every final answer plus its `<turn|>` (eos id
106). Everything else, the tool's `response:...<tool_response|>` blocks included, is context. An item whose call
does not parse back from the rendered text to the same name and arguments, or whose answer the template alters,
is refused.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

from .render import NUMBER_REF, PROMPT_ENUM, PROMPT_OMIT, model_view, scope_aliases, type_sig

FORMAT = "gemma4-it"
HERE = Path(__file__).resolve().parent.parent
MANIFEST = HERE / "sources" / "gemma4_it.json"
DEFAULT_DIR = HERE / "out" / "gemma4-it"

CALL_OPEN, CALL_CLOSE = "<|tool_call>", "<tool_call|>"
RESP_OPEN, RESP_CLOSE = "<|tool_response>", "<tool_response|>"
MODEL_HEAD, TURN_END = "<|turn>model\n", "<turn|>"
DQ = '<|"|>'
NAME_RE = re.compile(r"\w+")
NUM_RE = re.compile(r"-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?")
KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class TemplateRefusal(Exception):
    """An item the native template cannot carry faithfully."""


class TemplateFileError(Exception):
    """A template, tokenizer config or tokenizer whose bytes are not the pinned ones."""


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


@dataclass(frozen=True)
class Template:
    key: str
    sha256: str
    bos_token: str
    eos_token: str
    compiled: jinja2.Template

    @classmethod
    def load(cls, directory: Path, key: str) -> "Template":
        src = read_pinned(directory, key, "chat_template.jinja")
        cfg = json.loads(read_pinned(directory, key, "tokenizer_config.json"))
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=[jinja2.ext.loopcontrols])
        env.globals["raise_exception"] = _raise
        return cls(key, hashlib.sha256(src).hexdigest(), cfg["bos_token"], cfg["eos_token"],
                   env.from_string(src.decode("utf-8")))

    def render(self, messages: list[dict], tools: list[dict] | None, add_generation_prompt: bool = False) -> str:
        return self.compiled.render(messages=messages, tools=tools or None, add_generation_prompt=add_generation_prompt,
                                    enable_thinking=False, bos_token=self.bos_token, eos_token=self.eos_token)


def load_templates(directory: Path = DEFAULT_DIR) -> list[Template]:
    return [Template.load(directory, k) for k in model_keys()]


def absent_reason(directory: Path = DEFAULT_DIR, name: str = "chat_template.jinja") -> str | None:
    missing = [k for k in model_keys() if not (Path(directory) / k / name).is_file()]
    return f"{', '.join(f'{directory}/{k}/{name}' for k in missing)} absent (run `make templates`)" if missing else None


# --- tool declarations -------------------------------------------------------------------------------------------

# Keywords the template prints for a property (description, type, enum, items, properties, required, nullable) and
# the ones `declaration` folds into a description or drops because the validator enforces them.
KNOWN = frozenset({"type", "description", "enum", "properties", "required", "items", "additionalProperties",
                   "uniqueItems", "minItems", "maxItems", "minLength", "maxLength", "$ref", "oneOf", "anyOf",
                   "$schema", "$id", "title", "$defs"})


def _join(*parts) -> str | None:
    s = "; ".join(p for p in parts if p)
    return s or None


ENUMS = ("scope", "full")
# Argument descriptions the declarations keep, by property name: only where the name, type and enum leave the
# meaning open. Every other schema description is dropped; the validator still enforces what it states.
ARG_DESC = {"budget_sweep": "budgets for the trade-off table",
            "kind": "binary: go/no-go project, cost is its fixed cost"}
ALIAS_NOTE = {"ISO3": "country and countries take ISO3 codes from Countries", "series": "series a code from Series"}
NOTE_HEAD = "Arguments: "


class Declarations(list):
    """Tool declarations plus `note`, the line the system turn carries for what they leave out."""

    def __init__(self, decls, note: str = ""):
        super().__init__(decls)
        self.note = note


def _is_number(schema: dict) -> bool:
    return schema.get("$ref") == NUMBER_REF or any(_is_number(a) for a in schema.get("oneOf", ())) or \
        (schema.get("type") == "array" and _is_number(schema.get("items", {})))


def number_args(schema: dict, out: list | None = None) -> list[str]:
    """Property names, in first-seen order, whose values are the core's decimal strings (or arrays of them)."""
    out = [] if out is None else out
    for k, v in schema.get("properties", {}).items():
        if _is_number(v) and k not in out:
            out.append(k)
        number_args(v, out)
        number_args(v.get("items", {}), out)
    return out


def arg_note(tool_schemas: list[dict], aliases: dict) -> str:
    """The system-turn line for the declarations' omissions; empty when nothing was left out."""
    parts = [ALIAS_NOTE[a] for a in ("ISO3", "series") if a in aliases.values()]
    nums = []
    for t in tool_schemas:
        number_args(t["parameters"], nums)
    if nums:
        parts.append(", ".join(nums) + " are decimal strings, e.g. 12.5 or 3/4")
    return NOTE_HEAD + "; ".join(parts) + "." if parts else ""


def _bounds(lo, hi) -> str | None:
    if lo is not None and hi is not None:
        return f"{lo} to {hi} items"
    if hi is not None:
        return f"at most {hi} items"
    return f"at least {lo} items" if lo is not None and lo > 1 else None


def declaration(schema: dict, key: str | None = None, aliases: dict | None = None) -> dict:
    """A JSON schema reduced to what the Gemma 4 template renders. Unknown keywords raise, so a schema change is
    seen here rather than silently dropped. `aliases` maps a scope enum to the name the system prompt lists it
    under."""
    aliases = aliases or {}
    unknown = set(schema) - KNOWN
    if unknown:
        raise TemplateRefusal(f"schema keyword(s) {sorted(unknown)} at {key!r} have no Gemma 4 declaration")
    desc = ARG_DESC.get(key)
    if schema.get("$ref") == NUMBER_REF:
        return _clean({"type": "string", "description": desc})
    if "$ref" in schema:
        raise TemplateRefusal(f"unresolved $ref {schema['$ref']} at {key!r}")
    if "oneOf" in schema:
        alts = [a for a in schema["oneOf"] if a.get("type") != "null"]
        if len(alts) != 1:
            raise TemplateRefusal(f"oneOf with {len(alts)} non-null alternatives at {key!r}")
        d = declaration(alts[0], key, aliases)
        if len(alts) < len(schema["oneOf"]):
            d["nullable"] = True
        return d
    if "enum" in schema and tuple(schema["enum"]) in aliases:
        return {"type": "string"}
    if "enum" in schema:
        values = list(PROMPT_ENUM.get(key, schema["enum"]))
        return _clean({"type": schema.get("type", "string"), "description": desc, "enum": values})
    t = schema.get("type")
    if t == "object":
        props = {k: declaration(v, k, aliases) for k, v in schema.get("properties", {}).items() if k not in PROMPT_OMIT}
        req = [r for r in schema.get("required") or () if r not in PROMPT_OMIT]
        either = schema.get("anyOf")
        if either:
            if not all(set(a) == {"required"} for a in either):
                raise TemplateRefusal(f"anyOf other than alternative required sets at {key!r}")
            desc = _join(desc, "at least one of: " + ", ".join("+".join(a["required"]) for a in either))
        return _clean({"type": "object", "description": desc, "properties": props, "required": req})
    if t == "array":
        return _clean({"type": "array", "description": _join(desc, _bounds(schema.get("minItems"),
                                                                            schema.get("maxItems"))),
                       "items": declaration(schema.get("items", {}), None, aliases)})
    return _clean({"type": t, "description": desc})


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if v not in (None, [], {})}


# --- signature declarations --------------------------------------------------------------------------------------

DECLS = ("signature", "schema")
# Arguments written as their bare name, with the type said once in the note: the scope codes, and the years.
BARE = {"country": "ISO3", "countries": "ISO3", "series": "series", "year": "int", "from_year": "int",
        "to_year": "int"}
SIG_NOTE = {"?": "? optional", "codes": "country(ies), series: codes above", "ISO3": "country(ies): codes above",
            "series": "series: codes above", "int": "years int", "num": "num: decimal string (12.5, 3/4)"}


def _bare(name: str, schema: dict, aliases: dict) -> str | None:
    """The note's kind for an argument written bare, or None when its schema is not the one the note states."""
    kind = BARE.get(name)
    if kind == "int":
        return kind if schema == {"type": "integer"} else None
    target = schema.get("items", {}) if name == "countries" else schema
    if name == "countries" and schema.get("type") != "array":
        return None
    return kind if kind and aliases.get(tuple(target.get("enum") or ())) == kind else None


def signature(tool: dict, aliases: dict, used: set) -> str:
    """`(arg, arg?: type, ...): purpose`, the json-tools/1 signature with the arguments of BARE written bare (a
    bounded list of codes as `countries[2..5]`); `used` collects the conventions the note must state."""
    p = tool["parameters"]
    req = set(p.get("required") or ())
    args = []
    for k, v in p["properties"].items():
        if k in PROMPT_OMIT:
            continue
        opt = "" if k in req else "?"
        kind = _bare(k, v, aliases)
        lo, hi = v.get("minItems"), v.get("maxItems")
        if kind and (lo is None) == (hi is None):
            used.add(kind)
            args.append(k + opt + (f"[{lo}..{hi}]" if lo is not None else ""))
        else:
            t = type_sig(v, aliases, k)
            if "num" in re.findall(r"\w+", t):
                used.add("num")
            if "?:" in t:
                used.add("?")
            args.append(f"{k}{opt}: {t}")
        if opt:
            used.add("?")
    return f"({', '.join(args)}): {tool['description']}"


def sig_note(used: set) -> str:
    """The line for the conventions `signature` used; a list length `[m..n]` reads as written."""
    if {"ISO3", "series"} <= used:
        used = (used - {"ISO3", "series"}) | {"codes"}
    parts = [SIG_NOTE[k] for k in ("?", "codes", "ISO3", "series", "int", "num") if k in used]
    return NOTE_HEAD + "; ".join(parts) + "." if parts else ""


def tool_list(tool_schemas: list[dict], enums: str = "scope", decls: str = "schema") -> Declarations:
    """The native declarations. `schema` gives the template a parameters schema to render, the template's own
    form; `signature` (what the build writes, `--native-decls`) puts each tool's arguments in its description as
    the one-line signature json-tools/1 uses, about 600 tokens less on the shipped scope. Both say what they leave
    out in `note`."""
    if enums not in ENUMS:
        raise ValueError(f"enums must be one of {ENUMS}, not {enums!r}")
    if decls not in DECLS:
        raise ValueError(f"decls must be one of {DECLS}, not {decls!r}")
    aliases = scope_aliases(tool_schemas) if enums == "scope" else {}
    if decls == "schema":
        return Declarations([{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                               "parameters": declaration(t["parameters"],
                                                                                         aliases=aliases)}}
                             for t in tool_schemas], arg_note(tool_schemas, aliases))
    used: set = set()
    out = [{"type": "function", "function": {"name": t["name"], "description": signature(t, aliases, used)}}
           for t in tool_schemas]
    return Declarations(out, sig_note(used))


def _note(tools) -> str:
    return getattr(tools, "note", "")


def system_content(system: str, note: str) -> str:
    return f"{system}\n{note}" if note else system


# --- messages ----------------------------------------------------------------------------------------------------

def chat_messages(item: dict, note: str = "") -> list[dict]:
    """The item's neutral messages in the template's shapes (module docstring); `note` ends the system content."""
    msgs, i, src = [], 0, item["messages"]
    while i < len(src):
        m = src[i]
        if m["role"] == "system":
            msgs.append({"role": "system", "content": system_content(m["content"], note)})
        elif m["role"] == "user":
            msgs.append({"role": m["role"], "content": m["content"]})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            if m.get("content"):
                raise TemplateRefusal(f"{item['id']}: assistant text beside tool calls")
            calls = m["tool_calls"]
            results = src[i + 1:i + 1 + len(calls)]
            if [r.get("role") for r in results] != ["tool"] * len(calls) or \
                    [r["tool_call_id"] for r in results] != [c["id"] for c in calls]:
                raise TemplateRefusal(f"{item['id']}: tool results do not follow their calls in order")
            msgs.append({"role": "assistant", "content": "",
                         "tool_calls": [{"id": c["id"], "type": "function",
                                         "function": {"name": c["name"], "arguments": c["arguments"]}}
                                        for c in calls],
                         "tool_responses": [{"name": r["name"], "response": model_view(json.loads(r["content"]))}
                                            for r in results]})
            i += len(calls)
        elif m["role"] == "assistant":
            msgs.append({"role": "assistant", "content": m["content"]})
        else:
            raise TemplateRefusal(f"{item['id']}: unexpected {m['role']} message at {i}")
        i += 1
    return msgs


# --- parsing a call back -----------------------------------------------------------------------------------------

def _value(s: str, i: int):
    if s.startswith(DQ, i):
        j = s.find(DQ, i + len(DQ))
        if j < 0:
            raise ValueError(f"unterminated string at {i}")
        return s[i + len(DQ):j], j + len(DQ)
    if s.startswith("{", i):
        return _object(s, i)
    if s.startswith("[", i):
        out, i = [], i + 1
        if s.startswith("]", i):
            return out, i + 1
        while True:
            v, i = _value(s, i)
            out.append(v)
            if s.startswith(",", i):
                i += 1
            elif s.startswith("]", i):
                return out, i + 1
            else:
                raise ValueError(f"expected , or ] at {i}")
    for lit, v in (("true", True), ("false", False), ("null", None)):
        if s.startswith(lit, i):
            return v, i + len(lit)
    m = NUM_RE.match(s, i)
    if not m:
        raise ValueError(f"no value at {i}")
    text = m.group(0)
    return (float(text) if m.group(1) or m.group(2) else int(text)), m.end()


def _object(s: str, i: int):
    out, i = {}, i + 1
    if s.startswith("}", i):
        return out, i + 1
    while True:
        m = KEY_RE.match(s, i)
        if not m or not s.startswith(":", m.end()):
            raise ValueError(f"expected key: at {i}")
        if m.group(0) in out:
            raise ValueError(f"duplicate key {m.group(0)!r}")
        v, i = _value(s, m.end() + 1)
        out[m.group(0)] = v
        if s.startswith(",", i):
            i += 1
        elif s.startswith("}", i):
            return out, i + 1
        else:
            raise ValueError(f"expected , or }} at {i}")


def parse_call(text: str, i: int) -> tuple[str, dict, int]:
    """`<|tool_call>call:NAME{...}<tool_call|>` at `i` -> (name, arguments, end)."""
    head = CALL_OPEN + "call:"
    if not text.startswith(head, i):
        raise ValueError(f"no tool call at {i}")
    m = NAME_RE.match(text, i + len(head))
    if not m:
        raise ValueError(f"no tool name at {i}")
    args, j = _object(text, m.end()) if text.startswith("{", m.end()) else (None, m.end())
    if args is None or not text.startswith(CALL_CLOSE, j):
        raise ValueError(f"tool call at {i} not closed")
    return m.group(0), args, j + len(CALL_CLOSE)


def _typed(x) -> str:
    return json.dumps(x, sort_keys=True, ensure_ascii=False)


# --- rendering ---------------------------------------------------------------------------------------------------

def render(item: dict, tool_schemas: list[dict], template: Template, tools: list[dict] | None = None) -> dict:
    """`{text, assistant_spans}` for one item, or TemplateRefusal."""
    tools = tool_list(tool_schemas) if tools is None else tools
    msgs = chat_messages(item, _note(tools))
    text = template.render(msgs, tools)
    return {"text": text, "assistant_spans": spans(item, msgs, text)}


def spans(item: dict, msgs: list[dict], text: str) -> list[list[int]]:
    """Walk `text` through the item's assistant steps; every step must sit where the template puts it."""
    out, pos, after_tool = [], 0, False
    for m in msgs:
        if m["role"] != "assistant":
            after_tool = False
            continue
        if after_tool:
            start = pos
        else:
            h = text.find(MODEL_HEAD, pos)
            if h < 0:
                raise TemplateRefusal(f"{item['id']}: no model turn after offset {pos}")
            start = h + len(MODEL_HEAD)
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
            if not text.startswith(RESP_OPEN, j):
                raise TemplateRefusal(f"{item['id']}: calls not followed by {RESP_OPEN}")
            out.append([start, j + len(RESP_OPEN)])
            k = j + len(RESP_OPEN)
            for n, r in enumerate(m["tool_responses"]):
                if n and not text.startswith(RESP_OPEN, k):
                    raise TemplateRefusal(f"{item['id']}: tool response {n} missing")
                k += len(RESP_OPEN) if n else 0
                if not text.startswith(f"response:{r['name']}{{", k):
                    raise TemplateRefusal(f"{item['id']}: tool response {n} is not response:{r['name']}")
                e = text.find(RESP_CLOSE, k)
                if e < 0:
                    raise TemplateRefusal(f"{item['id']}: tool response {n} not closed")
                k = e + len(RESP_CLOSE)
            pos, after_tool = k, True
        else:
            content = m["content"]
            if not text.startswith(content + TURN_END, start):
                raise TemplateRefusal(f"{item['id']}: the template alters the final answer")
            out.append([start, start + len(content) + len(TURN_END)])
            pos, after_tool = start + len(content) + len(TURN_END), False
    if not out:
        raise TemplateRefusal(f"{item['id']}: no assistant turn")
    return out


def generation_drift(item: dict, tool_schemas: list[dict], template: Template,
                     enums: str = "scope", decls: str = "schema") -> list[tuple[int, str]]:
    """Generation points where the inference prompt (messages so far, `add_generation_prompt`) is not the training
    text up to the span: (span index, the prompt's extra suffix). Gemma 4 12B adds an empty thought channel after a
    user turn; E4B adds nothing."""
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


def system_and_tools(system: str, tool_schemas: list[dict], template: Template, enums: str = "scope",
                     decls: str = "schema") -> str:
    """The system turn with the native tool declarations, as the template writes it."""
    tools = tool_list(tool_schemas, enums, decls)
    return template.render([{"role": "system", "content": system_content(system, tools.note)}], tools)


# --- tokens ------------------------------------------------------------------------------------------------------

def load_tokenizer(directory: Path, key: str):
    """The model's tokenizer, or None when absent or the tokenizers package is missing. Wrong bytes raise."""
    p = Path(directory) / key / "tokenizer.json"
    if not p.is_file():
        return None
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    return Tokenizer.from_str(read_pinned(directory, key, "tokenizer.json").decode("utf-8"))


def token_counts(tk, rows: list[dict], batch: int = 128) -> list[dict]:
    """Per row: all tokens of `text` and the tokens that start inside an assistant span."""
    out = []
    for s in range(0, len(rows), batch):
        chunk = rows[s:s + batch]
        for r, enc in zip(chunk, tk.encode_batch([r["text"] for r in chunk], add_special_tokens=False)):
            sp = r["assistant_spans"]
            k, trained = 0, 0
            for a, _ in enc.offsets:
                while k < len(sp) and a >= sp[k][1]:
                    k += 1
                if k < len(sp) and sp[k][0] <= a:
                    trained += 1
            out.append({"total": len(enc.ids), "assistant": trained})
    return out
