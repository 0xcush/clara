"""Neutral trajectory -> plain chat messages in a fixed JSON tool-call convention.

`google/gemma-4-12B` at revision 1a2c7729392586f5ecddae8807ee2ef741eabb9a ships no chat template: its
`tokenizer_config.json` (sha256 522a38334973725dba8f7c645195b19dda0c284f403f43273f77837679ba2eab, read 2026-11-07)
names tool-call special tokens but has no `chat_template` key, and the repo has no `chat_template.jinja` or
`chat_template.json` (both 404). With no template to follow, the format is ours (`clara.train.json-tools/1`):

- system: the system prompt, then `Tools (...)` and one line per tool, `name(arg: type, ...): purpose`, with the
  signature derived from the tool's JSON schema (scope enums shown as `ISO3` and `series`, listed in the prompt);
  the schemas themselves stay with the validator (`tools.json`);
- assistant tool call: one line, `{"tool_call":{"arguments":{...},"name":"..."}}` (canonical JSON);
- tool: one line, `{"tool_result":{"name":"...","result":{...}}}`, the result less its proof material
  (`model_view`: Merkle chunk, span and leaf hash, duplicate certificate hashes); the item keeps all of it;
- final assistant: the answer text, starting with `[answer]`, `[abstain: <reason>]` or `[clarify: <missing>]`.

A completion for the reward is the model's assistant turns joined by newlines: zero or more tool-call lines, then
the answer.
"""

import json

from clara_evals.canonical import dumps

ANSWER_TAGS = ("[answer]", "[abstain:", "[clarify:")


def tool_call_line(name: str, arguments: dict) -> str:
    return dumps({"tool_call": {"name": name, "arguments": arguments}})


# Proof material the item keeps for receipts and the model never quotes: a snapshot citation's Merkle chunk, span
# and leaf hash, the certificate hash repeated inside a core citation and at the top of a solve, and the core's
# input and output hashes. Every cited id and every value stays in the model's view.
VIEW_DROP = frozenset({"chunk", "span", "leaf_hash", "certificate_sha256", "input_sha256", "output_sha256"})


def model_view(obj):
    """A tool result as the model sees it: the canonical result less VIEW_DROP, at any depth."""
    if isinstance(obj, dict):
        return {k: model_view(v) for k, v in obj.items() if k not in VIEW_DROP}
    if isinstance(obj, list):
        return [model_view(v) for v in obj]
    return obj


def tool_result_line(name: str, result: dict) -> str:
    return dumps({"tool_result": {"name": name, "result": model_view(result)}})


FORMAT = "clara.train.json-tools/1"
NUMBER_REF = "#/$defs/number"
TOOLS_HEAD = "Tools (JSON arguments; num: decimal string; ?: optional):"
# Free-text annotation fields of the core schema: accepted by the validator, never needed to call the tool.
PROMPT_OMIT = frozenset({"comment"})
# Enums the prompt narrows to the version whose fields the signature lists (budget/0 has no kind or budget_sweep);
# the validator still accepts every value.
class _Narrowing(dict):
    """Property name -> narrowed values. `get(key, enum)` narrows only an enum that holds every narrowed value, so
    `schema_version` of another core schema (appraisal/0, fiscal/0) keeps its own value."""

    def get(self, key, default=None):
        narrowed = super().get(key)
        if narrowed is None or default is None or not set(narrowed) <= set(default):
            return default
        return narrowed


PROMPT_ENUM = _Narrowing({"schema_version": ("clara.core.lp.budget/1",)})


def scope_aliases(tool_schemas: list[dict]) -> dict[tuple, str]:
    """The country and series enums, named once in the prompt instead of in every signature."""
    out = {}
    for t in tool_schemas:
        props = t["parameters"]["properties"]
        for key, alias in (("country", "ISO3"), ("series", "series")):
            if "enum" in props.get(key, {}):
                out[tuple(props[key]["enum"])] = alias
    return out


def type_sig(schema: dict, aliases: dict[tuple, str], key: str | None = None) -> str:
    if schema.get("$ref") == NUMBER_REF:
        return "num"
    if "enum" in schema:
        values = PROMPT_ENUM.get(key, schema["enum"])
        return aliases.get(tuple(schema["enum"])) or "|".join(str(v) for v in values)
    if "oneOf" in schema:
        return "|".join(type_sig(s, aliases) for s in schema["oneOf"])
    t = schema.get("type")
    if t == "object":
        req = set(schema.get("required") or ())
        return "{" + ", ".join(_arg(k, v, req, aliases) for k, v in schema.get("properties", {}).items()
                               if k not in PROMPT_OMIT) + "}"
    if t == "array":
        item = schema.get("items", {})
        if item.get("type") == "object":
            base = "[" + type_sig(item, aliases) + "]"
        else:
            base = type_sig(item, aliases) + "[]"
        if "minItems" in schema and "maxItems" in schema:
            base = base[:-2] + f"[{schema['minItems']}..{schema['maxItems']}]" if base.endswith("[]") else base
        return base
    return {"string": "str", "integer": "int", "number": "number", "boolean": "bool", "null": "null"}.get(t, str(t))


def _arg(name: str, schema: dict, required: set, aliases: dict[tuple, str]) -> str:
    """`name: type`, `name?: type` when optional, bare `name` when the type alias is the name (`series`)."""
    t = type_sig(schema, aliases, name)
    head = name + ("" if name in required else "?")
    return head if t == name else f"{head}: {t}"


def tool_line(tool: dict, aliases: dict[tuple, str]) -> str:
    p = tool["parameters"]
    req = set(p.get("required") or ())
    args = ", ".join(_arg(k, v, req, aliases) for k, v in p["properties"].items())
    return f"{tool['name']}({args}): {tool['description']}"


def tools_text(tool_schemas: list[dict]) -> str:
    aliases = scope_aliases(tool_schemas)
    return "\n".join([TOOLS_HEAD] + [tool_line(t, aliases) for t in tool_schemas])


def system_text(system: str, tool_schemas: list[dict]) -> str:
    return f"{system}\n{tools_text(tool_schemas)}"


def render_item(item: dict, tool_schemas: list[dict]) -> dict:
    msgs = []
    for m in item["messages"]:
        if m["role"] == "system":
            msgs.append({"role": "system", "content": system_text(m["content"], tool_schemas)})
        elif m["role"] == "user":
            msgs.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            msgs.append({"role": "assistant", "content": "\n".join(
                tool_call_line(c["name"], c["arguments"]) for c in m["tool_calls"])})
        elif m["role"] == "tool":
            msgs.append({"role": "tool", "content": tool_result_line(m["name"], json.loads(m["content"]))})
        else:
            msgs.append({"role": "assistant", "content": m["content"]})
    return {"id": item["id"], "split": item.get("split"), "format": FORMAT, "messages": msgs}


def gold_completion(item: dict) -> str:
    """The reference completion: the item's assistant turns in the convention above."""
    parts = []
    for m in item["messages"]:
        if m["role"] != "assistant":
            continue
        if m.get("tool_calls"):
            parts.extend(tool_call_line(c["name"], c["arguments"]) for c in m["tool_calls"])
        else:
            parts.append(m["content"])
    return "\n".join(parts)


def parse_completion(text: str) -> dict:
    """Split a completion into tool calls and the final answer.

    Lines before the first answer tag must each be a JSON tool call; anything else there is a format error.
    Returns {"calls": [(name, arguments)], "answer": str | None, "errors": [str]}.
    """
    calls, errors, answer = [], [], None
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line.startswith(ANSWER_TAGS):
            answer = "\n".join(lines[i:])
            break
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError as e:
            errors.append(f"line {i}: not JSON ({e.msg})")
            continue
        tc = obj.get("tool_call") if isinstance(obj, dict) else None
        if not (isinstance(tc, dict) and isinstance(tc.get("name"), str) and isinstance(tc.get("arguments"), dict)
                and set(obj) == {"tool_call"} and set(tc) == {"name", "arguments"}):
            errors.append(f"line {i}: not a tool call")
            continue
        calls.append((tc["name"], tc["arguments"]))
    if answer is None:
        errors.append("no final answer tag")
    return {"calls": calls, "answer": answer, "errors": errors}
