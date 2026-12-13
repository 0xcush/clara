"""Prompt rendering and reply parsing, per training format; the renderers are training's own.

`json-tools/1` (render.py): chat messages, the system turn carrying the tool signatures, tool calls as one JSON line
each, results as `{"tool_result": ...}` lines. `gemma4-it` (gemma4.py): the pinned Gemma 4 chat template with
native tool declarations; the prompt at each step is `template.render(messages so far, add_generation_prompt)`,
which after a tool response is the training text up to the model's next span. `qwen35-it` (qwen35.py): the pinned
Qwen3.5 template the same way, thinking off, so the generation prompt ends in the empty `<think>` block training
writes and a reply is `<tool_call>` blocks or an answer.

A reply becomes a `Reply` whose `segment` is the turn in json-tools/1 convention, so every format yields one
completion string the reward parses the same way. Text outside a call or answer is kept in the segment, where the
reward counts it as a format error.

Gemma 4's thought channel is the chat template's reasoning slot, not part of the answer protocol: `Gemma4.parse`
removes every closed thought block before the scan and counts it on the `Reply`; an unclosed one stays junk. The 12B
emits an empty block after a tool response; E4B emits none. `Qwen35.parse` does the same with a `<think>` block the
model emits anyway: training already closed an empty one in the prompt, and the loss starts after it.
"""

import re
from dataclasses import dataclass, field

from clara_train import gemma4 as g4
from clara_train import qwen35 as q35
from clara_train.render import ANSWER_TAGS, parse_completion, render_item, tool_call_line

FORMATS = ("json-tools/1", g4.FORMAT, q35.FORMAT)
NO_TAG = "no final answer tag"

# The pinned tokenizer_config.json: soc_token, eoc_token, and response_template thinking open "<|channel>thought\n" /
# close "<channel|>"; chat_template.jinja writes '<|channel>thought\n' + text + '\n<channel|>'.
CHANNEL_OPEN, CHANNEL_CLOSE, THOUGHT = "<|channel>", "<channel|>", "thought"
# Content may not contain another open, so an unclosed block never swallows a later closed one.
THOUGHT_RE = re.compile(re.escape(CHANNEL_OPEN + THOUGHT) + r"\n?((?:(?!" + re.escape(CHANNEL_OPEN) + r").)*?)\n?"
                        + re.escape(CHANNEL_CLOSE), re.S)


@dataclass
class Reply:
    raw: object
    calls: list = field(default_factory=list)
    answer: str | None = None
    errors: list = field(default_factory=list)
    segment: str = ""
    thought_channels: int = 0
    thought_chars: int = 0


def strip_thought(text: str) -> tuple[str, int, int]:
    """`text` without its closed Gemma 4 thought blocks, the number removed and their total content length."""
    found = [len(m.group(1)) for m in THOUGHT_RE.finditer(text)]
    return (THOUGHT_RE.sub("", text) if found else text), len(found), sum(found)


# Content may not contain another open, so an unclosed block never swallows a later closed one.
THINK_RE = re.compile(r"<think>\n?((?:(?!<think>).)*?)\n?</think>", re.S)


def strip_think(text: str) -> tuple[str, int, int]:
    """`text` without its closed `<think>` blocks, the number removed and their total content length."""
    found = [len(m.group(1)) for m in THINK_RE.finditer(text)]
    return (THINK_RE.sub("", text) if found else text), len(found), sum(found)


def json_reply(text: str) -> Reply:
    p = parse_completion(text)
    return Reply(text, list(p["calls"]), p["answer"], [e for e in p["errors"] if e != NO_TAG], text.strip("\n"))


class JsonTools:
    name = "json-tools/1"

    def __init__(self, tool_schemas: list[dict]):
        self.tool_schemas = tool_schemas

    def prompt(self, messages: list[dict], closed_book: bool) -> list[dict]:
        out = render_item({"id": "prompt", "messages": messages}, self.tool_schemas)["messages"]
        if closed_book:
            out[0] = dict(out[0], content=messages[0]["content"])
        return out

    def parse(self, text: str) -> Reply:
        return json_reply(text)

    def record(self) -> dict:
        return {"format": self.name}


class Gemma4:
    name = g4.FORMAT
    STOPS = (g4.RESP_OPEN, g4.TURN_END)

    def __init__(self, tool_schemas: list[dict], template: "g4.Template", enums: str = "scope"):
        self.tool_schemas = tool_schemas
        self.template = template
        self.enums = enums
        self.tools = g4.tool_list(tool_schemas, enums)

    def prompt(self, messages: list[dict], closed_book: bool) -> str:
        # The declarations' note ends the system turn in training (gemma4.render); without tools there is none.
        note = "" if closed_book else getattr(self.tools, "note", "")
        msgs = g4.chat_messages({"id": "prompt", "messages": messages}, note)
        return self.template.render(msgs, None if closed_book else self.tools, add_generation_prompt=True)

    def parse(self, text: str) -> Reply:
        """Error offsets index the reply with its thought blocks removed."""
        body = text
        for stop in self.STOPS:
            if body.endswith(stop):
                body = body[:-len(stop)]
                break
        body, n_thought, thought_chars = strip_thought(body)
        calls, errors, lines, answer, i = [], [], [], None, 0
        while i < len(body):
            if body[i].isspace():
                i += 1
                continue
            if body.startswith(g4.CALL_OPEN, i):
                try:
                    name, args, i = g4.parse_call(body, i)
                    calls.append((name, args))
                    lines.append(tool_call_line(name, args))
                    continue
                except ValueError as e:
                    errors.append(f"offset {i}: {e}")
            if body.startswith(ANSWER_TAGS, i):
                answer = body[i:]
                if answer.endswith(g4.TURN_END):
                    answer = answer[:-len(g4.TURN_END)]
                lines.append(answer)
                break
            j = body.find(g4.CALL_OPEN, i + 1)
            j = len(body) if j < 0 else j
            junk = body[i:j]
            errors.append(f"offset {i}: text outside a call or answer")
            lines.extend(f"#{ln}" for ln in junk.split("\n") if ln.strip())
            i = j
        return Reply(text, calls, answer, errors, "\n".join(lines), n_thought, thought_chars)

    def record(self) -> dict:
        return {"format": self.name, "template": self.template.key, "template_sha256": self.template.sha256,
                "enums": self.enums}


class Qwen35:
    name = q35.FORMAT
    STOPS = (q35.TURN_END,)
    # The scan's open marker. `qwen35.parse_call` owns the rest of the grammar, including the newline before a
    # second call of the same turn.
    CALL_OPEN = "<tool_call>"

    def __init__(self, tool_schemas: list[dict], template: "q35.Template", enums: str = "scope"):
        self.tool_schemas = tool_schemas
        self.template = template
        self.enums = enums
        self.tools = q35.tool_list(tool_schemas, enums)

    def prompt(self, messages: list[dict], closed_book: bool) -> str:
        # Thinking stays off, so this ends in the empty think block and matches the training text up to the span.
        note = "" if closed_book else getattr(self.tools, "note", "")
        msgs = q35.chat_messages({"id": "prompt", "messages": messages}, note)
        return self.template.render(msgs, None if closed_book else self.tools, add_generation_prompt=True)

    def parse(self, text: str) -> Reply:
        """Error offsets index the reply with its think blocks removed."""
        body = text
        for stop in self.STOPS:
            if body.endswith(stop):
                body = body[:-len(stop)]
                break
        body, n_thought, thought_chars = strip_think(body)
        calls, errors, lines, answer, i = [], [], [], None, 0
        while i < len(body):
            if body[i].isspace():
                i += 1
                continue
            if body.startswith(self.CALL_OPEN, i):
                try:
                    name, args, i = q35.parse_call(body, i)
                    calls.append((name, args))
                    lines.append(tool_call_line(name, args))
                    continue
                except ValueError as e:
                    # parse_call already named this opener. The junk branch would report the same offset again.
                    errors.append(f"offset {i}: {e}")
                    close = body.find("</tool_call>", i + len(self.CALL_OPEN))
                    end = len(body) if close < 0 else close + len("</tool_call>")
                    lines.extend(f"#{ln}" for ln in body[i:end].split("\n") if ln.strip())
                    i = end
                    continue
            if body.startswith(ANSWER_TAGS, i):
                answer = body[i:]
                if answer.endswith(q35.TURN_END):
                    answer = answer[:-len(q35.TURN_END)]
                lines.append(answer)
                break
            j = body.find(self.CALL_OPEN, i + 1)
            j = len(body) if j < 0 else j
            junk = body[i:j]
            errors.append(f"offset {i}: text outside a call or answer")
            lines.extend(f"#{ln}" for ln in junk.split("\n") if ln.strip())
            i = j
        return Reply(text, calls, answer, errors, "\n".join(lines), n_thought, thought_chars)

    def record(self) -> dict:
        return {"format": self.name, "template": self.template.key, "template_sha256": self.template.sha256,
                "enums": self.enums}
