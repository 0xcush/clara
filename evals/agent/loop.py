"""The multi-turn tool loop: model turn, parse, execute with training's executors, append results, repeat.

Outcomes: `answer`, `abstain`, `clarify` (a final tag the reward knows), `malformed_final` (a line opening with a
tag prefix the reward rejects), `no_action` (a turn with neither a call nor an answer), `no_final` (`max_turns`
model turns without an answer).
"""

from clara_evals.canonical import dumps
from clara_train.reward import answer_tag
from clara_train.tools import ToolError

DEFAULT_MAX_TURNS = 6


def opening(item: dict) -> list[dict]:
    """The item's system and user messages: the conversation every condition starts from."""
    sys_msg = next(m for m in item["messages"] if m["role"] == "system")
    user = next(m for m in item["messages"] if m["role"] == "user")
    return [{"role": "system", "content": sys_msg["content"]}, {"role": "user", "content": user["content"]}]


def execute(executor, name: str, args: dict) -> dict:
    """A tool result, or an error record the model sees in its place (closed-book calls land here)."""
    try:
        return executor.run(name, args)
    except ToolError as e:
        return {"tool": name, "status": "error", "error": str(e)}
    except Exception as e:  # noqa: BLE001  a schema-valid document the core rejects is still the model's turn
        return {"tool": name, "status": "error", "error": f"{type(e).__name__}: {e}"}


def run_item(item: dict, backend, fmt, executor, tool_schemas: list[dict], *, max_turns: int = DEFAULT_MAX_TURNS,
             closed_book: bool = False, context: list[dict] | None = None) -> dict:
    """`context`: prior exchanges (in-context shots) the model sees between the system turn and the question; they
    stay out of the transcript's messages."""
    backend.admit(item)
    messages = opening(item)
    seen = (lambda: messages[:1] + context + messages[1:]) if context else (lambda: messages)
    turns, segments, n_calls = [], [], 0
    outcome = "no_final"
    for k in range(max_turns):
        if backend.kind == "chat":
            reply = backend.chat(item, seen(), None if closed_book else tool_schemas)
        else:
            reply = fmt.parse(backend.generate(item, fmt.prompt(seen(), closed_book), k))
        turns.append({"raw": reply.raw, "calls": [{"name": n, "arguments": a} for n, a in reply.calls],
                      "errors": reply.errors, "answer": reply.answer})
        if reply.segment:
            segments.append(reply.segment)
        if reply.answer is not None:
            tag, _ = answer_tag(reply.answer)
            outcome = tag or "malformed_final"
            messages.append({"role": "assistant", "content": reply.answer})
            break
        if not reply.calls:
            outcome = "no_action"
            break
        calls = []
        for name, args in reply.calls:
            calls.append({"id": f"call_{n_calls}", "name": name, "arguments": args})
            n_calls += 1
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        for c in calls:
            result = execute(executor, c["name"], c["arguments"])
            messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": dumps(result)})
    return {"outcome": outcome, "n_turns": len(turns), "turns": turns, "messages": messages,
            "completion": "\n".join(segments)}
