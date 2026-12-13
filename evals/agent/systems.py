"""Scripted reference systems: the oracle (gold turns) and always-abstain.

The training oracle replays the item's own gold assistant turns, rendered by the format. The bench has no gold
trajectory, so its oracle calls the tool the item type needs and writes the answer from the tool's own result.
Both are sanity baselines for the harness and are never used as data.
"""

import json
from fractions import Fraction
from pathlib import Path

from clara_train import gemma4 as g4
from clara_train import qwen35 as q35
from clara_train.numerals import fmt
from clara_train.render import tool_call_line

from .formats import Gemma4, Qwen35

ABSTAIN = "[abstain: missing]\nThe tools cannot answer this."


def oracle_turns(item: dict, fmt_) -> list[str]:
    """A training item's gold assistant turns as the format writes them."""
    if isinstance(fmt_, Gemma4):
        r = g4.render(item, fmt_.tool_schemas, fmt_.template, fmt_.tools)
        return [r["text"][a:b] for a, b in r["assistant_spans"]]
    if isinstance(fmt_, Qwen35):
        r = q35.render(item, fmt_.tool_schemas, fmt_.template, fmt_.tools)
        return [r["text"][a:b] for a, b in r["assistant_spans"]]
    out = []
    for m in item["messages"]:
        if m["role"] == "assistant":
            out.append("\n".join(tool_call_line(c["name"], c["arguments"]) for c in m["tool_calls"])
                       if m.get("tool_calls") else m["content"])
    return out


def bench_turns(item: dict, env) -> list[str]:
    """A correct json-tools/1 transcript for a bench item (lookup, comparison, change, ranking, unanswerable)."""
    p = item["params"]
    s, cs, ys = p["series"], p["countries"], p["years"]
    kind = item["family"]
    ex = env.executor()
    if kind in ("lookup", "unanswerable"):
        args = {"country": cs[0], "series": s, "year": ys[0]}
        r = ex.run("get_indicator", args)
        if r["status"] != "ok":
            return [tool_call_line("get_indicator", args), "[abstain: missing]\nThe snapshot has no value for this."]
        cid = r["cite"][0]["id"]
        return [tool_call_line("get_indicator", args),
                f"[answer]\nThe value was {fmt(Fraction(r['value']), item['gold']['decimals'])} [{cid}]."]
    if kind == "change":
        args = {"country": cs[0], "series": s, "from_year": ys[0], "to_year": ys[1]}
        r = ex.run("change", args)
        v = fmt(Fraction(r["absolute" if item["gold"]["op"] == "difference" else "percent"]),
                item["gold"]["decimals"])
        cites = " ".join(f"[{c['id']}]" for c in r["cite"])
        return [tool_call_line("change", args), f"[answer]\nThe change was {v} {cites}."]
    if kind in ("comparison", "ranking"):
        args = {"series": s, "year": ys[0], "countries": cs}
        r = ex.run("compare", args)
        rows = [f"- {env.snap.country_name(row['country'], 'en')} [{row['cite'][0]['id']}]" for row in r["rows"]]
        return [tool_call_line("compare", args), "\n".join(["[answer]", "Highest first:"] + rows)]
    raise ValueError(f"{item['id']}: no bench oracle for {kind!r}")


def script(kind: str, items: list[dict], fmt_, env=None) -> dict:
    """`oracle`, `abstain`, or a JSONL path of `{id, turns}` rows."""
    if kind == "oracle":
        return {i["id"]: (bench_turns(i, env) if i["source"] == "bench" else oracle_turns(i, fmt_)) for i in items}
    if kind == "abstain":
        return {i["id"]: [ABSTAIN] for i in items}
    rows = [json.loads(line) for line in Path(kind).read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: list(r["turns"]) for r in rows}
