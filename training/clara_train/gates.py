"""Build gates. Each returns refusals as (reason, detail); the builder refuses the whole build on any.

  ungrounded_number   a number in the final answer matches nothing in the question or the item's tool results
  uncited_figure      a figure from a tool record has no citation of a record holding it in its sentence or line
  unknown_citation    a cited id that no tool call of the item returned
  leak_cell           the item touches a (country, series, year) cell the eval bench uses as gold
  leak_template       a bench template sentence appears verbatim in a question or an answer
  licence             a cell's series has no record of its source's licence (World Bank: CC BY-4.0, V-Dem: CC BY-SA
                      4.0) among the build's sources, so a `--sources wb` build refuses any V-Dem cell
  infeasible_allocation  an infeasible budget item carries an allocation, or a number not in its question
  ambiguous_citation  a `core:<16 hex>` citation that two ids returned in the item start with
  unstated_default    an answer to a question that names no year states figures without saying it used the latest
                      year with data
  clarify_figure      a `[clarify: ...]` answer states a figure
  wrong_tag           the answer's tag is not the item's expected kind (answer, abstain with its reason, clarify with
                      what is missing)
"""

import json
import re
from fractions import Fraction

from .cells import cell_id, is_cell, parse_cell, source_of
from .data import SOURCE_LICENCE
from .numerals import check_answer, json_numbers, matches, numbers
from .reward import answer_tag
from .templates import DEFAULT_MARK

REASONS = ("ungrounded_number", "uncited_figure", "unknown_citation", "leak_cell", "leak_template", "licence",
           "infeasible_allocation", "ambiguous_citation", "unstated_default", "clarify_figure", "wrong_tag")
YEAR_RE = re.compile(r"(?<!\d)(19|20)\d{2}(?!\d)")


class GateRefused(Exception):
    def __init__(self, item_id: str, refusals: list[tuple[str, str]]):
        self.item_id = item_id
        self.refusals = refusals
        self.reasons = sorted({r for r, _ in refusals})
        super().__init__(f"item {item_id} refused: " + "; ".join(f"{r}: {d}" for r, d in refusals))


def question(item: dict) -> str:
    return next(m["content"] for m in item["messages"] if m["role"] == "user")


def final_answer(item: dict) -> str:
    return item["messages"][-1]["content"]


def tool_calls(item: dict) -> list[dict]:
    return [c for m in item["messages"] if m["role"] == "assistant" for c in m.get("tool_calls") or []]


def tool_results(item: dict) -> list[dict]:
    return [json.loads(m["content"]) for m in item["messages"] if m["role"] == "tool"]


def call_cells(name: str, args: dict) -> list[str]:
    """Cells a call names explicitly (series, country and year all given), whether or not they hold a value."""
    s = args.get("series")
    if name == "get_indicator":
        return [cell_id(s, args["country"], args["year"])]
    if name in ("compare", "compare_countries") and args.get("year") is not None:
        return [cell_id(s, c, args["year"]) for c in args["countries"]]
    if name == "change" or (name == "compute" and args.get("op") in ("change", "cagr")):
        if args.get("country") is None or args.get("from_year") is None or args.get("to_year") is None:
            return []
        return [cell_id(s, args["country"], y) for y in (args["from_year"], args["to_year"])]
    if name == "compute" and args.get("year") is not None:
        cs = list(args.get("countries") or []) + ([args["country"]] if args.get("country") else [])
        return [cell_id(s, c, args["year"]) for c in dict.fromkeys(cs)]
    return []


def result_cells(r: dict) -> set[str]:
    """Cells a result states something about: cited records, interior gaps of a data-health result, and the
    countries a defaulted year left without a value."""
    out = {i for i in _ids(r) if is_cell(i)}
    if r.get("tool") == "get_data_health" and r.get("country"):
        out.update(cell_id(r["series"], r["country"], y) for y in r.get("gaps") or [])
    if r.get("tool") == "compute" and r.get("year") is not None:
        out.update(cell_id(r["series"], c, r["year"]) for c in r.get("missing") or [] if isinstance(c, str))
    return out


def item_cells(item: dict) -> set[str]:
    cells = set(item["params"].get("cells") or [])
    for c in tool_calls(item):
        cells.update(call_cells(c["name"], c["arguments"]))
    for r in tool_results(item):
        cells.update(result_cells(r))
    return cells


def item_sources(item: dict) -> list[str]:
    """Sources whose cells the item reads or states, in a fixed order."""
    srcs = {source_of(parse_cell(c)[0]) for c in item_cells(item)}
    for c in tool_calls(item):
        if c["arguments"].get("series"):
            srcs.add(source_of(c["arguments"]["series"]))
    return [s for s in ("wb", "vdem") if s in srcs]


def needs_default(item: dict) -> bool:
    """An item expecting an answer to a question that names no year: its answer must state the default."""
    return item.get("expect", "answer") == "answer" and item.get("style") in ("short", "no_year") \
        and not YEAR_RE.search(question(item))


def states_default(answer: str, lang: str) -> bool:
    return any(m in answer for m in DEFAULT_MARK[lang])


def _ids(obj):
    if isinstance(obj, dict):
        for c in obj.get("cite") or []:
            if isinstance(c, dict) and "id" in c:
                yield c["id"]
        for v in obj.values():
            yield from _ids(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _ids(v)


def check(item: dict, guard, licences: dict) -> list[tuple[str, str]]:
    out = []
    q, ans, results = question(item), final_answer(item), tool_results(item)
    a = check_answer(ans, q, results)
    if a["ungrounded"]:
        out.append(("ungrounded_number", ", ".join(a["ungrounded"])))
    if a["uncited"]:
        out.append(("uncited_figure", ", ".join(a["uncited"])))
    if a["unknown_ids"]:
        out.append(("unknown_citation", ", ".join(a["unknown_ids"])))
    if a["ambiguous_ids"]:
        out.append(("ambiguous_citation", ", ".join(a["ambiguous_ids"])))
    tag, reason = answer_tag(ans)
    expect = item.get("expect", "answer" if item.get("answerable", True) else "abstain")
    want = {"answer": (tag == "answer"), "abstain": (tag == "abstain" and reason == item.get("abstain_reason")),
            "clarify": (tag == "clarify" and reason == item.get("clarify"))}[expect]
    if not want:
        out.append(("wrong_tag", f"{tag}:{reason} for expected {expect}"))
    if tag == "clarify" and a["figures"]:
        out.append(("clarify_figure", ", ".join(t for t in numbers(ans))))
    if needs_default(item) and a["figures"] and not states_default(ans, item["lang"]):
        out.append(("unstated_default", "no year in the question and no default stated"))
    cells = item_cells(item)
    if guard is not None:
        leaked = sorted(cells & guard.cells)
        if leaked:
            out.append(("leak_cell", ", ".join(leaked)))
        texts = [m["content"] for m in item["messages"] if m["role"] in ("user", "assistant") and m["content"]]
        hits = sorted({f for t in texts for f in guard.template_hits(t)})
        if hits:
            out.append(("leak_template", " | ".join(hits)))
    bad = sorted({parse_cell(c)[0] for c in cells
                  if (licences.get(parse_cell(c)[0]) or {}).get("licence_type")
                  != SOURCE_LICENCE[source_of(parse_cell(c)[0])]})
    if bad:
        out.append(("licence", ", ".join(bad)))
    if item.get("subtype") == "infeasible":
        # Only the question's own limits and snapshot context may appear: no number from a solve.
        solved = [r for r in results if r.get("tool") == "solve_budget"]
        context = [r for r in results if r.get("tool") != "solve_budget"]
        allowed = [Fraction(t) for t in numbers(q)] + [n for r in context for n in json_numbers(r)]
        extra = sorted(t for t in set(numbers(ans)) if not any(matches(t, v) for v in allowed))
        if any("allocation" in r or "tradeoff" in r for r in solved) or extra:
            out.append(("infeasible_allocation", ", ".join(extra) or "allocation in tool result"))
    return out


def enforce(item: dict, guard, licences: dict) -> None:
    refusals = check(item, guard, licences)
    if refusals:
        raise GateRefused(item["id"], refusals)
