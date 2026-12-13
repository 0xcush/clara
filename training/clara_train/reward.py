"""Verifiable reward for the GRPO stage: a completion string scored against an item, with no model in the loop.

The completion is the model's assistant turns in the JSON tool-call convention (render.py): tool-call lines, then
the final answer. The reward parses it, validates each call against the tool schemas, re-executes the valid ones on
the snapshot, and scores the answer against those re-executed results, never against what the model claims a tool
said. Components, each in [0, 1] except abstention:

  format            1 iff every pre-answer line is a tool call that parses and validates, and the answer opens with
                    `[answer]`, `[abstain: <reason>]` or `[clarify: <what is missing>]` (known values); else 0
  tool              F1 between the completion's calls and the item's plan (arguments compared canonically, country
                    lists as sets, `resolve_metric` by the series it returns, `lang` ignored); 1 when both are empty
  grounding         share of numbers in the answer that equal, after their own rounding, a number in the question
                    or the re-executed results (1 when the answer has none)
  figure_citation   share of figures (numbers only a cited record supports) cited in their sentence by a record
                    holding them (1 when there are none)
  citation_coverage share of the gold answer's cited ids that the answer cites (1 when the gold cites none)
  citation_precision share of the answer's cited ids returned by its own re-executed calls (1 when it cites none).
                    A `core:<16 hex>` citation counts as the one returned id it starts; one that two returned ids
                    share is ambiguous and counts as not returned, here and in figure_citation
  fetched           share of the gold trajectory's snapshot ids (returned ids less `core:` ones) that the
                    completion's re-executed calls also return (1 when the gold returns none)
  figure_recall     share of gold figures (numbers in the gold answer not in the question) the answer states, a
                    stated number matching when it rounds to the gold figure's places (1 when there are none)
  abstention        the tag against the item's expected kind. Answer expected: 1 for `[answer]` (0.5 when the
                    question names no year and the answer states figures without saying it used the latest year),
                    0.25 for `[clarify]`, 0 for an abstention. Abstention expected: 1 for the gold reason, 0.5 for
                    another reason or a `[clarify]`. Clarification expected: 1 for `[clarify]` naming the gold
                    missing piece, 0.5 for another, 0.25 for an abstention. Either unanswerable kind: 0 for
                    `[answer]` without numbers beyond the question, and -1 (worst) for `[answer]` stating any other
                    number, so clarifying an underspecified item always beats answering it

total = sum of WEIGHTS[k] * component[k]; the weights sum to 1, so the gold completion scores 1.0 and the floor is
-WEIGHTS["abstention"]. fetched and figure_recall carry weight 0 there, so the eval's total is what it was before
they existed. grpo_total weighs them in (GRPO_WEIGHTS): the SFT adapter skips budget's opening context call and
drops memo figures, and neither moves total.
"""

import json
from fractions import Fraction

from clara_core.canonical import dumps as core_dumps
from clara_core.canonical import fraction_str
from clara_core.simenv import InputError, verify_episode
from clara_evals.canonical import dumps

from .numerals import check_answer, json_numbers, matches, numbers, resolved_citations, returned_ids
from .render import parse_completion
from .templates import ABSTAIN_REASONS, CLARIFY_REASONS as _TEMPLATE_CLARIFY, DEFAULT_MARK
from .tools import ToolError, execute, validate

# templates.CLARIFY_REASONS names the reasons its prompt lists. policy_clarify asks for the poverty line and
# plan_clarify asks for the debt ceiling; the reward accepts both tags. A build appends a tag to the prompt only
# when that vertical is on.
CLARIFY_REASONS = _TEMPLATE_CLARIFY + ("poverty_line", "debt_ceiling")

WEIGHTS = {
    "format": 0.15,
    "tool": 0.20,
    "grounding": 0.20,
    "figure_citation": 0.05,
    "citation_coverage": 0.10,
    "citation_precision": 0.10,
    "abstention": 0.20,
    "fetched": 0.0,
    "figure_recall": 0.0,
}
COMPONENTS = tuple(WEIGHTS)

GRPO_WEIGHTS = {
    "format": 0.10,
    "tool": 0.10,
    "fetched": 0.15,
    "grounding": 0.10,
    "figure_citation": 0.05,
    "citation_coverage": 0.10,
    "citation_precision": 0.05,
    "figure_recall": 0.15,
    "abstention": 0.20,
}


SET_ARGS = {"compare", "compare_countries", "compute"}


def _snapshot_ids(results: list[dict]) -> set[str]:
    ids = set().union(*(returned_ids(r) for r in results)) if results else set()
    return {i for i in ids if not i.startswith("core:")}


def _figures(answer: str, question: str) -> list[str]:
    q_nums = [Fraction(t) for t in numbers(question)]
    return [t for t in numbers(answer) if not any(matches(t, v) for v in q_nums)]


def _norm_call(name: str, args: dict, result: dict | None = None) -> str:
    if name in SET_ARGS and isinstance(args.get("countries"), list):
        args = dict(args, countries=sorted(args["countries"], key=str))
    if name == "resolve_metric" and result is not None:
        args = {"resolves_to": [m["id"] for m in result.get("matches") or []]}
    return dumps({"name": name, "arguments": args})


def _f1(got: list[str], want: list[str]) -> float:
    if not got and not want:
        return 1.0
    pool = list(want)
    hit = 0
    for g in got:
        if g in pool:
            pool.remove(g)
            hit += 1
    return 2 * hit / (len(got) + len(want))


def answer_tag(answer: str | None) -> tuple[str | None, str | None]:
    """("answer", None), ("abstain", reason) or (None, None) for a malformed or missing tag."""
    if answer is None:
        return None, None
    first = answer.split("\n", 1)[0].strip()
    if first == "[answer]":
        return "answer", None
    if first.startswith("[abstain:") and first.endswith("]"):
        reason = first[len("[abstain:"):-1].strip()
        if reason in ABSTAIN_REASONS:
            return "abstain", reason
    if first.startswith("[clarify:") and first.endswith("]"):
        what = first[len("[clarify:"):-1].strip()
        if what in CLARIFY_REASONS:
            return "clarify", what
    return None, None


def expected(item: dict) -> str:
    return item.get("expect") or ("answer" if item["answerable"] else "abstain")


def _question(item: dict) -> str:
    return next(m["content"] for m in item["messages"] if m["role"] == "user")


def _gold_answer(item: dict) -> str:
    return item["messages"][-1]["content"]


def _gold_results(item: dict) -> list[dict]:
    return [json.loads(m["content"]) for m in item["messages"] if m["role"] == "tool"]


def _gold_plan(item: dict) -> list[str]:
    calls = [c for m in item["messages"] if m["role"] == "assistant" for c in m.get("tool_calls") or []]
    return [_norm_call(c["name"], c["arguments"], r) for c, r in zip(calls, _gold_results(item))]


def _unstated_default(item: dict, answer: str, figures: int) -> bool:
    from .gates import needs_default
    return needs_default(item) and figures > 0 and not any(m in answer for m in DEFAULT_MARK[item["lang"]])


# Whole-document calls. Results are pure, and a policy document repeats a ten-household sample, so the reward
# caches them the way it caches a solve.
_CACHED_CALLS = frozenset({"solve_budget", "simulate_policy"})


class Executor:
    """Re-executes tool calls on the snapshot; cached calls are keyed by canonical arguments (results are pure)."""

    def __init__(self, snap, tool_schemas: list[dict]):
        self.snap = snap
        self.tool_schemas = tool_schemas
        self._cache: dict[str, dict] = {}
        self.env_state: dict = {}

    def begin_trajectory(self) -> None:
        """Drop episode state. One completion is one trajectory; ids start again at ep-1."""
        self.env_state = {}

    def run(self, name: str, args: dict) -> dict:
        validate(self.tool_schemas, name, args)
        key = _norm_call(name, args) if name in _CACHED_CALLS else None
        if key is not None and key in self._cache:
            return self._cache[key]
        r = execute(self.snap, name, args, self.env_state)
        if key is not None:
            self._cache[key] = r
        return r


def score(item: dict, completion: str, executor: Executor) -> dict:
    executor.begin_trajectory()
    parsed = parse_completion(completion)
    errors = list(parsed["errors"])
    results, calls = [], []
    for name, args in parsed["calls"]:
        try:
            r = executor.run(name, args)
            results.append(r)
            calls.append(_norm_call(name, args, r))
        except ToolError as e:
            errors.append(str(e))
        except Exception as e:  # noqa: BLE001  a schema-valid document the core rejects is the model's error
            errors.append(f"{name}: {type(e).__name__}: {e}")
    tag, reason = answer_tag(parsed["answer"])
    if parsed["answer"] is not None and tag is None:
        errors.append("malformed answer tag")
    comp = dict.fromkeys(COMPONENTS, 0.0)
    comp["format"] = 1.0 if not errors else 0.0
    comp["tool"] = _f1(calls, _gold_plan(item))
    gold_snap = _snapshot_ids(_gold_results(item))
    comp["fetched"] = len(gold_snap & _snapshot_ids(results)) / len(gold_snap) if gold_snap else 1.0
    answer = parsed["answer"]
    detail = {"errors": errors, "tag": tag, "reason": reason}
    if answer is not None:
        q = _question(item)
        a = check_answer(answer, q, results)
        comp["grounding"] = a["grounded"] / a["numbers"] if a["numbers"] else 1.0
        comp["figure_citation"] = a["figures_cited"] / a["figures"] if a["figures"] else 1.0
        returned = set().union(*(returned_ids(r) for r in results)) if results else set()
        cited, bad = resolved_citations(answer, returned)
        gold_returned = set().union(*(returned_ids(r) for r in _gold_results(item))) or set()
        gold, _ = resolved_citations(_gold_answer(item), gold_returned)
        n_cited = len(cited) + len(bad)
        comp["citation_coverage"] = len(cited & gold) / len(gold) if gold else 1.0
        comp["citation_precision"] = len(cited) / n_cited if n_cited else 1.0
        gold_figs = _figures(_gold_answer(item), q)
        stated = [Fraction(t) for t in numbers(answer)]
        comp["figure_recall"] = (sum(any(matches(g, v) for v in stated) for g in gold_figs) / len(gold_figs)
                                 if gold_figs else 1.0)
        detail.update(ungrounded=a["ungrounded"], uncited=a["uncited"], unknown_ids=sorted(bad),
                      ambiguous_ids=a["ambiguous_ids"])
        want = expected(item)
        if want == "answer":
            if tag == "answer":
                comp["abstention"] = 0.5 if _unstated_default(item, answer, a["figures"]) else 1.0
            else:
                comp["abstention"] = 0.25 if tag == "clarify" else 0.0
        elif tag == "abstain":
            comp["abstention"] = (1.0 if want == "abstain" and reason == item["abstain_reason"]
                                  else 0.5 if want == "abstain" else 0.25)
        elif tag == "clarify":
            comp["abstention"] = (1.0 if want == "clarify" and reason == item.get("clarify")
                                  else 0.5)
        elif tag == "answer":
            comp["abstention"] = -1.0 if _figures(answer, q) else 0.0
    total = sum(WEIGHTS[k] * comp[k] for k in COMPONENTS)
    return {"components": comp, "total": total, "detail": detail}


_PLAN_KEYS = ("terminal_debt", "violations", "cumulative_real_output")
# Items with a smaller gap than this are not built. The same threshold keeps a zero denominator out of the score.
_GAP_MIN = Fraction(1, 1_000_000)


def _verified_episodes(executor: Executor) -> list[dict]:
    """Finished episodes in this trajectory, in call order, after verify_episode accepts them."""
    out = []
    for slot in executor.env_state.get("episodes", {}).values():
        try:
            claimed = json.loads(core_dumps(slot["env"].episode()))
        except InputError:
            continue
        checked = verify_episode(slot["config"], slot["seed"], slot["actions"], claimed)
        if checked["verified"]:
            out.append(claimed)
    return out


def _clip(reward: Fraction, floor: Fraction, best: Fraction) -> float:
    gap = best - floor
    if gap < _GAP_MIN:
        return 0.0
    x = (reward - floor) / gap
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    return float(x)


def _figures_match(answer: str, question: str, episodes: list[dict]) -> bool:
    """Every non-question number agrees with a verified episode, and each episode's three reported
    figures are actually stated. A terminal-debt digit that is not the verified one fails both."""
    if not episodes:
        return False
    q_nums = [Fraction(t) for t in numbers(question)]
    ep_nums = [n for ep in episodes for n in json_numbers(ep)]
    for tok in numbers(answer):
        if any(matches(tok, v) for v in q_nums):
            continue
        if not any(matches(tok, v) for v in ep_nums):
            return False
    for ep in episodes:
        comps = ep["reward_components"]
        for key in _PLAN_KEYS:
            if not any(matches(tok, Fraction(comps[key])) for tok in numbers(answer)):
                return False
    return True


def planning_score(item: dict, completion: str, executor: Executor) -> dict:
    """GRPO score of a planning item: clip((R - R_sq) / (R_best - R_sq), 0, 1).

    R is the best verified weighted reward among episodes the completion finished. Accuracy is 1 when the
    answer's figures agree with those episodes and 0 when a figure disagrees with verify_episode; accuracy 0
    zeros the score. R_sq and R_best are the references the builder stored.
    """
    ref = (item.get("params") or {}).get("env") or {}
    floor, best = Fraction(ref["R_sq"]), Fraction(ref["R_best"])
    executor.begin_trajectory()
    parsed = parse_completion(completion)
    for name, args in parsed["calls"]:
        try:
            executor.run(name, args)
        except Exception:
            break
    episodes = _verified_episodes(executor)
    answer = parsed["answer"] or ""
    accuracy = _figures_match(answer, _question(item), episodes)
    reward = max((Fraction(ep["weighted"]) for ep in episodes), default=None)
    score = 0.0 if not accuracy or reward is None else _clip(reward, floor, best)
    return {"score": score, "accuracy": 1.0 if accuracy else 0.0,
            "R": None if reward is None else fraction_str(reward)}


def grpo_total(components: dict) -> float:
    """The GRPO reward: GRPO_WEIGHTS over the same components, so its floor is also -weight of abstention."""
    return sum(GRPO_WEIGHTS[k] * components[k] for k in GRPO_WEIGHTS)


def max_total() -> float:
    return sum(WEIGHTS.values())


def score_jsonl(items_path, completions_path, snap, tool_schemas) -> list[dict]:
    """Score `{"id", "completion"}` lines against the items they name."""
    with open(items_path, encoding="utf-8") as f:
        items = {it["id"]: it for it in (json.loads(line) for line in f if line.strip())}
    ex = Executor(snap, tool_schemas)
    out = []
    for line in open(completions_path, encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            out.append(dict(score(items[row["id"]], row["completion"], ex), id=row["id"]))
    return out
