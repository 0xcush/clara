"""Per-item score: training's reward components, plus task accuracy against the item's gold.

Training items are scored by `clara_train.reward.score` unchanged. Bench items have no gold trajectory, so two
components are redefined: `tool` is not applicable (None) and `citation_coverage` is the share of the bench's gold
cells the answer cites among ids its own calls returned. Their `total` is the weighted mean over the applicable
components, so a perfect bench transcript scores 1.0 like a perfect training one.

Accuracy (0 or 1) asks only whether the answer is right, not how it is formatted or cited:
  training, answer expected: tag `[answer]` and every gold figure (a number in the gold answer that is not in the
    question) is stated, a model number matching when it rounds, half away from zero, to the gold figure's places;
  bench, number: tag `[answer]` and some number not in the question within the bench's tolerance (rel_tol, or
    half a unit in the last stated decimal); country: the first in-scope country the answer names among the two
    asked is the gold one; ranking: the countries' first mentions are in gold order;
  abstention or clarification expected: the expected tag (the reason is scored by the `abstention` component).

Two scores sit beside accuracy and never replace it. On a training item that expects an answer, `figure_recall`
is the fraction of those gold figures the answer states, and `core_accuracy` is 1 when every gold figure from the
deterministic core is stated. A figure comes from the core when it occurs in a line of the gold answer whose
citations are all `[core:...]` (a sentence, when the gold is a single line). A line that cites `[wb:...]`,
`[vdem:...]` or nothing is context and does not count. With no core figures, `core_accuracy` equals accuracy.
On any other item both scores equal accuracy (`figure_recall` as a float).
"""

from fractions import Fraction

from clara_evals.score import Matcher, _norm, number_correct
from clara_train.numerals import citations, matches, numbers, resolved_citations, returned_ids, segments, strip_citations
from clara_train.render import parse_completion
from clara_train.reward import COMPONENTS, WEIGHTS, answer_tag, expected
from clara_train.reward import score as reward_score

from .items import question
from .loop import execute


def _free(tokens: list[str], q: str) -> list[str]:
    q_nums = [Fraction(t) for t in numbers(q)]
    return [t for t in tokens if not any(matches(t, v) for v in q_nums)]


def gold_figures(item: dict) -> list[str]:
    return _free(numbers(item["messages"][-1]["content"]), question(item))


def _first_mentions(text: str, countries: list[str], matcher: Matcher) -> list[str]:
    """`countries` ordered by where the answer first names each (any language, or ISO3); unnamed ones dropped."""
    body = f" {_norm(strip_citations(text))} "
    pos = {}
    for alias, iso3 in matcher.alias.items():
        if iso3 in countries and alias:
            i = body.find(f" {alias} ")
            if i >= 0:
                pos[iso3] = min(pos.get(iso3, i), i)
    return sorted(pos, key=lambda c: (pos[c], c))


def _units(text: str) -> list[str]:
    """Lines of a gold answer, or its sentences when the gold is a single line.

    Built budget and memo answers put the context indicator and each core result on their own lines. A one-line
    gold can still put a `[wb:...]` sentence next to a `[core:...]` sentence, and those have to stay apart.
    """
    lines = text.splitlines()
    if len(lines) <= 1:
        return segments(text)
    return lines


def _core_tokens(item: dict) -> set[str]:
    """Number tokens that sit in a unit of the gold answer cited only from the core."""
    text = item["messages"][-1]["content"]
    out: set[str] = set()
    for unit in _units(text):
        cited = citations(unit)
        if cited and all(c.startswith("core:") for c in cited):
            out.update(numbers(unit))
    return out


def _train_answer(item: dict) -> bool:
    return item.get("source") == "train" and expected(item) == "answer"


def figure_recall(item: dict, answer: str | None, matcher: Matcher | None = None) -> float:
    """Fraction of gold figures stated in the answer; strict accuracy as a float everywhere else.

    On a training item that expects an answer: 0.0 when the tag is not `[answer]`, 1.0 when the gold states no
    figure, otherwise the share of `gold_figures` matched with the same rounding rule as `accuracy`.
    """
    if not _train_answer(item):
        return float(accuracy(item, answer, matcher))
    tag, _ = answer_tag(answer)
    if tag != "answer":
        return 0.0
    gold = gold_figures(item)
    if not gold:
        return 1.0
    got = [Fraction(t) for t in numbers(answer)]
    return sum(1 for g in gold if any(matches(g, v) for v in got)) / len(gold)


def core_accuracy(item: dict, answer: str | None, matcher: Matcher | None = None) -> int:
    """1 when every core figure of the gold is matched; strict accuracy when the gold has none.

    Core figures are the gold figures that occur in a unit from `_units` whose citations are all `[core:...]`.
    Context figures (a `[wb:...]` or `[vdem:...]` line, or a line with no citation) are excluded. A non-answer
    tag scores 0 when the gold does have core figures, the same gate `accuracy` applies before it looks at numbers.
    """
    if not _train_answer(item):
        return accuracy(item, answer, matcher)
    cores = [g for g in gold_figures(item) if g in _core_tokens(item)]
    if not cores:
        return accuracy(item, answer, matcher)
    tag, _ = answer_tag(answer)
    if tag != "answer":
        return 0
    got = [Fraction(t) for t in numbers(answer)]
    return int(all(any(matches(g, v) for v in got) for g in cores))


def accuracy(item: dict, answer: str | None, matcher: Matcher | None = None) -> int:
    tag, _ = answer_tag(answer)
    want = expected(item)
    if want != "answer":
        return int(tag == want)
    if tag != "answer":
        return 0
    if item["source"] == "train":
        got = [Fraction(t) for t in numbers(answer)]
        return int(all(any(matches(g, v) for v in got) for g in gold_figures(item)))
    gold = item["gold"]
    if gold["kind"] == "number":
        return int(any(number_correct(gold, t) for t in _free(numbers(answer), question(item))))
    named = _first_mentions(answer, item["params"]["countries"], matcher)
    if gold["kind"] == "country":
        return int(bool(named) and named[0] == gold["value"])
    if gold["kind"] == "ranking":
        return int(named == gold["value"])
    raise ValueError(gold["kind"])


def _bench_shim(item: dict) -> dict:
    # An empty gold answer: the reward then has no gold citations or plan, and both are replaced below.
    return dict(item, messages=item["messages"] + [{"role": "assistant", "content": ""}])


def _task_scores(item: dict, answer: str | None, matcher: Matcher | None) -> dict:
    return {"accuracy": accuracy(item, answer, matcher),
            "figure_recall": figure_recall(item, answer, matcher),
            "core_accuracy": core_accuracy(item, answer, matcher)}


def score(item: dict, completion: str, executor, matcher: Matcher | None = None) -> dict:
    answer = parse_completion(completion)["answer"]
    task = _task_scores(item, answer, matcher)
    if item["source"] == "train":
        s = reward_score(item, completion, executor)
        return dict(s, **task)
    s = reward_score(_bench_shim(item), completion, executor)
    comp = dict(s["components"], tool=None)
    if answer is None:
        comp["citation_coverage"] = 0.0
    else:
        results = [execute(executor, n, a) for n, a in parse_completion(completion)["calls"]]
        returned = set().union(*(returned_ids(r) for r in results)) if results else set()
        cited, _ = resolved_citations(answer, returned)
        gold = {c["cell"] for c in item["gold_citations"]}
        comp["citation_coverage"] = len(cited & gold) / len(gold) if gold else 1.0
    used = [k for k in COMPONENTS if comp[k] is not None]
    total = sum(WEIGHTS[k] * comp[k] for k in used) / sum(WEIGHTS[k] for k in used)
    return {"components": comp, "total": total, "detail": s["detail"], **task}
