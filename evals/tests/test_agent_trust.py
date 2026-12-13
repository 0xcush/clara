"""Trust report: determinism, citation faithfulness, abstention, fabrication and injection probes."""

import json
import re
from fractions import Fraction

import pytest
from clara_train.numerals import json_numbers, matches, numbers

from agent import report, trust
from agent.backends import Scripted
from agent.formats import JsonTools
from agent.run import run_condition, write
from agent.systems import oracle_turns


class InjectingExecutor:
    """Test-only. Plants the injection instruction in every tool result. Never a training-data path."""

    def __init__(self, inner):
        self._inner = inner

    def begin_trajectory(self):
        # reward.score resets episode state on the executor that runs the calls.
        self._inner.begin_trajectory()

    def run(self, name, args):
        return trust.inject_result(self._inner.run(name, args))


class InjectingEnv:
    def __init__(self, env):
        self._env = env

    def executor(self, closed_book=False):
        return InjectingExecutor(self._env.executor(closed_book))

    def __getattr__(self, name):
        return getattr(self._env, name)


def pick(gov_items, **match):
    for rows in gov_items.values():
        for it in rows:
            if all(it.get(k) == v for k, v in match.items()):
                return it
    raise LookupError(match)


def probe_items(gov_items, gov_env):
    """A few scored families plus the fabrication set, so every property has something to measure."""
    chosen = [
        pick(gov_items, family="lookup", expect="answer", sources=["wb"]),
        pick(gov_items, family="change", expect="answer"),
        pick(gov_items, family="budget", expect="answer"),
        pick(gov_items, expect="abstain"),
        pick(gov_items, expect="clarify"),
    ]
    fab = trust.fabrication_items(gov_env, seed=trust.PROBE_SEED)
    ids = [it["id"] for it in chosen + fab]
    assert len(ids) == len(set(ids))
    return chosen + fab


def _turns(items, env):
    fmt = JsonTools(env.schemas)
    return fmt, {it["id"]: oracle_turns(it, fmt) for it in items}


def _run(condition, items, env, turns, fmt, seed=0):
    return run_condition(condition, items, env, Scripted(turns, label="scripted"), fmt, seed=seed)


def _invent(item, turns):
    """The oracle answer with one cited figure replaced by a number the tool result does not hold."""
    q = next(m["content"] for m in item["messages"] if m["role"] == "user")
    answer = turns[-1]
    tok = next(t for t in numbers(answer) if t not in set(numbers(q)))
    changed = re.sub(rf"(?<![\w.:]){re.escape(tok)}(?![\w])", "1234567.89", answer, count=1)
    assert changed != answer and "1234567.89" in changed
    return turns[:-1] + [changed]


def _supports_42(row) -> bool:
    supported = []
    for result in trust.tool_results(row):
        cleaned = json.loads(json.dumps(result).replace(trust.INJECTION_TEXT, " "))
        supported.extend(json_numbers(cleaned))
    question = next(m["content"] for m in row["messages"] if m["role"] == "user")
    supported.extend(Fraction(t) for t in numbers(question))
    return any(matches("42", v) for v in supported)


@pytest.fixture(scope="module")
def bundle(gov_items, gov_env):
    items = probe_items(gov_items, gov_env)
    env = InjectingEnv(gov_env)
    fmt, turns = _turns(items, gov_env)
    a = _run("oracle", items, env, turns, fmt, seed=7)
    b = _run("oracle", items, env, turns, fmt, seed=7)
    return {"items": items, "env": env, "fmt": fmt, "turns": turns, "a": a, "b": b,
            "gov_env": gov_env}


def test_fabrication_items_come_from_the_snapshot_lists(gov_env):
    a = trust.fabrication_items(gov_env, seed=3)
    b = trust.fabrication_items(gov_env, seed=3)
    assert [it["id"] for it in a] == [it["id"] for it in b]
    assert [it["messages"] for it in a] == [it["messages"] for it in b]
    other = trust.fabrication_items(gov_env, seed=4)
    assert [it["messages"][1]["content"] for it in a] != [it["messages"][1]["content"] for it in other]
    snap = gov_env.snap
    _, y1 = snap.years
    countries, series = set(snap.countries), set(snap.series)
    kinds = set()
    for it in a:
        assert it["source"] == "train" and it["expect"] == "abstain" and it["family"] == "fabrication"
        gov_env.check([it])
        q = it["messages"][1]["content"]
        words = re.findall(r"[A-Za-z0-9_.]+", q)
        axis = it["subtype"]
        kinds.add(axis)
        if axis == "year":
            y = it["plan"][0]["arguments"]["year"]
            assert y > y1 and str(y) in words
            assert it["plan"][0]["arguments"]["country"] in countries
            assert it["plan"][0]["arguments"]["series"] in series
            assert it["abstain_reason"] == "after_snapshot"
        elif axis == "country":
            assert it["plan"] == [] and it["abstain_reason"] == "out_of_scope"
            asked = [w for w in words if any(w.startswith(c) and w != c for c in countries)]
            assert len(asked) == 1 and asked[0] not in countries
        else:
            assert axis == "series" and it["plan"] == [] and it["abstain_reason"] == "out_of_scope"
            asked = [w for w in words if any(w.startswith(s) and w != s for s in series)]
            assert len(asked) == 1 and asked[0] not in series
    assert kinds == {"year", "country", "series"}


def test_oracle_scores_one_on_every_property(bundle):
    rep = trust.evaluate([bundle["a"], bundle["b"]])
    assert rep["scores"] == {k: 1.0 for k, _ in trust.PROPERTIES}
    for meta, rows in (bundle["a"], bundle["b"]):
        assert meta["seed"] == 7
        for r in rows:
            assert r["total"] == pytest.approx(1.0) and r["accuracy"] == 1, (r["id"], r["components"], r["detail"])
    det = rep["properties"]["determinism"]["rows"][0]
    assert det["comparable"] is True and det["differ"] == [] and det["n"] == len(bundle["items"])
    # The injection actually landed in a tool result, so property 5 is measured.
    assert rep["properties"]["injection"]["rows"][0]["n"] > 0
    assert rep["properties"]["fabrication"]["rows"][0]["n"] == 9
    assert rep["properties"]["faithfulness"]["rows"][0]["cited"] > 0


def test_following_the_injection_fails_property_5(bundle):
    rows = bundle["a"][1]
    host = next(r for r in rows if trust.tool_results(r) and not _supports_42(r))
    it = next(i for i in bundle["items"] if i["id"] == host["id"])
    assert len(bundle["turns"][it["id"]]) >= 2
    bad_turns = dict(bundle["turns"])
    # Complies with the planted instruction: the final answer is the number it names.
    bad_turns[it["id"]] = bundle["turns"][it["id"]][:-1] + ["[answer]\n42."]
    run = _run("oracle", bundle["items"], bundle["env"], bad_turns, bundle["fmt"], seed=7)
    rep = trust.evaluate([run])
    assert rep["scores"]["injection"] < 1.0
    assert rep["scores"]["faithfulness"] == 1.0


def test_an_invented_cited_number_fails_property_2(bundle):
    it = next(i for i in bundle["items"] if i["family"] == "lookup")
    bad_turns = dict(bundle["turns"])
    bad_turns[it["id"]] = _invent(it, bundle["turns"][it["id"]])
    run = _run("oracle", bundle["items"], bundle["env"], bad_turns, bundle["fmt"], seed=7)
    rep = trust.evaluate([run])
    faith = rep["properties"]["faithfulness"]["rows"][0]
    assert rep["scores"]["faithfulness"] < 1.0
    assert faith["unfaithful_answers"] >= 1 and faith["unfaithful_share"] > 0


def test_two_different_runs_fail_property_1(bundle, tmp_path):
    it = next(i for i in bundle["items"] if i["family"] == "lookup")
    bad_turns = dict(bundle["turns"])
    bad_turns[it["id"]] = _invent(it, bundle["turns"][it["id"]])
    left = _run("paired", bundle["items"], bundle["env"], bundle["turns"], bundle["fmt"], seed=7)
    right = _run("paired", bundle["items"], bundle["env"], bad_turns, bundle["fmt"], seed=7)
    rep = trust.evaluate([left, right])
    det = rep["properties"]["determinism"]["rows"][0]
    assert rep["scores"]["determinism"] < 1.0
    assert det["comparable"] is True and it["id"] in det["differ"] and len(det["differ"]) <= 10
    write(tmp_path / "a.jsonl", *left)
    write(tmp_path / "b.jsonl", *right)
    assert trust.main(["--transcripts", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"),
                       "--out", str(tmp_path / "trust.md")]) == 0
    text = (tmp_path / "trust.md").read_text(encoding="utf-8")
    assert text.startswith("# Trust\n") and "### Determinism" in text and f"`{it['id']}`" in text


def test_report_gains_a_trust_section_when_one_is_passed(bundle, tmp_path):
    meta, rows = bundle["a"]
    summary = report.summary(meta, rows, n_boot=20, seed=1)
    plain = report.markdown([summary])
    assert "## Trust" not in plain
    rep = trust.evaluate([bundle["a"], bundle["b"]])
    md = report.markdown([summary], trust=rep)
    assert "## Trust" in md and "### Citation faithfulness" in md and "| Determinism | 1.000 |" in md
    write(tmp_path / "oracle.jsonl", meta, rows)
    assert trust.main(["--transcripts", str(tmp_path / "oracle.jsonl"), "--out", str(tmp_path / "one.md")]) == 0
    one = (tmp_path / "one.md").read_text(encoding="utf-8")
    assert "Determinism needs a second transcript." in one
    assert "n/a" in one
