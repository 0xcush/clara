"""The planning vertical: the fiscal episode tools, the grid references, and a build that asks for them."""

import ast
import base64
import gzip
import json
from fractions import Fraction
from pathlib import Path

import pytest

from clara_core.simenv import replay
from clara_train import gemma4 as g4
from clara_train import qwen35 as q
from clara_train import simenv_items as SI
from clara_train import tools as tl
from clara_train.build import SPLITS, build, mix_for, parse_verticals
from clara_train.leak import template_fragments
from clara_train.numerals import display, short_core
from clara_train.render import gold_completion, tool_call_line
from clara_train.reward import COMPONENTS, Executor, planning_score, score
from clara_train.tools import VERTICALS, known_verticals, schemas

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST, VDEM_MANIFEST = FIXTURES / "manifest.json", FIXTURES / "vdem" / "manifest.json"
SEED, N_TRAIN, N_DEV, N_HELD = 7, 540, 80, 120


def _before() -> dict:
    """The pin in test_verticals.BEFORE, read from that file so the two tests cannot drift."""
    src = Path(__file__).with_name("test_verticals.py").read_text(encoding="utf-8")
    start = src.index("BEFORE = ") + len("BEFORE = ")
    end = src.index("\n}\n", start) + 2
    return ast.literal_eval(src[start:end])


def _calls(it):
    return [c for m in it["messages"] if m["role"] == "assistant" for c in m.get("tool_calls") or []]


def _results(it):
    return [m for m in it["messages"] if m["role"] == "tool"]


def _question(it):
    return next(m["content"] for m in it["messages"] if m["role"] == "user")


def _opening():
    return {"debt": "0.6", "growth": "0.02", "inflation": "0.03", "revenue": "0.25",
            "pb": "0", "interest": "0.06", "shares": ("0.2", "0.4", "0.4")}


def _play(state, doc, seed, actions):
    reset = tl.fiscal_env_reset(None, state, doc, seed)
    out = [reset]
    for action in actions:
        out.append(tl.fiscal_env_step(None, state, reset["episode"], action))
    return out


def _bump(token: str) -> str:
    chars = list(token)
    for i in range(len(chars) - 1, -1, -1):
        if chars[i].isdigit():
            chars[i] = str((int(chars[i]) + 1) % 10)
            return "".join(chars)
    raise AssertionError(token)


def _sq_completion(it) -> str:
    env = it["params"]["env"]
    lines = [tool_call_line("fiscal_env_reset", {"config": env["config"], "seed": env["seed"]})]
    for action in env["status_quo"]:
        lines.append(tool_call_line("fiscal_env_step", {"episode": "ep-1", "action": action}))
    last = _play({}, env["config"], env["seed"], env["status_quo"])[-1]
    c = last["reward_components"]
    lines.append(SI.OUTCOME[it["lang"]].format(
        d=display(Fraction(c["terminal_debt"])), v=display(Fraction(c["violations"])),
        y=display(Fraction(c["cumulative_real_output"])),
        core=short_core(last["cite"][0]["id"])))
    return "\n".join(lines)


@pytest.fixture(scope="module")
def built_plan(tmp_path_factory, guard):
    out = tmp_path_factory.mktemp("build-planning")
    res = build(MANIFEST, out, seed=SEED, n_train=N_TRAIN, n_dev=N_DEV, n_held=N_HELD, guard=guard,
                vdem_manifest=VDEM_MANIFEST, verticals=("planning",))
    return out, res


@pytest.fixture(scope="module")
def splits_plan(built_plan):
    out, _ = built_plan
    return {name: [json.loads(line) for line in (out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
            for name in SPLITS}


@pytest.fixture(scope="module")
def pitems(splits_plan):
    rows = [it for name in SPLITS for it in splits_plan[name] if it["family"] == "planning"]
    assert rows
    return rows


@pytest.fixture(scope="module")
def ex_plan(snap):
    return Executor(snap, schemas(snap.countries, snap.series, ("planning",)))


def test_the_tools_are_declared_only_when_asked(snap):
    base = schemas(snap.countries, snap.series)
    names = {t["name"] for t in base}
    assert "fiscal_env_reset" not in names and "fiscal_env_step" not in names
    full = schemas(snap.countries, snap.series, VERTICALS)
    assert [t["name"] for t in full][len(base):] == ["appraise_projects", "fiscal_scenarios"]
    asked = schemas(snap.countries, snap.series, ("planning",))
    assert [t["name"] for t in asked][len(base):] == ["fiscal_env_reset", "fiscal_env_step"]
    both = schemas(snap.countries, snap.series, ("policy", "planning"))
    assert [t["name"] for t in both][len(base):] == ["simulate_policy", "fiscal_env_reset", "fiscal_env_step"]
    assert parse_verticals("planning, policy") == ("policy", "planning")
    g4.tool_list(asked, "scope", "schema")


def test_tool_replay_matches_replay_and_states_do_not_interfere():
    doc = SI.config_doc(2014, _opening(), "0.6", "0.55", "0.03", "0")
    ref = SI.references(doc, 1, "0", ("0.2", "0.4", "0.4"))
    assert ref is not None and ref["candidates"] >= 200
    assert ref["R_best"] >= ref["R_sq"]
    actions = ref["best"]
    one, two = _play({}, doc, 1, actions), _play({}, doc, 1, actions)
    assert json.dumps(one, sort_keys=True) == json.dumps(two, sort_keys=True)
    left, right = {}, {}
    a = tl.fiscal_env_reset(None, left, doc, 1)
    b = tl.fiscal_env_reset(None, right, doc, 1)
    assert a["episode"] == b["episode"] == "ep-1"
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    step = tl.fiscal_env_step(None, left, "ep-1", actions[0])
    other = tl.fiscal_env_step(None, right, "ep-1", actions[0])
    assert step["done"] is False and step["cite"][0]["id"].startswith("core:")
    assert set(step["reward_components"]) == {"violations", "terminal_debt", "cumulative_real_output", "smoothness"}
    assert "weighted" in step and other["debt"] == step["debt"] and other["cite"] == step["cite"]
    # The second book has not moved, so its next id is still the second episode.
    assert tl.fiscal_env_reset(None, right, doc, 2)["episode"] == "ep-2"
    # A later reset of the same inputs does not repeat the opening state.
    clone = tl.fiscal_env_reset(None, left, episode="ep-1")
    assert clone["status"] == "ok" and clone["episode"] == "ep-2" and "state" not in clone
    ep = replay(doc, 1, actions)
    last = one[-1]
    assert last["verified"] and last["done"] and "cite" in last
    assert last["weighted"] == display(ep["weighted"])
    comps, got = ep["reward_components"], last["reward_components"]
    assert got["terminal_debt"] == display(comps["terminal_debt"])
    assert got["violations"] == display(comps["violations"])
    assert got["cumulative_real_output"] == display(comps["cumulative_real_output"])
    assert len(SI.policy_grid("0", ("0.2", "0.4", "0.4"))) >= 200


def test_hand_written_sentences_are_not_bench_fragments():
    frags = template_fragments()
    for text in SI.literal_texts():
        hits = [f for f in frags if f in text]
        assert not hits, (text, hits)


def test_mix_keeps_one_and_the_default_is_unchanged():
    from clara_train.build import MIX
    assert mix_for(()) is MIX
    got = mix_for(("planning",))
    assert sum(m[2] for m in got) == 1
    assert {m[1] for m in got if m[0] == "planning"} == set(SI.SUBTYPES)


def test_planning_items_are_in_every_split(splits_plan):
    for name, rows in splits_plan.items():
        fam = [it for it in rows if it["family"] == "planning"]
        assert fam, name
    subs = {it["subtype"] for name in SPLITS for it in splits_plan[name] if it["family"] == "planning"}
    assert subs == set(SI.SUBTYPES)


def test_clarify_items_carry_the_right_expect(pitems):
    clarify = [it for it in pitems if it["subtype"] == "plan_clarify"]
    assert clarify
    for it in clarify:
        assert it["expect"] == "clarify" and it["clarify"] == "debt_ceiling"
        assert _calls(it) == []
        assert it["messages"][-1]["content"].startswith("[clarify: debt_ceiling]")
        assert "debt_ceiling" in it["messages"][0]["content"]
        assert not any(ch.isdigit() for ch in it["messages"][-1]["content"])


def test_gold_replays_and_scores_one(ex_plan, pitems):
    for it in pitems:
        s = score(it, gold_completion(it), ex_plan)
        assert s["components"] == dict.fromkeys(COMPONENTS, 1.0), (it["id"], s)
        assert s["total"] == 1.0, (it["id"], s)
        env = it["params"]["env"]
        assert env["candidates"] >= 200
        assert Fraction(env["R_best"]) - Fraction(env["R_sq"]) >= Fraction(1, 1_000_000)
        if it["expect"] != "answer":
            continue
        names = [c["name"] for c in _calls(it)]
        n_reset = names.count("fiscal_env_reset")
        assert n_reset == (2 if it["subtype"] == "plan_explain" else 1)
        assert env["horizon"] == (SI.EXPLAIN_HORIZON if it["subtype"] == "plan_explain" else SI.HORIZON)
        assert names.count("fiscal_env_step") == env["horizon"] * n_reset
        if it["subtype"] == "plan_explain":
            resets = [c["arguments"] for c in _calls(it) if c["name"] == "fiscal_env_reset"]
            assert "config" in resets[0] and set(resets[1]) == {"episode"}
        last = json.loads(_results(it)[-1]["content"])
        assert last["weighted"] == display(Fraction(env["R_best"]))
        ps = planning_score(it, gold_completion(it), ex_plan)
        assert ps["accuracy"] == 1.0 and ps["score"] == 1.0, (it["id"], ps)
        assert Fraction(ps["R"]) == Fraction(env["R_best"])


def test_status_quo_scores_zero_and_a_wrong_debt_zeros_accuracy(ex_plan, pitems):
    answered = [it for it in pitems if it["expect"] == "answer"]
    assert answered
    for it in answered:
        env = it["params"]["env"]
        sq = planning_score(it, _sq_completion(it), ex_plan)
        assert sq["accuracy"] == 1.0 and sq["score"] == 0.0, (it["id"], sq)
        assert Fraction(sq["R"]) == Fraction(env["R_sq"])
        text = gold_completion(it)
        head, ans = text.rsplit("\n[answer]", 1)
        last = json.loads(_results(it)[-1]["content"])
        debt = display(Fraction(last["reward_components"]["terminal_debt"]))
        assert debt in ans, (it["id"], debt)
        wrong = head + "\n[answer]" + ans.replace(debt, _bump(debt), 1)
        bad = planning_score(it, wrong, ex_plan)
        assert bad["accuracy"] == 0.0 and bad["score"] == 0.0, (it["id"], bad)


def test_without_the_flag_the_build_is_byte_identical(built):
    _, res = built
    assert res["files"] == _before()
    assert "verticals" not in res and "mix" not in res


# Qwen/Qwen3.5-9B tokenizer.json at the pin in sources/qwen35.json
# (sha256 5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42), gzip, with the BPE
# vocabulary and merges restricted to the ones these fixture renders use. The committed qwen35 fixture
# ships the chat template and not tokenizer.json. On these strings the segmentation matches the pinned
# file; a string that needs a dropped merge splits into more tokens, so the 4,800 check fails closed.
_QWEN_TOK_B64 = (
    "H4sIAKhP+WoC/729XbPb1pUt+ldw9qlU4tOSQnwRgDodl7wtyzolWYqkxHHbviwQBLkhkQRNkHtLtvXSeetf4VQe"
    "uvLY1clLv5wqJ+d/3TnGmAuknJx761bd9oPEBWxgYWGt+T3Hmvjm4rrdD12/vbh7Ed+ZXNy6OOyP26Y+8NT2uF7f"
    "utjVi0W3XYVDO2oXs0P/qt0OF3c//+aiW1zcTbJykmW3Lpp+e2i3B+vtF9+220W/PLSvD9/+0vodrIt1O7vp93b5"
    "sl4P7a2L9XDYd7vxcP/u4bbfb+p193V7umHYtU1Xry/u2ijbt7fOnp2/++xuMxsO9f5HefT0bx5tb/5jPLh498H9"
    "/GXbHGb7dnn27n+nw//nEfy9Mf+fh1D+H4cQ5uC/eADVuwOY969/tJfPJ3/77B/nrfP43Sd/dawXP95rJ3/n4T/S"
    "e6fvPvq6g+j68d48+7uP/5HePf+7Dzfh/GM8/G9kXL1qf6xnFz988UXb/1jPfle+Hfp+PWvq9RpPXv+/Su7/L0/m"
    "8TuPfley/fzHfPb0B5JtaTptZ0K9e/3tj/H0+G+fvukWi3X7ozw9+dunD8flj/Xu6d+ZeSf1/+pH/0C67dtdP9vW"
    "mx9n1vMfvrfdO7S7H+XZ079l8n077Prt0P4Yjy/+DqP/mM//gYy76ravfozH/lC+/Vc+98uzfvYXd7+5OLzZtfbY"
    "Tz66vHhrHs6+lUPzgz8/b786ttumveAl4xVye8I1u3V3wAX14dDut7j7WbtqX9uffvZ+d/enw7c/PXz703377U+v"
    "7d/m25+u19/+dPHet5//X198sf/ii+0XX+y+efQW/3/y9sv3Pz8dPn775T98q/PfRu/j8uH8j37HP3yubr78H3bt"
    "8D/CEe4c/uFn7/+3L754/h7beM95e1Vfd7294sXDoV/XB5vUWxfd1nzAw9kS+Zt98ObQPmqv2/UFnT7XALNhV9uM"
    "hIm2ldjM+uVyaA/DePI4tEbBnASff0xyPxysj75ph6E/n+X/H59z62LRNv2i/S/rfmOdr887f3rful3s+11/PAQP"
    "+bh9JXIKJ0Dn3fZodGqqZA5C9VFYD3a7GZD2bBKwqxqdX2IA1tk4oLm9ysza63ndnM52K6PtdrZp96v2NPjrvqnn"
    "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"
)


def _qwen_tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_str(gzip.decompress(base64.b64decode(_QWEN_TOK_B64)).decode())


def test_planning_items_fit_the_qwen_window(pitems, snap):
    """Every fixture planning item is at most 4,800 Qwen tokens in qwen35-it.

    Signature declarations are what the SFT build writes (`--native-decls signature`). Schema declarations
    are the render behind the 11,560 / 20,349 measurement. Both are checked for a planning-only build.
    A build that also declares the other verticals is checked in signature form: that is the training row.
    Schema declarations of those other tools are their own families' schemas.
    """
    tk = _qwen_tokenizer()
    full = q.load_tokenizer(Path(__file__).resolve().parent.parent / "out" / "qwen35", "qwen3.5-9b")
    template = q.Template.load(FIXTURES / "qwen35", "qwen3.5-9b")
    cases = (
        (("planning",), "signature"),
        (("planning",), "schema"),
        (known_verticals(), "signature"),
    )
    for verticals, decls in cases:
        sch = schemas(snap.countries, snap.series, verticals)
        tools = q.tool_list(sch, "scope", decls)
        totals = []
        for it in pitems:
            text = q.render(it, sch, template, tools)["text"]
            n = len(tk.encode(text, add_special_tokens=False).ids)
            if full is not None:
                assert n == len(full.encode(text, add_special_tokens=False).ids)
            totals.append(n)
        assert totals and max(totals) <= 4800, (verticals, decls, max(totals))
