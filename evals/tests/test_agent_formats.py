"""Gemma 4 reply parsing: thought-channel blocks are removed before the scan, counted, and never scored."""

import json

import pytest
from clara_train import gemma4 as g4
from clara_train.render import ANSWER_TAGS, parse_completion, tool_call_line

from agent.formats import CHANNEL_CLOSE, CHANNEL_OPEN, THOUGHT, Gemma4
from agent.systems import oracle_turns

KEYS = ("gemma-4-12B-it", "gemma-4-E4B-it")
ARGS = {"country": "JAM", "series": "GOV_WGI_CC.EST", "year": 2008}
CALL = g4.CALL_OPEN + 'call:get_indicator{country:<|"|>JAM<|"|>,series:<|"|>GOV_WGI_CC.EST<|"|>,year:2008}' \
    + g4.CALL_CLOSE
ANSWER = "[answer] O controle da corrupção na Jamaica em 2008 é -0.2901379 [wb:wdi:GOV_WGI_CC.EST:JAM:2008]."
EMPTY = CHANNEL_OPEN + THOUGHT + "\n" + CHANNEL_CLOSE


@pytest.fixture(scope="module")
def templates(gov_paths):
    return {k: g4.Template.load(gov_paths["templates"], k) for k in KEYS}


@pytest.fixture(scope="module")
def fmt(gov_env, templates):
    return Gemma4(gov_env.schemas, templates["gemma-4-12B-it"])


def legacy_parse(fmt, text):
    """`Gemma4.parse` as it was before thought channels were removed: the reference for replies without one."""
    body = text
    for stop in fmt.STOPS:
        if body.endswith(stop):
            body = body[:-len(stop)]
            break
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
        errors.append(f"offset {i}: text outside a call or answer")
        lines.extend(f"#{ln}" for ln in body[i:j].split("\n") if ln.strip())
        i = j
    return calls, answer, errors, "\n".join(lines)


def fields(r):
    return r.calls, r.answer, r.errors, r.segment


@pytest.mark.parametrize("key", KEYS)
def test_token_strings_are_the_pinned_ones(gov_paths, key):
    cfg = json.loads(g4.read_pinned(gov_paths["templates"], key, "tokenizer_config.json"))
    assert (cfg["soc_token"], cfg["eoc_token"]) == (CHANNEL_OPEN, CHANNEL_CLOSE)
    thinking = cfg["response_template"]["fields"]["thinking"]
    assert (thinking["open"], thinking["close"]) == (CHANNEL_OPEN + THOUGHT + "\n", CHANNEL_CLOSE)
    src = g4.read_pinned(gov_paths["templates"], key, "chat_template.jinja").decode("utf-8")
    assert "'" + CHANNEL_OPEN + THOUGHT + "\\n' + thinking_text + '\\n" + CHANNEL_CLOSE + "'" in src


def test_transcript_example_parses_to_the_call_and_the_answer(fmt):
    """eval-gemma-4-12b-gov tools-base: the call, an empty thought channel, then the answer."""
    r = fmt.parse(CALL + EMPTY + ANSWER + g4.TURN_END)
    assert r.calls == [("get_indicator", ARGS)] and r.answer == ANSWER and r.errors == []
    assert (r.thought_channels, r.thought_chars) == (1, 0)
    assert r.segment == tool_call_line("get_indicator", ARGS) + "\n" + ANSWER
    assert "#" not in r.segment and CHANNEL_OPEN not in r.segment
    scored = parse_completion(r.segment)
    assert scored["calls"] == [("get_indicator", ARGS)] and scored["answer"] == ANSWER


def test_answer_turn_after_a_tool_response(fmt):
    r = fmt.parse(EMPTY + ANSWER + g4.TURN_END)
    assert (r.calls, r.answer, r.errors, r.segment) == ([], ANSWER, [], ANSWER)
    assert (r.thought_channels, r.thought_chars) == (1, 0)


def test_non_empty_thought_before_a_call_is_removed(fmt):
    thought = "The question asks for control of corruption.\nget_indicator takes ISO3."
    r = fmt.parse(CHANNEL_OPEN + THOUGHT + "\n" + thought + "\n" + CHANNEL_CLOSE + CALL + g4.RESP_OPEN)
    assert r.calls == [("get_indicator", ARGS)] and r.answer is None and r.errors == []
    assert (r.thought_channels, r.thought_chars) == (1, len(thought))
    assert r.segment == tool_call_line("get_indicator", ARGS)


def test_every_block_is_removed_and_counted(fmt):
    r = fmt.parse(EMPTY + CALL + "\n" + CHANNEL_OPEN + THOUGHT + "\nabc\n" + CHANNEL_CLOSE + ANSWER)
    assert r.calls == [("get_indicator", ARGS)] and r.answer == ANSWER and r.errors == []
    assert (r.thought_channels, r.thought_chars) == (2, 3)


@pytest.mark.parametrize("text", [
    CHANNEL_OPEN + THOUGHT + "\n" + ANSWER,
    CHANNEL_OPEN + THOUGHT + "\nstill thinking" + g4.TURN_END,
    CALL + CHANNEL_OPEN + THOUGHT + "\n",
])
def test_unterminated_block_is_still_an_error(fmt, text):
    r = fmt.parse(text)
    assert r.thought_channels == 0 and r.thought_chars == 0
    assert any("text outside a call or answer" in e for e in r.errors)
    assert fields(r) == legacy_parse(fmt, text)
    assert "#" + CHANNEL_OPEN + THOUGHT in r.segment.split("\n")


def test_unclosed_block_does_not_swallow_a_later_closed_one(fmt):
    r = fmt.parse(CHANNEL_OPEN + THOUGHT + "\nx" + EMPTY + ANSWER)
    assert r.thought_channels == 1 and r.answer is None and len(r.errors) == 1
    assert r.segment.split("\n")[0] == "#" + CHANNEL_OPEN + THOUGHT


def test_other_channels_are_not_removed(fmt):
    text = CHANNEL_OPEN + "final\n" + CHANNEL_CLOSE + ANSWER
    r = fmt.parse(text)
    assert r.thought_channels == 0 and r.errors and fields(r) == legacy_parse(fmt, text)


def test_replies_without_a_channel_parse_exactly_as_before(gov_items, gov_env, templates):
    """Gold turns from the fixture build under both pinned templates, and the same turns with junk around them."""
    items = gov_items["dev"] + gov_items["test-template"]
    replies = []
    for key in KEYS:
        fmt = Gemma4(gov_env.schemas, templates[key])
        replies += [(fmt, t) for it in items for t in oracle_turns(it, fmt)]
    assert len(replies) >= 3 and any(g4.CALL_OPEN in t for _, t in replies)
    assert any(t.lstrip().startswith(ANSWER_TAGS) for _, t in replies)
    junk = [(f, w) for f, t in replies[:40]
            for w in ("preamble\n" + t, t + "\ntrailing", "x " + t.replace("{", "{{", 1))]
    for fmt, text in replies + junk:
        assert CHANNEL_OPEN not in text
        r = fmt.parse(text)
        assert fields(r) == legacy_parse(fmt, text), text
        assert (r.thought_channels, r.thought_chars) == (0, 0) and r.raw == text
