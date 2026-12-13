import copy
import re

import pytest

from clara_train.cells import parse_cell as parse_cell_id
from clara_train import gates
from clara_train.build import Builder


def _with_answer(it, answer):
    it = copy.deepcopy(it)
    it["messages"][-1]["content"] = answer
    return it


def _reasons(it, guard, snap):
    return {r for r, _ in gates.check(it, guard, snap.licences)}


def test_built_items_pass_every_gate(items, guard, snap):
    for it in items:
        assert gates.check(it, guard, snap.licences) == [], it["id"]


def test_ungrounded_number_is_refused(pick, guard, snap):
    it = pick(subtype="lookup", sources=["wb"])
    ans = it["messages"][-1]["content"]
    tok = re.search(r"(\d)(?=\D*\[wb:)", ans)
    changed = ans[:tok.start(1)] + str((int(tok.group(1)) + 1) % 10) + ans[tok.end(1):]
    bad = _with_answer(it, changed)
    with pytest.raises(gates.GateRefused) as e:
        gates.enforce(bad, guard, snap.licences)
    assert "ungrounded_number" in e.value.reasons


def test_uncited_figure_is_refused(pick, guard, snap):
    it = pick(subtype="lookup", sources=["wb"])
    bad = _with_answer(it, re.sub(r" \[wb:[^\]]+\]", "", it["messages"][-1]["content"]))
    assert _reasons(bad, guard, snap) == {"uncited_figure"}


def test_citation_no_tool_returned_is_refused(pick, guard, snap):
    it = pick(subtype="lookup", sources=["wb"])
    s, c, y = parse_cell_id(gates.tool_results(it)[0]["cite"][0]["id"])
    other = f"wb:wdi:{s}:{c}:{y - 1}"
    bad = _with_answer(it, it["messages"][-1]["content"] + f" [{other}]")
    assert _reasons(bad, guard, snap) == {"unknown_citation"}


class _Pinned:
    """An rng whose choice returns a given cell: builds an item on a cell the builder would never draw."""

    def __init__(self, cell):
        self.cell = cell

    def choice(self, seq):
        return self.cell

    def randrange(self, n):
        return 0


def test_a_leaked_bench_cell_is_refused(snap, guard):
    leaked = sorted(c for c in guard.cells if snap.present(c))
    assert leaked, "fixture overlap with the bench fixture is needed for this test"
    unguarded = Builder(snap, None, 7)
    it = unguarded.lookup(_Pinned(leaked[0]), "en")
    with pytest.raises(gates.GateRefused) as e:
        gates.enforce(it, guard, snap.licences)
    assert e.value.reasons == ["leak_cell"]


def test_the_guarded_builder_never_draws_a_bench_cell(snap, guard, items):
    b = Builder(snap, guard, 7)
    assert not (set(b.present) & guard.cells) and not (set(b.missing) & guard.cells)
    touched = set().union(*(gates.item_cells(it) for it in items))
    assert not (touched & guard.cells)


def test_a_bench_template_sentence_is_refused(pick, guard, snap):
    it = copy.deepcopy(pick(subtype="lookup", sources=["wb"]))
    frag = guard.fragments[0]
    it["messages"][1]["content"] = it["messages"][1]["content"] + " " + frag
    assert _reasons(it, guard, snap) == {"leak_template"}


def test_a_series_without_cc_by_record_is_refused(pick, guard, snap):
    it = pick(subtype="lookup", sources=["wb"])
    s = parse_cell_id(gates.tool_results(it)[0]["cite"][0]["id"])[0]
    licences = copy.deepcopy(snap.licences)
    licences[s]["licence_type"] = "CC BY-NC 4.0"
    assert {r for r, _ in gates.check(it, guard, licences)} == {"licence"}


def test_an_infeasible_item_with_an_allocation_is_refused(pick, guard, snap):
    it = pick(subtype="infeasible")
    core = re.search(r"\[core:[0-9a-f]{16}\]", it["messages"][-1]["content"]).group(0)
    bad = _with_answer(it, it["messages"][-1]["content"] + f"\n- teacher training: 3.50 units {core}")
    assert "infeasible_allocation" in _reasons(bad, guard, snap)
