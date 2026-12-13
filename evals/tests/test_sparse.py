import copy
import hashlib
from collections import Counter
from pathlib import Path

import pytest

from clara_evals.build import BuildError, build, stratified_quota, unanswerable_by_series
from clara_evals.canonical import jsonl_bytes
from clara_evals.score import score
from clara_evals.series import cell_id
from clara_evals.systems import SPARSE_THRESHOLD, sparse_abstainer, sparse_series

# tests/fixtures/items.jsonl as built by v0 (uniform unanswerable sampling), before stratification.
FIXTURE_V0_SHA256 = "4e29cf129722d223680290036e83fef1e0821526c4d23e59e3bda52f3137a2c1"


def test_sparse_stratified_quota():
    assert stratified_quota({"a": 3, "b": 100, "c": 100}, 10) == {"a": 3, "b": 4, "c": 3}
    assert stratified_quota({"a": 5, "b": 5}, 10) == {"a": 5, "b": 5}
    assert stratified_quota({"b": 9, "a": 9}, 3) == {"a": 2, "b": 1}
    with pytest.raises(BuildError):
        stratified_quota({"a": 2, "b": 2}, 5)


def test_sparse_uniform_sampling_reproduces_v0(raw_snap):
    # Historical v0 draw on the raw snapshot with no mask; stratum tags are new but the cell draw matches.
    items = build(raw_snap, per_cell=2, unanswerable="uniform", masked_share=0.0)
    # Strip stratum so the hash matches the pre-stratum v0 fixture bytes.
    stripped = [{k: v for k, v in it.items() if k != "stratum"} for it in items]
    assert hashlib.sha256(jsonl_bytes(stripped)).hexdigest() == FIXTURE_V0_SHA256


@pytest.fixture
def two_sparse(raw_snap):
    """The raw fixture snapshot with life-expectancy cells blanked, so two series have missing cells."""
    s = copy.copy(raw_snap)
    s.cells = dict(raw_snap.cells)
    s.natural_missing = sorted(c for c, v in s.cells.items() if v is None)
    blank = [cell_id("SP.DYN.LE00.IN", "ARG", y) for y in (2017, 2018)]
    for cid in blank:
        s.cells[cid] = None
    s.natural_missing = sorted(c for c, v in s.cells.items() if v is None)
    s.mask = []
    return s, blank


def test_sparse_stratified_unanswerable_balances_series(two_sparse):
    s, blank = two_sparse
    # No mask: natural missing only, the v0.1 split.
    items = build(s, per_cell=2, masked_share=0.0, construction="unbalanced")
    # Life expectancy has only two missing cells: both are used and Gini takes the rest.
    assert unanswerable_by_series(items) == Counter({"SI.POV.GINI": 4, "SP.DYN.LE00.IN": 2})
    assert set(blank) <= {it["params"]["cells"][0] for it in items if it["type"] == "unanswerable"}
    uniform = build(s, per_cell=2, unanswerable="uniform", masked_share=0.0, construction="unbalanced")
    assert sum(unanswerable_by_series(uniform).values()) == 6


def test_sparse_stratified_build_is_deterministic(snap):
    assert jsonl_bytes(build(snap, per_cell=2)) == jsonl_bytes(build(snap, per_cell=2))


def test_sparse_abstainer_rule(items, snap):
    assert snap.missing_rates()["SI.POV.GINI"] > SPARSE_THRESHOLD
    sparse = sparse_series(snap)
    preds = {p["id"]: p for p in sparse_abstainer(items, snap=snap)}
    for it in items:
        p = preds[it["id"]]
        should = len(it["params"]["cells"]) == 1 and it["params"]["series"] in sparse
        assert (p.get("abstain") is True) == should, it["id"]
        if not should and it["gold"] != "abstain":
            assert p["answer"] == it["gold"]["value"]


def test_sparse_abstainer_precision_recall_by_hand(items, snap):
    sparse = sparse_series(snap)
    abst = [it for it in items if len(it["params"]["cells"]) == 1 and it["params"]["series"] in sparse]
    hits = sum(it["gold"] == "abstain" for it in abst)
    m = score(items, sparse_abstainer(items, snap=snap), snap, n_boot=10)["overall"]
    assert m["abstention_precision"]["value"] == hits / len(abst)
    assert m["abstention_recall"]["value"] == hits / sum(it["gold"] == "abstain" for it in items)


def test_sparse_abstainer_ignores_type_and_gold(items, snap):
    """Relabelling an unanswerable item as a lookup must not change whether it abstains."""
    it = next(i for i in items if i["type"] == "unanswerable")
    disguised = dict(it, type="lookup")
    a, b = (sparse_abstainer([x], snap=snap)[0].get("abstain") for x in (it, disguised))
    assert a == b


def test_sparse_abstainer_needs_snapshot(items):
    with pytest.raises(ValueError):
        sparse_abstainer(items)
