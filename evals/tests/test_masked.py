"""Masked view, exchangeable held-out lookup slots, two-sided cross-validated series leak gate."""

from pathlib import Path

import pytest
from clara_receipts_verify.merkle import verify_inclusion

from clara_evals.build import (
    DEFAULT_SEED,
    BuildError,
    build,
    build_parallel,
    exchangeable_mask,
    gate_verdict,
    leak_gate,
    leak_gate_verdict,
    lookup_pool,
    plan_lookups,
    prepare_snapshot,
    unanswerable_by_stratum,
)
from clara_evals.canonical import dumps, jsonl_bytes
from clara_evals.score import cv_series_leak
from clara_evals.snapshot import mask_document, mask_sha256, select_mask_equalised

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST = FIXTURES / "manifest.json"


def test_oracle_cannot_see_masked_cells(raw_snap, snap, mask_doc):
    assert mask_doc["cells"]
    assert snap.masked_root != raw_snap.raw_root
    raw_root = bytes.fromhex(raw_snap.raw_root)
    masked_root = bytes.fromhex(snap.masked_root)
    for cid in mask_doc["cells"]:
        assert raw_snap.present(cid)
        assert snap.value(cid) is None
        assert not snap.present(cid)
        assert cid not in snap.cell_chunk
        chunk_id, _ = raw_snap.cell_chunk[cid]
        index, leaf = raw_snap.tree.leaf(chunk_id)
        _, path = raw_snap.tree.proof(chunk_id)
        assert verify_inclusion(bytes.fromhex(leaf["leaf_hash"]), index, raw_snap.tree.tree.size, path, raw_root)
        assert not verify_inclusion(
            bytes.fromhex(leaf["leaf_hash"]), index, raw_snap.tree.tree.size, path, masked_root
        )


def test_mask_is_exactly_the_held_out_slots(raw_snap, snap, mask_doc, items):
    par = build_parallel(snap, per_fact=2, per_cell=2)
    held = {it["params"]["cells"][0] for it in items + par if it["type"] == "unanswerable"}
    assert held == set(mask_doc["cells"])
    assert mask_doc["slots"] == {"main": [6, 6], "parallel": [2, 2]}
    main_cells = {it["params"]["cells"][0] for it in items if len(it["params"]["cells"]) == 1}
    par_cells = {it["params"]["cells"][0] for it in par if len(it["params"]["cells"]) == 1}
    assert not main_cells & par_cells


def test_plan_lookups_holds_out_exactly_n_from_raw_present_cells(raw_snap):
    pool = lookup_pool(raw_snap)
    assert not set(pool) & set(raw_snap.natural_missing)
    answerable, heldout = plan_lookups(pool, DEFAULT_SEED, 6)
    assert len(answerable) == len(heldout) == 6
    assert len(set(answerable + heldout)) == 12
    assert plan_lookups(pool, DEFAULT_SEED, 6) == (answerable, heldout)
    assert plan_lookups(pool, DEFAULT_SEED + 1, 6) != (answerable, heldout)


def test_build_refuses_a_view_that_does_not_hold_out_the_plan(raw_snap):
    cells, _ = select_mask_equalised(raw_snap, DEFAULT_SEED)
    with pytest.raises(BuildError, match="hold out the planned"):
        build(raw_snap.masked(cells), per_cell=2)


def test_two_builds_byte_identical_items_mask_masked_root(raw_snap):
    a_cells, a_meta = exchangeable_mask(raw_snap, DEFAULT_SEED, 2, 2)
    b_cells, b_meta = exchangeable_mask(raw_snap, DEFAULT_SEED, 2, 2)
    assert a_cells == b_cells
    doc_a = mask_document(DEFAULT_SEED, a_cells, mode="exchangeable", **a_meta)
    doc_b = mask_document(DEFAULT_SEED, b_cells, mode="exchangeable", **b_meta)
    assert dumps(doc_a) == dumps(doc_b)
    assert mask_sha256(doc_a) == mask_sha256(doc_b)
    snap_a = raw_snap.masked(a_cells)
    snap_b = raw_snap.masked(b_cells)
    assert snap_a.masked_root == snap_b.masked_root
    assert jsonl_bytes(build(snap_a, per_cell=2)) == jsonl_bytes(build(snap_b, per_cell=2))


def test_prepare_snapshot_matches_session_fixture(snap, mask_doc):
    _, view, doc = prepare_snapshot(MANIFEST, DEFAULT_SEED, per_cell=2, per_fact=2)
    assert doc == mask_doc
    assert view.masked_root == snap.masked_root


def test_committed_fixture_mask_and_items(raw_snap, snap, mask_doc, items):
    committed_mask = (FIXTURES / "mask.json").read_bytes()
    assert committed_mask == (dumps(mask_doc) + "\n").encode()
    assert (FIXTURES / "items.jsonl").read_bytes() == jsonl_bytes(items)
    assert snap.masked_root is not None


def test_unanswerable_strata(items, mask_doc):
    # Natural gaps are never asked: their share would differ by series.
    assert unanswerable_by_stratum(items) == {"masked": 6}
    for it in items:
        if it["type"] != "unanswerable":
            assert "stratum" not in it
            continue
        assert it["params"]["cells"][0] in mask_doc["cells"]


def test_equalised_mask_rates_within_tolerance(raw_snap):
    """The v0.2 view, still used by the quota construction the regression tests rebuild."""
    cells, meta = select_mask_equalised(raw_snap, DEFAULT_SEED)
    rates = raw_snap.masked(cells).missing_rates()
    assert max(rates.values()) - min(rates.values()) <= meta["tolerance"] + 1e-12
    for s, r in meta["achieved_rates"].items():
        assert abs(rates[s] - r) < 1e-12


def _lookup_item(i: int, series: str, unanswerable: bool, stratum: str = "natural") -> dict:
    """A lookup-worded item on its own cell (country-year from i), so ids and cells never repeat."""
    country, year = f"Q{chr(65 + i // 26 % 26)}{chr(65 + i % 26)}", 2000 + i // 676
    cell = f"wb:wdi:{series}:{country}:{year}"
    return {
        "id": f"{'unanswerable' if unanswerable else 'lookup'}-{series}-{i:03d}",
        "type": "unanswerable" if unanswerable else "lookup",
        "lang": "en",
        "gold": "abstain" if unanswerable else {"kind": "number", "value": "1"},
        "params": {"series": series, "countries": [country], "years": [year], "cells": [cell]},
        **({"stratum": stratum} if unanswerable else {}),
    }


def _unique(items: list[dict]) -> list[dict]:
    assert len({it["id"] for it in items}) == len(items)
    assert len({it["params"]["cells"][0] for it in items}) == len(items)
    return items


def test_gate_fails_when_one_series_monopolises_unanswerables():
    """The v0.1 failure mode: one series carries almost every unanswerable."""
    items, i = [], 0
    for k in range(40):
        for series, u in (("SI.POV.GINI", True), ("SI.POV.GINI", False), ("SP.POP.TOTL", False)):
            items.append(_lookup_item(i, series, u))
            i += 1
        if k < 2:
            items.append(_lookup_item(i, "SP.POP.TOTL", True))
            i += 1
    gate = leak_gate(_unique(items), n_boot=400)
    assert leak_gate_verdict(gate["pooled"]) == "fail", gate["pooled"]
    assert gate["pooled"]["ci95"][0] > 0
    assert gate_verdict(gate) == "fail"


def test_cv_leak_point_inside_ci_on_fixture(items):
    leak = cv_series_leak(items, n_boot=400)
    if leak["value"] is None or leak["ci95"] is None:
        assert leak["abstained"] == 0
        return
    lo, hi = leak["ci95"]
    assert lo <= leak["value"] <= hi, leak


def test_two_sided_gate_fails_ci_entirely_below_zero():
    """A CI entirely below 0 means the reverse rule profits; the gate fails it like a positive leak."""
    leak = {"value": -0.2, "ci95": [-0.3, -0.1], "abstained": 10, "insufficient_data": False}
    assert leak_gate_verdict(leak) == "fail"
    leak = {"value": 0.2, "ci95": [0.1, 0.3], "abstained": 10, "insufficient_data": False}
    assert leak_gate_verdict(leak) == "fail"
    leak = {"value": -0.02, "ci95": [-0.1, 0.05], "abstained": 10, "insufficient_data": False}
    assert leak_gate_verdict(leak) == "pass"


def test_gate_fails_when_any_stratum_fails():
    ok = {"value": 0.0, "ci95": [-0.1, 0.1], "abstained": 10, "insufficient_data": False}
    bad = {"value": 0.15, "ci95": [0.05, 0.25], "abstained": 10, "insufficient_data": False}
    assert gate_verdict({"pooled": ok, "masked": ok}) == "pass"
    assert gate_verdict({"pooled": ok, "masked": ok, "natural": bad}) == "fail"
    assert gate_verdict({"pooled": ok, "masked": dict(ok, value=None, abstained=0)}) == "cannot_measure"


def test_cv_leak_no_abstentions_is_undefined_not_zero():
    """Single series ⇒ share never exceeds base ⇒ no abstentions ⇒ undefined, not 0."""
    items = []
    for i in range(40):
        items.append(_lookup_item(2 * i, "A", True))
        items.append(_lookup_item(2 * i + 1, "A", False))
    leak = cv_series_leak(_unique(items), n_boot=100)
    assert leak["abstained"] == 0
    assert leak["value"] is None, leak
    assert leak_gate_verdict(leak) == "cannot_measure"
