"""Adversarial series-share abstainers in both directions, against the shipped and the v0.2 construction.

The CV rule learns per-series unanswerable shares on training folds and abstains on held-out items whose series
share is above (or below) the training base rate. On the shipped construction neither direction may show a leak
whose CI excludes 0, pooled or per stratum; on the v0.2 exact-quota construction both must be caught.

The tests run on a synthetic cell table shaped like the pinned snapshot (7 series x 33 countries x 24 years, with
each series' natural-gap count as measured on it), so they need neither the snapshot nor the network.
"""

import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from clara_evals import manifest as mf
from clara_evals.build import (
    DEFAULT_SEED,
    build,
    gate_verdict,
    plan_lookups,
    plan_quota,
    prepare_snapshot,
)
from clara_evals.score import CV_DIRECTIONS, cv_leaks_by_stratum, lookup_worded
from clara_evals.series import cell_id
from clara_evals.snapshot import select_mask_equalised

SOURCE_MANIFEST = Path(__file__).resolve().parents[1] / "sources" / "manifest.json"
# Natural-gap cells per series in the 2026-10-30 snapshot (LAC-33, 2000-2023), counted by Snapshot.natural_missing.
NATURAL_GAPS = {"FP.CPI.TOTL.ZG": 63, "NY.GDP.PCAP.CD": 3, "SE.XPD.TOTL.GD.ZS": 208, "SI.POV.GINI": 449,
                "SL.UEM.TOTL.ZS": 96, "SP.DYN.LE00.IN": 0, "SP.POP.TOTL": 0}
COUNTRIES = [f"Q{chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(33)]
YEARS = range(2000, 2024)
N = 60  # lookup and unanswerable items in the shipped main slice (20 per language)


@pytest.fixture(scope="module")
def table() -> dict:
    rng = random.Random("synthetic-wdi")
    cells = {}
    for s, gaps in NATURAL_GAPS.items():
        ids = [cell_id(s, c, y) for c in COUNTRIES for y in YEARS]
        missing = set(rng.sample(ids, gaps))
        cells.update({cid: None if cid in missing else 1 for cid in ids})
    return cells


def _items(answerable: list[str], unanswerable: list[str], stratum) -> list[dict]:
    out = []
    for cid, u in [(c, False) for c in answerable] + [(c, True) for c in unanswerable]:
        series = cid.split(":")[2]
        it = {"id": f"{'unanswerable' if u else 'lookup'}:{cid}", "type": "unanswerable" if u else "lookup",
              "gold": "abstain" if u else {"kind": "number", "value": "1"},
              "params": {"series": series, "cells": [cid]}}
        if u:
            it["stratum"] = stratum(cid)
        out.append(it)
    assert len({it["params"]["cells"][0] for it in out}) == len(out)
    return out


def shipped(cells: dict, seed: int) -> list[dict]:
    answerable, heldout = plan_lookups([c for c, v in cells.items() if v is not None], seed, N)
    return _items(answerable, heldout, lambda _: "masked")


def quota_v02(cells: dict, seed: int) -> list[dict]:
    """#25: equalised view, then per-series quotas that match unanswerable fractions within one item."""
    mask, _ = select_mask_equalised(SimpleNamespace(cells=cells), seed)
    masked = set(mask)
    present = sorted(c for c, v in cells.items() if v is not None and c not in masked)
    natural = sorted(c for c, v in cells.items() if v is None)
    lookups, unans = plan_quota(present, natural, sorted(masked), N, N, seed)
    return _items(lookups, unans, lambda c: "masked" if c in masked else "natural")


@pytest.mark.parametrize("direction", CV_DIRECTIONS)
def test_adversarial_series_share_abstainer_finds_no_leak_on_shipped_construction(table, direction):
    items = shipped(table, DEFAULT_SEED)
    assert len(lookup_worded(items)) == 2 * N
    leaks = cv_leaks_by_stratum(items, n_boot=1000, direction=direction)
    for name, leak in leaks.items():
        lo, hi = leak["ci95"]
        assert lo <= 0 <= hi, (direction, name, leak["value"], leak["ci95"])


@pytest.mark.parametrize("direction", CV_DIRECTIONS)
def test_adversarial_series_share_abstainer_is_caught_on_quota_construction(table, direction):
    leaks = cv_leaks_by_stratum(quota_v02(table, DEFAULT_SEED), n_boot=1000, direction=direction)
    assert set(leaks) == {"pooled", "masked", "natural"}
    lo, hi = leaks["pooled"]["ci95"]
    # Quotas make each held-out fold the mirror of its training folds: the above rule loses, the below rule wins.
    if direction == "above":
        assert hi < 0, leaks["pooled"]
    else:
        assert lo > 0, leaks["pooled"]
    assert gate_verdict(leaks) == "fail"


def test_leak_gate_passes_on_pinned_snapshot_for_shipped_seed_and_four_more():
    """The shipped construction on the real snapshot (needs `make restore`; skipped offline)."""
    m = mf.load(SOURCE_MANIFEST)
    if mf.verify(m, SOURCE_MANIFEST):
        pytest.skip("pinned snapshot not on disk; run `make restore`")
    for seed in range(DEFAULT_SEED, DEFAULT_SEED + 5):
        _, snap, _ = prepare_snapshot(SOURCE_MANIFEST, seed)
        leaks = cv_leaks_by_stratum(build(snap, seed=seed))
        assert gate_verdict(leaks) == "pass", (seed, {k: (v["value"], v["ci95"]) for k, v in leaks.items()})
