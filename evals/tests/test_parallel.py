from collections import defaultdict

import pytest

from clara_evals.build import TYPES, build_parallel, prepare_snapshot
from clara_evals.canonical import jsonl_bytes, sha256_hex
from clara_evals.check import check_items
from clara_evals.score import PARALLEL_METRICS, parallel, score
from clara_evals.systems import noisy_oracle, oracle
from clara_evals.templates import LANGS


@pytest.fixture(scope="module")
def par(snap):
    return build_parallel(snap, per_fact=2, per_cell=2)


def test_parallel_each_fact_in_every_language(par):
    by_fact = defaultdict(list)
    for it in par:
        by_fact[it["fact"]].append(it)
    assert len(by_fact) == 2 * len(TYPES)
    for fact, versions in by_fact.items():
        assert sorted(v["lang"] for v in versions) == sorted(LANGS)
        assert len({v["question"] for v in versions}) == len(LANGS)
        for key in ("type", "gold", "gold_citations", "params", "licence"):
            assert all(v[key] == versions[0][key] for v in versions), (fact, key)
        assert fact == f"{versions[0]['type']}-{versions[0]['id'].rsplit('-', 1)[1]}"


def test_parallel_is_deterministic_and_passes_audit(snap, par):
    assert jsonl_bytes(build_parallel(snap, per_fact=2, per_cell=2)) == jsonl_bytes(par)
    # Another seed holds out other cells, so it needs its own view.
    _, view7, _ = prepare_snapshot(snap.manifest_path, 7, per_cell=2, per_fact=2)
    other = build_parallel(view7, per_fact=2, seed=7, per_cell=2)
    assert sha256_hex(jsonl_bytes(other)) != sha256_hex(jsonl_bytes(par))
    assert check_items(par, snap) == []


def test_parallel_oracle_deltas_are_zero(snap, par):
    p = score(par, oracle(par), snap, n_boot=50)["parallel"]
    assert p["n_facts"] == 2 * len(TYPES) and p["langs"] == sorted(LANGS)
    for m in PARALLEL_METRICS:
        assert p["metrics"][m]["es-en"] == {"value": 0.0, "ci95": [0.0, 0.0]}
        assert p["metrics"][m]["pt-en"] == {"value": 0.0, "ci95": [0.0, 0.0]}


def test_parallel_deltas_are_paired_differences(snap, par):
    res = score(par, noisy_oracle(par, seed=0), snap, n_boot=200)
    p, by_lang = res["parallel"]["metrics"], res["by_lang"]
    for m in PARALLEL_METRICS:
        for lang in LANGS:
            assert p[m][lang]["value"] == by_lang[lang][m]["value"]
        assert p[m]["es-en"]["value"] == pytest.approx(p[m]["es"]["value"] - p[m]["en"]["value"])
        lo, hi = p[m]["pt-en"]["ci95"]
        assert lo <= hi


def test_parallel_rejects_incomplete_facts(snap, par):
    rows = score(par, oracle(par), snap, n_boot=10)["items"]
    with pytest.raises(ValueError, match="every language"):
        parallel([r for r in rows if not (r["lang"] == "pt" and r["type"] == "lookup")], n_boot=10)


def test_main_slice_has_no_fact_field(items, snap):
    assert all("fact" not in it for it in items)
    assert "parallel" not in score(items, oracle(items), snap, n_boot=10)
