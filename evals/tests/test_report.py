from pathlib import Path

from clara_evals.report import report

EVALS = Path(__file__).resolve().parents[1]
FIXTURE_MANIFEST = EVALS / "tests" / "fixtures" / "manifest.json"


def test_report_on_fixture_names_every_required_number():
    text = report(FIXTURE_MANIFEST, per_cell=2, per_fact=2, n_boot=50)
    for needle in ("`bench/out/items.jsonl`", "`bench/out/parallel.jsonl`", "`bench/out/mask.json`",
                   "## Unanswerable items by series", "| noisy-oracle |", "masked_root", "exchangeable",
                   "cross-validated series", "two-sided", "either direction", "covers 0", "reverse rule leak",
                   "optimistic upper bound", "oracle-of-series", "unanswerable fraction", "held-out rows",
                   "cannot measure", "undefined bootstrap", "Seed stability", "20261034",
                   "| pooled |", "| masked |", "| natural | n/a: no items in this stratum",
                   "oracle, 10 facts:", "noisy-oracle, 10 facts:", "| es-en | pt-en |",
                   "cited_accuracy_lenient", "Main-slice unanswerable strata", "v0 slice"):
        assert needle in text, needle
    for gone in ("sparse-abstainer", "Threshold sweep", "degenerate", "max over thresholds"):
        assert gone not in text, gone
    assert text == report(FIXTURE_MANIFEST, per_cell=2, per_fact=2, n_boot=50)
