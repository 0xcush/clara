import csv
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PAPER = Path(__file__).resolve().parents[1]
SCRIPT = PAPER / "scripts" / "figdata.py"
spec = importlib.util.spec_from_file_location("figdata", SCRIPT)
figdata = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figdata)


@pytest.fixture
def paper(tmp_path):
    """A copy of the inputs validate() reads, safe to corrupt."""
    shutil.copytree(PAPER / "sections", tmp_path / "sections")
    shutil.copytree(PAPER / "figures" / "data", tmp_path / "figures" / "data")
    shutil.copy(PAPER / "CLAIMS.md", tmp_path / "CLAIMS.md")
    return tmp_path


def edit(paper, name, row, **cols):
    path = paper / "figures" / "data" / f"{name}.csv"
    rows = list(csv.DictReader(path.open(newline="")))
    rows[row].update(cols)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=figdata.COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def test_every_value_is_in_its_table():
    assert figdata.validate() == []


def test_every_chart_has_rows_and_a_table_label():
    for name in figdata.CHARTS:
        rows = figdata.read_csv(PAPER / "figures" / "data" / f"{name}.csv")
        assert rows, name
        assert all(r["table"].startswith("tab:") for r in rows), name


@pytest.mark.parametrize("col,value", [("value", "0.881"), ("lo", "0.839"), ("hi", "0.918")])
def test_value_absent_from_table_fails(paper, col, value):
    edit(paper, "strict", 0, **{col: value})
    errors = figdata.validate(paper)
    assert len(errors) == 1 and f"{col} {value} does not occur in tab:eval-frontier" in errors[0]


def test_value_from_another_table_fails(paper):
    # 0.597 is the base model's score in tab:eval-qwen; tab:eval-frontier does not hold it.
    edit(paper, "strict", 5, table="tab:eval-frontier")
    assert any("0.597 does not occur in tab:eval-frontier" in e for e in figdata.validate(paper))


def test_sign_and_trailing_zero_are_ignored(paper):
    edit(paper, "strict", 0, value="0.88", lo="-0.840", hi="+0.9170")
    assert figdata.validate(paper) == []


def test_parameter_count_checked_against_x_table(paper):
    edit(paper, "size", 0, x="4.2")
    assert any("x 4.2 does not occur in tab:model-sizes" in e for e in figdata.validate(paper))


def test_claims_table_row_is_the_source_for_tab_claims(paper):
    edit(paper, "recipe", 1, claim="C14")
    assert any("value 0.843 does not occur in tab:claims" in e for e in figdata.validate(paper))


def test_unknown_table_and_claim_fail(paper):
    edit(paper, "shot", 0, table="tab:nope")
    edit(paper, "shot", 1, claim="C999")
    errors = figdata.validate(paper)
    assert any("tab:nope: no table with this label" in e for e in errors)
    assert any("claim 'C999' not in the claims table" in e for e in errors)


def test_figures_regenerate_byte_identically():
    for name in figdata.CHARTS:
        path = figdata.target(name)
        assert path.is_file(), path
        assert path.read_bytes() == figdata.render(name).encode(), f"{path.name} differs from its CSV"


def test_rendering_is_deterministic():
    for name in figdata.CHARTS:
        assert figdata.render(name) == figdata.render(name)


def test_negation_flips_strings_without_arithmetic():
    assert figdata.negate("+0.013") == "-0.013"
    assert figdata.negate("-0.060") == "+0.060"
    assert figdata.negate("0.030") == "-0.030"
    assert figdata.negate("0.000") == "0.000"
    text = figdata.render("paired")
    # tab:eval-frontier: Opus 9-shot minus the adapter is +0.013 [-0.030, +0.060].
    assert "coordinates {(-0.060,9) (0.030,9)}" in text
    assert "coordinates {(-0.013,9)}" in text


def test_check_flag_passes_on_the_committed_tree():
    out = subprocess.run([sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "0 errors" in out.stdout
