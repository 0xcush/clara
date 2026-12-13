import importlib.util
import subprocess
import sys
from pathlib import Path

CHECK = Path(__file__).resolve().parents[1] / "check.py"
spec = importlib.util.spec_from_file_location("paper_check", CHECK)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

SOURCE = """\
| run | acc | delta |
|---|---|---|
| base | 0.843 | +0.030 |
| lora | 0.836 | −0.007 |
max abs error 4.59 × 10⁻⁷, lr 2.95e-4, 1,507 rows, 27.5% abstain, 2048 tokens
"""


def run(tmp_path, tex):
    (tmp_path / "src.md").write_text(SOURCE)
    sec = tmp_path / "s.tex"
    sec.write_text(tex)
    return check.numbers([sec], sources=("src.md",), root=tmp_path)


def test_passing_numbers(tmp_path):
    failures, checked, skipped = run(tmp_path, "Accuracy 0.843 (+0.030) on 1,507 rows; 27.5\\% abstain.\n")
    assert failures == [] and checked == 4 and skipped == 0


def test_table_row_and_failure_line_numbers(tmp_path):
    failures, checked, _ = run(tmp_path, "\\begin{tabular}{lr}\nbase & 0.843 \\\\\nlora & 0.835 \\\\\n")
    assert checked == 2
    assert failures == [f"{tmp_path / 's.tex'}:3: 0.835 not in sources"]


def test_verbatim_not_rounded(tmp_path):
    failures, _, _ = run(tmp_path, "accuracy 0.84 and 0.8430\n")
    assert len(failures) == 2


def test_integers_ignored(tmp_path):
    failures, checked, _ = run(tmp_path, "312 steps on 1 A100 in 2026, model Qwen3.5-9B\n")
    assert failures == [] and checked == 0


def test_sign_kept_for_negatives(tmp_path):
    # -0.030 is not +0.030; a range dash is not a sign.
    failures, _, _ = run(tmp_path, "delta -0.030; range 0.836--0.843\n")
    assert failures == [f"{tmp_path / 's.tex'}:1: -0.030 not in sources"]


def test_comments_and_reference_args_ignored(tmp_path):
    tex = (
        "% 0.999 in a comment\n"
        "See Table~\\ref{tab:0.5} \\label{sec:1.25} \\cite{gentry2.0}. % 0.111\n"
        "Plain 100\\% is not a comment start: 27.5\\%\n"
        "\\includegraphics[width=0.9\\linewidth]{fig3.14.pdf}\\vspace{0.5em}\n"
    )
    failures, checked, _ = run(tmp_path, tex)
    assert failures == [] and checked == 1


def test_escape_skips_line_and_is_counted(tmp_path):
    tex = "derived 0.007 per step % numcheck: 0.836-0.843, maintainer ok\nbad 0.5\n"
    failures, checked, skipped = run(tmp_path, tex)
    assert skipped == 1 and checked == 1 and len(failures) == 1 and ":2: 0.5 " in failures[0]


def test_escape_needs_a_reason(tmp_path):
    failures, _, skipped = run(tmp_path, "derived 0.123 % numcheck:\n")
    assert skipped == 0 and len(failures) == 1


def test_latex_forms(tmp_path):
    tex = (
        "$-0.007$ and {-}0.007 and $-$0.007\n"
        "\\num{4.59e-7}, $4.59\\times10^{-7}$, $4.59 \\times 10^{-7}$, 4.59e-07\n"
        "\\num{2.95e-4}, \\num{0.843}, 1{,}507, 1\\,507\n"
    )
    failures, checked, _ = run(tmp_path, tex)
    assert failures == [] and checked == 11


def test_missing_source_fails(tmp_path):
    sec = tmp_path / "s.tex"
    sec.write_text("no numbers\n")
    failures, _, _ = check.numbers([sec], sources=("gone.md",), root=tmp_path)
    assert failures == ["gone.md: source file missing"]


def test_cli_exit_codes(tmp_path):
    good, bad = tmp_path / "good.tex", tmp_path / "bad.tex"
    good.write_text("no decimals here\n")
    bad.write_text("an invented 0.98765432\n")
    ok = subprocess.run([sys.executable, str(CHECK), "numbers", str(good)], capture_output=True, text=True)
    assert ok.returncode == 0 and "0 checked" in ok.stdout
    ko = subprocess.run([sys.executable, str(CHECK), "numbers", str(bad)], capture_output=True, text=True)
    assert ko.returncode == 1 and "bad.tex:1: 0.98765432 not in sources" in ko.stderr


def test_sources_constant_exists():
    for rel in check.SOURCES:
        assert (check.ROOT / rel).is_file(), rel


def test_source_sign_is_strict(tmp_path):
    # A signed source entry does not license the unsigned figure.
    failures, _, _ = run(tmp_path, "lora falls 0.007\n")
    assert failures == [f"{tmp_path / 's.tex'}:1: 0.007 not in sources"]


def test_source_tokens_match_paper_tokens():
    s = check.source_numbers("Apache-2.0, CC BY-4.0, Claude Code 2.1.325, Cursor CLI 2026.11.13, n=1461.6, sha a1507f")
    assert s.isdisjoint({"-2.0", "-4.0", "2.1", "2026.11", "1461", "1507"})
    assert {"2.0", "4.0", "1461.6"} <= s


def test_source_integer_and_signs(tmp_path):
    (tmp_path / "src.md").write_text("rows 1461.\nrange 0.80--0.84, gap 1-0.5, delta (−0.007)\n")
    sec = tmp_path / "s.tex"
    sec.write_text("1,461 rows; 0.84 and 0.5; drop $-0.007$\n")
    failures, checked, _ = check.numbers([sec], sources=("src.md",), root=tmp_path)
    assert failures == [] and checked == 4
