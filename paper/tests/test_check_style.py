import importlib.util
import subprocess
import sys
from pathlib import Path

CHECK = Path(__file__).resolve().parents[1] / "check.py"
spec = importlib.util.spec_from_file_location("paper_check", CHECK)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

LISTS = check.style_lists()


def hits(tmp_path, tex):
    sec = tmp_path / "s.tex"
    sec.write_text(tex)
    return [(line, rule) for _, line, rule, _ in check.style([sec], LISTS)]


def words(n):
    return " ".join(["plain"] * n)


def test_lists_hold_the_spec_entries():
    banned = {e.lower() for e in LISTS["banned-word"]}
    for w in ("delve", "harness", "going forward", "novel", "state-of-the-art", "utilize", "commendable"):
        assert w in banned
    assert "not only ... but also" in LISTS["stock-phrase"]
    assert "cabe destacar" in LISTS["es-phrase"]
    assert LISTS["em-dash-density"] == ["1 200"] and LISTS["raya-density"] == ["2 500"]


def test_banned_word_and_inflections(tmp_path):
    tex = "They delve into it.\nThe results were delved.\nA robustly made table.\nTapestries abound.\n"
    assert hits(tmp_path, tex) == [(1, "banned-word"), (2, "banned-word"), (3, "banned-word"), (4, "banned-word")]


def test_inflection_not_derivation_and_whole_words(tmp_path):
    # transformer is an architecture, not "transform"; harnessing-free words must stay clean.
    assert hits(tmp_path, "A transformer model. Unrealm is not a word. Novelty aside.\n") == []


def test_hyphenated_entry_spans_space_and_line_break(tmp_path):
    assert hits(tmp_path, "a state of the\nart result and a cutting-edge one\n") == [(1, "banned-word"), (2, "banned-word")]


def test_stock_phrase_and_gap(tmp_path):
    tex = "It is worth noting that x.\nIt was not only fast but also cheap.\nNot only fast. But also cheap.\n"
    assert hits(tmp_path, tex) == [(1, "stock-phrase"), (2, "stock-phrase")]


def test_stock_phrase_inflected_token(tmp_path):
    assert hits(tmp_path, "The log served as a record.\n") == [(1, "stock-phrase")]


def test_stripped_contexts_do_not_count(tmp_path):
    tex = (
        "% delve into a comment\n"
        "See \\path{evals/harness/run.py} and \\texttt{robust\\_fit} at \\url{https://x.org/novel}.\n"
        "As shown \\cite{delve2020} in Section~\\ref{sec:robust} \\label{tab:crucial}.\n"
        "Math $\\mathit{robust} = 1$ and \\(x_{novel}\\) and \\[ \\text{crucial} \\]\n"
        "\\begin{equation}\n  \\text{leverage} = 2\n\\end{equation}\n"
        "Plain 100\\% text. % leverage after a percent sign\n"
    )
    assert hits(tmp_path, tex) == []


def test_command_names_are_not_words(tmp_path):
    assert hits(tmp_path, "\\newcommand{\\robust}{x} \\robust\n") == []


def test_table_cells_of_numbers(tmp_path):
    tex = "\\begin{tabular}{lr}\nrun & 0.84 \\\\\nrobust run & 1,507 \\\\\n\\end{tabular}\n"
    assert hits(tmp_path, tex) == [(3, "banned-word")]


def test_ignore_marker_same_line_and_line_above(tmp_path):
    tex = (
        "the eval harness % style-ignore: harness is the module name\n"
        "% style-ignore: quoted title\n"
        "A Robust Method\n"
        "a robust fit\n"
    )
    assert hits(tmp_path, tex) == [(4, "banned-word")]


def test_ignore_marker_needs_a_reason(tmp_path):
    assert hits(tmp_path, "a robust fit % style-ignore:\n") == [(1, "banned-word")]


def test_em_dash_density_boundary(tmp_path):
    # One dash in exactly 200 words passes; in 199 it fails. The heading title is a word.
    assert hits(tmp_path, f"\\section{{A}}\n{words(100)} --- {words(99)}\n") == []
    assert hits(tmp_path, f"\\section{{A}}\n{words(99)} --- {words(99)}\n") == [(1, "em-dash-density")]


def test_em_dash_counts_unicode_and_is_per_section(tmp_path):
    tex = f"\\section{{A}}\n{words(400)} \u2014 x --- y\n\\section{{B}}\n{words(50)}\u2014{words(50)}\n"
    # Section A: 2 dashes in 402 words passes; section B: 1 dash in 100 words fails.
    assert hits(tmp_path, tex) == [(3, "em-dash-density")]


def test_em_dash_reported_at_heading_after_comments(tmp_path):
    tex = f"% a long comment line before the heading\n% another\n\\section{{A}}\n{words(10)} --- x\n"
    assert hits(tmp_path, tex) == [(3, "em-dash-density")]


def test_em_dash_on_ignored_line_not_counted(tmp_path):
    tex = f"\\section{{A}}\n{words(10)} --- x % style-ignore: quoted\n"
    assert hits(tmp_path, tex) == []


def test_em_dash_in_math_or_path_not_counted(tmp_path):
    assert hits(tmp_path, f"\\section{{A}}\n{words(10)} \\path{{a---b}} $a---b$\n") == []


SPANISH = (
    "\\begin{otherlanguage}{spanish}\n"
    "Cabe destacar que el modelo no solo es rápido sino barato.\n"
    "El tapiz robusto de datos.\n"
    "\\end{otherlanguage}\n"
)


def test_spanish_block_rules(tmp_path):
    # Spanish rules fire inside the block; the English list does not (robusto is not robust).
    assert hits(tmp_path, SPANISH) == [(2, "es-phrase"), (2, "es-phrase")]


def test_spanish_phrases_do_not_fire_in_english(tmp_path):
    assert hits(tmp_path, "Cabe destacar en conclusión.\n") == []


def test_english_rules_skip_spanish_block(tmp_path):
    tex = "\\begin{otherlanguage*}{spanish}\nUn modelo novel y robust.\n\\end{otherlanguage*}\nA novel model.\n"
    assert hits(tmp_path, tex) == [(4, "banned-word")]


def test_lang_marker_and_spanish_inflection(tmp_path):
    tex = "English text.\n% lang: es\nPara navegar los datos.\n% lang: en\nnavegar here is English.\n"
    assert hits(tmp_path, tex) == [(3, "es-phrase")]


def test_raya_density_boundary(tmp_path):
    ok = f"% lang: es\n{words(250)} --- {words(250)} --- x\n"
    assert hits(tmp_path, ok) == []
    ko = f"% lang: es\n{words(200)} --- {words(200)} --- {words(98)} \u2014 x\n"
    # Reported at the block's first line, the marker.
    assert hits(tmp_path, ko) == [(1, "raya-density")]


def test_rayas_do_not_count_towards_english_density(tmp_path):
    tex = f"\\section{{A}}\n{words(400)}\n% lang: es\n{words(500)} --- x --- y\n"
    assert hits(tmp_path, tex) == []


def test_cli_output_and_exit_codes(tmp_path):
    good, bad = tmp_path / "good.tex", tmp_path / "bad.tex"
    good.write_text("Plain prose with a measured 0.84.\n")
    bad.write_text("We leverage it.\nIn summary, done.\n")
    ok = subprocess.run([sys.executable, str(CHECK), "style", str(good)], capture_output=True, text=True)
    assert ok.returncode == 0 and "; 0 hits" in ok.stdout
    ko = subprocess.run([sys.executable, str(CHECK), "style", str(bad)], capture_output=True, text=True)
    assert ko.returncode == 1
    assert "bad.tex:1: banned-word: We leverage it." in ko.stdout
    assert "bad.tex:2: stock-phrase: In summary, done." in ko.stdout
    assert "banned-word 1, stock-phrase 1, em-dash-density 0" in ko.stdout
