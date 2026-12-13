"""Charts of the paper's measurements, generated from figures/data/*.csv.

  python3 scripts/figdata.py           check every CSV against its tables, then write figures/chart_*.tex
  python3 scripts/figdata.py --check   check the CSVs and that every chart file equals its rendering; write nothing

Each CSV row is one plotted value transcribed from a table: label,value,lo,hi,table,claim, then the optional
series,group,x,x_table used for layout. `table` is the LaTeX label the row was read from (`tab:claims` means the
claims table row named in `claim`, in CLAIMS.md). value, lo, hi and x must each occur as a number in that
table's source lines, ignoring sign and trailing zeros; nothing here computes a plotted number. A negated chart
flips the sign of the transcribed strings and swaps lo and hi, with no arithmetic.
"""

import csv
import importlib.util
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
DATA = PAPER / "figures" / "data"

_spec = importlib.util.spec_from_file_location("paper_check", PAPER / "check.py")
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

COLUMNS = ["label", "value", "lo", "hi", "table", "claim", "series", "group", "x", "x_table"]

# One look per system across every chart: the adapters in the house accent (shape tells Qwen from Gemma),
# the frontier models in two greys with distinct filled shapes, the base model open, so greyscale still reads.
SERIES = {
    "qwen": "mark=*, mark size=2pt, mark options={draw=claraaccent, fill=claraaccent}",
    "gemma": "mark=triangle*, mark size=2.6pt, mark options={draw=claraaccent, fill=claraaccent}",
    "opus": "mark=square*, mark size=1.8pt, mark options={draw=black!85, fill=black!85}",
    "grok": "mark=diamond*, mark size=2.7pt, mark options={draw=black!45, fill=black!45}",
    "base": "mark=*, mark size=2pt, mark options={draw=black!55, fill=white}",
    "neutral": "mark=*, mark size=2pt, mark options={draw=black!85, fill=black!85}",
    "all": "mark=*, mark size=2pt, mark options={solid, draw=claraaccent, fill=claraaccent}",
    "appraisal": "mark=triangle*, mark size=2.6pt, mark options={solid, draw=claraaccent, fill=white}",
    "fiscal": "mark=square*, mark size=1.8pt, mark options={solid, draw=claraaccent, fill=white}",
}
LINE = {
    "qwen": "claraaccent", "gemma": "claraaccent", "opus": "black!85", "grok": "black!45",
    "base": "black!55", "neutral": "black!85", "all": "claraaccent", "appraisal": "claraaccent",
    "fiscal": "claraaccent",
}
DASH = {"all": "solid", "appraisal": "dashed", "fiscal": "densely dotted"}

# Layout per chart; the numbers here are axis ranges and sizes, never data.
CHARTS = {
    "strict": dict(kind="rows", xmin=0.5, xmax=1.0, xtick="0.5,0.6,0.7,0.8,0.9,1.0",
                   xlabel="strict accuracy (axis starts at 0.5)", column="strict [95\\% CI]", digits=1),
    "paired": dict(kind="rows", xmin=-0.1, xmax=0.25, xtick="-0.1,0,0.1,0.2", negate=True, zero=True,
                   xlabel="adapter minus comparator, strict (right: adapter ahead)",
                   column="$\\Delta$ [95\\% CI]", digits=1),
    "shot": dict(kind="rows", xmin=0.0, xmax=1.04, xtick="0,0.2,0.4,0.6,0.8,1.0",
                 xlabel="strict accuracy", column="strict [95\\% CI]", digits=1),
    "encrypted": dict(kind="rows", xmin=0.001, xmax=100, xtick="0.001,0.01,0.1,1,10,100", log=True,
                      xlabel="ms per input, median (log scale)", column="median", unit="\\,ms"),
    "recipe": dict(kind="lines", ymin=0.0, ymax=1.0, ytick="0,0.2,0.4,0.6,0.8,1.0",
                   ylabel="strict accuracy",
                   names={"all": "all 300 items", "appraisal": "appraisal (14)", "fiscal": "fiscal (13)"},
                   shift={"all": "4pt", "appraisal": "-4pt", "fiscal": "0pt"}),
    "size": dict(kind="panels", xmin=3, xmax=13, xtick="4,6,8,10,12", ymin=0.7, ymax=0.95,
                 ytick="0.7,0.75,0.8,0.85,0.9,0.95", xlabel="total parameters (billions)",
                 ylabel="strict accuracy (axis starts at 0.7)",
                 left={(1, "E4B"), (1, "12B")}),
}


class DataError(Exception):
    pass


def read_csv(path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise DataError(f"{path.name}: header must be {','.join(COLUMNS)}")
        return list(reader)


# ---- numbers in tables ----

_NUM = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def numbers_in(lines):
    found = set()
    for line in lines:
        code = check._COMMENT.split(line, maxsplit=1)[0]
        for m in _NUM.finditer(check.normalize_tex(code)):
            found.add(Decimal(m.group(0).replace(",", "")))
    return found


def as_number(s):
    try:
        return abs(Decimal(s))
    except InvalidOperation:
        raise DataError(f"not a number: {s!r}") from None


def table_lines(label, sections):
    """Source lines of the table environment that carries \\label{label}."""
    for path in sorted(sections.glob("*.tex")):
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines):
            if f"\\label{{{label}}}" not in check._COMMENT.split(line, maxsplit=1)[0]:
                continue
            lo = next((j for j in range(i, -1, -1) if re.search(r"\\begin\{table\*?\}", lines[j])), None)
            hi = next((j for j in range(i, len(lines)) if re.search(r"\\end\{table\*?\}", lines[j])), None)
            if lo is None or hi is None:
                raise DataError(f"{label}: label not inside a table environment ({path.name}:{i + 1})")
            return lines[lo:hi + 1]
    raise DataError(f"{label}: no table with this label in sections/*.tex")


def claim_rows(outline):
    return {row[0]: " | ".join(row) for row in check.claims_rows(outline.read_text())}


def validate(paper=PAPER):
    """Return a list of errors over every CSV in figures/data."""
    errors, cache = [], {}
    claims = claim_rows(paper / "CLAIMS.md")
    csvs = sorted((paper / "figures" / "data").glob("*.csv"))
    names = {p.stem for p in csvs}
    if names != set(CHARTS):
        errors.append(f"figures/data holds {sorted(names)}, charts are {sorted(CHARTS)}")

    def nums(label, claim):
        key = (label, claim if label == "tab:claims" else None)
        if key not in cache:
            if label == "tab:claims":
                if claim not in claims:
                    raise DataError(f"tab:claims: no claims row {claim}")
                cache[key] = numbers_in([claims[claim]])
            else:
                cache[key] = numbers_in(table_lines(label, paper / "sections"))
        return cache[key]

    for path in csvs:
        try:
            rows = read_csv(path)
        except DataError as e:
            errors.append(str(e))
            continue
        for n, row in enumerate(rows, 2):
            where = f"{path.name}:{n}"
            try:
                if row["claim"] not in claims:
                    raise DataError(f"claim {row['claim']!r} not in the claims table")
                if row["series"] not in SERIES:
                    raise DataError(f"series {row['series']!r} unknown")
                if not row["value"]:
                    raise DataError("empty value")
                if bool(row["lo"]) != bool(row["hi"]):
                    raise DataError("lo and hi go together")
                for col, tab in (("value", "table"), ("lo", "table"), ("hi", "table"), ("x", "x_table")):
                    if not row[col]:
                        continue
                    if not row[tab]:
                        raise DataError(f"{col} given without {tab}")
                    if as_number(row[col]) not in nums(row[tab], row["claim"]):
                        raise DataError(f"{col} {row[col]} does not occur in {row[tab]}")
            except DataError as e:
                errors.append(f"{where}: {e}")
    return errors


# ---- rendering ----

def coord(s):
    return s.lstrip("+")


def negate(s):
    if Decimal(s) == 0:
        return s.lstrip("+-")
    return ("+" + s[1:]) if s.startswith("-") else "-" + s.lstrip("+")


def signed(s):
    if s.startswith("-"):
        return "$-$" + s[1:]
    if s.startswith("+"):
        return "$+$" + s[1:]
    return s


def head(name, extra=""):
    return [
        f"% Generated by paper/scripts/figdata.py from figures/data/{name}.csv; edit the CSV, not this file.",
        "\\begin{tikzpicture}[font=\\footnotesize]",
        "  \\definecolor{claraaccent}{RGB}{31,94,140}",
    ] + ([extra] if extra else [])


AXIS = [
    "    scale only axis, clip=false,",
    "    tick label style={font=\\footnotesize}, label style={font=\\footnotesize},",
    "    tick align=outside, tick style={black!60, thin}, axis line style={black!60, thin},",
    "    major grid style={black!12, line width=0.4pt},",
]


def render_rows(name, rows, cfg):
    flip = cfg.get("negate", False)
    unit = cfg.get("unit", "")
    lines, last = [], None
    for r in rows:
        if r["group"] and r["group"] != last:
            lines.append(("head", r["group"]))
        last = r["group"]
        v, lo, hi = r["value"], r["lo"], r["hi"]
        if flip:
            v, lo, hi = negate(v), negate(hi) if hi else "", negate(lo) if lo else ""
        lines.append(("row", dict(r, value=v, lo=lo, hi=hi)))
    top = len(lines)
    ys = [top - i for i in range(top)]
    ticks = ",".join(str(y) for y in ys)
    labels = ",".join("{\\textit{%s}}" % t if k == "head" else "{%s}" % t["label"] for (k, t) in lines)
    out = head(name)
    out += [
        "  \\begin{axis}[",
        *AXIS,
        "    width=7.4cm, y=4.6mm,",
        f"    ymin=0.4, ymax={top}.6, ytick={{{ticks}}}, yticklabels={{{labels}}},",
        "    y axis line style={draw=none}, ytick style={draw=none},",
        f"    xmin={cfg['xmin']}, xmax={cfg['xmax']}, xtick={{{cfg['xtick']}}}, xmajorgrids,",
        "    axis x line*=bottom, axis y line*=left,",
        f"    xlabel={{{cfg['xlabel']}}},",
    ]
    if cfg.get("log"):
        out.append("    xmode=log, log basis x=10, log ticks with fixed point,")
    else:
        out.append("    xticklabel style={/pgf/number format/fixed, /pgf/number format/fixed zerofill,"
                   f" /pgf/number format/precision={cfg['digits']}}},")
    out.append("  ]")
    if cfg.get("zero"):
        out.append(f"  \\draw[black!70, thin] (axis cs:0,0.4) -- (axis cs:0,{top}.6);")
    out.append(f"  \\node[anchor=south west, inner xsep=0pt, xshift=3mm, font=\\footnotesize\\itshape]"
               f" at (axis cs:{cfg['xmax']},{top}.6) {{{cfg['column']}}};")
    for (kind, r), y in zip(lines, ys):
        if kind != "row":
            continue
        s = r["series"]
        if r["lo"]:
            out.append(f"  \\addplot[{LINE[s]}, line width=0.9pt, forget plot]"
                       f" coordinates {{({coord(r['lo'])},{y}) ({coord(r['hi'])},{y})}};")
        out.append(f"  \\addplot[only marks, {SERIES[s]}, forget plot] coordinates {{({coord(r['value'])},{y})}};")
        fmt = signed if flip else (lambda t: t)
        text = fmt(r["value"]) + unit
        if r["lo"]:
            text += f" [{fmt(r['lo'])}, {fmt(r['hi'])}]"
        out.append(f"  \\node[anchor=west, inner xsep=0pt, xshift=3mm] at (axis cs:{cfg['xmax']},{y}) {{{text}}};")
    out += ["  \\end{axis}", "\\end{tikzpicture}"]
    return out


def render_lines(name, rows, cfg):
    stages = list(dict.fromkeys(r["label"] for r in rows))
    series = list(dict.fromkeys(r["series"] for r in rows))
    xs = {s: i + 1 for i, s in enumerate(stages)}
    labels = ",".join("{%s}" % s for s in stages)
    out = head(name)
    out += [
        "  \\begin{axis}[",
        *AXIS,
        "    width=9.6cm, height=5.6cm,",
        f"    xmin=0.6, xmax={len(stages)}.4, xtick={{{','.join(str(xs[s]) for s in stages)}}},"
        f" xticklabels={{{labels}}},",
        "    xticklabel style={align=center, text width=2.2cm}, x tick style={draw=none},",
        f"    ymin={cfg['ymin']}, ymax={cfg['ymax']}, ytick={{{cfg['ytick']}}}, ymajorgrids,",
        "    yticklabel style={/pgf/number format/fixed, /pgf/number format/fixed zerofill,"
        " /pgf/number format/precision=1},",
        "    axis x line*=bottom, axis y line*=left,",
        f"    ylabel={{{cfg['ylabel']}}},",
        "  ]",
    ]
    for s in series:
        pts = [r for r in rows if r["series"] == s]
        for r in pts:
            if r["lo"]:
                x = xs[r["label"]]
                out.append(f"  \\addplot[{LINE[s]}, line width=0.9pt, forget plot]"
                           f" coordinates {{({x},{coord(r['lo'])}) ({x},{coord(r['hi'])})}};")
        coords = " ".join(f"({xs[r['label']]},{coord(r['value'])})" for r in pts)
        out.append(f"  \\addplot[{LINE[s]}, {DASH[s]}, thick, {SERIES[s]}, forget plot]"
                   f" coordinates {{{coords}}};")
        end = pts[-1]
        out.append(f"  \\node[anchor=west, xshift=4pt, yshift={cfg['shift'][s]}, text={LINE[s]}]"
                   f" at (axis cs:{xs[end['label']]},{coord(end['value'])}) {{{cfg['names'][s]}}};")
    out += ["  \\end{axis}", "\\end{tikzpicture}"]
    return out


def render_panels(name, rows, cfg):
    groups = list(dict.fromkeys(r["group"] for r in rows))
    out = head(name)
    for i, g in enumerate(groups):
        place = "name=p0" if i == 0 else f"name=p{i}, at={{(p{i - 1}.south east)}}, anchor=south west, xshift=0.9cm"
        out += [
            "  \\begin{axis}[",
            *AXIS,
            f"    {place},",
            "    width=5.6cm, height=4.6cm,",
            f"    title={{{g}}}, title style={{font=\\footnotesize, align=center}},",
            f"    xmin={cfg['xmin']}, xmax={cfg['xmax']}, xtick={{{cfg['xtick']}}},",
            f"    ymin={cfg['ymin']}, ymax={cfg['ymax']}, ytick={{{cfg['ytick']}}}, ymajorgrids,",
            "    yticklabel style={/pgf/number format/fixed, /pgf/number format/fixed zerofill,"
            " /pgf/number format/precision=2},",
            "    axis x line*=bottom, axis y line*=left,",
            f"    xlabel={{{cfg['xlabel']}}},",
            f"    ylabel={{{cfg['ylabel']}}}," if i == 0 else "    yticklabels={},",
            "  ]",
        ]
        for r in (r for r in rows if r["group"] == g):
            s, x = r["series"], r["x"]
            if r["lo"]:
                out.append(f"  \\addplot[{LINE[s]}, line width=0.9pt, forget plot]"
                           f" coordinates {{({x},{coord(r['lo'])}) ({x},{coord(r['hi'])})}};")
            out.append(f"  \\addplot[only marks, {SERIES[s]}, forget plot] coordinates {{({x},{coord(r['value'])})}};")
            side = "east, xshift=-4pt" if (i, r["label"]) in cfg["left"] else "west, xshift=4pt"
            out.append(f"  \\node[anchor={side}] at (axis cs:{x},{coord(r['value'])}) {{{r['label']}}};")
        out.append("  \\end{axis}")
    out.append("\\end{tikzpicture}")
    return out


RENDER = {"rows": render_rows, "lines": render_lines, "panels": render_panels}


def render(name, paper=PAPER):
    cfg = CHARTS[name]
    rows = read_csv(paper / "figures" / "data" / f"{name}.csv")
    return "\n".join(RENDER[cfg["kind"]](name, rows, cfg)) + "\n"


def target(name, paper=PAPER):
    return paper / "figures" / f"chart_{name}.tex"


def main(argv):
    check_only = "--check" in argv
    errors = validate()
    if not errors:
        for name in CHARTS:
            text, path = render(name), target(name)
            if check_only:
                if not path.is_file() or path.read_text() != text:
                    errors.append(f"{path.relative_to(PAPER)} differs from its rendering; run scripts/figdata.py")
            elif not path.is_file() or path.read_text() != text:
                path.write_text(text)
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    rows = sum(len(read_csv(p)) for p in DATA.glob("*.csv"))
    print(f"figdata: {len(CHARTS)} charts, {rows} rows, {len(errors)} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
