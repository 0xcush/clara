"""T3 determinism matrix: one column per machine record from ``bench/run.py``.

Agreement is one shared ``output_sha256`` on every record. A missing instance, an
empty hash list, or any other set of hashes is a difference.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load(path: Path) -> dict:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"compare: {path}: {e}", file=sys.stderr)
        raise SystemExit(2) from e
    if not isinstance(doc, dict) or not isinstance(doc.get("instances"), list):
        print(f"compare: {path}: expected a bench JSON object with instances", file=sys.stderr)
        raise SystemExit(2)
    return doc


def _hashes(row: dict, where: str) -> tuple[str, ...]:
    hashes = row.get("hashes")
    if not isinstance(hashes, list) or not all(isinstance(h, str) for h in hashes):
        print(f"compare: {where}: hashes must be a list of strings", file=sys.stderr)
        raise SystemExit(2)
    return tuple(hashes)


def _labels(docs: list[tuple[dict, Path]]) -> list[str]:
    bases = []
    for doc, path in docs:
        plat = doc.get("platform") if isinstance(doc.get("platform"), dict) else {}
        bases.append(str(plat.get("machine") or path.stem))
    if len(set(bases)) == len(bases):
        return bases
    return [f"{base} ({path.stem})" for (_, path), base in zip(docs, bases)]


def _index(doc: dict, path: Path) -> dict[str, dict]:
    out = {}
    for row in doc["instances"]:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            print(f"compare: {path}: an instance has no name", file=sys.stderr)
            raise SystemExit(2)
        out[row["name"]] = row
    return out


def _short(hashes: tuple[str, ...]) -> str:
    if not hashes:
        return "(none)"
    shown = [h if len(h) <= 16 else h[:16] + "..." for h in hashes]
    return ", ".join(shown)


def _tex(s: str) -> str:
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def matrix(docs: list[tuple[dict, Path]]) -> tuple[list[str], list[str], list[tuple[str, list[str], bool]]]:
    """Column labels, instance names, and per instance the cells plus whether the hashes agree."""
    labels = _labels(docs)
    indexes = [_index(doc, path) for doc, path in docs]
    names = sorted({name for index in indexes for name in index})
    rows = []
    for name in names:
        cells: list[str] = []
        sets: list[tuple[str, ...] | None] = []
        for index, (_, path) in zip(indexes, docs):
            row = index.get(name)
            if row is None:
                cells.append("missing")
                sets.append(None)
                continue
            hashes = _hashes(row, f"{path}:{name}")
            cells.append(_short(hashes))
            sets.append(hashes)
        agree = all(s is not None and len(s) == 1 for s in sets) and len(set(sets)) == 1
        rows.append((name, cells, agree))
    return labels, names, rows


def render_markdown(labels: list[str], rows: list[tuple[str, list[str], bool]]) -> str:
    head = "T3. Determinism matrix. agree is one shared output hash on every machine."
    cols = ("instance", *labels, "agree")
    lines = [head, "", "| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for name, cells, agree in rows:
        body = (f"`{name}`", *cells, "yes" if agree else "no")
        lines.append("| " + " | ".join(body) + " |")
    return "\n".join(lines)


def render_latex(labels: list[str], rows: list[tuple[str, list[str], bool]]) -> str:
    spec = "l" * (len(labels) + 2)
    lines = [
        "% T3 determinism matrix. agree is one shared output hash.",
        r"\begin{tabular}{" + spec + "}",
        r"\hline",
        " & ".join([r"instance", *(_tex(label) for label in labels), r"agree"]) + r" \\",
        r"\hline",
    ]
    for name, cells, agree in rows:
        body = [_tex(name), *(_tex(cell) for cell in cells), "yes" if agree else "no"]
        lines.append(" & ".join(body) + r" \\")
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def report_lines(rows: list[tuple[str, list[str], bool]]) -> list[str]:
    differ = [name for name, _, agree in rows if not agree]
    lines = [f"compare: {len(rows)} instances, {len(differ)} differ"]
    lines.extend(f"differ: {name}" for name in differ)
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T3 determinism matrix across bench/run.py JSON records.")
    ap.add_argument("--latex", action="store_true", help="print the T3 table as LaTeX")
    ap.add_argument("json", nargs="+", type=Path, help="bench JSON records, one per machine")
    args = ap.parse_args(argv)
    if len(args.json) < 2:
        print("compare: need at least two bench JSON files", file=sys.stderr)
        return 2
    docs = [(_load(path), path) for path in args.json]
    _labels, _names, rows = matrix(docs)
    table = render_latex(_labels, rows) if args.latex else render_markdown(_labels, rows)
    print(table)
    for line in report_lines(rows):
        print(line)
    return 1 if any(not agree for _, _, agree in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
