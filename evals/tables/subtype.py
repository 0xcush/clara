"""Governance-eval breakdown by (family, item subtype) from decrypted runs.

    uv run --directory evals --python 3.11 python -m tables.subtype \
        --run E4B runs/e4b dev.jsonl test.jsonl --condition adapter --family budget \
        --out SUBTYPE.md --json SUBTYPE.json

Arguments for `--run` are those of `tables.compare`: a label, a directory of `transcript-<condition>.jsonl`
and that run's item files (`agent.rescore.read_items`). Each transcript row joins to its item by id and is
rescored with `agent.rescore.score_row`. A row whose id has no item is counted as `unmatched`, never dropped. A row whose first user message differs from
the item's (canonical JSON), or that has none, is `mismatched` and not scored.
Items with no `subtype` go under `-`. `answered_wrong` is an `answer` outcome with core_accuracy 0.
Outside the eval pack, like `tables.compare`, so a run in flight keeps its digest.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent.report import OUTCOMES
from agent.rescore import read_items, read_transcripts, score_row
from clara_evals.canonical import dumps
from tables.compare import _md_table

NO_SUBTYPE = "-"


def _name(value) -> str:
    return NO_SUBTYPE if value is None or value == "" else str(value)


def _question(messages) -> str | None:
    """Canonical JSON of the first user message content, None when there is none."""
    for m in messages or []:
        if isinstance(m, dict) and m.get("role") == "user":
            return dumps(m.get("content"))
    return None


def load_run(label: str, directory: Path, item_paths: list[Path]) -> dict:
    items = read_items(item_paths)
    by_condition: dict[str, list[dict]] = {}
    unmatched: dict[str, list[str]] = {}
    mismatched: dict[str, list[str]] = {}
    seen: set[tuple] = set()
    for row in read_transcripts(directory):
        condition, iid = row["condition"], row["id"]
        if (condition, iid) in seen:
            raise ValueError(f"{label}: {iid}: duplicate item id in {condition}")
        seen.add((condition, iid))
        by_condition.setdefault(condition, [])
        unmatched.setdefault(condition, [])
        mismatched.setdefault(condition, [])
        item = items.get(iid)
        if item is None:
            unmatched[condition].append(iid)
            continue
        asked = _question(item.get("messages"))
        if asked is None or asked != _question(row.get("messages")):
            mismatched[condition].append(iid)
            continue
        outcome = row["outcome"]
        if outcome not in OUTCOMES:
            raise ValueError(f"{iid}: outcome {outcome!r}")
        scored = score_row(item, row)
        by_condition[condition].append({
            "id": iid, "family": _name(item.get("family", scored.get("family"))),
            "subtype": _name(item.get("subtype")), "accuracy": scored["accuracy"],
            "core_accuracy": scored["core_accuracy"], "outcome": outcome,
        })
    return {"label": label, "by_condition": by_condition,
            "unmatched": {c: sorted(v) for c, v in unmatched.items()},
            "mismatched": {c: sorted(v) for c, v in mismatched.items()}}


def _cell(rows: list[dict]) -> dict:
    n = len(rows)
    strict = sum(r["accuracy"] for r in rows)
    core = sum(r["core_accuracy"] for r in rows)
    outcomes = {name: 0 for name in OUTCOMES}
    for r in rows:
        outcomes[r["outcome"]] += 1
    return {
        "n": n, "strict": strict, "strict_mean": strict / n, "core": core, "core_mean": core / n,
        "outcomes": outcomes,
        "answered_wrong": sum(r["outcome"] == "answer" and r["core_accuracy"] == 0 for r in rows),
    }


def assemble(runs: list[dict], conditions: list[str] | None, families: list[str] | None) -> dict:
    out = []
    for run in runs:
        for condition in sorted(run["by_condition"]):
            if conditions and condition not in conditions:
                continue
            rows = run["by_condition"][condition]
            if families:
                rows = [r for r in rows if r["family"] in families]
            groups: dict[tuple, list[dict]] = {}
            for r in rows:
                groups.setdefault((r["family"], r["subtype"]), []).append(r)
            out.append({
                "run": run["label"], "condition": condition,
                "unmatched": len(run["unmatched"].get(condition, [])),
                "unmatched_ids": run["unmatched"].get(condition, []),
                "mismatched": len(run["mismatched"].get(condition, [])),
                "mismatched_ids": run["mismatched"].get(condition, []),
                "total": _cell(rows) if rows else None,
                "rows": [{"family": f, "subtype": s, **_cell(g)}
                         for (f, s), g in sorted(groups.items())],
            })
    return {"outcomes": list(OUTCOMES), "tables": out}


def render(report: dict) -> str:
    lines = ["# Governance eval by subtype", "",
             "Strict and core accuracy recomputed with agent.rescore, as counts and means. `answered_wrong` is an "
             "answer outcome with core accuracy 0. Items with no subtype are `-`.", ""]
    for block in report["tables"]:
        lines += [f"## {block['run']} / {block['condition']}", "",
                  f"unmatched rows: {block['unmatched']}", f"mismatched rows: {block['mismatched']}", ""]
        rows = block["rows"] + ([{"family": "all", "subtype": "all", **block["total"]}] if block["total"] else [])
        acc = [[r["family"], r["subtype"], str(r["n"]), f"{r['strict']} ({r['strict_mean']:.3f})",
                f"{r['core']} ({r['core_mean']:.3f})"] for r in rows]
        lines += _md_table(["Family", "Subtype", "n", "strict", "core"], acc) + [""]
        wrong = [[r["family"], r["subtype"], *[str(r["outcomes"][o]) for o in report["outcomes"][:3]],
                  str(r["answered_wrong"])] for r in rows]
        lines += _md_table(["Family", "Subtype", *report["outcomes"][:3], "answered_wrong"], wrong) + [""]
        bad = [[r["family"], r["subtype"], *[str(r["outcomes"][o]) for o in report["outcomes"][3:]]]
               for r in rows]
        lines += _md_table(["Family", "Subtype", *report["outcomes"][3:]], bad) + [""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", nargs="+", required=True, metavar="SPEC",
                    help="LABEL TRANSCRIPT_DIR ITEMS... (repeat once per run)")
    ap.add_argument("--condition", action="append", help="only this condition (repeatable)")
    ap.add_argument("--family", action="append", help="only this family (repeatable)")
    ap.add_argument("--out", type=Path, required=True, help="Markdown table")
    ap.add_argument("--json", type=Path, required=True, help="every number in the tables")
    args = ap.parse_args(argv)
    try:
        runs, seen = [], set()
        for spec in args.run:
            if len(spec) < 3:
                raise ValueError("--run needs LABEL TRANSCRIPT_DIR ITEMS...")
            label, directory, *items = spec
            if label in seen:
                raise ValueError(f"duplicate run label {label}")
            seen.add(label)
            runs.append(load_run(label, Path(directory), [Path(p) for p in items]))
        report = assemble(runs, args.condition, args.family)
    except (OSError, ValueError, json.JSONDecodeError, KeyError) as e:
        print(f"subtype: {e}", file=sys.stderr)
        return 1
    text = render(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
