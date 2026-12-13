"""Recompute strict accuracy, core accuracy and figure recall from decrypted transcripts.

    uv run --project evals --python 3.11 python -m agent.rescore \
        --items training/out/dev.jsonl training/out/test-template.jsonl \
        --transcripts runs/decrypted --json rescore.json

Reads every `transcript-*.jsonl` in the transcripts directory (rows with `kind` `transcript`) and the item
files named by `--items`, joins on `id`, and scores the row's `completion` with the same completion parse
`scoring.score` uses: that is the string the node scored. A row with no `completion` is scored from
`turns[-1]["raw"]` after the template end-of-turn token is stripped. Training item files have no `source`
field; those rows are stamped `train`.

Prints, per condition, n and the three means, each with a 95% bootstrap interval (2,000 resamples, seed 0,
the same percentile as `agent.report`), then the means by split and by family. Then how many rows'
recomputed strict accuracy differs from the accuracy the node recorded, and those ids. A non-zero count is
a finding: it is printed and the process still exits 0. No network. Only the paths given are read.
"""

import argparse
import json
import random
import sys
from pathlib import Path

from clara_train.gemma4 import TURN_END
from clara_train.render import parse_completion

from .report import bootstrap
from .scoring import accuracy, core_accuracy, figure_recall

N_BOOT = 2000
SEED = 0
METRICS = ("accuracy", "core_accuracy", "figure_recall")


def read_items(paths: list[Path]) -> dict[str, dict]:
    items: dict[str, dict] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "source" not in row:
                if "messages" not in row:
                    raise ValueError(f"{row.get('id')}: not a training item")
                row = dict(row, source="train")
            iid = row["id"]
            if iid in items:
                raise ValueError(f"{iid}: duplicate item id")
            items[iid] = row
    if not items:
        raise ValueError("no items")
    return items


def read_transcripts(directory: Path) -> list[dict]:
    paths = sorted(p for p in directory.glob("transcript-*.jsonl") if p.is_file())
    if not paths:
        raise ValueError(f"{directory}: no transcript-*.jsonl")
    rows = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("kind") == "transcript":
                rows.append(row)
    if not rows:
        raise ValueError(f"{directory}: no transcript rows")
    return rows


def _scored_text(row: dict) -> str:
    """The completion the node scored, or the final raw turn with `<turn|>` removed.

    The end token is stripped only on that fallback. A present `completion` is already the segment the
    node passed to `parse_completion`, and is used unchanged.
    """
    if "completion" in row and row["completion"] is not None:
        return row["completion"]
    try:
        raw = row["turns"][-1]["raw"]
    except (KeyError, IndexError, TypeError) as e:
        raise ValueError(f"{row.get('condition')} {row.get('id')}: no turns[-1].raw") from e
    if isinstance(raw, str) and raw.endswith(TURN_END):
        raw = raw[:-len(TURN_END)]
    return raw


def _answer(row: dict) -> str | None:
    return parse_completion(_scored_text(row))["answer"]


def score_row(item: dict, row: dict) -> dict:
    answer = _answer(row)
    return {
        "id": row["id"], "condition": row["condition"], "split": row.get("split"), "family": row.get("family"),
        "accuracy": accuracy(item, answer), "core_accuracy": core_accuracy(item, answer),
        "figure_recall": figure_recall(item, answer), "node_accuracy": row["accuracy"],
    }


def _stat(xs: list[float]) -> dict:
    # A fresh generator per metric, so each interval is the seed-0 bootstrap and order does not matter.
    return {"mean": sum(xs) / len(xs), "ci95": bootstrap(xs, N_BOOT, random.Random(SEED))}


def _means(rows: list[dict]) -> dict:
    return {"n": len(rows), **{m: sum(r[m] for r in rows) / len(rows) for m in METRICS}}


def _grouped(rows: list[dict], key: str) -> dict:
    groups: dict = {}
    for r in rows:
        groups.setdefault(r.get(key), []).append(r)
    return dict(sorted(groups.items(), key=lambda kv: str(kv[0])))


def summarise(scored: list[dict]) -> dict:
    by_cond: dict[str, list[dict]] = {}
    for r in scored:
        by_cond.setdefault(r["condition"], []).append(r)
    conditions = []
    for name in sorted(by_cond):
        rows = by_cond[name]
        conditions.append({
            "condition": name, "n": len(rows),
            **{m: _stat([r[m] for r in rows]) for m in METRICS},
            "by_split": {str(k): _means(v) for k, v in _grouped(rows, "split").items()},
            "by_family": {str(k): _means(v) for k, v in _grouped(rows, "family").items()},
            "rows": rows,
        })
    disagreements = sorted(
        ({"condition": r["condition"], "id": r["id"], "node": r["node_accuracy"], "recomputed": r["accuracy"]}
         for r in scored if r["accuracy"] != r["node_accuracy"]),
        key=lambda d: (str(d["condition"]), str(d["id"])))
    return {"n_boot": N_BOOT, "seed": SEED, "conditions": conditions, "disagreements": disagreements}


def _fmt_ci(stat: dict) -> str:
    lo, hi = stat["ci95"]
    return f"{stat['mean']:.3f} [{lo:.3f}, {hi:.3f}]"


def _fmt_means(kind: str, key: str, block: dict) -> str:
    return (f"{kind} {key} n {block['n']} accuracy {block['accuracy']:.3f} "
            f"core_accuracy {block['core_accuracy']:.3f} figure_recall {block['figure_recall']:.3f}")


def render(summary: dict) -> str:
    lines: list[str] = []
    for c in summary["conditions"]:
        lines.append(f"condition {c['condition']}")
        lines.append(f"n {c['n']}")
        for m in METRICS:
            lines.append(f"{m} {_fmt_ci(c[m])}")
        for key, block in c["by_split"].items():
            lines.append(_fmt_means("split", key, block))
        for key, block in c["by_family"].items():
            lines.append(_fmt_means("family", key, block))
        lines.append("")
    disag = summary["disagreements"]
    lines.append(f"accuracy_disagreements {len(disag)}")
    lines += [f"{d['condition']} {d['id']}" for d in disag]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", type=Path, nargs="+", required=True)
    ap.add_argument("--transcripts", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    try:
        items = read_items(args.items)
        scored = []
        for row in read_transcripts(args.transcripts):
            item = items.get(row["id"])
            if item is None:
                raise ValueError(f"{row.get('id')}: no matching item")
            scored.append(score_row(item, row))
        summary = summarise(scored)
    except (OSError, ValueError, json.JSONDecodeError, KeyError) as e:
        print(f"rescore: {e}", file=sys.stderr)
        return 1
    sys.stdout.write(render(summary))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
