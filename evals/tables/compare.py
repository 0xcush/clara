"""Governance-eval results table from decrypted runs: one column per run, paired only on the same items.

    uv run --project evals --python 3.11 python -m tables.compare \
        --run E4B runs/e4b dev.jsonl test.jsonl \
        --run 12B runs/12b dev.jsonl test.jsonl \
        --out T5.md --json T5.json

Each `--run` is a label, a directory of `transcript-<condition>.jsonl` and the item files for that run.
Item files are read per run (`agent.rescore.read_items`), so a gov-sft-v1 file and a gov-sft-v2 file never
share a dict. Conditions of one run must agree on `items_sha256`.

A pair column is the later run minus the earlier. Items pair on (id, sha256 of the canonical JSON of the
first user message and the last assistant message). The same id is not a pair: v2 adds families and is a
different build. The interval is `agent.rescore._stat` (2,000 resamples, seed 0, the percentile rule in
`agent.report.bootstrap`). This package stays out of the eval pack so a run in flight keeps its digest.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent.formats import strip_think, strip_thought
from agent.report import OUTCOMES
from agent.rescore import N_BOOT, SEED, _stat, read_items, read_transcripts, score_row
from clara_evals.canonical import dumps, sha256_hex

# Long enough to tell two item files apart in a cell.
SHA_PREFIX = 12
HEADER_FIELDS = ("model_id", "model_revision", "format", "template_sha256", "adapter_sha256",
                 "code_commit", "n_items")


def pair_key(item: dict) -> tuple[str, str]:
    """Identity of the asked question and its gold answer, not the id alone.

    gov-sft-v2 can reuse an id for a different question or gold. Canonical JSON so spacing and key order
    cannot split two copies of the same text.
    """
    messages = item.get("messages") or []
    users = [m.get("content") for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    assistants = [m.get("content") for m in messages if isinstance(m, dict) and m.get("role") == "assistant"]
    if not users or not assistants:
        raise ValueError(f"{item.get('id')}: pair key needs a user message and an assistant message")
    digest = sha256_hex(dumps([users[0], assistants[-1]]).encode())
    return item["id"], digest


def closed_block(fmt: str, turns) -> int:
    """1 when any turn holds a closed reasoning block. json-tools/1 has no reasoning channel, so it is 0."""
    if fmt == "json-tools/1":
        return 0
    if fmt == "gemma4-it":
        strip = strip_thought
    elif fmt == "qwen35-it":
        strip = strip_think
    else:
        raise ValueError(f"format {fmt!r} has no reasoning-block rule")
    if not isinstance(turns, list):
        return 0
    for turn in turns:
        raw = turn.get("raw") if isinstance(turn, dict) else None
        if isinstance(raw, str) and strip(raw)[1]:
            return 1
    return 0


def _header_field(metas: list[dict], key: str):
    vals = []
    for meta in metas:
        if key not in meta or meta[key] is None:
            continue
        if meta[key] not in vals:
            vals.append(meta[key])
    if not vals:
        return None
    return vals[0] if len(vals) == 1 else vals


def _metas(directory: Path) -> list[dict]:
    paths = sorted(p for p in directory.glob("transcript-*.jsonl") if p.is_file())
    if not paths:
        raise ValueError(f"{directory}: no transcript-*.jsonl")
    metas = []
    for path in paths:
        meta = None
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("kind") == "meta":
                meta = row
                break
        if meta is None:
            raise ValueError(f"{path.name}: no meta line")
        if "items_sha256" not in meta:
            raise ValueError(f"{path.name}: no items_sha256")
        metas.append(meta)
    return metas


def _format_score(row: dict) -> float:
    try:
        return float(row["components"]["format"])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{row.get('id')}: no components.format") from e


def load_run(label: str, directory: Path, item_paths: list[Path]) -> dict:
    items = read_items(item_paths)
    keys = {iid: pair_key(item) for iid, item in items.items()}
    raw_rows = read_transcripts(directory)
    metas = _metas(directory)
    if len({m["items_sha256"] for m in metas}) != 1:
        names = ", ".join(sorted(str(m.get("condition")) for m in metas))
        raise ValueError(f"{label}: items_sha256 disagrees across {names}")
    meta_by = {}
    for meta in metas:
        condition = meta.get("condition")
        if not condition:
            raise ValueError(f"{label}: a transcript meta has no condition")
        if condition in meta_by:
            raise ValueError(f"{label}: duplicate condition {condition}")
        meta_by[condition] = meta
    grouped: dict[str, list] = {c: [] for c in meta_by}
    seen: set[tuple] = set()
    for row in raw_rows:
        condition = row["condition"]
        if condition not in meta_by:
            raise ValueError(f"{label}: {row.get('id')} condition {condition} has no meta")
        iid = row["id"]
        if (condition, iid) in seen:
            raise ValueError(f"{iid}: duplicate item id")
        seen.add((condition, iid))
        item = items.get(iid)
        if item is None:
            raise ValueError(f"{iid}: no matching item")
        fmt = meta_by[condition].get("format")
        if not fmt:
            raise ValueError(f"{label}: {condition} meta has no format")
        outcome = row["outcome"]
        if outcome not in OUTCOMES:
            raise ValueError(f"{iid}: outcome {outcome!r}")
        scored = score_row(item, row)
        grouped[condition].append({
            "id": iid, "family": scored.get("family"), "pair": keys[iid],
            "accuracy": scored["accuracy"], "core_accuracy": scored["core_accuracy"],
            "node_accuracy": scored["node_accuracy"], "outcome": outcome,
            "format": _format_score(row), "closed": closed_block(fmt, row.get("turns")),
        })
    empty = [c for c, rows in grouped.items() if not rows]
    if empty:
        raise ValueError(f"{label}: no transcript rows for {', '.join(sorted(empty))}")
    disagreements = sorted(
        ({"condition": c, "id": r["id"], "node": r["node_accuracy"], "recomputed": r["accuracy"]}
         for c, rows in grouped.items() for r in rows if r["accuracy"] != r["node_accuracy"]),
        key=lambda d: (str(d["condition"]), str(d["id"])))
    n_items = _header_field(metas, "n_items")
    header = {key: _header_field(metas, key) for key in HEADER_FIELDS}
    header.update(label=label, n_items=len(items) if n_items is None else n_items,
                  items_sha256=metas[0]["items_sha256"], disagreement_count=len(disagreements),
                  disagreement_ids=disagreements)
    return {"header": header, "by_condition": grouped}


def _metric(rows: list[dict], field: str) -> dict:
    # The percentile draw indexes the list. Sorting by id keeps the interval off the transcript order.
    ordered = sorted(rows, key=lambda r: str(r["id"]))
    return _stat([float(r[field]) for r in ordered])


def _mean(rows: list[dict], field: str) -> float:
    return sum(float(r[field]) for r in rows) / len(rows)


def _family_key(family) -> tuple:
    return (family is None, "" if family is None else str(family))


def assemble(runs: list[dict]) -> dict:
    labels = [r["header"]["label"] for r in runs]
    conditions = sorted({c for r in runs for c in r["by_condition"]})
    accuracy, families, formats = [], [], []
    for condition in conditions:
        run_cells = {}
        for run in runs:
            rows = run["by_condition"].get(condition)
            if not rows:
                continue
            label = run["header"]["label"]
            run_cells[label] = {
                "strict": _metric(rows, "accuracy"), "core": _metric(rows, "core_accuracy"),
                "n": len(rows), "node_accuracy": _mean(rows, "node_accuracy"),
                "disagreement_count": sum(r["accuracy"] != r["node_accuracy"] for r in rows),
            }
        pairs = []
        shared = []
        for i, left in enumerate(runs):
            for right in runs[i + 1:]:
                a, b = left["header"]["label"], right["header"]["label"]
                rows_a = left["by_condition"].get(condition)
                rows_b = right["by_condition"].get(condition)
                if not rows_a or not rows_b:
                    continue
                pairs.append(_pair(condition, left, right, rows_a, rows_b))
                shared.append(_shared(a, b, rows_a, rows_b, pairs[-1]))
        accuracy.append({"condition": condition, "runs": run_cells, "pairs": pairs})
        fams = sorted({r["family"] for run in runs for r in run["by_condition"].get(condition, [])},
                      key=_family_key)
        fam_rows = []
        for family in fams:
            cells = {}
            for run in runs:
                rows = [r for r in run["by_condition"].get(condition, []) if r["family"] == family]
                label = run["header"]["label"]
                cells[label] = None if not rows else {"accuracy": _mean(rows, "accuracy"), "n": len(rows)}
            fam_rows.append({"family": family, "runs": cells})
        families.append({"condition": condition, "rows": fam_rows, "shared": shared})
        fmt_runs = {}
        for run in runs:
            rows = run["by_condition"].get(condition)
            if not rows:
                continue
            counts = {name: 0 for name in OUTCOMES}
            for row in rows:
                counts[row["outcome"]] += 1
            fmt_runs[run["header"]["label"]] = {
                "outcomes": counts, "format_mean": _mean(rows, "format"),
                "closed_reasoning": sum(r["closed"] for r in rows),
            }
        formats.append({"condition": condition, "runs": fmt_runs})
    return {
        "n_boot": N_BOOT, "seed": SEED, "runs": [r["header"] for r in runs],
        "labels": labels, "accuracy": accuracy, "families": families, "format": formats,
    }


def cross_pairs(runs: list[dict], specs: list[str]) -> list[dict]:
    """One pair per `A:COND_A B:COND_B`; the difference is B's condition minus A's."""
    by_label = {r["header"]["label"]: r for r in runs}
    out = []
    for spec in specs:
        if len(spec) != 2 or any(":" not in side for side in spec):
            raise ValueError(f"--cross needs A:COND_A B:COND_B, got {' '.join(spec)}")
        ends = []
        for side in spec:
            label, condition = side.split(":", 1)
            run = by_label.get(label)
            if run is None:
                raise ValueError(f"--cross: unknown run label {label}")
            if condition not in run["by_condition"]:
                raise ValueError(f"--cross: run {label} has no condition {condition}")
            ends.append((run, condition))
        (left, cond_a), (right, cond_b) = ends
        pair = _pair(cond_b, left, right, left["by_condition"][cond_a], right["by_condition"][cond_b])
        out.append({**pair, "condition_a": cond_a, "condition_b": cond_b})
    return out


def _pair(condition: str, left: dict, right: dict, rows_a: list[dict], rows_b: list[dict]) -> dict:
    set_a = {r["pair"] for r in rows_a}
    set_b = {r["pair"] for r in rows_b}
    matched = sorted(set_a & set_b)
    k, n_a, n_b = len(matched), len(rows_a), len(rows_b)
    n = max(n_a, n_b)
    by_a = {r["pair"]: r for r in rows_a}
    by_b = {r["pair"]: r for r in rows_b}
    prefixes = [left["header"]["items_sha256"][:SHA_PREFIX], right["header"]["items_sha256"][:SHA_PREFIX]]
    base = {"condition": condition, "a": left["header"]["label"], "b": right["header"]["label"],
            "k": k, "n": n, "items_sha256_prefix": prefixes}
    if k == 0:
        return {**base, "status": "none", "difference": None}
    diffs = [float(by_b[key]["accuracy"]) - float(by_a[key]["accuracy"]) for key in matched]
    status = "paired" if k == n_a == n_b else "partial"
    return {**base, "status": status, "difference": _stat(diffs)}


def _shared(a: str, b: str, rows_a: list[dict], rows_b: list[dict], pair: dict) -> dict:
    both = sorted({r["family"] for r in rows_a} & {r["family"] for r in rows_b}, key=_family_key)
    block = {"a": a, "b": b, "families": both}
    if not both:
        return {**block, "label": "no shared families", "difference": None}
    both_set = set(both)
    if pair["status"] == "paired":
        by_b = {r["id"]: r for r in rows_b}
        diffs = []
        for row in sorted(rows_a, key=lambda r: str(r["id"])):
            other = by_b[row["id"]]
            if row["family"] in both_set and other["family"] in both_set:
                diffs.append(float(other["accuracy"]) - float(row["accuracy"]))
        # Same ids can still carry different family labels. With nothing left on both sides, the
        # per-run means below are the shared-family figure.
        if diffs:
            return {**block, "label": "paired", "difference": _stat(diffs)}

    def side(rows: list[dict]) -> dict:
        kept = sorted((r for r in rows if r["family"] in both_set), key=lambda r: str(r["id"]))
        return {**_metric(kept, "accuracy"), "n": len(kept)}

    return {**block, "label": "unpaired, shared families", "runs": {a: side(rows_a), b: side(rows_b)},
            "difference": None}


def _fmt_ci(stat: dict) -> str:
    lo, hi = stat["ci95"]
    return f"{stat['mean']:.3f} [{lo:.3f}, {hi:.3f}]"


def _fmt_diff(stat: dict) -> str:
    lo, hi = stat["ci95"]
    return f"{stat['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def _fmt_value(value) -> str:
    if value is None:
        return "none"
    if isinstance(value, (dict, list)):
        return f"`{json.dumps(value, sort_keys=True)}`"
    return f"`{value}`"


def _fmt_pair(pair: dict) -> str:
    if pair["status"] == "none":
        pa, pb = pair["items_sha256_prefix"]
        return f"not paired: no shared items {pa} {pb}"
    diff = _fmt_diff(pair["difference"])
    if pair["status"] == "paired":
        return f"{diff} paired"
    return f"{diff} paired on {pair['k']} of {pair['n']} items"


def _fmt_shared(block: dict) -> str:
    title = f"{block['b']} - {block['a']}"
    if block["label"] == "paired":
        return f"{title}: {_fmt_diff(block['difference'])} paired"
    if block["label"] == "no shared families":
        return f"{title}: no shared families"
    bits = [f"{label} {_fmt_ci(block['runs'][label])} (n {block['runs'][label]['n']})"
            for label in (block["a"], block["b"])]
    return f"{title}: {'; '.join(bits)}; unpaired, shared families"


def _family_name(family) -> str:
    return "none" if family is None else str(family)


def _md_table(head: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _fmt_cross(pair: dict) -> str:
    if pair["status"] == "none":
        pa, pb = pair["items_sha256_prefix"]
        return f"| {pair['a']} {pair['condition_a']} | {pair['b']} {pair['condition_b']} | not paired: no shared items {pa} {pb} | 0 of {pair['n']} | none |"
    return (f"| {pair['a']} {pair['condition_a']} | {pair['b']} {pair['condition_b']} | "
            f"{_fmt_diff(pair['difference'])} | {pair['k']} of {pair['n']} | {pair['status']} |")


def render(report: dict) -> str:
    labels = report["labels"]
    lines = ["# Governance eval", "",
             f"Strict and core accuracy recomputed with agent.rescore. Intervals are {report['n_boot']} "
             f"resamples, seed {report['seed']}. A pair column is the later run minus the earlier. "
             "Items pair on the id and the canonical question-and-gold hash; n is the larger condition.", ""]
    for run in report["runs"]:
        lines += [f"## {run['label']}", ""]
        for key in HEADER_FIELDS:
            if key == "adapter_sha256" and run.get(key) is None:
                continue
            lines.append(f"- {key}: {_fmt_value(run.get(key))}")
        lines.append(f"- items_sha256: {_fmt_value(run['items_sha256'])}")
        lines.append(f"- accuracy_disagreements: {run['disagreement_count']}")
        lines.append("")
    pair_labels = [(labels[i], labels[j]) for i in range(len(labels)) for j in range(i + 1, len(labels))]
    head = ["Condition", *labels, *[f"{b} - {a}" for a, b in pair_labels]]
    rows = []
    for block in report["accuracy"]:
        cells = []
        for label in labels:
            cell = block["runs"].get(label)
            if cell is None:
                cells.append("-")
                continue
            cells.append(
                f"strict {_fmt_ci(cell['strict'])}; core {_fmt_ci(cell['core'])}; n {cell['n']}; "
                f"node {cell['node_accuracy']:.3f}; disagree {cell['disagreement_count']}")
        found = {(p["a"], p["b"]): p for p in block["pairs"]}
        for key in pair_labels:
            cells.append(_fmt_pair(found[key]) if key in found else "-")
        rows.append([block["condition"], *cells])
    lines += ["## Accuracy", ""] + _md_table(head, rows) + [""]
    if report.get("cross"):
        lines += ["## Cross-condition pairs", "",
                  "Difference is the second condition minus the first, on items whose pair key matches.", ""]
        lines += ["| A | B | B - A | k of n | Status |", "|---|---|---|---|---|"]
        lines += [_fmt_cross(p) for p in report["cross"]] + [""]
    lines += ["## By family", ""]
    for block in report["families"]:
        lines += [f"### {block['condition']}", ""]
        fam_head = ["Family", *labels]
        fam_rows = []
        for row in block["rows"]:
            fam_rows.append([_family_name(row["family"]), *[
                "-" if row["runs"].get(label) is None
                else f"{row['runs'][label]['accuracy']:.3f} (n {row['runs'][label]['n']})"
                for label in labels]])
        lines += _md_table(fam_head, fam_rows) + [""]
        lines += [f"- {_fmt_shared(s)}" for s in block["shared"]]
        lines.append("")
    lines += ["## Format", ""]
    fmt_head = ["Condition", "Run", *OUTCOMES, "mean format", "closed reasoning"]
    fmt_rows = []
    for block in report["format"]:
        for label in labels:
            cell = block["runs"].get(label)
            if cell is None:
                continue
            fmt_rows.append([block["condition"], label, *[str(cell["outcomes"][name]) for name in OUTCOMES],
                             f"{cell['format_mean']:.3f}", str(cell["closed_reasoning"])])
    lines += _md_table(fmt_head, fmt_rows) + [""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", nargs="+", required=True, metavar="SPEC",
                    help="LABEL TRANSCRIPT_DIR ITEMS... (repeat once per run)")
    ap.add_argument("--cross", action="append", nargs=2, default=[], metavar=("A:COND_A", "B:COND_B"),
                    help="pair two conditions across runs, B minus A (A, B are --run labels; repeatable)")
    ap.add_argument("--out", type=Path, required=True, help="Markdown table")
    ap.add_argument("--json", type=Path, required=True, help="every number in the tables")
    args = ap.parse_args(argv)
    try:
        runs = []
        seen = set()
        for spec in args.run:
            if len(spec) < 3:
                raise ValueError("--run needs LABEL TRANSCRIPT_DIR ITEMS...")
            label, directory, *items = spec
            if label in seen:
                raise ValueError(f"duplicate run label {label}")
            seen.add(label)
            runs.append(load_run(label, Path(directory), [Path(p) for p in items]))
        report = assemble(runs)
        if args.cross:
            report["cross"] = cross_pairs(runs, args.cross)
    except (OSError, ValueError, json.JSONDecodeError, KeyError) as e:
        print(f"compare: {e}", file=sys.stderr)
        return 1
    text = render(report)
    if not text.endswith("\n"):
        text += "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
