"""Repeat table: do two sessions' transcripts for the same model, adapter and condition agree token for token.

    uv run --directory evals --python 3.11 python -m tables.repeat \
        --pair A100 a/transcript-adapter.jsonl b/transcript-adapter.jsonl \
        --out REPEAT.md --json REPEAT.json

Each file is a `transcript-<condition>.jsonl` as `evals/agent` writes it: a meta line, then one row per item.
Rows pair on the id plus the sha256 of the canonical JSON of the first user message's content; an id present in
both files under a different key is counted as `id_only` and not paired. A pair whose two files are byte-identical
is refused as evidence (copies of one run are not a repeat). A pair is `confounded` when a key that changes the
computation differs between the metas. Operator-side and outside the eval pack, like `tables.compare`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from clara_evals.canonical import dumps, sha256_hex

CONFOUNDERS = ("code_commit", "adapter_sha256", "model_revision", "template_sha256", "attn_implementation",
               "format")
TRUNC = 80


def _trunc(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    return text if len(text) <= TRUNC else text[:TRUNC - 3] + "..."


def read_transcript(path: Path) -> tuple[dict, list[dict]]:
    meta, rows = None, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if meta is None:
            if row.get("kind") != "meta":
                raise ValueError(f"{path.name}: line 1 is not a meta object")
            meta = row
        else:
            rows.append(row)
    if meta is None:
        raise ValueError(f"{path.name}: no meta line")
    return meta, rows


def row_key(row: dict) -> tuple[str, str]:
    for m in row.get("messages") or []:
        if isinstance(m, dict) and m.get("role") == "user":
            return row["id"], sha256_hex(dumps(m.get("content")).encode())
    raise ValueError(f"{row.get('id')}: row has no user message")


def _index(rows: list[dict], name: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in rows:
        if row["id"] in out:
            raise ValueError(f"{name}: duplicate id {row['id']}")
        out[row["id"]] = row
    return out


def first_divergence(a: list, b: list) -> tuple[int, str]:
    """Index of the first differing message and the role of the one in A (B's when A has run out)."""
    for i in range(max(len(a), len(b))):
        ma = a[i] if i < len(a) else None
        mb = b[i] if i < len(b) else None
        if dumps(ma) != dumps(mb):
            src = ma if isinstance(ma, dict) else mb
            return i, str(src.get("role")) if isinstance(src, dict) else "none"
    raise ValueError("messages are identical")


def compare_pair(label: str, path_a: Path, path_b: Path) -> dict:
    meta_a, rows_a = read_transcript(path_a)
    meta_b, rows_b = read_transcript(path_b)
    same_file = path_a.read_bytes() == path_b.read_bytes()
    diff_keys = []
    for key in sorted(set(meta_a) | set(meta_b)):
        va, vb = meta_a.get(key), meta_b.get(key)
        if va != vb:
            diff_keys.append({"key": key, "a": _trunc(va), "b": _trunc(vb)})
    confounded = [d["key"] for d in diff_keys if d["key"] in CONFOUNDERS]
    by_a, by_b = _index(rows_a, str(path_a)), _index(rows_b, str(path_b))
    paired = id_only = same_msgs = same_completion = same_accuracy = 0
    hist: Counter = Counter()
    for iid in sorted(set(by_a) & set(by_b)):
        ra, rb = by_a[iid], by_b[iid]
        if row_key(ra) != row_key(rb):
            id_only += 1
            continue
        paired += 1
        ma, mb = ra.get("messages") or [], rb.get("messages") or []
        if dumps(ma) == dumps(mb):
            same_msgs += 1
        else:
            idx, role = first_divergence(ma, mb)
            hist[f"msg {idx} {role}"] += 1
        same_completion += dumps(ra.get("completion")) == dumps(rb.get("completion"))
        same_accuracy += ra.get("accuracy") == rb.get("accuracy")
    return {
        "label": label, "a": str(path_a), "b": str(path_b), "same_file": same_file,
        "evidence": not same_file, "n_a": len(rows_a), "n_b": len(rows_b), "paired": paired, "id_only": id_only,
        "identical_messages": same_msgs, "identical_completion": same_completion, "same_accuracy": same_accuracy,
        "first_divergence": dict(sorted(hist.items())), "meta_differences": diff_keys,
        "confounded": confounded,
    }


def _md_table(head: list[str], rows: list[list[str]]) -> list[str]:
    return (["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            + ["| " + " | ".join(r) + " |" for r in rows])


def render(report: dict) -> str:
    lines = ["# Repeat table", "",
             "Two transcripts of one model, adapter and condition. Rows pair on the id and the canonical hash of "
             "the first user message; `id_only` rows share an id but not the question and are not paired.", ""]
    rows = []
    for p in report["pairs"]:
        if p["same_file"]:
            rows.append([p["label"], "same file: not evidence", "-", "-", "-", "-"])
            continue
        rows.append([p["label"], f"{p['paired']} (id_only {p['id_only']}; A {p['n_a']}, B {p['n_b']})",
                     str(p["identical_messages"]), str(p["identical_completion"]), str(p["same_accuracy"]),
                     ", ".join(p["confounded"]) or "none"])
    lines += _md_table(["Pair", "Paired", "Identical messages", "Identical completion", "Same accuracy",
                        "Confounded"], rows) + [""]
    for p in report["pairs"]:
        lines += [f"## {p['label']}", ""]
        if p["same_file"]:
            lines += ["same file: the two files are byte-identical, so this is a copy and not a repeat.", ""]
            continue
        hist = p["first_divergence"]
        lines += ["First divergence (non-identical paired rows):", ""]
        lines += [f"- {k}: {v}" for k, v in sorted(hist.items(), key=lambda kv: (-kv[1], kv[0]))] or ["- none"]
        lines += ["", "Meta keys that differ:", ""]
        lines += [f"- {d['key']}: `{d['a']}` vs `{d['b']}`" for d in p["meta_differences"]] or ["- none"]
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", action="append", nargs=3, required=True, metavar=("LABEL", "A", "B"),
                    help="LABEL A.jsonl B.jsonl (repeatable)")
    ap.add_argument("--out", type=Path, required=True, help="Markdown table")
    ap.add_argument("--json", type=Path, required=True, help="every number in the table")
    args = ap.parse_args(argv)
    try:
        labels = [p[0] for p in args.pair]
        if len(set(labels)) != len(labels):
            raise ValueError("duplicate pair label")
        report = {"pairs": [compare_pair(lab, Path(a), Path(b)) for lab, a, b in args.pair]}
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"repeat: {e}", file=sys.stderr)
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
