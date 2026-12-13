"""T6: testbed accounting per trained run, from decrypted run records.

    python3 paper/scripts/sessions_table.py RECORD.json... [--latex]

Records are decrypted on the key host only (bella/pack.py); nothing here reads a key. Train hours are the final step
times the mean seconds per step over the chunks that recorded one: a session killed before it wrote its chunk
leaves no timing, and steps redone after a resume are not counted twice. GPU is the largest max_memory_allocated over chunks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def row(rec: dict) -> dict | None:
    chunks = rec.get("chunks") or []
    if not chunks:
        return None  # eval and teacher jobs carry no training chunks
    sessions = rec.get("sessions") or []
    timed = [c for c in chunks if c.get("mean_s_per_step") and c.get("last_step")]
    n = sum(c["last_step"] - c["first_step"] + 1 for c in timed)
    s_per_step = sum((c["last_step"] - c["first_step"] + 1) * c["mean_s_per_step"] for c in timed) / n
    steps = max(c.get("last_step") or 0 for c in chunks)
    gpu = max((c.get("max_memory_allocated") or 0) for c in chunks) or rec.get("peak_memory_bytes") or 0
    return {
        "run": rec["job"],
        "sessions": len(sessions),
        "resumes": sum(1 for s in sessions if s.get("resumed_from") is not None),
        "steps": steps,
        "train_h": steps * s_per_step / 3600,
        "tok_s": rec.get("tok_s_median"),
        "gpu_gb": gpu / 1e9 if gpu else None,
    }


def fmt(v, spec):
    return "--" if v is None else format(v, spec)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("records", nargs="+", type=Path)
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args(argv)
    rows = [r for p in a.records if (r := row(json.loads(p.read_text())))]
    rows.sort(key=lambda r: r["run"])
    for r in rows:
        cells = [r["run"], str(r["sessions"]), str(r["resumes"]), str(r["steps"]), fmt(r["train_h"], ".1f"),
                 fmt(r["tok_s"], ",.0f"), fmt(r["gpu_gb"], ".1f")]
        if a.latex:
            cells[0] = r"\texttt{" + cells[0] + "}"
            print(" & ".join(cells) + r" \\")
        else:
            print("| " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
