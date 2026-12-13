"""What the eval bench uses as gold, so training never touches it.

The bench is rebuilt by its own builder (`clara_evals.build.main`, the code behind `evals/bench/build.py`) into a
temporary directory, from the manifest the caller names; both the main slice and the parallel subset count. Every
cell in any bench item's `params.cells` is excluded, unanswerable ones included (their cell is the gold
abstention). Template sentences are the literal fragments of the bench's question templates and rounding phrases.
"""

import contextlib
import io
import json
import re
import tempfile
from pathlib import Path

from clara_evals import build as bench_build
from clara_evals import templates as bench_templates

# Fragments shorter than this ("for", "in") are ordinary words, not template sentences.
MIN_FRAGMENT = 16
DEFAULT_BENCH_MANIFEST = Path(bench_build.__file__).resolve().parent.parent / "sources" / "manifest.json"


class BenchError(Exception):
    pass


def bench_items(manifest: Path, extra_args: list[str] = ()) -> list[dict]:
    with tempfile.TemporaryDirectory(prefix="clara-train-bench-") as tmp:
        out, par, mask = Path(tmp) / "items.jsonl", Path(tmp) / "parallel.jsonl", Path(tmp) / "mask.json"
        argv = ["--manifest", str(manifest), "--out", str(out), "--parallel-out", str(par),
                "--mask-out", str(mask), *extra_args]
        log = io.StringIO()
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                rc = bench_build.main(argv)
            except SystemExit as e:
                rc = e.code
        if rc not in (0, None):
            raise BenchError(f"bench build exited {rc}:\n{log.getvalue()[-2000:]}")
        rows = []
        for p in (out, par):
            rows.extend(json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
        return rows


def gold_cells(items: list[dict]) -> frozenset:
    return frozenset(c for it in items for c in it["params"]["cells"])


def template_fragments() -> list[str]:
    texts = [t for kind in bench_templates.TEMPLATES.values() for t in kind.values()]
    texts += [p for phrases in bench_templates.ROUNDING.values() for p in phrases]
    frags = set()
    for t in texts:
        for part in re.split(r"\{[^}]*\}", t):
            part = part.strip()
            if len(part) >= MIN_FRAGMENT:
                frags.add(part)
    return sorted(frags)


class BenchGuard:
    def __init__(self, items: list[dict], manifest: Path | None = None):
        self.cells = gold_cells(items)
        self.fragments = template_fragments()
        self.n_items = len(items)
        self.manifest = None if manifest is None else str(manifest)

    @classmethod
    def from_manifest(cls, manifest: Path, extra_args: list[str] = ()) -> "BenchGuard":
        return cls(bench_items(manifest, extra_args), manifest)

    def template_hits(self, text: str) -> list[str]:
        return [f for f in self.fragments if f in text]
