"""Aggregate transcript files into a Markdown table per condition, with seeded 95% bootstrap intervals.

    uv run --project evals --python 3.11 python -m agent.report evals/agent/out/*.jsonl --out REPORT.md \
        --json summary.json

Strata: all items; split; split x family; split x style; split x language; tool-dependent or not. The summary JSON
also carries every split x family x style x language cell. An interval is the 2.5th and 97.5th percentile of
`n_boot` resampled means (nearest rank); each stratum and metric draws from its own generator, seeded by
sha256(seed, condition, metric, stratum), so adding a stratum or a condition moves no other interval.

`markdown(summaries, trust=...)` appends the trust tables when a report from `agent.trust` is passed.
"""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

from clara_train.reward import COMPONENTS

DEFAULT_N_BOOT = 1000
DEFAULT_SEED = 20261108
METRICS = ("total", "accuracy") + COMPONENTS
TABLE_STRATA = (("split",), ("split", "family"), ("split", "style"), ("split", "lang"), ("tool_dependent",))
CELL = ("split", "family", "style", "lang")
OUTCOMES = ("answer", "abstain", "clarify", "malformed_final", "no_action", "no_final")
SHORT = {"figure_citation": "fig cite", "citation_coverage": "cite cov", "citation_precision": "cite prec"}


def read(path) -> tuple[dict, list[dict]]:
    lines = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines or lines[0].get("kind") != "meta":
        raise ValueError(f"{path}: no meta line")
    return lines[0], [r for r in lines[1:] if r.get("kind") == "transcript"]


def value(row: dict, metric: str):
    return row[metric] if metric in ("total", "accuracy") else row["components"][metric]


def _rng(seed: int, *key) -> random.Random:
    h = hashlib.sha256(json.dumps([seed, *key], ensure_ascii=False).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def bootstrap(xs: list[float], n_boot: int, rng: random.Random) -> list[float] | None:
    if not xs:
        return None
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo, hi = means[int(0.025 * (n_boot - 1))], means[int(round(0.975 * (n_boot - 1)))]
    return [lo, hi]


def stratum_key(row: dict, dims: tuple) -> str:
    return " / ".join(f"{d}={row.get(d)}" for d in dims) if dims else "all"


def summarise(rows: list[dict], condition: str, dims: tuple, n_boot: int, seed: int) -> dict:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(stratum_key(r, dims), []).append(r)
    out = {}
    for key in sorted(groups):
        g = groups[key]
        stats = {"n": len(g), "outcomes": dict(sorted(Counter(r["outcome"] for r in g).items()))}
        for m in METRICS:
            xs = [float(v) for v in (value(r, m) for r in g) if v is not None]
            stats[m] = {"n": len(xs), "mean": sum(xs) / len(xs) if xs else None,
                        "ci95": bootstrap(xs, n_boot, _rng(seed, condition, m, key))}
        out[key] = stats
    return out


def summary(meta: dict, rows: list[dict], n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED) -> dict:
    c = meta["condition"]
    strata = {"all": summarise(rows, c, (), n_boot, seed)}
    for dims in TABLE_STRATA + (CELL,):
        strata[" x ".join(dims)] = summarise(rows, c, dims, n_boot, seed)
    return {"meta": meta, "n_boot": n_boot, "bootstrap_seed": seed, "strata": strata}


def _f(stat: dict, ci: bool = False) -> str:
    if stat["mean"] is None:
        return "n/a"
    s = f"{stat['mean']:.3f}"
    if ci and stat["ci95"] is not None:
        s += f" [{stat['ci95'][0]:.3f}, {stat['ci95'][1]:.3f}]"
    return s


META_KEYS = ("backend", "model_id", "model_revision", "adapter_sha256", "decoding", "format", "template",
             "template_sha256", "closed_book", "max_turns", "seed", "items_file", "items_file_sha256", "snapshot",
             "code_commit")


def shots_k(meta: dict) -> int:
    return (meta.get("shots") or {}).get("k", 0)


def label(meta: dict) -> str:
    """The condition with its in-context shot count, so zero-shot and k-shot runs read apart."""
    return f"{meta['condition']} (k={shots_k(meta)})"


def condition_md(s: dict) -> list[str]:
    meta = s["meta"]
    lines = [f"## {label(meta)}", ""]
    for k in META_KEYS:
        if k in meta:
            v = meta[k]
            lines.append(f"- {k}: `{json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v}`")
    if meta.get("shots"):
        sh = meta["shots"]
        lines.append(f"- shots: k={sh['k']}, seed {sh['seed']}, sha256 `{sh['sha256']}`, ids "
                     f"`{json.dumps(sh['by_lang'], sort_keys=True)}`")
    lines += [f"- bootstrap: {s['n_boot']} resamples, seed {s['bootstrap_seed']}", ""]
    head = ["stratum", "n", "total [95% CI]", "accuracy [95% CI]"] + [SHORT.get(k, k) for k in COMPONENTS] + \
        ["outcomes"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name in ("all",) + tuple(" x ".join(d) for d in TABLE_STRATA):
        for key, st in s["strata"][name].items():
            oc = ", ".join(f"{k} {v}" for k, v in st["outcomes"].items())
            lines.append("| " + " | ".join([key, str(st["n"]), _f(st["total"], True), _f(st["accuracy"], True)]
                                           + [_f(st[k]) for k in COMPONENTS] + [oc]) + " |")
    return lines + [""]


def comparison_md(summaries: list[dict]) -> list[str]:
    splits = sorted({k for s in summaries for k in s["strata"]["split"]})
    head = ["condition"] + [f"{k.split('=', 1)[1]} total / acc" for k in splits]
    lines = ["## Conditions", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for s in summaries:
        cells = []
        for k in splits:
            st = s["strata"]["split"].get(k)
            cells.append("n/a" if st is None else f"{_f(st['total'])} / {_f(st['accuracy'])}")
        lines.append("| " + " | ".join([label(s["meta"])] + cells) + " |")
    return lines + [""]


def markdown(summaries: list[dict], trust: dict | None = None) -> str:
    lines = ["# Agent eval", "", "Mean total reward and task accuracy per split; per-condition tables below.", ""]
    lines += comparison_md(summaries)
    for s in summaries:
        lines += condition_md(s)
    if trust is not None:
        from .trust import property_tables
        lines += ["## Trust", ""]
        lines += property_tables(trust)
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = ap.parse_args(argv)
    summaries = [summary(*read(p), n_boot=a.n_boot, seed=a.seed) for p in a.runs]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(markdown(summaries), encoding="utf-8")
    if a.json is not None:
        a.json.write_text(json.dumps(summaries, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
