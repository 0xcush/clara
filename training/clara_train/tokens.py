"""Gemma 4 token counts of rendered items, for the datasheet's token report and the prompt-size test.

The tokenizer is `google/gemma-4-12B` `tokenizer.json` at revision 1a2c7729392586f5ecddae8807ee2ef741eabb9a,
downloaded by `make tokenizer` into out/ (32 MB, never committed) and checked against the sha256 the Hub's LFS
record gives for that file. A count is the sum over an item's rendered messages of the content's tokens, without
special tokens: there is no chat template (render.py), so turn markers are left out and cost a few tokens per
message on top.
"""

import hashlib
import json
from pathlib import Path

URL = ("https://huggingface.co/google/gemma-4-12B/resolve/1a2c7729392586f5ecddae8807ee2ef741eabb9a/"
       "tokenizer.json")
SHA256 = "42cacba08980fc39bfe2c73cb8c4486b9d00f2f2671072c6cb9c45ee2c5cfaae"
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "out" / "gemma4-tokenizer.json"


class TokenizerError(Exception):
    pass


def absent_reason(path: Path = DEFAULT_PATH) -> str | None:
    """Why the tokenizer cannot be used, or None when it can."""
    if not Path(path).is_file():
        return f"{path} is absent (run `make tokenizer`)"
    try:
        import tokenizers  # noqa: F401
    except ImportError:
        return "the tokenizers package is not installed"
    return None


def load(path: Path = DEFAULT_PATH):
    """The tokenizer, or None when it is absent. A file with the wrong sha256 is an error, never a fallback."""
    if absent_reason(path) is not None:
        return None
    from tokenizers import Tokenizer
    data = Path(path).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != SHA256:
        raise TokenizerError(f"{path}: sha256 {got}, expected {SHA256}")
    return Tokenizer.from_str(data.decode("utf-8"))


def count(tk, text: str) -> int:
    return len(tk.encode(text, add_special_tokens=False).ids)


def item_counts(tk, rendered: list[dict], batch: int = 256) -> list[int]:
    """Tokens per item, encoded `batch` items at a time: a whole split's encodings at once is gigabytes."""
    out = []
    for start in range(0, len(rendered), batch):
        rows = rendered[start:start + batch]
        lens = [len(e.ids) for e in tk.encode_batch([m["content"] for r in rows for m in r["messages"]],
                                                    add_special_tokens=False)]
        i = 0
        for r in rows:
            n = len(r["messages"])
            out.append(sum(lens[i:i + n]))
            i += n
    return out


def stats(values: list[int]) -> dict:
    """Mean, nearest-rank median / p90 / p99, and total."""
    if not values:
        return {"items": 0, "mean": None, "median": None, "p90": None, "p99": None, "total": 0}
    v = sorted(values)

    def rank(q):
        return v[max(0, -(-q * len(v) // 100) - 1)]
    return {"items": len(v), "mean": round(sum(v) / len(v), 1), "median": rank(50), "p90": rank(90),
            "p99": rank(99), "total": sum(v)}


def report(tk, rendered: dict[str, list[dict]], system: str) -> dict:
    return {"tokenizer_sha256": SHA256, "system_and_tools": count(tk, system),
            "splits": {name: stats(item_counts(tk, rows)) for name, rows in rendered.items()}}


def prefix_saving(tk, items: list[dict]) -> dict:
    """Tokens the `core:<16 hex>` citations save over full certificate hashes in the final answers of `items`."""
    from .numerals import citations, resolve_id, returned_ids

    n, short, full = 0, 0, 0
    batch_s, batch_f = [], []
    for it in items:
        ans = it["messages"][-1]["content"]
        cores = [c for c in citations(ans) if c.startswith("core:")]
        if not cores:
            continue
        returned = set().union(*(returned_ids(json.loads(m["content"])) for m in it["messages"]
                                 if m["role"] == "tool"))
        expanded = ans
        for c in sorted(set(cores)):
            fid, _ = resolve_id(c, returned)
            expanded = expanded.replace(f"[{c}]", f"[{fid}]")
        n += len(cores)
        batch_s.append(ans)
        batch_f.append(expanded)
    for start in range(0, len(batch_s), 256):
        short += sum(len(e.ids) for e in tk.encode_batch(batch_s[start:start + 256], add_special_tokens=False))
        full += sum(len(e.ids) for e in tk.encode_batch(batch_f[start:start + 256], add_special_tokens=False))
    return {"items": len(batch_s), "core_citations": n, "answer_tokens_prefix": short, "answer_tokens_full": full,
            "saved": full - short, "saved_per_citation": round((full - short) / n, 1) if n else None}


def report_lines(rep: dict | None, order) -> list[str]:
    lines = ["Gemma 4 tokens per rendered item (content tokens, no turn markers; `clara_train/tokens.py`):", ""]
    if rep is None:
        return lines + ["Not measured: the tokenizer was absent at build time (`make tokenizer`)."]
    lines += [f"System prompt plus tools: {rep['system_and_tools']} tokens.", "",
              "| split | items | mean | median | p90 | p99 | total |", "|---|---|---|---|---|---|---|"]
    extra = [k for k in rep["splits"] if k not in order]
    for name in list(order) + extra:
        s = rep["splits"][name]
        lines.append(f"| {name} | {s['items']} | {s['mean']} | {s['median']} | {s['p90']} | {s['p99']} | "
                     f"{s['total']} |")
    cp = rep.get("core_prefix")
    if cp and cp["core_citations"]:
        lines += ["", f"Core citations as `core:<16 hex>` (train): {cp['core_citations']} citations in "
                      f"{cp['items']} answers, {cp['answer_tokens_prefix']} answer tokens against "
                      f"{cp['answer_tokens_full']} with full hashes: {cp['saved']} saved, "
                      f"{cp['saved_per_citation']} per citation."]
    return lines
