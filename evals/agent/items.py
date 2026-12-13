"""Item sources: a training split file, the public bench, or a private file in either format.

Every item comes out in the training item shape the reward reads (`messages` with system and user first, `expect`,
`abstain_reason`, `clarify`, `family`, `style`, `lang`, `split`), plus `source` (`train` or `bench`) and `private`.
A bench item has no gold trajectory: its `messages` stop at the question and it keeps `gold` and `gold_citations`.
"""

import hashlib
import json
from pathlib import Path

from clara_evals.canonical import sha256_hex

SOURCES = ("train", "bench")


class ItemError(Exception):
    pass


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def detect(row: dict) -> str:
    if "messages" in row and "plan" in row:
        return "train"
    if "question" in row and "gold" in row:
        return "bench"
    raise ItemError(f"{row.get('id')!r}: neither a training item nor a bench item")


def from_bench(row: dict, system: str) -> dict:
    """A bench item in the training shape. Unanswerable bench items are masked cells: the tools return `missing`."""
    unanswerable = row["gold"] == "abstain"
    return {
        "id": row["id"], "source": "bench", "split": "bench", "family": row["type"], "subtype": row["type"],
        "style": "precise", "lang": row["lang"], "expect": "abstain" if unanswerable else "answer",
        "answerable": not unanswerable, "abstain_reason": "missing" if unanswerable else None, "clarify": None,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": row["question"]}],
        "plan": None, "gold": row["gold"], "gold_citations": row["gold_citations"], "params": row["params"],
        "private": bool(row.get("private", False)),
    }


def load(path, system: str | None = None, private: bool = False) -> tuple[str, list[dict]]:
    """(source, items). `system` is the prompt bench items get (training items carry their own). `private` marks
    every item private, whatever the file says."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ItemError(f"{path}: no items")
    kinds = {detect(r) for r in rows}
    if len(kinds) != 1:
        raise ItemError(f"{path}: mixes {sorted(kinds)} items")
    source = kinds.pop()
    if source == "bench":
        if system is None:
            raise ItemError("bench items need the environment's system prompt")
        items = [from_bench(r, system) for r in rows]
    else:
        items = [dict(r, source="train", private=bool(r.get("private", False))) for r in rows]
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        raise ItemError(f"{path}: duplicate item ids")
    if private:
        items = [dict(it, private=True) for it in items]
    return source, items


def items_sha256(items: list[dict]) -> str:
    return sha256_hex("\n".join(json.dumps(it, sort_keys=True, ensure_ascii=False) for it in items).encode())


def question(item: dict) -> str:
    return next(m["content"] for m in item["messages"] if m["role"] == "user")


def system(item: dict) -> str:
    return next(m["content"] for m in item["messages"] if m["role"] == "system")


def tool_dependent(item: dict) -> bool:
    """Whether the gold answer needs a tool result: a training item with a plan, or any bench item."""
    return bool(item.get("plan")) if item["source"] == "train" else True
