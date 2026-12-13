"""Open-weight teacher transcripts -> SFT items the deterministic core already scored correct.

    python -m clara_train.distill --transcripts F... --items TRAIN.jsonl --out OUT.jsonl --report REPORT.json

Transcripts are `evals/agent/run.py` files: a `meta` line, then one `transcript` line per item. Claude, Grok, Cursor and any other
subscription output is never training data, so the meta line is
judged before any transcript row is read. The only admitted run is `orch llm` (`backend` sub, `cli` orchllm) of
an alias in `TEACHERS` whose licence and terms URL are filled in. A `TODO` entry is refused.

A row is kept only when `accuracy`, `format`, `grounding` and `citation_precision` are 1, `fetched` is 1 when the
row has it, no turn's raw text contains a tool result the model wrote, and the output text hits neither a bench
template sentence nor a held-out bench cell (`leak.py`). Kept messages are the transcript's final `messages`:
the harness re-executed every tool result there.
"""

import argparse
import copy
import json
import re
import sys
from pathlib import Path

from clara_evals.canonical import dumps, sha256_file, sha256_hex

from .leak import DEFAULT_BENCH_MANIFEST, BenchGuard

# Open-weight teacher aliases. `licence` and `terms_url` stay TODO until the model's terms are recorded. An entry still TODO is refused, so a teacher with no recorded licence cannot be trained on.
TEACHERS = {
    "deepseek": {"model_id": "deepseek/deepseek-v4-pro-0813", "licence": "TODO", "terms_url": "TODO"},
    "qwen": {"model_id": "qwen/qwen3.8-2.4t-a95b", "licence": "TODO", "terms_url": "TODO"},
    "kimi": {"model_id": "moonshotai/kimi-k3", "licence": "TODO", "terms_url": "TODO"},
    "glm": {"model_id": "z-ai/glm-5.3", "licence": "TODO", "terms_url": "TODO"},
}

# Fields that name the system that produced the text. Paths and hashes are not scanned: a worktree path can
# contain "cursor" without the run being Cursor.
_MARKER_FIELDS = ("backend", "cli", "model", "model_id", "model_revision")
_MARKERS = ("claude", "grok", "cursor", "anthropic", "chatgpt", "openai", "gemini", "gpt-", "subscription")

DROP_REASONS = (
    "model_tool_result",
    "accuracy",
    "format",
    "grounding",
    "citation_precision",
    "fetched",
    "leak_template",
    "leak_cell",
)

# A tool result the model wrote, rather than the harness. `<|tool_response>` is the model's handoff token
# (end of its call); the result body is `response:<name>{...}<tool_response|>` or a `tool_result` object.
_WRITTEN_RESULT = re.compile(
    r'"tool_result"'
    r"|TOOL RESULT"
    r"|<tool_response\|>"
    r"|response:[A-Za-z_]\w*\{"
)
_CELL = re.compile(r"(?:wb:wdi:|vdem:v16:)[A-Za-z0-9_.-]+:[A-Z]{3}:\d{4}")


class DistillError(Exception):
    """The run is refused. No output is written."""


def _is_one(value) -> bool:
    return type(value) in (int, float) and value == 1


def _bucket() -> dict:
    return {"seen": 0, "kept": 0, "dropped": {reason: 0 for reason in DROP_REASONS}}


def _note(bucket: dict, reasons: list[str]) -> None:
    bucket["seen"] += 1
    if reasons:
        for reason in reasons:
            bucket["dropped"][reason] += 1
    else:
        bucket["kept"] += 1


def subscription_marker(meta: dict) -> str | None:
    """A meta field that marks the run as subscription output, or None."""
    cli = meta.get("cli")
    if cli in ("claude", "cursor"):
        return f"cli {cli}"
    for key in _MARKER_FIELDS:
        value = meta.get(key)
        if not isinstance(value, str):
            continue
        low = value.lower()
        for marker in _MARKERS:
            if marker in low:
                return f"{key} {value}"
    return None


def read_meta(path: Path) -> tuple[dict, str]:
    """The meta object and the exact first line. Nothing past that line is read."""
    try:
        with open(path, "rb") as handle:
            raw = handle.readline()
    except OSError as e:
        raise DistillError(f"{path}: {e.strerror}") from e
    if not raw:
        raise DistillError(f"{path}: no meta line")
    line = raw.decode("utf-8").rstrip("\r\n")
    try:
        meta = json.loads(line)
    except json.JSONDecodeError as e:
        raise DistillError(f"{path}: meta line is not JSON ({e.msg})") from e
    if not isinstance(meta, dict) or meta.get("kind") != "meta":
        raise DistillError(f"{path}: first line is not a meta record")
    return meta, line


def admit_meta(path: Path, meta: dict) -> dict:
    """The teacher entry. Raises before any transcript row is read."""
    marker = subscription_marker(meta)
    if marker is not None:
        raise DistillError(f"{path}: {marker} is subscription output and is never training data (subscription-output rule)")
    backend, cli = meta.get("backend"), meta.get("cli")
    if backend != "sub" or cli != "orchllm":
        raise DistillError(f"{path}: backend {backend!r} cli {cli!r} is not an open-weight orch llm run")
    alias = meta.get("model")
    entry = TEACHERS.get(alias) if isinstance(alias, str) else None
    if entry is None:
        raise DistillError(f"{path}: model {alias!r} is not an allowlisted open-weight teacher")
    if entry["licence"] == "TODO" or entry["terms_url"] == "TODO":
        raise DistillError(f"{path}: teacher {alias!r} licence is TODO and is refused")
    return entry


def load_items(path: Path) -> dict[str, dict]:
    """Train items by id. Any other split refuses the run."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise DistillError(f"{path}: {e.strerror}") from e
    by_id: dict[str, dict] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as e:
            raise DistillError(f"{path}: item line is not JSON ({e.msg})") from e
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise DistillError(f"{path}: an item has no id")
        iid = item["id"]
        if item.get("split") != "train":
            raise DistillError(f"{iid}: split {item.get('split')!r} is not train")
        if iid in by_id:
            raise DistillError(f"{iid}: duplicate id in {path}")
        by_id[iid] = item
    if not by_id:
        raise DistillError(f"{path}: no items")
    return by_id


def model_wrote_tool_result(turns) -> bool:
    """True when a turn's raw text contains a tool result the model wrote."""
    if not isinstance(turns, list):
        return False
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        raw = turn.get("raw")
        if raw is None:
            continue
        text = raw if isinstance(raw, str) else dumps(raw)
        if _WRITTEN_RESULT.search(text):
            return True
    return False


def output_text(row: dict, messages: list) -> str:
    """Model output and the trajectory text that would be trained on."""
    parts: list[str] = []
    turns = row.get("turns")
    if isinstance(turns, list):
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            raw = turn.get("raw")
            if isinstance(raw, str):
                parts.append(raw)
            elif raw is not None:
                parts.append(dumps(raw))
    for message in messages:
        content = message.get("content")
        if isinstance(content, str) and content:
            parts.append(content)
        elif content not in (None, ""):
            parts.append(dumps(content))
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict):
                parts.append(dumps(call.get("arguments")))
    return "\n".join(parts)


def held_out_cells(text: str, guard: BenchGuard) -> list[str]:
    """Bench gold cells named in `text`. Those cells are what `leak.py` holds out of training."""
    if not text or not guard.cells:
        return []
    found = {match.group(0) for match in _CELL.finditer(text)}
    return sorted(found & guard.cells)


def drop_reasons(row: dict, messages: list, guard: BenchGuard) -> list[str]:
    reasons = []
    if model_wrote_tool_result(row.get("turns")):
        reasons.append("model_tool_result")
    if not _is_one(row.get("accuracy")):
        reasons.append("accuracy")
    components = row.get("components") if isinstance(row.get("components"), dict) else {}
    for key in ("format", "grounding", "citation_precision"):
        if not _is_one(components.get(key)):
            reasons.append(key)
    if "fetched" in components and not _is_one(components.get("fetched")):
        reasons.append("fetched")
    text = output_text(row, messages)
    if guard.template_hits(text):
        reasons.append("leak_template")
    if held_out_cells(text, guard):
        reasons.append("leak_cell")
    return reasons


def _messages(row: dict) -> list:
    messages = row.get("messages")
    if (not isinstance(messages, list) or not messages
            or any(not isinstance(m, dict) or "role" not in m for m in messages)):
        raise DistillError(f"{row.get('id')!r}: transcript messages are not a trajectory")
    return messages


def plan_of(messages: list) -> list:
    return [{"name": call["name"], "arguments": call["arguments"]}
            for message in messages if message.get("role") == "assistant"
            for call in message.get("tool_calls") or []]


def training_item(src: dict, messages: list, provenance: dict) -> dict:
    """The train item with the transcript's messages and this distillation's provenance."""
    item = dict(src)
    item["messages"] = copy.deepcopy(messages)
    item["plan"] = plan_of(item["messages"])
    item["source"] = "train"
    item["provenance"] = provenance
    return item


def _rows(path: Path):
    """Transcript rows, skipping the meta line already admitted."""
    with open(path, encoding="utf-8") as handle:
        next(handle, None)
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise DistillError(f"{path}: transcript line is not JSON ({e.msg})") from e
            if not isinstance(row, dict):
                raise DistillError(f"{path}: transcript line is not an object")
            yield row


def _admit_row(row: dict, items: dict[str, dict]) -> dict:
    iid = row.get("id")
    if not isinstance(iid, str) or iid not in items:
        raise DistillError(f"{iid!r}: not in --items")
    item = items[iid]
    split = row["split"] if "split" in row else item["split"]
    if split != "train":
        raise DistillError(f"{iid}: split {split!r} is not train")
    return item


def _provenance(alias: str, entry: dict, file_sha: str, meta_sha: str, item_id: str) -> dict:
    return {
        "teacher": alias,
        "model_id": entry["model_id"],
        "licence": entry["licence"],
        "terms_url": entry["terms_url"],
        "transcript_sha256": file_sha,
        "meta_sha256": meta_sha,
        "item_id": item_id,
    }


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(dumps(row) + "\n" for row in rows).encode())


def distill(transcripts: list[Path], items_path: Path, out_path: Path, report_path: Path,
            guard: BenchGuard | None = None) -> dict:
    """Write the kept items and the report. Refusals raise `DistillError` and write nothing.

    `guard` defaults to the bench gold cells and template sentences in `leak.py`. Tests pass their own.
    """
    admitted = []
    for path in transcripts:
        meta, line = read_meta(path)
        admitted.append((path, meta, line, admit_meta(path, meta)))
    items = load_items(items_path)
    if guard is None:
        guard = BenchGuard.from_manifest(DEFAULT_BENCH_MANIFEST)

    kept = []
    teachers: dict[str, dict] = {}
    families: dict[str, dict] = {}
    for path, meta, line, entry in admitted:
        alias = meta["model"]
        file_sha = sha256_file(path)
        meta_sha = sha256_hex(line.encode())
        bucket = teachers.setdefault(alias, dict(_bucket(), model_id=entry["model_id"], licence=entry["licence"]))
        for row in _rows(path):
            src = _admit_row(row, items)
            messages = _messages(row)
            reasons = drop_reasons(row, messages, guard)
            family = src.get("family") or row.get("family") or "unknown"
            _note(bucket, reasons)
            _note(families.setdefault(family, _bucket()), reasons)
            if reasons:
                continue
            kept.append(training_item(
                src, messages, _provenance(alias, entry, file_sha, meta_sha, src["id"])))
    kept.sort(key=lambda item: (item["id"], item["provenance"]["teacher"], item["provenance"]["transcript_sha256"]))
    report = {"teachers": teachers, "families": families}
    _write_jsonl(out_path, kept)
    _write_json(report_path, report)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcripts", type=Path, nargs="+", required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        distill(args.transcripts, args.items, args.out, args.report)
    except DistillError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
