"""Snapshot commitment: the receipts tree over the raw snapshot files.

`clara_receipts.snapshot` (`clara.receipts.snapshot/0`) cuts each JSON file into one chunk per top-level record,
chunk bytes being its RFC 8785 form, and builds the RFC 9162 tree over `UTF8(chunk_id) || 0x00 || SHA256(chunk)`.
A receipt citing a benchmark source therefore proves it against the root recorded in the manifest.

A WDI response is `[page metadata, records]`, so every cell of a data file lies in chunk `<path>#r000001`. A gold
citation names that chunk and the code-point span of the cell's record inside the chunk's JCS text, which is the
(chunk_id, span) pair a receipt `Cite` takes.
"""

from clara_receipts import jcs
from clara_receipts import snapshot as rs

SCHEME = rs.SCHEMA_VERSION
RECORDS_INDEX = 1


def records_chunk_id(path: str) -> str:
    return f"{path}#r{RECORDS_INDEX:06d}"


def receipts_manifest(documents: dict[str, bytes]) -> dict:
    return rs.build_manifest(documents)


def commitment(documents: dict[str, bytes]) -> dict:
    """What the evals manifest records; the full leaf list is rebuilt from the snapshot when needed."""
    m = rs.build_manifest(documents)
    return {"scheme": m["schema_version"], "root": m["root"], "tree_size": m["tree_size"], "snapshot_id": m["snapshot_id"]}


def record_spans(raw: bytes) -> list[tuple[int, int]]:
    """Code-point [start, end) of each record within the JCS text of the records chunk of a WDI response."""
    records = jcs.loads(raw)[RECORDS_INDEX]
    spans, pos = [], 1  # past the opening "["
    for rec in records:
        n = len(jcs.dumps(rec).decode("utf-8"))
        spans.append((pos, pos + n))
        pos += n + 1  # the "," or closing "]"
    return spans
