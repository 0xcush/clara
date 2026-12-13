"""Byte-stable serialisation: the benchmark and the Merkle leaves depend on it."""

import hashlib
import json
from decimal import Decimal


def dumps(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dec_str(d: Decimal) -> str:
    """Fixed-point text without exponent, so '1E+3' never reaches an item."""
    s = format(d, "f")
    return "0" if s in ("-0", "-0.0") else s


def jsonl_bytes(rows) -> bytes:
    return "".join(dumps(r) + "\n" for r in rows).encode("utf-8")


def write_jsonl(path, rows) -> bytes:
    data = jsonl_bytes(rows)
    with open(path, "wb") as f:
        f.write(data)
    return data


def read_jsonl(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
