"""RFC 8785 JSON Canonicalization Scheme (JCS).

Object members are sorted by the UTF-16 code units of their names, strings are
escaped as ECMAScript ``JSON.stringify`` does, and numbers are written with the
ECMAScript ``Number.prototype.toString`` algorithm over IEEE 754 doubles. Python
``int`` values are accepted only where they are exactly representable as a double, since
that is the value an RFC 8785 reader sees.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

_ESCAPES = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


class JCSError(ValueError):
    pass


def _number(x: float) -> str:
    if not math.isfinite(x):
        raise JCSError(f"non-finite number {x!r}")
    if x == 0:
        return "0"
    if x < 0:
        return "-" + _number(-x)
    # repr is the shortest round-trip decimal; JCS needs only its digits and exponent.
    mant, _, exp = repr(x).partition("e")
    ip, _, fp = mant.partition(".")
    raw = ip + fp
    stripped = raw.lstrip("0")
    n = len(ip) + (int(exp) if exp else 0) - (len(raw) - len(stripped))
    digits = stripped.rstrip("0")
    k = len(digits)
    if k <= n <= 21:
        return digits + "0" * (n - k)
    if 0 < n <= 21:
        return digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return "0." + "0" * (-n) + digits
    e = n - 1
    sign = "+" if e >= 0 else "-"
    head = digits if k == 1 else digits[0] + "." + digits[1:]
    return f"{head}e{sign}{abs(e)}"


def _string(s: str) -> str:
    out = ['"']
    for ch in s:
        if ch in _ESCAPES:
            out.append(_ESCAPES[ch])
        elif ord(ch) < 0x20:
            out.append(f"\\u{ord(ch):04x}")
        elif 0xD800 <= ord(ch) <= 0xDFFF:
            raise JCSError("lone surrogate in string")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _utf16_key(s: str) -> bytes:
    # Big-endian code units compare bytewise in code-unit order.
    return s.encode("utf-16-be", "surrogatepass")


def _encode(v: Any, out: list[str]) -> None:
    if v is None:
        out.append("null")
    elif v is True:
        out.append("true")
    elif v is False:
        out.append("false")
    elif isinstance(v, int):
        try:
            f = float(v)
        except OverflowError:
            raise JCSError(f"integer {v} overflows a double") from None
        if int(f) != v:
            raise JCSError(f"integer {v} is not exactly representable as a double")
        out.append(_number(f))
    elif isinstance(v, float):
        out.append(_number(v))
    elif isinstance(v, str):
        out.append(_string(v))
    elif isinstance(v, (list, tuple)):
        out.append("[")
        for i, item in enumerate(v):
            if i:
                out.append(",")
            _encode(item, out)
        out.append("]")
    elif isinstance(v, dict):
        for k in v:
            if not isinstance(k, str):
                raise JCSError(f"object key {k!r} is not a string")
        out.append("{")
        for i, k in enumerate(sorted(v, key=_utf16_key)):
            if i:
                out.append(",")
            out.append(_string(k))
            out.append(":")
            _encode(v[k], out)
        out.append("}")
    else:
        raise JCSError(f"cannot canonicalise {type(v).__name__}")


def dumps(value: Any) -> bytes:
    out: list[str] = []
    _encode(value, out)
    return "".join(out).encode("utf-8")


def _pairs(pairs: list[tuple[str, Any]]) -> dict:
    d = {}
    for k, v in pairs:
        if k in d:
            raise JCSError(f"duplicate object key {k!r}")
        d[k] = v
    return d


def _reject_constant(name: str) -> Any:
    raise JCSError(f"{name} is not valid JSON")


def _finite_float(s: str) -> float:
    f = float(s)
    if not math.isfinite(f):
        raise JCSError(f"number {s} overflows a double")
    return f


def _int(s: str) -> int | float:
    # An RFC 8785 reader sees every number as a double; past 2**53 keep the double it would see.
    i = int(s)
    return i if abs(i) <= 2**53 else _finite_float(s)


def loads(data: bytes | str) -> Any:
    """Strict JSON: UTF-8, no duplicate keys, no NaN/Infinity, no overflowing numbers."""
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    return json.loads(
        data, object_pairs_hook=_pairs, parse_constant=_reject_constant, parse_float=_finite_float, parse_int=_int
    )


def sha256(value: Any) -> str:
    return hashlib.sha256(dumps(value)).hexdigest()
