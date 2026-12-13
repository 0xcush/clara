"""Canonical JSON: the byte form that hashes and receipts are computed over.

RFC 8785 (JCS) for the value types core emits: objects, arrays, strings, booleans
and null. Object members are sorted by the UTF-16 code units of their names, no
insignificant whitespace, UTF-8 output; strings escape only ``"``, ``\\`` and
U+0000..U+001F (``\\b \\t \\n \\f \\r`` short forms, otherwise ``\\u00xx`` in
lower-case hex). Strings that are not valid Unicode (lone surrogates) are rejected.

There are no JSON numbers at all. Numbers are strings: ``int`` and ``Decimal`` as
plain decimals, ``Fraction`` as an exact decimal when its denominator is
``2^a 5^b`` and as ``"p/q"`` otherwise. Floats are rejected; callers decide how a
float becomes a string (see ``float_str``) because that choice is part of the
contract. JCS number serialisation is therefore never exercised.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from decimal import Decimal
from fractions import Fraction
from typing import Any

_DECIMAL_RE = re.compile(r"^-?\d+(\.\d+)?$")
_RATIONAL_RE = re.compile(r"^-?\d+/\d+$")


def fraction_str(q: Fraction) -> str:
    q = Fraction(q)
    if q.denominator == 1:
        return str(q.numerator)
    d = q.denominator
    twos = fives = 0
    while d % 2 == 0:
        d //= 2
        twos += 1
    while d % 5 == 0:
        d //= 5
        fives += 1
    if d != 1:
        return f"{q.numerator}/{q.denominator}"
    k = max(twos, fives)
    scaled = abs(q.numerator) * (10**k // q.denominator)
    digits = str(scaled).rjust(k + 1, "0")
    sign = "-" if q < 0 else ""
    return f"{sign}{digits[:-k]}.{digits[-k:]}"


def float_str(f: float) -> str:
    """Shortest round-trip decimal of a finite float, without exponent.

    ``float(float_str(f)) == f`` holds exactly, so a reader recovers the very
    double the solver produced. ``-0.0`` is normalised to ``0.0``.
    """
    f = float(f) + 0.0
    if not math.isfinite(f):
        raise ValueError(f"non-finite float {f!r}")
    return format(Decimal(repr(f)), "f")


def parse_number(s: str) -> Fraction:
    """Exact value of a decimal or ``p/q`` string."""
    if not isinstance(s, str):
        raise TypeError(f"number must be a string, got {type(s).__name__}: {s!r}")
    if _DECIMAL_RE.match(s) or _RATIONAL_RE.match(s):
        return Fraction(s)
    raise ValueError(f"not a decimal or rational string: {s!r}")


def parse_float(s: str) -> float:
    """A float that was written with ``float_str``; the value is the double itself."""
    if not isinstance(s, str) or not _DECIMAL_RE.match(s):
        raise ValueError(f"not a decimal string: {s!r}")
    return float(s)


def _normalise(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return str(obj)
    if isinstance(obj, Fraction):
        return fraction_str(obj)
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise ValueError(f"non-finite Decimal {obj!r}")
        return format(obj, "f")
    if isinstance(obj, float):
        raise TypeError("floats are not canonical; convert with float_str first")
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"object keys must be strings, got {k!r}")
            out[k] = _normalise(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_normalise(v) for v in obj]
    raise TypeError(f"cannot canonicalise {type(obj).__name__}")


_SHORT_ESCAPES = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\t": "\\t", "\n": "\\n", "\f": "\\f", "\r": "\\r"}
_ESCAPE_RE = re.compile('["\\\\\x00-\x1f]')


def _escape(m: re.Match) -> str:
    c = m.group(0)
    return _SHORT_ESCAPES.get(c) or f"\\u{ord(c):04x}"


def _string(s: str) -> str:
    return '"' + _ESCAPE_RE.sub(_escape, s) + '"'


def _utf16_key(k: str) -> bytes:
    return k.encode("utf-16-be", errors="surrogatepass")


def _write(v: Any, out: list[str]) -> None:
    if v is None:
        out.append("null")
    elif v is True:
        out.append("true")
    elif v is False:
        out.append("false")
    elif isinstance(v, str):
        out.append(_string(v))
    elif isinstance(v, list):
        out.append("[")
        for k, item in enumerate(v):
            if k:
                out.append(",")
            _write(item, out)
        out.append("]")
    else:
        out.append("{")
        for k, key in enumerate(sorted(v, key=_utf16_key)):
            if k:
                out.append(",")
            out.append(_string(key))
            out.append(":")
            _write(v[key], out)
        out.append("}")


def dumps(obj: Any) -> bytes:
    out: list[str] = []
    _write(_normalise(obj), out)
    try:
        return "".join(out).encode("utf-8")
    except UnicodeEncodeError as e:
        raise ValueError(f"string is not valid Unicode: {e.reason}") from None


def _no_json_numbers(s: str) -> Any:
    raise ValueError(f"JSON number {s} found; numbers must be decimal strings")


def loads(data: bytes | str) -> Any:
    """Parse JSON, refusing JSON numbers so no float ever enters through the boundary."""
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    return json.loads(
        data,
        parse_float=_no_json_numbers,
        parse_int=_no_json_numbers,
        parse_constant=_no_json_numbers,
    )


def sha256(obj: Any) -> str:
    return hashlib.sha256(dumps(obj)).hexdigest()


def with_hashes(doc: dict[str, Any]) -> dict[str, Any]:
    """Add ``certificate_sha256`` (canonical ``doc["certificate"]``) and ``output_sha256``.

    ``output_sha256`` is over the canonical bytes of the document without the
    ``output_sha256`` member itself (``certificate_sha256`` included).
    """
    out = {k: v for k, v in doc.items() if k not in ("certificate_sha256", "output_sha256")}
    out["certificate_sha256"] = sha256(out["certificate"])
    out["output_sha256"] = sha256(out)
    return out
