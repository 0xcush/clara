"""RFC 8785 (JCS), written independently of the producer.

Numbers: the shortest ``%.{p}e`` rendering that round-trips (correct rounding makes it the
closest of that length, as ECMAScript requires), then laid out by the ECMAScript
Number-to-String rules. Keys: sorted by explicit UTF-16 code unit lists.
"""

from __future__ import annotations

import json
import math


class CanonError(ValueError):
    pass


def _digits_exponent(x: float) -> tuple[str, int]:
    """Shortest digits d1..dk and n with x = 0.d1..dk * 10**n."""
    for p in range(1, 18):
        s = f"{x:.{p - 1}e}"
        if float(s) == x:
            mant, exp = s.split("e")
            digits = mant.replace(".", "").rstrip("0")
            return digits, int(exp) + 1
    raise CanonError(f"no round-trip representation for {x!r}")


def number(x: float) -> str:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise CanonError(f"not a number: {x!r}")
    if isinstance(x, int):
        try:
            f = float(x)
        except OverflowError:
            raise CanonError(f"integer {x} overflows a double") from None
        if int(f) != x:
            raise CanonError(f"integer {x} is not exactly a double")
        x = f
    if math.isnan(x) or math.isinf(x):
        raise CanonError("NaN and Infinity are not JSON")
    if x == 0.0:
        return "0"
    sign = "-" if x < 0 else ""
    digits, n = _digits_exponent(abs(x))
    k = len(digits)
    if k <= n <= 21:
        body = digits + "0" * (n - k)
    elif 0 < n <= 21:
        body = f"{digits[:n]}.{digits[n:]}"
    elif -6 < n <= 0:
        body = "0." + "0" * -n + digits
    else:
        mant = digits if k == 1 else f"{digits[0]}.{digits[1:]}"
        body = f"{mant}e{'+' if n - 1 >= 0 else '-'}{abs(n - 1)}"
    return sign + body


def string(s: str) -> str:
    parts = []
    for ch in s:
        o = ord(ch)
        if ch == '"':
            parts.append('\\"')
        elif ch == "\\":
            parts.append("\\\\")
        elif o < 0x20:
            short = {0x08: "\\b", 0x09: "\\t", 0x0A: "\\n", 0x0C: "\\f", 0x0D: "\\r"}.get(o)
            parts.append(short if short else "\\u%04x" % o)
        elif 0xD800 <= o < 0xE000:
            raise CanonError("lone surrogate")
        else:
            parts.append(ch)
    return '"' + "".join(parts) + '"'


def utf16_units(s: str) -> list[int]:
    units = []
    for ch in s:
        o = ord(ch)
        if o > 0xFFFF:
            o -= 0x10000
            units += [0xD800 + (o >> 10), 0xDC00 + (o & 0x3FF)]
        else:
            units.append(o)
    return units


def serialize(v) -> str:
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, (int, float)):
        return number(v)
    if isinstance(v, str):
        return string(v)
    if isinstance(v, list):
        return "[" + ",".join(serialize(x) for x in v) + "]"
    if isinstance(v, dict):
        if not all(isinstance(k, str) for k in v):
            raise CanonError("non-string object key")
        keys = sorted(v, key=utf16_units)
        return "{" + ",".join(string(k) + ":" + serialize(v[k]) for k in keys) + "}"
    raise CanonError(f"not a JSON value: {type(v).__name__}")


def canonicalize(v) -> bytes:
    return serialize(v).encode("utf-8")


def _no_duplicates(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise CanonError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _bad_constant(c):
    raise CanonError(f"{c} is not JSON")


def _float(s):
    f = float(s)
    if math.isinf(f):
        raise CanonError(f"{s} overflows a double")
    return f


def _integer(s):
    n = int(s)
    return n if -(2**53) <= n <= 2**53 else _float(s)


def parse(data: bytes):
    """Strict JSON; integers beyond 2**53 become the double an RFC 8785 reader would see."""
    return json.loads(
        data.decode("utf-8"),
        object_pairs_hook=_no_duplicates,
        parse_constant=_bad_constant,
        parse_float=_float,
        parse_int=_integer,
    )
