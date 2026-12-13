"""Canonical text bytes: strict UTF-8, one leading BOM dropped, CRLF and CR to LF, NFC."""

from __future__ import annotations

import re
import unicodedata

_NEWLINES = re.compile(r"\r\n?")


def canonical(data: bytes) -> bytes:
    s = data.decode("utf-8", errors="strict")
    if s[:1] == "\ufeff":
        s = s[1:]
    return unicodedata.normalize("NFC", _NEWLINES.sub("\n", s)).encode("utf-8")
