"""Canonical text: UTF-8, no BOM, ``\\n`` line endings, Unicode NFC.

Order matters only for the BOM, which is removed before anything else; CRLF and lone CR
become LF; NFC is applied last. Paragraphs are maximal runs of non-blank lines, a blank
line being one that holds only spaces and tabs.
"""

from __future__ import annotations

import unicodedata

_BLANK = frozenset(" \t")


def canonical_str(data: bytes | str) -> str:
    s = data.decode("utf-8") if isinstance(data, bytes) else data
    if any(0xD800 <= ord(c) <= 0xDFFF for c in s):
        raise ValueError("lone surrogate in text")
    if s.startswith("\ufeff"):
        s = s[1:]
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", s)


def canonical_bytes(data: bytes | str) -> bytes:
    return canonical_str(data).encode("utf-8")


def paragraphs(canonical: str) -> list[str]:
    out: list[str] = []
    run: list[str] = []
    for line in canonical.split("\n"):
        if all(c in _BLANK for c in line):
            if run:
                out.append("\n".join(run))
                run = []
        else:
            run.append(line)
    if run:
        out.append("\n".join(run))
    return out
