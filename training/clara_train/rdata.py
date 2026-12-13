"""Streaming reader for the R serialisation format (`.RData`, XDR, versions 2 and 3), columns on demand.

The V-Dem country-year data frame is about 27,000 rows by 4,600 columns: materialised it is over a gigabyte, more
than a worker unit may hold. A data frame is serialised as its column list first and its `names` attribute last,
so `read_columns` reads the stream twice: once skipping every column to learn the names, once keeping only the
columns asked for. Pure Python, no network; only the parts of the format a saved data frame uses are implemented
(R Internals, "Serialization Formats"; R's `src/main/serialize.c`).
"""

import gzip
import io
import math
import struct
from pathlib import Path

NILVALUE, GLOBALENV, UNBOUNDVALUE, MISSINGARG, BASENAMESPACE = 254, 253, 252, 251, 250
NAMESPACESXP, PACKAGESXP, PERSISTSXP, REFSXP = 249, 248, 247, 255
EMPTYENV, BASEENV, ATTRLANGSXP, ATTRLISTSXP, ALTREP = 242, 241, 240, 239, 238
SYMSXP, LISTSXP, CLOSXP, ENVSXP, PROMSXP, LANGSXP, SPECIALSXP, BUILTINSXP, CHARSXP = 1, 2, 3, 4, 5, 6, 7, 8, 9
LGLSXP, INTSXP, REALSXP, CPLXSXP, STRSXP, DOTSXP, VECSXP, EXPRSXP = 10, 13, 14, 15, 16, 17, 19, 20
EXTPTRSXP, WEAKREFSXP, RAWSXP, S4SXP = 22, 23, 24, 25
PAIRLISTS = {LISTSXP, CLOSXP, PROMSXP, LANGSXP, DOTSXP, ATTRLANGSXP, ATTRLISTSXP}
SPECIAL_MARKERS = {NILVALUE, GLOBALENV, UNBOUNDVALUE, MISSINGARG, BASENAMESPACE, EMPTYENV, BASEENV}
NA_INTEGER = -(2 ** 31)


class RDataError(Exception):
    pass


class Symbol(str):
    pass


class Pairlist(list):
    """[(tag or None, value)] of a pairlist, attributes included."""


class Vector:
    def __init__(self, kind: int, data, attrs=None):
        self.kind = kind
        self.data = data
        self.attrs = attrs or {}


def _open(path: Path):
    raw = Path(path).open("rb")
    head = raw.read(2)
    raw.seek(0)
    if head == b"\x1f\x8b":
        return io.BufferedReader(gzip.GzipFile(fileobj=raw), buffer_size=1 << 20)
    if head in (b"BZ", b"\xfd7"):
        raise RDataError(f"{path}: bzip2/xz-compressed RData is not supported")
    return io.BufferedReader(raw, buffer_size=1 << 20)


class _Stream:
    def __init__(self, f):
        self.f = f
        self.refs: list = []

    def read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise RDataError(f"truncated stream: wanted {n} bytes, got {len(b)}")
        return b

    def skip(self, n: int) -> None:
        while n > 0:
            k = min(n, 1 << 22)
            self.read(k)
            n -= k

    def int(self) -> int:
        return struct.unpack(">i", self.read(4))[0]

    def length(self) -> int:
        n = self.int()
        if n == -1:
            hi, lo = self.int(), self.int()
            return (hi << 32) + lo
        return n

    def charsxp_body(self, keep: bool):
        n = self.int()
        if n == -1:
            return None
        b = self.read(n)
        return b.decode("utf-8", errors="replace") if keep else None

    def item(self, keep: bool = True, select=None):
        """One serialised object. `keep=False` reads past it; `select` (indices) keeps only those list elements."""
        flags = self.int()
        t = flags & 0xFF
        has_attr, has_tag = bool(flags & (1 << 9)), bool(flags & (1 << 10))
        if t in SPECIAL_MARKERS:
            return None
        if t == REFSXP:
            i = flags >> 8
            if i == 0:
                i = self.int()
            return self.refs[i - 1]
        if t in (PERSISTSXP, NAMESPACESXP, PACKAGESXP):
            if self.int() != 0:
                raise RDataError("unexpected persistent-name header")
            names = [self.item(True) for _ in range(self.int())]
            self.refs.append(names)
            return names
        if t == SYMSXP:
            sym = Symbol(self.item(True) or "")
            self.refs.append(sym)
            return sym
        if t == ENVSXP:
            self.int()  # locked
            env = {}
            self.refs.append(env)
            for _ in range(4):  # enclosure, frame, hash table, attributes
                self.item(False)
            return env
        if t in PAIRLISTS:
            out = Pairlist()
            while True:
                if has_attr:
                    self._attrs(keep)
                tag = self.item(True) if has_tag else None
                out.append((tag, self.item(keep)))
                nxt = self.int()
                nt = nxt & 0xFF
                if nt not in PAIRLISTS:
                    # The cdr is not a pairlist cell: push its header back by handling it here.
                    if nt != NILVALUE:
                        raise RDataError(f"pairlist ends in type {nt}")
                    return out
                has_attr, has_tag = bool(nxt & (1 << 9)), bool(nxt & (1 << 10))
        if t in (SPECIALSXP, BUILTINSXP):
            self.read(self.int())
            return None
        if t == CHARSXP:
            return self.charsxp_body(keep)
        if t == EXTPTRSXP:
            self.refs.append(None)
            self.item(False)
            self.item(False)
            if has_attr:
                self._attrs(False)
            return None
        if t == WEAKREFSXP:
            self.refs.append(None)
            if has_attr:
                self._attrs(False)
            return None
        if t == S4SXP:
            return Vector(t, None, self._attrs(keep) if has_attr else None)
        if t == ALTREP:
            return self._altrep(keep)
        if t in (LGLSXP, INTSXP, REALSXP, CPLXSXP, RAWSXP, STRSXP, VECSXP, EXPRSXP):
            n = self.length()
            data = self._vector(t, n, keep, select)
            attrs = self._attrs(keep) if has_attr else {}
            return Vector(t, data, attrs) if keep else None
        raise RDataError(f"unsupported SEXP type {t}")

    def _vector(self, t: int, n: int, keep: bool, select):
        width = {LGLSXP: 4, INTSXP: 4, REALSXP: 8, CPLXSXP: 16, RAWSXP: 1}.get(t)
        if width is not None:
            if not keep:
                self.skip(n * width)
                return None
            b = self.read(n * width)
            if t == REALSXP:
                return [None if math.isnan(x) else x for x in struct.unpack(f">{n}d", b)]
            if t in (LGLSXP, INTSXP):
                return [None if x == NA_INTEGER else x for x in struct.unpack(f">{n}i", b)]
            return b
        if t == STRSXP:
            out = []
            for _ in range(n):
                self.int()  # CHARSXP header
                out.append(self.charsxp_body(keep))
            return out if keep else None
        out = []
        for i in range(n):
            k = keep and (select is None or i in select)
            out.append(self.item(k))
        return out if keep else None

    def _attrs(self, keep: bool) -> dict:
        pl = self.item(keep)
        if not keep or pl is None:
            return {}
        return {str(k): v for k, v in pl}

    def _altrep(self, keep: bool):
        info = self.item(True)
        state = self.item(True)
        attr = self.item(keep)
        cls = str(info[0][1]) if isinstance(info, Pairlist) and info else None
        if cls in ("compact_intseq", "compact_realseq"):
            n, start, step = state.data[:3]
            kind = INTSXP if cls == "compact_intseq" else REALSXP
            data = [start + i * step for i in range(int(n))]
            data = [int(x) for x in data] if kind == INTSXP else data
            return Vector(kind, data)
        if cls and cls.startswith("wrap_"):
            inner = state[0][1] if isinstance(state, Pairlist) else state.data[0]
            return inner
        if cls == "deferred_string":
            arg = state[0][1] if isinstance(state, Pairlist) else state.data[0]
            return Vector(STRSXP, [None if v is None else _num_str(v) for v in arg.data])
        raise RDataError(f"unsupported ALTREP class {cls!r}")


def _num_str(v) -> str:
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def _header(s: _Stream) -> None:
    magic = s.read(5)
    if magic not in (b"RDX2\n", b"RDX3\n"):
        raise RDataError(f"not an RData file (magic {magic!r})")
    if s.read(2) != b"X\n":
        raise RDataError("only the XDR format is supported")
    version = s.int()
    s.int()
    s.int()
    if version == 3:
        s.read(s.int())  # native encoding
    elif version != 2:
        raise RDataError(f"serialisation version {version}")


def _frame(path: Path, select=None):
    """(object name, data frame Vector) of the first object, its columns kept per `select` (None: none)."""
    with _open(path) as f:
        s = _Stream(f)
        _header(s)
        flags = s.int()
        if flags & 0xFF != LISTSXP or not flags & (1 << 10):
            raise RDataError("top level is not a tagged pairlist")
        if flags & (1 << 9):
            s._attrs(False)
        name = s.item(True)
        sel = frozenset() if select is None else frozenset(select)
        frame = s.item(True, select=sel)
        return str(name), frame


def column_names(path: Path) -> tuple[str, list[str], int]:
    """(object name, column names, rows) of the data frame saved first in `path`, without keeping any column."""
    name, frame = _frame(path)
    if not isinstance(frame, Vector) or frame.kind != VECSXP:
        raise RDataError(f"{name} is not a list")
    names = frame.attrs.get("names")
    if names is None:
        raise RDataError(f"{name} has no names attribute")
    rn = frame.attrs.get("row.names")
    rows = _nrows(rn)
    return name, list(names.data), rows


def _nrows(rn) -> int:
    if rn is None:
        return 0
    d = rn.data
    if rn.kind == INTSXP and len(d) == 2 and d[0] is None:
        return abs(d[1])
    return len(d)


def read_columns(path: Path, wanted: list[str]) -> dict[str, list]:
    """The named columns of the data frame saved first in `path`, as Python lists (NA as None)."""
    _, names, _ = column_names(path)
    index = {}
    for w in wanted:
        if w not in names:
            raise RDataError(f"column {w!r} not in the data frame")
        index[w] = names.index(w)
    _, frame = _frame(path, select=index.values())
    out = {}
    for w, i in index.items():
        col = frame.data[i]
        if isinstance(col, Vector) and "levels" in col.attrs:
            levels = col.attrs["levels"].data
            out[w] = [None if v is None else levels[v - 1] for v in col.data]
        else:
            out[w] = col.data
    return out
