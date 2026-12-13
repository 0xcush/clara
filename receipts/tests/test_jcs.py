"""RFC 8785 against the reference vectors, for both the producer and the verifier implementation."""

from __future__ import annotations

import struct

import pytest
from helpers import VECTORS
from hypothesis import given
from hypothesis import strategies as st

from clara_receipts import jcs
from clara_receipts_verify import jcs as vjcs

NAMES = ["arrays", "french", "structures", "unicode", "values", "weird"]

# "Number Serialization Samples", draft-rundgren-json-canonicalization-scheme-06 (became RFC 8785),
# https://github.com/cyberphone/ietf-json-canon/blob/master/draft-rundgren-json-canonicalization-scheme.xml
NUMBERS = [
    ("0000000000000000", "0"),
    ("8000000000000000", "0"),
    ("0000000000000001", "5e-324"),
    ("8000000000000001", "-5e-324"),
    ("7fefffffffffffff", "1.7976931348623157e+308"),
    ("ffefffffffffffff", "-1.7976931348623157e+308"),
    ("4340000000000000", "9007199254740992"),
    ("c340000000000000", "-9007199254740992"),
    ("4430000000000000", "295147905179352830000"),
    ("44b52d02c7e14af5", "9.999999999999997e+22"),
    ("44b52d02c7e14af6", "1e+23"),
    ("44b52d02c7e14af7", "1.0000000000000001e+23"),
    ("444b1ae4d6e2ef4e", "999999999999999700000"),
    ("444b1ae4d6e2ef4f", "999999999999999900000"),
    ("444b1ae4d6e2ef50", "1e+21"),
    ("3eb0c6f7a0b5ed8c", "9.999999999999997e-7"),
    ("3eb0c6f7a0b5ed8d", "0.000001"),
    ("41b3de4355555553", "333333333.3333332"),
    ("41b3de4355555554", "333333333.33333325"),
    ("41b3de4355555555", "333333333.3333333"),
    ("41b3de4355555556", "333333333.3333334"),
    ("41b3de4355555557", "333333333.33333343"),
    ("becbf647612f3696", "-0.0000033333333333333333"),
]
# Sample lines of the ES6 number test file, same repository's testdata/README.md.
NUMBERS += [("4340000000000001", "9007199254740994"), ("4340000000000002", "9007199254740996")]
INVALID = ["7fffffffffffffff", "7ff0000000000000"]


def _double(h: str) -> float:
    return struct.unpack(">d", bytes.fromhex(h))[0]


@pytest.mark.parametrize("name", NAMES)
def test_jcs_reference_files(name):
    raw = (VECTORS / "jcs" / "input" / f"{name}.json").read_bytes()
    want = (VECTORS / "jcs" / "output" / f"{name}.json").read_bytes()
    assert jcs.dumps(jcs.loads(raw)) == want
    assert vjcs.canonicalize(vjcs.parse(raw)) == want


@pytest.mark.parametrize("ieee,want", NUMBERS)
def test_jcs_number_vectors(ieee, want):
    x = _double(ieee)
    assert jcs.dumps(x) == want.encode()
    assert vjcs.number(x) == want


@pytest.mark.parametrize("ieee", INVALID)
def test_jcs_rejects_nan_and_infinity(ieee):
    x = _double(ieee)
    with pytest.raises(ValueError):
        jcs.dumps(x)
    with pytest.raises(ValueError):
        vjcs.number(x)


def test_jcs_utf16_ordering_differs_from_code_points():
    # U+1F602 is D83D DE02 in UTF-16, so it sorts before U+FB33 although its code point is larger.
    doc = {"\ufb33": 1, "\U0001f602": 2}
    assert jcs.dumps(doc) == '{"\U0001f602":2,"\ufb33":1}'.encode()
    assert vjcs.canonicalize(doc) == jcs.dumps(doc)


@pytest.mark.parametrize(
    "bad",
    [b'{"a":1,"a":2}', b"NaN", b"[Infinity]", b"1e400", b'"\\ud800"'],
)
def test_jcs_strict_parsing(bad):
    for parse, dump in ((jcs.loads, jcs.dumps), (vjcs.parse, vjcs.canonicalize)):
        with pytest.raises(ValueError):
            dump(parse(bad))


def test_jcs_rejects_unsafe_integers():
    with pytest.raises(ValueError):
        jcs.dumps(2**53 + 1)
    with pytest.raises(ValueError):
        vjcs.canonicalize(2**53 + 1)
    assert jcs.dumps(2**53) == b"9007199254740992"
    # Past 2**53 a parsed integer is the double a JCS reader sees.
    assert jcs.dumps(jcs.loads(b"51658043798918500")) == b"51658043798918500"
    assert vjcs.canonicalize(vjcs.parse(b"9007199254740993")) == b"9007199254740992"


json_values = st.recursive(
    st.none()
    | st.booleans()
    | st.integers(min_value=-(2**53), max_value=2**53)
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(),
    lambda inner: st.lists(inner, max_size=5) | st.dictionaries(st.text(max_size=8), inner, max_size=5),
    max_leaves=25,
)


@given(json_values)
def test_jcs_producer_and_verifier_agree(value):
    out = jcs.dumps(value)
    assert vjcs.canonicalize(value) == out
    # Idempotent and value-preserving through a strict parse.
    assert jcs.dumps(jcs.loads(out)) == out


@given(st.floats(allow_nan=False, allow_infinity=False))
def test_jcs_numbers_round_trip(x):
    s = jcs.dumps(x).decode()
    assert float(s) == x
