from decimal import Decimal
from fractions import Fraction

import pytest

from clara_core import canonical


@pytest.mark.parametrize(
    "q, s",
    [
        (Fraction(3), "3"),
        (Fraction(-7, 5), "-1.4"),
        (Fraction(1, 4), "0.25"),
        (Fraction(1, 3), "1/3"),
        (Fraction(-29, 3), "-29/3"),
        (Fraction(1, 10**9), "0.000000001"),
        (Fraction(0), "0"),
    ],
)
def test_fraction_str(q, s):
    assert canonical.fraction_str(q) == s
    assert canonical.parse_number(s) == q


@pytest.mark.parametrize("f", [0.1, 1e-5, 2.6666666666666665, -48.99999999999999, 1e16, 5e-324, 1.7976931348623157e308])
def test_float_str_roundtrips(f):
    s = canonical.float_str(f)
    assert "e" not in s
    assert float(s) == f


def test_float_str_negative_zero():
    assert canonical.float_str(-0.0) == "0.0"


def test_dumps_sorted_compact_utf8():
    assert canonical.dumps({"b": [1, Fraction(1, 2)], "a": "é", "c": Decimal("1.50")}) == (
        '{"a":"é","b":["1","0.5"],"c":"1.50"}'.encode()
    )


def test_dumps_rejects_float():
    with pytest.raises(TypeError):
        canonical.dumps({"x": 0.5})


def test_loads_rejects_json_numbers():
    with pytest.raises(ValueError):
        canonical.loads('{"budget": 10}')
    with pytest.raises(ValueError):
        canonical.loads('{"budget": 1.5}')


def test_sha256_ignores_key_order_and_whitespace():
    assert canonical.sha256(canonical.loads('{"a": "1", "b": "2"}')) == canonical.sha256(canonical.loads('{"b":"2","a":"1"}'))
