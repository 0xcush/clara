"""RFC 8785 conformance for the value types core emits; vectors in fixtures/jcs (see its README)."""

import json
import re

import pytest
from helpers import FIXTURES

from clara_core import canonical

JCS = FIXTURES / "jcs"


def _expected(name: str) -> bytes:
    return bytes.fromhex((JCS / "outhex" / f"{name}.txt").read_text())


@pytest.mark.parametrize("name", ["weird", "unicode", "french"])
def test_jcs_reference_vectors(name):
    doc = canonical.loads((JCS / "input" / f"{name}.json").read_bytes())
    assert canonical.dumps(doc) == _expected(name)


def test_jcs_values_vector_without_numbers():
    doc = json.loads((JCS / "input" / "values.json").read_text())
    del doc["numbers"]
    expected = re.sub(rb'"numbers":\[[^\]]*\],', b"", _expected("values"))
    assert canonical.dumps(doc) == expected


def test_jcs_sorts_by_utf16_code_units_not_code_points():
    # U+1F600 is D83D DE00 in UTF-16, below U+FB33; code-point order would put it last.
    assert canonical.dumps({"\U0001f600": "a", "דּ": "b"}) == '{"\U0001f600":"a","דּ":"b"}'.encode()


@pytest.mark.parametrize(
    "s, out",
    [
        ("\x00\x1f", '"\\u0000\\u001f"'),
        ("\b\t\n\f\r", '"\\b\\t\\n\\f\\r"'),
        ('"\\/', '"\\"\\\\/"'),
        ("\x7f é", '"\x7f é"'),
    ],
)
def test_jcs_string_escaping(s, out):
    assert canonical.dumps(s) == out.encode()


def test_jcs_rejects_lone_surrogate():
    with pytest.raises(ValueError):
        canonical.dumps({"k": "\ud800"})


def test_jcs_output_hashes():
    doc = canonical.with_hashes({"certificate": {"verified": True}, "a": "1"})
    assert doc["certificate_sha256"] == canonical.sha256({"verified": True})
    body = {k: v for k, v in doc.items() if k != "output_sha256"}
    assert doc["output_sha256"] == canonical.sha256(body)


@pytest.mark.parametrize("name", ["budget_small", "lp_ranging", "milp_gap", "milp_infeasible"])
def test_jcs_fixture_output_hashes_recompute(name):
    from helpers import load_fixture

    from clara_core.lp.solve import solve_document

    out = canonical.loads(canonical.dumps(solve_document(load_fixture(name))))
    body = {k: v for k, v in out.items() if k != "output_sha256"}
    assert out["output_sha256"] == canonical.sha256(body)
    assert out["certificate_sha256"] == canonical.sha256(out["certificate"])
