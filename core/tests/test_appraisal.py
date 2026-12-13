"""Appraisal: a worked textbook case, IRR brackets, selection against enumeration, and the verifier."""

import ast
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from helpers import FIXTURES, load_fixture

from clara_core import canonical
from clara_core.appraisal import IRR_WIDTH, appraise, parse_appraisal, verify_appraisal
from clara_core.lp.schema import InputError

CORE = Path(__file__).resolve().parents[1]
SCHEMAS = CORE / "schemas"
PKG = CORE / "clara_core"

# Bonner, Social Cost Benefit Analysis and Economic Evaluation (The University of Queensland, 2022),
# chapter 2. https://uq.pressbooks.pub/socialcba/chapter/decisions/
# Example 2.3: investment 1000 at year 0, benefit 300 and ongoing cost 50 in years 1..5, rate 6%.
# Net flow -1000, then 250 five times. Equation (8): NPV = sum_t (B_t - C_t) / (1+r)^t.
# Let q = 1/1.06 = 50/53. Annuity A = q (1 - q^5) / (1 - q) = (50/3) (1 - (50/53)^5).
# NPV = -1000 + 250 A. PV benefits = 300 A. PV costs = 1000 + 50 A. BCR = PV benefits / PV costs.
# The book rounds those three to the cent: 53.09, 1263.71, 1210.62.
# Undiscounted cumulative net: -1000, -750, -500, -250, 0, 250, so simple payback is year 4.
# The book's column (7) is still negative through year 4 and positive at year 5, so discounted payback is year 5.


def _annuity(rate: Fraction, years: int = 5) -> Fraction:
    q = 1 / (1 + rate)
    return q * (1 - q**years) / (1 - q)


def _example_npv(rate: Fraction) -> Fraction:
    return -1000 + 250 * _annuity(rate)


def _cents(q: Fraction) -> Fraction:
    """Half away from zero, which is how the book's displayed cents round."""
    sign = 1 if q >= 0 else -1
    scaled = abs(q) * 100
    quot, rem = divmod(scaled.numerator, scaled.denominator)
    if rem * 2 >= scaled.denominator:
        quot += 1
    return sign * Fraction(quot, 100)


def _roundtrip(doc):
    return canonical.loads(canonical.dumps(doc))


def test_textbook_npv_bcr_payback_and_irr_bracket():
    doc = load_fixture("appraisal_small")
    out = appraise(doc)
    row = out["projects"][0]
    rate = Fraction(6, 100)
    annuity = _annuity(rate)
    # Derived from the cash flows in Bonner table 2.2, not from the rounded cents.
    assert row["npv"] == _example_npv(rate)
    assert row["pv_benefits"] == 300 * annuity
    assert row["pv_costs"] == 1000 + 50 * annuity
    assert row["bcr"] == (300 * annuity) / (1000 + 50 * annuity)
    assert _cents(row["npv"]) == Fraction(5309, 100)
    assert _cents(row["pv_benefits"]) == Fraction(126371, 100)
    assert _cents(row["pv_costs"]) == Fraction(121062, 100)
    assert row["simple_payback"] == 4
    assert row["discounted_payback"] == 5
    assert row["sign_changes"] == 1 and row["irr_unique"] and row["irr_verdict"] == "unique"
    # The book does not publish an IRR for example 2.3. Hand sign check at 7% and 8%:
    # NPV(7/100) > 0 > NPV(8/100), so the unique root lies in (0.07, 0.08).
    assert _example_npv(Fraction(7, 100)) > 0 > _example_npv(Fraction(8, 100))
    bracket = row["irr_bracket"]
    assert bracket is not None and row["irr"] is None
    lo, hi = bracket["lo"], bracket["hi"]
    assert Fraction(7, 100) < lo < hi < Fraction(8, 100)
    assert hi - lo <= IRR_WIDTH
    assert _example_npv(lo) * _example_npv(hi) < 0
    assert out["selection"] is None
    assert out["certificate"]["verified"] and out["certificate"]["method"] == "exact"
    loaded = _roundtrip(out)
    assert verify_appraisal(doc, loaded)["verified"]
    assert verify_appraisal(doc, out)["verified"]


def test_exact_rational_irr():
    # One period: -1000, +1100. (1+r) = 11/10, so r = 1/10 exactly, and NPV(1/10) = 0.
    # NPV at 5%: -1000 + 1100 / (21/20) = 1000/21. BCR = (1100 * 20/21) / 1000 = 22/21.
    doc = {
        "schema_version": "clara.core.appraisal/0",
        "discount_rate": "0.05",
        "projects": [{"id": "bond", "benefits": ["0", "1100"], "costs": ["1000", "0"]}],
    }
    row = appraise(doc)["projects"][0]
    assert row["irr"] == Fraction(1, 10)
    assert row["irr_bracket"] is None and row["irr_unique"]
    assert row["npv"] == Fraction(1000, 21)
    assert row["bcr"] == Fraction(22, 21)
    assert row["simple_payback"] == 1 and row["discounted_payback"] == 1


def test_two_sign_changes_are_multiple_or_none():
    # Example 2.10. Both roots are exact; a single IRR is still the wrong report.
    # NPV(1/10) = -200 + 460*(10/11) - 264*(100/121) = (-24200 + 50600 - 26400) / 121 = 0.
    # NPV(1/5) = -200 + 460*(5/6) - 264*(25/36) = -200 + 1150/3 - 550/3 = 0.
    doc = load_fixture("appraisal_signs")
    nets = [-200, 460, -264]

    def at(rate: Fraction) -> Fraction:
        return sum(v / (1 + rate)**t for t, v in enumerate(nets))

    assert at(Fraction(1, 10)) == 0 and at(Fraction(1, 5)) == 0
    row = appraise(doc)["projects"][0]
    assert row["sign_changes"] == 2
    assert row["irr_unique"] is False
    assert row["irr_verdict"] == "multiple or none"
    assert row["irr"] is None and row["irr_bracket"] is None


def test_irrational_bracket_width_and_signs():
    # Nets -100, 60, 60. P(x) = -100 x^2 + 60 x + 60, or 5x^2 - 3x - 3 = 0.
    # Discriminant 9 + 60 = 69, not a square, so the positive root is irrational.
    doc = {
        "schema_version": "clara.core.appraisal/0",
        "discount_rate": "0.05",
        "projects": [{"id": "quad", "benefits": ["0", "60", "60"], "costs": ["100", "0", "0"]}],
    }
    row = appraise(doc)["projects"][0]
    lo, hi = row["irr_bracket"]["lo"], row["irr_bracket"]["hi"]
    assert row["irr"] is None and row["irr_unique"]
    assert 0 < hi - lo <= IRR_WIDTH

    def npv(rate: Fraction) -> Fraction:
        return -100 + 60 / (1 + rate) + 60 / (1 + rate)**2

    assert npv(lo) * npv(hi) < 0
    assert verify_appraisal(doc, appraise(doc))["verified"]


def test_sensitivity_table():
    doc = load_fixture("appraisal_small")
    block = appraise(doc)["sensitivity"][0]
    assert [row["delta"] for row in block["rate"]] == [Fraction(-2, 100), Fraction(-1, 100),
                                                       Fraction(1, 100), Fraction(2, 100)]
    assert [row["rate"] for row in block["rate"]] == [Fraction(4, 100), Fraction(5, 100),
                                                      Fraction(7, 100), Fraction(8, 100)]
    # One cell by hand: rate 4% is -1000 + 250 * annuity(0.04).
    assert block["rate"][0]["npv"] == _example_npv(Fraction(4, 100))
    assert [row["scale"] for row in block["benefits"]] == [Fraction(4, 5), Fraction(9, 10),
                                                           Fraction(11, 10), Fraction(6, 5)]
    # Benefits at 80% of table 2.2, costs unchanged, still at 6%.
    annuity = _annuity(Fraction(6, 100))
    assert block["benefits"][0]["npv"] == -1000 + (Fraction(4, 5) * 300 - 50) * annuity
    assert block["costs"][-1]["npv"] == -(Fraction(6, 5) * 1000) + (300 - Fraction(6, 5) * 50) * annuity


def test_selection_matches_bruteforce():
    doc = load_fixture("appraisal_select")
    out = appraise(doc)
    rate = Fraction(doc["discount_rate"])
    budget = Fraction(doc["budget"])
    npvs, costs = [], []
    for p in doc["projects"]:
        benefits = [Fraction(v) for v in p["benefits"]]
        project_costs = [Fraction(v) for v in p["costs"]]
        npvs.append(sum((b - c) / (1 + rate)**t for t, (b, c) in enumerate(zip(benefits, project_costs))))
        costs.append(project_costs[0])
    best = None
    winners = []
    n = len(doc["projects"])
    for mask in range(1 << n):
        chosen = [i for i in range(n) if mask & (1 << i)]
        spent = sum(costs[i] for i in chosen)
        if spent <= budget:
            value = sum(npvs[i] for i in chosen)
            if best is None or value > best:
                best, winners = value, [chosen]
            elif value == best:
                winners.append(chosen)
    assert len(winners) == 1
    ids = [doc["projects"][i]["id"] for i in winners[0]]
    assert out["selection"]["selected"] == ids
    assert out["selection"]["objective"] == best
    assert out["selection"]["spent"] == sum(costs[i] for i in winners[0])
    assert out["selection"]["status"] == "proven_optimal"
    assert out["selection"]["milp"]["certificate"]["verified"]
    assert out["certificate"]["verified"]
    assert verify_appraisal(doc, _roundtrip(out))["verified"]


def test_verify_rejects_any_altered_number():
    doc = load_fixture("appraisal_small")
    out = _roundtrip(appraise(doc))
    assert verify_appraisal(doc, out)["verified"]
    for path in (
        ("projects", 0, "npv"),
        ("projects", 0, "bcr"),
        ("projects", 0, "pv_benefits"),
        ("projects", 0, "sign_changes"),
        ("sensitivity", 0, "rate", 0, "npv"),
        ("sensitivity", 0, "benefits", 1, "npv"),
        ("sensitivity", 0, "costs", 2, "scale"),
        ("discount_rate",),
        ("certificate", "irr_width_max"),
    ):
        tampered = json.loads(json.dumps(out))
        cursor = tampered
        for key in path[:-1]:
            cursor = cursor[key]
        cursor[path[-1]] = "0" if cursor[path[-1]] != "0" else "1"
        summary = verify_appraisal(doc, tampered)
        assert not summary["verified"], path
    bracket = json.loads(json.dumps(out))
    bracket["projects"][0]["irr_bracket"]["lo"] = "0"
    assert not verify_appraisal(doc, bracket)["verified"]
    selected = _roundtrip(appraise(load_fixture("appraisal_select")))
    selected["selection"]["objective"] = "0"
    assert not verify_appraisal(load_fixture("appraisal_select"), selected)["verified"]
    selected = _roundtrip(appraise(load_fixture("appraisal_select")))
    selected["selection"]["selected"] = []
    assert not verify_appraisal(load_fixture("appraisal_select"), selected)["verified"]


def test_determinism_byte_identical():
    for name in ("appraisal_small", "appraisal_signs", "appraisal_select"):
        doc = load_fixture(name)
        assert canonical.dumps(appraise(doc)) == canonical.dumps(appraise(doc))


def test_bcr_undefined_when_costs_are_zero():
    doc = {
        "schema_version": "clara.core.appraisal/0",
        "discount_rate": "0.1",
        "projects": [{"id": "grant", "benefits": ["5", "5"], "costs": ["0", "0"]}],
    }
    row = appraise(doc)["projects"][0]
    assert row["bcr"] is None and row["pv_costs"] == 0
    assert row["simple_payback"] == 0
    # No sign change: every net flow is positive, so there is no IRR.
    assert row["irr_verdict"] == "multiple or none"


def test_schema_lists_every_field():
    out = _roundtrip(appraise(load_fixture("appraisal_select")))
    schema = json.loads((SCHEMAS / "appraisal_result.schema.json").read_text())
    defs = schema["$defs"]

    def keys(spec, record):
        assert set(spec["required"]) == set(record) == set(spec["properties"])

    keys(schema, out)
    keys(defs["project"], out["projects"][0])
    keys(defs["sensitivity"], out["sensitivity"][0])
    keys(defs["certificate"], out["certificate"])
    keys(defs["selection"], out["selection"])
    assert out["projects"][0]["irr_verdict"] in defs["project"]["properties"]["irr_verdict"]["enum"]
    small = _roundtrip(appraise(load_fixture("appraisal_small")))
    bracket = defs["project"]["properties"]["irr_bracket"]["oneOf"][1]
    keys(bracket, small["projects"][0]["irr_bracket"])
    src = json.loads((SCHEMAS / "appraisal_input.schema.json").read_text())
    for name in ("appraisal_small", "appraisal_signs", "appraisal_select"):
        doc = load_fixture(name)
        assert set(doc) <= set(src["properties"])
        assert doc["schema_version"] == src["$id"]
        parse_appraisal(doc)


def test_verify_imports_no_solver(tmp_path):
    tree = ast.parse((PKG / "appraisal.py").read_text())
    mods = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    assert not mods & {"highspy", "scipy", "clara_core.lp.solve", "clara_core.milp.solve"}
    doc = load_fixture("appraisal_select")
    out = tmp_path / "out.json"
    out.write_bytes(canonical.dumps(appraise(doc)) + b"\n")
    src = tmp_path / "in.json"
    src.write_bytes(canonical.dumps(doc))
    code = (
        "import sys\n"
        "sys.modules['highspy'] = None\n"
        "sys.modules['scipy'] = None\n"
        "from clara_core import canonical\n"
        "from clara_core.appraisal import verify_appraisal\n"
        f"doc = canonical.loads(open({str(src)!r}, 'rb').read())\n"
        f"out = canonical.loads(open({str(out)!r}, 'rb').read())\n"
        "summary = verify_appraisal(doc, out)\n"
        "assert summary['verified'], summary\n"
        "assert 'clara_core.lp.solve' not in sys.modules\n"
        "assert 'clara_core.milp.solve' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=CORE, capture_output=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_cli_appraise_and_verify(tmp_path):
    src = FIXTURES / "appraisal_small.json"
    proc = subprocess.run(
        [sys.executable, "-m", "clara_core.cli", "appraise", str(src)],
        cwd=CORE, capture_output=True, check=True,
    )
    assert b"npv" in proc.stdout
    out = tmp_path / "out.json"
    proc_o = subprocess.run(
        [sys.executable, "-m", "clara_core.cli", "appraise", str(src), "-o", str(out)],
        cwd=CORE, capture_output=True, check=True,
    )
    assert out.read_bytes() == proc.stdout == proc_o.stdout
    verified = subprocess.run(
        [sys.executable, "-m", "clara_core.cli", "verify-appraisal", str(src), str(out)],
        cwd=CORE, capture_output=True,
    )
    assert verified.returncode == 0, verified.stdout + verified.stderr
    assert b'"verified":true' in verified.stdout
    bad = tmp_path / "bad.json"
    tampered = canonical.loads(out.read_bytes())
    tampered["projects"][0]["npv"] = "1"
    bad.write_bytes(canonical.dumps(tampered))
    rejected = subprocess.run(
        [sys.executable, "-m", "clara_core.cli", "verify-appraisal", str(src), str(bad)],
        cwd=CORE, capture_output=True,
    )
    assert rejected.returncode == 2


def test_input_validation():
    base = load_fixture("appraisal_small")
    with pytest_raises("discount_rate"):
        parse_appraisal(dict(base, discount_rate="-1"))
    with pytest_raises("requires budget"):
        parse_appraisal(dict(base, select=True))
    with pytest_raises("requires select"):
        parse_appraisal(dict(base, budget="1"))
    broken = json.loads(json.dumps(base))
    broken["projects"][0]["costs"] = ["1000"]
    with pytest_raises("differ in length"):
        parse_appraisal(broken)


def pytest_raises(message):
    import pytest
    return pytest.raises(InputError, match=message)
