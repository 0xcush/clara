"""A failed contract suite prints each failed test's message, not only its id.
The lines are free text from the suite, so they are redacted, printable ASCII, capped and withheld on a secret hit.
Not itself `contract`: it runs gate.py run, which runs a contract suite."""

import secrets
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import bella_testlib as lib

BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
# The stub suite: the failing shape first, then a test whose message holds an hf_ token, one holding an
# age identity (both built when the test runs: no key-shaped literal sits in the bundle), then twelve more.
STUB = """import secrets

import pytest

BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"


@pytest.mark.contract
def test_holds():
    pass


@pytest.mark.contract
@pytest.mark.parametrize("case", ["valid"])
def test_forced(case):
    seen = [("layout", None)] + [("key", i) for i in range(7)]
    assert len(seen) == 5, [a for a in seen[:1]]


@pytest.mark.contract
def test_token():
    tok = "hf" + "_" + secrets.token_hex(20)
    raise AssertionError(f"leaked {tok}")


@pytest.mark.contract
def test_age():
    key = "AGE-SECRET-" + "KEY-1" + "".join(secrets.choice(BECH32) for _ in range(58)).upper()
    raise AssertionError(f"identity {key}")


@pytest.mark.contract
@pytest.mark.parametrize("i", range(12))
def test_many(i):
    assert i < 0, "(refuse:bundle-mismatch) quoted from a cell"
"""
DOC = """# stub contract

| # | Clause | Enforced by | Status |
|---|---|---|---|
| R1 | stub | `tests/test_stub.py::test_holds`, `tests/test_stub.py::test_forced` | enforced |
"""
FORCED = "tests/test_stub.py::test_forced[valid]"


def stub_gate(keys, tmp_path):
    import gate as gate_mod

    _, env, bundle = lib.real_run(keys, tmp_path)
    shutil.rmtree(bundle / "tests")
    (bundle / "tests").mkdir()
    for f in ("conftest.py", "bella_testlib.py"):
        shutil.copy2(lib.BELLA / "tests" / f, bundle / "tests")
    (bundle / "RUN_CONTRACT.md").write_text(DOC)
    (bundle / "tests" / "test_stub.py").write_text(STUB)
    lib.stamp_bundle(bundle)
    py = Path(env["CLARA_VENV"]) / "bin" / "python"
    r = subprocess.run([str(py), "-I", str(bundle / "gate.py"), "run", "--interval", "5"], env=env,
                       capture_output=True, text=True, timeout=lib.T(300))
    assert r.returncode == gate_mod.GATE_EXIT, r.stdout + r.stderr
    return r


def test_a_failed_suite_prints_each_failure_message_redacted_and_capped_after_the_ids(keys, tmp_path):
    import heartbeat
    import launch

    r = stub_gate(keys, tmp_path)
    err = r.stderr.splitlines()
    fails = [ln for ln in err if ln.startswith("gate: FAIL tests/") or ln.startswith("gate: FAIL [")
             or ln.startswith("gate: FAIL +") or ln.startswith("gate: FAIL (")]
    assert fails[0].startswith(f"gate: FAIL {FORCED}: AssertionError: [('layout', None)] / assert 8 == 5"), r.stderr
    # The token and identity tests: withheld whole, nothing of either value printed.
    assert fails[1:3] == [f"gate: FAIL tests/test_stub.py::test_{t} (output withheld: secret pattern)"
                          for t in ("token", "age")], r.stderr
    assert "hf_" not in r.stderr and "AGE-SECRET-KEY-1" not in r.stderr.upper()
    # 15 failed: ten message lines, then the count, as the id lines do.
    assert len(fails) == 11 and fails[-1] == "gate: FAIL +5 more", fails
    assert fails[3].startswith("gate: FAIL tests/test_stub.py::test_many[0]: AssertionError: (refuse bundle-mismatch)")
    assert not any(heartbeat.TAG_RE.search(ln) for ln in fails)
    assert all(len(ln) <= len("gate: FAIL ") + len(FORCED) + 2 + 200 for ln in fails)
    # Order: ids, then messages, then the refusal, so the refusal's tag stays the exit line's.
    first_id = err.index(f"gate: contract suite failed: failed {FORCED} (refuse:contract-suite)")
    assert first_id < err.index(fails[0]) < err.index(fails[-1]) < len(err) - 1
    assert err[-1] == "gate: contract suite failed (refuse:contract-suite)"
    # The cell's log block is the last LOG_TAIL stderr lines through launch.log_line: every message line is in it.
    block = [launch.log_line(ln) for ln in err[-heartbeat.LOG_TAIL:]]
    for ln in fails:
        assert heartbeat.LOG_PREFIX + ln in block, block
    assert all(heartbeat.LOG_LINE_RE.fullmatch(ln) for ln in block)


def junit(tmp_path, cases: str) -> Path:
    p = tmp_path / "r.xml"
    p.write_text(f'<testsuites><testsuite name="pytest" tests="3">{cases}</testsuite></testsuites>')
    return p


def test_messages_come_from_the_junit_report_with_controls_replaced_and_a_cap(tmp_path):
    import gate as gate_mod

    long = "x" * 500
    xml = junit(tmp_path, '<testcase classname="tests.test_a" name="test_e"><error message="">E   boom&#10;more'
                          '</error></testcase>'
                          f'<testcase classname="tests.test_a" name="test_f"><failure message="a&#9;b&#x7f;&#xe9;'
                          f'{long}"/></testcase>'
                          '<testcase classname="tests.test_a" name="test_s"><skipped message="s"/></testcase>'
                          '<testcase classname="tests.test_a" name="test_n"><failure/></testcase>')
    got = gate_mod.junit_failures(xml)
    assert [n for n, _ in got] == ["tests/test_a.py::test_e", "tests/test_a.py::test_f", "tests/test_a.py::test_n"]
    lines = gate_mod.failure_lines(got)
    assert lines[0] == "gate: FAIL tests/test_a.py::test_e: E   boom / more"
    assert lines[1].startswith("gate: FAIL tests/test_a.py::test_f: a?b??xxx")
    assert len(lines[1]) == len("gate: FAIL tests/test_a.py::test_f: ") + gate_mod.FAIL_MSG_MAX
    assert lines[2] == "gate: FAIL tests/test_a.py::test_n: (no failure message)"
    assert gate_mod.junit_failures(tmp_path / "absent.xml") == []


def test_a_secret_withholds_the_line_and_more_than_ten_end_in_a_count():
    import gate as gate_mod
    import launch

    tok = "hf" + "_" + secrets.token_hex(20)
    age = "AGE-SECRET-" + "KEY-1" + "".join(secrets.choice(BECH32) for _ in range(58))
    bare = "AGE-SECRET-" + "KEY-Q"  # no Bech32 body: redact.py leaves it, the gate's age pattern refuses it
    lines = gate_mod.failure_lines([("tests/t.py::a", f"assert {tok!r} == ''"), ("tests/t.py::b", f"x {age} y"),
                                    ("tests/t.py::c", f"x {bare}"), ("tests/t.py::d", "assert 1 == 2")])
    assert lines[:3] == [f"gate: FAIL tests/t.py::{t} (output withheld: secret pattern)" for t in "abc"]
    assert lines[3] == "gate: FAIL tests/t.py::d: assert 1 == 2"
    assert not any(launch.log_line(ln).endswith("[line withheld: secret pattern]") for ln in lines[3:])
    many = gate_mod.failure_lines([(f"tests/t.py::t{i}", "assert 0") for i in range(13)])
    assert len(many) == 11 and many[-1] == "gate: FAIL +3 more" and many[9] == "gate: FAIL tests/t.py::t9: assert 0"
    assert gate_mod.failure_lines([]) == []


def test_withheld_when_the_scanner_is_missing(monkeypatch):
    import sys

    import gate as gate_mod

    monkeypatch.setitem(sys.modules, "preflight", None)
    assert gate_mod.failure_lines([("tests/t.py::d", "assert 1 == 2")]) == ["gate: FAIL (test id withheld: secret pattern)"]


def test_report_shape_matches_pytest(tmp_path):
    """pytest's own JUnit report puts the assertion in the failure's message attribute (what junit_failures reads)."""
    import sys

    t = tmp_path / "t"
    t.mkdir()
    (t / "test_x.py").write_text("def test_x():\n    assert 8 == 5, [('layout', None)]\n")
    xml = tmp_path / "r.xml"
    subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-c", "/dev/null",
                    "--rootdir", str(t), "--junitxml", str(xml), str(t)], capture_output=True, timeout=lib.T(120))
    el = next(ET.parse(xml).getroot().iter("failure"))
    assert el.get("message", "").startswith("AssertionError: [('layout', None)]")


def key_pieces_in(key: str, text: str, n: int = 12) -> bool:
    """Whether any n-character piece of key appears in text, in either case."""
    low = text.lower()
    return any(key[i:i + n].lower() in low for i in range(len(key) - n + 1))


def split_keys() -> dict[str, str]:
    """A fake uppercase age identity and a fake GitHub token, built at runtime: no key-shaped literal in the bundle."""
    import string

    alnum = string.ascii_letters + string.digits
    return {"SPLIT_AGE": "AGE-SECRET-" + "KEY-1" + "".join(secrets.choice(BECH32) for _ in range(58)).upper(),
            "SPLIT_GH": "gh" + "p_" + "".join(secrets.choice(alnum) for _ in range(36))}


SPLIT_STUB = """import os


def test_age_after_one_char():
    raise AssertionError("A\\n" + os.environ["SPLIT_AGE"][1:])


def test_gh_after_two():
    k = os.environ["SPLIT_GH"]
    raise AssertionError(k[:2] + "\\n" + k[2:])


def test_age_in_three_with_a_blank():
    k = os.environ["SPLIT_AGE"]
    raise AssertionError(k[:20] + "\\n\\n" + k[20:40] + "\\n" + k[40:])


def test_plain():
    raise AssertionError("first\\nsecond")
"""


def test_a_key_split_across_message_lines_withholds_the_line(tmp_path):
    """Review 2026-11-03: a key split by a newline in the failure message re-formed only after ' / ' joined its
    halves, and the '/' kept the joined() projection from seeing it: `gate: FAIL ...: A / GE-SECRET-KEY-1...`."""
    import os
    import sys

    import gate as gate_mod
    import launch

    keys = split_keys()
    t = tmp_path / "t"
    t.mkdir()
    (t / "test_split.py").write_text(SPLIT_STUB)
    xml = tmp_path / "r.xml"
    subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-c", "/dev/null",
                    "--rootdir", str(t), "--junitxml", str(xml), str(t)], capture_output=True, timeout=lib.T(120),
                   env=os.environ | keys)
    got = gate_mod.junit_failures(xml)
    assert len(got) == 4, got
    lines = gate_mod.failure_lines(got)
    # Withheld, never silent: each line still names its test.
    assert lines[:3] == [f"gate: FAIL test_split.py::{t} (output withheld: secret pattern)" for t in
                         ("test_age_after_one_char", "test_gh_after_two", "test_age_in_three_with_a_blank")], lines
    assert lines[3] == "gate: FAIL test_split.py::test_plain: AssertionError: first / second", lines[3]
    shown = "\n".join(launch.log_line(ln) for ln in lines)
    assert [w for w in keys if key_pieces_in(keys[w], shown)] == []
    # The same through failure_lines directly, each split shape.
    age, gh = keys["SPLIT_AGE"], keys["SPLIT_GH"]
    for msg in ("A\n" + age[1:], age[:30] + "\n" + age[30:], gh[:2] + "\n" + gh[2:], gh[:20] + "\r\n" + gh[20:]):
        got = gate_mod.failure_lines([("tests/t.py::s", msg)])
        assert got == ["gate: FAIL tests/t.py::s (output withheld: secret pattern)"], msg.count("\n")
    # A test id that itself trips the scan is withheld too, and the line still says a test failed.
    for nid in (f"tests/t.py::test_x[{age}]", f"tests/t.py::test_{gh[:2]}\n{gh[2:]}"):
        assert gate_mod.failure_lines([(nid, "assert 0")]) == ["gate: FAIL (test id withheld: secret pattern)"]


def test_only_a_node_skip_with_its_exact_reason_passes_and_the_pass_line_counts_it(tmp_path):
    """a test that cannot run on the node skips with one of gate.NODE_SKIPS' reasons
    word for word; the gate admits those, counts them on its pass line, and fails any other skip, an xfail that borrows
    the wording, and a node-skipped test RUN_CONTRACT.md names."""
    import gate as gate_mod

    bwrap, unshipped = gate_mod.NODE_SKIPS["bwrap"], gate_mod.NODE_SKIPS["unshipped"]

    def case(name, skipped=""):
        return f'<testcase classname="tests.test_a" name="{name}">{skipped}</testcase>'

    def skip(msg, kind="pytest.skip"):
        return f'<skipped type="{kind}" message="{msg}"/>'

    ok = junit(tmp_path, case("test_p") + case("test_b1", skip(bwrap)) + case("test_b2", skip(bwrap))
               + case("test_u", skip(unshipped)))
    assert gate_mod.junit_problems(ok, set()) == []
    assert gate_mod.junit_unpassed(ok) == []
    assert gate_mod.junit_node_skips(ok) == {"bwrap": 2, "unshipped": 1}
    assert gate_mod.passed_line(gate_mod.junit_node_skips(ok)) == \
        "gate: contract suite passed, 3 node skips (bwrap 2, unshipped 1)"
    assert gate_mod.passed_line({}) == "gate: contract suite passed"
    assert gate_mod.junit_problems(ok, {"tests/test_a.py::test_b1"}) == \
        ["named in RUN_CONTRACT.md but not passed: ['tests/test_a.py::test_b1']"]
    for bad in (skip("bwrap absent"), skip(bwrap + "."), skip(bwrap, "pytest.xfail"), skip("node-skip: other")):
        xml = junit(tmp_path, case("test_p") + case("test_s", bad))
        assert gate_mod.junit_problems(xml, set()) == ["1 skipped"], bad
        assert gate_mod.junit_unpassed(xml) == [("skipped", "tests/test_a.py::test_s")], bad
        assert gate_mod.junit_node_skips(xml) == {}, bad


def test_node_skip_skips_in_a_cut_and_fails_in_a_checkout(tmp_path, monkeypatch):
    import gate as gate_mod
    import pytest

    cut = lib.copy_bundle(tmp_path / "bella")
    lib.stamp_bundle(cut)
    for src, want in ((cut, pytest.skip.Exception), (lib.BELLA if not lib.shipped() else None, pytest.fail.Exception)):
        if src is None:
            continue
        monkeypatch.setattr(lib, "BELLA", src)
        with pytest.raises(want) as e:
            lib.node_skip("bwrap", "bwrap not installed")
        assert str(e.value) == (gate_mod.NODE_SKIPS["bwrap"] if want is pytest.skip.Exception else "bwrap not installed")
