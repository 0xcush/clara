"""RUN_CONTRACT.md names tests that exist, and only the HF store is still pending."""

import ast
import re

import pytest

import bella_testlib as lib


@pytest.mark.contract
def test_run_contract_rows_name_existing_tests():
    text = (lib.BELLA / "RUN_CONTRACT.md").read_text()
    rows = [ln for ln in text.splitlines() if re.match(r"^\| R\d", ln)]
    assert [r.split("|")[1].strip() for r in rows] == ["R1", "R2", "R3", "R4", "R4-HF", "R5", "R6", "R7"]
    for row in rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        status = cells[-1]
        assert status == ("approved; awaiting repo and token" if cells[0] == "R4-HF" else "enforced"), row
        refs = re.findall(r"`(tests/\w+\.py)::(\w+)`", cells[2])
        assert refs, row
        for path, name in refs:
            tree = ast.parse((lib.BELLA / path).read_text())
            assert name in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}, f"{path}::{name}"
    assert "test_runsh_refuses_until_suite_passes" in text


def test_guard_tests_are_in_the_gate():
    import gate

    required = gate.required_tests(lib.BELLA)
    assert "tests/test_node_check.py::test_session_setup_refuses_low_space_and_synced_tmp" in required
    assert "tests/test_heartbeat.py::test_relay_watchdog_speaks_for_a_silent_child" in required
    rows = {r.split("|")[1].strip(): r for r in (lib.BELLA / "RUN_CONTRACT.md").read_text().splitlines()
            if r.startswith("| R")}
    assert "test_session_setup_refuses_low_space_and_synced_tmp" in rows["R5"]
    assert "test_relay_watchdog_speaks_for_a_silent_child" in rows["R1"]


def test_r3_says_cuda_rng_is_checked_on_gpu_only():
    row = next(r for r in (lib.BELLA / "RUN_CONTRACT.md").read_text().splitlines() if r.startswith("| R3 |"))
    assert "CUDA RNG" in row and "only by a GPU run" in row


def test_gate_and_token_claims_are_honest():
    contract = (lib.BELLA / "RUN_CONTRACT.md").read_text()
    assert "No variable, option or file skips it" not in contract
    assert "Code running as our uid on the node can" in contract
    rows = [r for r in (lib.BELLA / "THREAT_MODEL.md").read_text().splitlines() if r.startswith("| Stage tokens |")]
    assert len(rows) == 1 and rows[0].rstrip().endswith("| `obfuscation / procedural` |"), rows
    assert "nothing skips it" not in (lib.BELLA / "gate.py").read_text() + (lib.BELLA / "run.sh").read_text()


def test_exported_function_limit_documented():
    """A hand-started bash imports exported functions before run.sh's first line; the docs say so
    and send real runs through launch.py."""
    contract = (lib.BELLA / "RUN_CONTRACT.md").read_text()
    threat = (lib.BELLA / "THREAT_MODEL.md").read_text()
    readme = (lib.BELLA / "README.md").read_text()
    for text in (contract, threat):
        assert "exported functions" in text.lower() and "`builtin`, `exec`, `set`" in text
    assert "Real runs start only through `launch.py`" in readme


@pytest.mark.contract
def test_threat_model_names_the_out_of_scope_uid_class():
    """The same-uid class the gate does not stop is stated in THREAT_MODEL.md, with its mitigation."""
    text = (lib.BELLA / "THREAT_MODEL.md").read_text()
    not_protected = text.split("## Not protected", 1)[1].split("\n## ", 1)[0]
    row = next(ln for ln in not_protected.splitlines() if ln.startswith("| Code running as our uid on the node"))
    for item in ("rewrites both a checker and the record it checks against", "image interpreter",
                 "`BASH_ENV`", "`ENV`", "`LD_PRELOAD`", "Exported functions", "hand-started", "builtin",
                 "launch.py", "Out of scope", "A tree without BUNDLE.json is a development checkout",
                 "planted env.sh", "defined before `dry=0`", "same class",
                 "a real run requires BUNDLE.json and refuses (exit 3) before env.sh is sourced"):
        assert item in row, item


def test_encoded_secrets_documented_as_not_caught():
    """Pattern scanning cannot catch an escaped, encoded or runtime-assembled secret; both the threat
    model and manifest.py say so."""
    import manifest

    text = (lib.BELLA / "THREAT_MODEL.md").read_text()
    not_protected = text.split("## Not protected", 1)[1].split("\n## ", 1)[0]
    row = next(ln for ln in not_protected.splitlines() if ln.startswith("| Secrets the bundle scan cannot see"))
    for item in ("escapes", "`\\xNN`", "`\\uNNNN`", "base64", "assembled at runtime", "`not protected`"):
        assert item in row, item
    doc = manifest.__doc__
    for item in ("escapes", "base64", "assembled at runtime", "THREAT_MODEL.md"):
        assert item in doc, item


R1_CLAUSE = ("A long job prints a progress line into its notebook cell at least every 120 s (default 60 s), including "
             "while it checkpoints, encrypts, uploads, loads data or installs. `nohup`, `tmux` and silent cells count "
             "as idle and are culled after 45 min.")


def test_terminal_launch_is_an_opt_in_exception_with_the_cull_unmeasured():
    """R1, the heartbeat in the notebook cell, stays the default contract word for word; the terminal launch has its
    own section, opt-in, with the cull question marked unmeasured, and names tests that exist."""
    text = (lib.BELLA / "RUN_CONTRACT.md").read_text()
    r1 = next(r for r in text.splitlines() if r.startswith("| R1 |"))
    assert r1.split("|")[2].strip() == R1_CLAUSE
    section = text.split("## Opt-in: terminal launch (`launch.py --terminal`)", 1)[1].split("\n## ", 1)[0]
    body = " ".join(section.split())
    for needle in ("R1 above is the contract", "without that flag nothing here applies",
                   "**Unmeasured: whether CEDIA's idle cull counts terminal output as activity.**",
                   "The question is put to the maintainer", "at least every 60 s", "Status: opt-in fallback; the cull is "
                   "unmeasured", "terminal_last_activity"):
        assert needle in body, needle
    refs = re.findall(r"`(tests/\w+\.py)::(\w+)`", section)
    assert len(refs) >= 5
    for path, name in refs:
        tree = ast.parse((lib.BELLA / path).read_text())
        assert name in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}, f"{path}::{name}"
