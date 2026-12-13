"""Every nonzero exit names its reason in the cell.

A testbed launch ended `launch: exit 5; ...; stop` right after the bundle line: the reason
was on stderr, which in a kernel goes only to the panel log, and that died with the kernel. Now launch.py prints
`launch: exit N at PHASE: REASON` before the session line, REASON fixed text for the last refusal tag
(`(refuse:TAG)`, heartbeat.EXIT_REASONS) whose code is N, else `reason not tagged; see the launch log` and the
jobs/README.md exit row.

The parse below finds every `exit N` / `builtin exit N` / `return N` (shell) and every `return N`, `sys.exit(N)`,
`raise SystemExit(...)`, `os._exit(N)` (Python, N an int literal or a module constant, also from a tuple unpack, as the first item of
a returned tuple, a branch of a conditional or the code argument of an EXIT_WRAPPERS call) with N not 0 or 75
(CHUNK_EXIT: launch.py prints no exit line for either) in run.sh, session_setup.sh, node_check.py, jobs/precheck.py,
launch.py, and the scripts run.sh runs during the real job: lora.py, crypto.py, gate.py, launch_receipt.py, pack.py,
report.py (hub.py has no exit of its own: NO_EXITS). Each is preceded (within WINDOW lines, the statement included) by a known tag whose code is N (a shell
`return` may hand its caller another code), or listed in UNTAGGED with its reason. Then one real path per script
runs with stubs and the cell line is asserted."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import bella_testlib as lib
import heartbeat
import launch
import node_check

BELLA = lib.BELLA
FILES = ["run.sh", "session_setup.sh", "node_check.py", "jobs/precheck.py", "launch.py", "lora.py", "hub.py", "crypto.py",
         "gate.py", "launch_receipt.py", "pack.py", "report.py", "a100_check.py"]
WINDOW = 5
# A tag counts only where it is written as one: `(refuse:TAG)`, or the first argument of refuse() / tag(), which
# print it so. A bare quoted word ("crash.txt.age") never does.
TAG_MENTION = re.compile(r"(?:\(refuse:|\brefuse\(\s*[\"']|\btag\(\s*[\"'])([a-z0-9]+(?:-[a-z0-9]+)*)")
SHELL_EXIT = re.compile(r"\b(?:builtin\s+)?(exit|return)\s+([1-9][0-9]*)\b")

# (file, the exit's line stripped): (how many exit statements read so, why none carries a literal tag in its window).
# A row covers exactly that many statements: a second exit of the same text is not hidden behind the first.
UNTAGGED = {
    ("run.sh", 'builtin exit 5'): (2,
        "the two image-interpreter exits: the echo before each tags it with image_tag's result (the recorded path) or "
        "${tag:-image-none}, the first existing candidate's (test_image_tag_names_the_check)"),
    ("run.sh", '"$job_py" -I -B "$here/node_check.py" --target "$PYLIB" --no-record || builtin exit 5'):
        (1, "node_check.py tags its own refusal (node_check.refuse_tag)"),
    ("run.sh", '"$py" "$here/node_check.py" "${node_args[@]}" || builtin exit 5'):
        (1, "node_check.py tags its own refusal (node_check.refuse_tag)"),
    ("run.sh", '"$py" "$here/launch.py" check-job "${argv[1]}" || builtin exit 7'):
        (1, "launch.py check-job tags each refusal (refuse:check-job)"),
    ("gate.py", "return GATE_EXIT, problems"): (2,
        "shipped_problems hands (code, problems) to run(), which prints them and (refuse:bundle-mismatch)"),
    ("gate.py", "return KEY_EXIT, [why]"): (1,
        "shipped_problems hands (code, problems) to run(), which prints them and (refuse:bundle-recipient)"),
    ("a100_check.py", "return 1"): (2,
        "gpu-probe's own exit, read by launch.py's Probe from its JSON lines, each naming its tag; never launch's exit"),
    ("node_check.py", "return 5"): (1,
        "fail_closed, the one refusal of main(): the full check's line is tagged refuse_tag(problems) "
        "(test_node_check_tag_names_the_first_problem), --hub-check's (launch.hub_check, before key entry) "
        "refuse:hub-check (test_node_check.py::test_the_hub_check_cli_refuses_with_its_tag_and_never_imports_torch)"),
}


# Files in FILES with no exit statement of their own, and where their refusals become exits.
NO_EXITS = {
    "hub.py": "raises MalformedToken and the store errors; lora.py and jobs/precheck.py exit for it, tagged there",
}


def tags_in(text: str) -> set[str]:
    return {t for t in TAG_MENTION.findall(text) if t in heartbeat.EXIT_REASONS}


def shell_exits(name: str) -> list[tuple[int, str, str, int]]:
    """(line number, kind, stripped line, code) for each literal nonzero exit or return in a shell file."""
    out = []
    for i, ln in enumerate((BELLA / name).read_text().splitlines(), 1):
        if ln.lstrip().startswith("#"):
            continue
        for kind, code in SHELL_EXIT.findall(ln):
            out.append((i, kind, ln.strip(), int(code)))
    return out


def _consts(tree: ast.Module) -> dict[str, int]:
    """Module-level int constants, also from a tuple unpack (`A, B = 75, 143`)."""
    out = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for t in node.targets:
            pairs = [(t, node.value)]
            if isinstance(t, ast.Tuple) and isinstance(node.value, ast.Tuple) and len(t.elts) == len(node.value.elts):
                pairs = list(zip(t.elts, node.value.elts))
            for name, value in pairs:
                if isinstance(name, ast.Name) and isinstance(value, ast.Constant) and type(value.value) is int:
                    out[name.id] = value.value
    return out


# Calls that return one of their arguments as the exit code: {name: that argument's index}. lora.py's finish(rc, wait);
# launch.py's refuse(tag, rc), whose own first argument is then the literal tag the window finds.
EXIT_WRAPPERS = {"finish": 0, "refuse": 1}


def _codes(node, consts: dict[str, int]) -> list[int]:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return [node.value]
    if isinstance(node, ast.Name) and node.id in consts:
        return [consts[node.id]]
    if isinstance(node, ast.IfExp):
        return _codes(node.body, consts) + _codes(node.orelse, consts)
    if isinstance(node, ast.Tuple) and node.elts:
        return _codes(node.elts[0], consts)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in EXIT_WRAPPERS:
        i = EXIT_WRAPPERS[node.func.id]
        return _codes(node.args[i], consts) if len(node.args) > i else []
    return []


def python_exits(name: str) -> list[tuple[int, int, str, int]]:
    """(first line, last line, stripped first line, code) for each nonzero exit-shaped statement."""
    src = (BELLA / name).read_text()
    tree = ast.parse(src)
    consts, lines, out = _consts(tree), src.splitlines(), []
    for node in ast.walk(tree):
        codes = []
        if isinstance(node, ast.Return) and node.value is not None:
            codes = _codes(node.value, consts)
        elif isinstance(node, ast.Call) and ast.unparse(node.func) in ("sys.exit", "os._exit") and node.args:
            codes = _codes(node.args[0], consts)
        elif isinstance(node, ast.Raise) and node.exc is not None and ast.unparse(node.exc).startswith("SystemExit("):
            arg = node.exc.args[0] if isinstance(node.exc, ast.Call) and node.exc.args else None
            codes = [1] if isinstance(arg, (ast.JoinedStr, ast.Constant)) and not _codes(arg, consts) else \
                _codes(arg, consts)
        for code in codes:
            if code not in (0, 75):
                out.append((node.lineno, node.end_lineno, lines[node.lineno - 1].strip(), code))
    return out


def test_every_nonzero_exit_is_tagged_or_tabled():
    missing, used = [], {}
    for name in FILES:
        lines = (BELLA / name).read_text().splitlines()
        if name.endswith(".sh"):
            exits = [(i, i, text, code, kind) for i, kind, text, code in shell_exits(name)]
        else:
            exits = [(a, b, text, code, "exit") for a, b, text, code in python_exits(name)]
        if name in NO_EXITS:
            assert exits == [], (name, exits)
            continue
        assert exits, name
        for first, last, text, code, kind in exits:
            window = "\n".join(lines[max(0, first - WINDOW):last])
            ok = [t for t in tags_in(window) if kind == "return" or heartbeat.EXIT_REASONS[t][0] == code]
            if ok:
                continue
            if (name, text) in UNTAGGED:
                used[(name, text)] = used.get((name, text), 0) + 1
                continue
            missing.append(f"{name}:{first}: {text} (exit {code})")
    assert missing == [], "\n".join(missing)
    assert used == {k: n for k, (n, _) in UNTAGGED.items()}, used  # each row covers exactly its count; none stale


def test_the_registry_is_one_dict_of_tag_shaped_keys():
    """heartbeat.EXIT_REASONS is the only registry, and no key looks like a file name (no '.' or '/'): a quoted path
    can never pass for a tag."""
    assert all(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", t) for t in heartbeat.EXIT_REASONS), \
        [t for t in heartbeat.EXIT_REASONS if "." in t or "/" in t or not t.islower()]
    for name in (n for n in FILES if n.endswith(".py")):
        tree = ast.parse((BELLA / name).read_text())
        own = {t.id for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign))
               for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)}
        assert not own & {"EXIT_REASONS", "REASONS", "TAGS"}, (name, own & {"EXIT_REASONS", "REASONS", "TAGS"})


def test_every_tag_written_is_in_the_vocabulary_and_every_reason_is_a_progress_line():
    written = set()
    for name in FILES:
        written |= set(re.findall(r"\(refuse:([a-z0-9-]+)\)", (BELLA / name).read_text()))
        written |= set(re.findall(r"refuse\(\"([a-z0-9-]+)\"", (BELLA / name).read_text()))
        written |= set(re.findall(r"tag\(['\"]([a-z0-9-]+)['\"]", (BELLA / name).read_text()))
    assert written and written <= set(heartbeat.EXIT_REASONS), written - set(heartbeat.EXIT_REASONS)
    for tag, (code, text) in heartbeat.EXIT_REASONS.items():
        for phase in heartbeat.EXIT_PHASES:
            line = launch.exit_line(code, phase, tag)
            assert line == f"launch: exit {code} at {phase}: {text}"
            assert heartbeat.PROGRESS_RE.fullmatch(line), line
        assert text.isascii() and "hf_" not in text.lower() and "[" not in text
    # A tag whose code is not the exit's is never the reason: an earlier refusal cannot explain a later exit.
    assert launch.exit_line(1, "run.sh", "venv-missing") == \
        f"launch: exit 1 at run.sh: {heartbeat.UNTAGGED}; exit row: {heartbeat.EXIT_ROWS[1]}"


def test_untagged_exits_carry_the_readme_row_and_progress_re_admits_exactly_these():
    import preflight

    for code in (*heartbeat.EXIT_ROWS, 99, -9):
        if code in (0, 75):
            continue
        line = launch.exit_line(code, "run.sh", None)
        row = heartbeat.EXIT_ROWS.get(code, "none")
        assert line == f"launch: exit {code} at run.sh: reason not tagged; see the launch log; exit row: {row}"
        assert heartbeat.PROGRESS_RE.fullmatch(line) and not preflight.text_hazard(line), line
    import launch_receipt

    assert all(heartbeat.EXIT_ROWS[c] == launch_receipt.exit_row(c) for c in heartbeat.EXIT_ROWS)
    for bad in ("launch: exit 5 at run.sh: anything a child printed",
                "launch: exit 5 at lora: run.sh usage error",
                "launch: exit 5 at run.sh: reason not tagged; see the launch log; exit row: | 5 | made up |",
                "launch: exit 5 at run.sh: run.sh usage error; extra",
                "launch: sealed blob opened for job x (key id 0123456789abcdef)",
                "launch: sealed blob opened for x (key id 0123456789ABCDEF)",
                "launch: log: anything"):
        assert not heartbeat.PROGRESS_RE.fullmatch(bad), bad
    assert heartbeat.PROGRESS_RE.fullmatch(launch.SEALED_OPENED.format(job="lora-gemma-2-2b-dolly",
                                                                       key_id="0123456789abcdef"))


def extract(name: str) -> str:
    m = re.search(rf"(?ms)^    {name}\(\) \{{\n.*?^    \}}\n", (BELLA / "run.sh").read_text())
    assert m, f"run.sh no longer defines {name}()"
    return m.group(0)


@pytest.mark.parametrize("why, owner, tag", [
    ("not an absolute path", "", "image-relative"),
    ("missing", "", "image-missing"),
    ("/opt/x/python3: missing", "", "image-missing"),
    ("under /home/u, not the image", "", "image-under-home"),
    ("not an ELF binary", "", "image-not-elf"),
    ("reports Python '3.12.1', image.toml pins 3.11", "", "image-version"),
    ("/usr/bin/python3: more than 40 symlinks", "", "image-symlinks"),
    ("/usr/local is writable by this user", "", "image-writable"),
    ("/usr/local is group- or other-writable", "", "image-writable"),
    ("/opt is not root-owned", "65534", "image-overflowuid"),
    ("/opt is owned by uid 65534", "65534", "image-overflowuid"),
    ("/opt is not root-owned", "1000", "image-owner"),
    ("/opt is owned by uid 1000", "1000", "image-owner"),
    ("something new", "", "image-other"),
    # The non-root owner rule's refusals name the node, its owner uid and mode.
    ("/usr/bin/python3.11 is not root-owned (uid 1000, mode 755): owned by this user", "1000", "image-owner"),
    ("/usr/bin/python3.11 is not root-owned (uid 1001, mode 775): group- or other-writable", "1001", "image-owner"),
    ("/usr/bin/python3.11 is not root-owned (uid 1001, mode 755): writable by this user", "1001", "image-owner"),
    ("/usr/bin is not root-owned (uid 1002, mode 755): a second non-root owner (uid 1001)", "1002", "image-owner"),
    ("/usr/bin/python3.11 is not root-owned (uid 65534, mode 755): the overflowuid, which an unmapped owner shows as",
     "65534", "image-overflowuid"),
    ("/usr/bin/python3.11 is not root-owned (uid 1001, mode 755): image.toml owner_uid is 1002, pins that accept it: "
     "owner_uid = 1001, accepted_sha256 entry '" + "ab" * 32 + "'", "1001", "image-owner-pin"),
    ("/usr/bin/python3.11: sha256 " + "ab" * 32 + " not in accepted_sha256 (owner uid 1001, mode 755), pins that accept it: "
     "owner_uid = 1001, accepted_sha256 entry '" + "ab" * 32 + "'", "", "image-sha256"),
])
def test_image_tag_names_the_check(why, owner, tag):
    """run.sh's image_tag, extracted and run with stat and the overflowuid file replaced: the owner refusals name
    the unmapped overflowuid when that is the node's owner (the user-namespace case)."""
    fake = f"stat() {{ echo {owner or 0}; }}\ncat() {{ echo 65534; }}\n"
    script = f"{fake}{extract('image_tag')}image_tag \"$1\"\n"
    r = subprocess.run(["bash", "-c", script, "t", why], capture_output=True, text=True, timeout=lib.T(30))
    assert r.stdout.strip() == tag and tag in heartbeat.EXIT_REASONS, r.stdout + r.stderr


@pytest.mark.parametrize("problem, tag", [
    ("python 3.12.1, need 3.11.x", "node-python"),
    ("torch 2.10.0, need 2.11.x (never reinstall torch on the node)", "node-torch"),
    ("import smoke: import peft failed (ImportError)", "node-imports"),
    ("planted 1.0: imported by the job, in neither requirements-bella.txt nor image.toml", "node-imports"),
    ("transformers: 5.20.1 installed, image.toml pins 5.19.*", "node-image"),
    ("/x/venv: no usable venv record or pyvenv.cfg (OSError: x); run session_setup.sh", "node-venv"),
    ("/x/site-packages: no session lib; run session_setup.sh", "node-venv"),
    ("peft: 0.13.0 installed, 0.13.2 locked", "node-packages"),
    ("peft: not installed", "node-packages"),
])
def test_node_check_tag_names_the_first_problem(problem, tag):
    assert node_check.refuse_tag([problem, "torch 1.0, need 2.11.x"]) == tag and tag in heartbeat.EXIT_REASONS


# --- one real path per script, driven with stubs ------------------------------------------------------------------

def cell_lines(out: str) -> list[str]:
    return [ln for ln in out.splitlines() if heartbeat.PROGRESS_RE.fullmatch(ln)]


def launch_cli(launch_py: Path, argv: list[str], env: dict) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-B", str(launch_py), *argv], capture_output=True, text=True,
                          timeout=lib.T(300), env=env)


def base_env(home: Path) -> dict:
    home.mkdir(parents=True, exist_ok=True)
    return {"PATH": os.environ["PATH"], "HOME": str(home), "LANG": "C.UTF-8", "BELLA_SESSION_START_UTC":
            "2026-11-02T09:46:00Z", "BELLA_SESSION_HOURS": "1000", "BELLA_VENV_ROOT": str(lib.venv_root(home.parent))}


def test_run_sh_image_interpreter_refusal_names_its_reason(tmp_path):
    """run.sh: a real run whose recorded image interpreter does not exist exits 5 at the image check, the first
    thing a real run does; the cell line names it."""
    copy = lib.copy_bundle(tmp_path / "bella")
    toml = copy / "image.toml"
    text = toml.read_text()
    assert text.count('\npython = ""\n') == 1
    toml.write_text(text.replace('\npython = ""\n', '\npython = "/nonexistent/bella-image/python3"\n'))
    r = launch_cli(copy / "launch.py", ["lora", "--assistant-disabled-confirmed"], base_env(tmp_path / "home"))
    assert r.returncode == 5, r.stdout + r.stderr
    assert "(refuse:image-missing)" in r.stdout
    lines = cell_lines(r.stdout)
    assert lines[-2] == "launch: exit 5 at run.sh: image interpreter: missing", lines
    assert lines[-1].startswith("launch: exit 5; session time left ")


def test_session_setup_refusal_names_its_reason(tmp_path):
    """session_setup.sh: a node /tmp with less free space than it needs exits 2 before anything is built."""
    env = {**base_env(tmp_path / "home"), "CLARA_TMP_MIN_FREE_KB": str(10 ** 15)}
    r = launch_cli(BELLA / "launch.py", ["lora", "--setup", "--dry-run", "--assistant-disabled-confirmed"], env)
    assert r.returncode == 2, r.stdout + r.stderr
    lines = cell_lines(r.stdout)
    assert lines[-2] == ("launch: exit 2 at session_setup: not enough free space for pip's temp files beside the "
                         "session venv (node /tmp is capped at 4 GB)"), lines
    assert not lib.session_venv(lib.venv_root(tmp_path)).joinpath("bin", "python").exists()


def test_terminal_refusal_names_its_reason(tmp_path):
    """--terminal refused (here, not a terminal on stdin): the refusal on stderr, then the exit line like any other."""
    r = launch_cli(BELLA / "launch.py", ["lora", "--terminal", "--dry-run"], base_env(tmp_path / "home"))
    assert r.returncode == 5 and "--terminal needs a terminal" in r.stderr, r.stdout + r.stderr
    assert cell_lines(r.stdout)[-2] == "launch: exit 5 at env: " + heartbeat.EXIT_REASONS["terminal"][1]
    assert not hasattr(launch, "NO_EXIT_LINE")


def test_launch_own_refusal_names_its_reason(tmp_path):
    """launch.py: an inherited BASH_ENV is refused before run.sh starts."""
    env = {**base_env(tmp_path / "home"), "BASH_ENV": "/dev/null"}
    r = launch_cli(BELLA / "launch.py", ["lora", "--dry-run", "--assistant-disabled-confirmed"], env)
    assert r.returncode == 3, r.stdout + r.stderr
    assert cell_lines(r.stdout)[-2] == ("launch: exit 3 at env: BASH_ENV, ENV, LD_PRELOAD or another inherited "
                                        "variable is set")


@pytest.fixture
def fresh_run(monkeypatch):
    monkeypatch.setitem(launch._RUN, "tag", None)
    monkeypatch.setitem(launch._RUN, "phase", "run.sh")
    launch._RUN["tail"].clear()
    yield
    launch._RUN["tail"].clear()


def test_node_check_refusal_names_its_reason(tmp_path, fresh_run, subreaper):
    """node_check.py, as run.sh runs it on a real run, against a session lib that does not exist: exit 5, and the
    relay keeps its tag."""
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"}
    rc = launch.relay([sys.executable, "-B", str(BELLA / "node_check.py"), "--target", str(tmp_path / "nolib"),
                       "--no-record"], env=env)
    assert rc == 5 and launch._RUN["tag"] in {"node-python", "node-torch", "node-venv", "node-packages",
                                              "node-image"}, launch._RUN["tag"]
    line = launch.exit_line(rc, "run.sh", launch._RUN["tag"])
    assert line.startswith("launch: exit 5 at run.sh: node_check: ") and heartbeat.PROGRESS_RE.fullmatch(line)
    assert any("node: refusing to run (fail closed) (refuse:" in ln for ln in launch._RUN["tail"])


def test_precheck_refusal_names_its_reason(tmp_path, fresh_run, subreaper):
    """jobs/precheck.py with the job's own config and no token in the environment: exit 5 before any hub call."""
    # No offline variable: precheck refuses one itself (hub-env); without a token it never asks the hub anyway.
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"}
    rc = launch.relay([sys.executable, "-B", str(BELLA / "jobs" / "precheck.py"), "--config",
                       str(BELLA / "jobs" / "lora-gemma-2-2b-dolly.toml")], env=env)
    assert rc == 5 and launch._RUN["tag"] == "token-missing", (rc, list(launch._RUN["tail"]))
    assert launch.exit_line(rc, "run.sh", launch._RUN["tag"]) == \
        "launch: exit 5 at run.sh: precheck: the HF token variable is not set"


def test_lora_refusals_are_enumerated_and_a_bare_quoted_word_is_no_tag():
    """lora.py's codes come from a tuple unpack and its signal exit goes through finish(): both are enumerated, and a
    quoted file name that happens to spell a tag ("crash.txt.age") does not tag the exit after it."""
    tree = ast.parse("A, B = 5, 143\nC = 2\nD, E = 1\n")
    assert _consts(tree) == {"A": 5, "B": 143, "C": 2}
    codes = {code for _, _, _, code in python_exits("lora.py")}
    assert {1, 2, 5, 8, 143} <= codes and 75 not in codes, codes
    assert tags_in('vault.write_text("crash.txt.age", x)') == set()
    launch_codes = {(code, text) for _, _, text, code in python_exits("launch.py")}
    assert (5, 'return refuse("terminal", BLOB_EXIT)') in launch_codes
    assert (2, 'return 0 if argv[:1] in (["-h"], ["--help"]) else refuse("launch-usage", 2)') in launch_codes
    assert tags_in('say("lora: crashed (refuse:lora-crash)")') == {"lora-crash"}


SHIPPED = BELLA / "jobs" / "lora-gemma-2-2b-dolly.toml"
# The one stub: jobs/precheck.py asks the hub (network) before a real run; everything else runs as run.sh starts it.
NO_HUB = ("import sys; sys.dont_write_bytecode = True; sys.path[:0] = [{bella!r}, {bella!r} + '/jobs']; "
          "import precheck; precheck.check = lambda *a, **k: (0, 'precheck: stubbed, no network in tests'); "
          "import lora; sys.exit(lora.main(sys.argv[1:]))")


@pytest.fixture(scope="module")
def lora_killed(tmp_path_factory):
    """Job keys, and a dry run of the shipped config over 2 steps that SIGTERMs itself after step 1: lora's halt()
    writes the step-1 checkpoint and the run record, then exits 143. Each case below starts from a copy."""
    shm = lib.new_shm()
    root = tmp_path_factory.mktemp("lora-exits")
    keys = lib.make_keys(root / "run", shm)
    out = root / "killed"
    launch._RUN["tail"].clear()
    # Module-scoped, so it cannot take the function-scoped `subreaper` fixture: hold the flag around its one relay.
    prev, before = launch.hold_subreaper()
    launch.set_subreaper(1)
    try:
        rc = launch.relay([sys.executable, "-B", str(BELLA / "lora.py"), "--config", str(SHIPPED), "--dry-run",
                           "--out", str(out), "--dry-steps", "2", "--kill-at-step", "1", "--upload-wait", "5"],
                          env=lib.make_env(keys))
    finally:
        launch.release_subreaper(prev, before)
    yield keys, out, rc, launch._RUN["tag"], list(launch._RUN["tail"])
    shutil.rmtree(shm, ignore_errors=True)


def _lora_case(case: str, keys, killed: Path, tmp: Path) -> tuple[list[str], dict]:
    """The command and environment that drive lora.py into `case`'s exit, from a copy of the killed run."""
    out = tmp / "out"
    shutil.copytree(killed, out)
    env = lib.make_env(keys)
    dry = [sys.executable, "-B", str(BELLA / "lora.py"), "--config", str(SHIPPED), "--dry-run", "--out", str(out),
           "--upload-wait", "5"]
    if case == "config":
        bad = tmp / "bad.toml"
        bad.write_text("[job\n")
        return [*dry[:4], str(bad), *dry[5:]], env
    if case == "token":
        return [*dry, "--dry-steps", "2"], {**env, "HF_TOKEN": "has a space"}
    if case == "record-fingerprint":
        return [*dry, "--dry-steps", "4"], env
    if case == "checkpoint-fingerprint":
        # The record claims the 4-step config, so it loads; the step-1 checkpoint inside was written under 2 steps.
        import lora

        rec = json.loads(keys.decrypt(out / "record.json.age"))
        rec["fingerprint"] = lora.fingerprint(lora.load_config(SHIPPED), True, 4)
        keys.vault(out).write_text("record.json.age", json.dumps(rec))
        return [*dry, "--dry-steps", "4"], env
    if case == "crash":
        data = tmp / "data.jsonl"
        data.write_text("{not json\n")
        return [*dry, "--dry-steps", "2", "--dry-data", str(data)], env
    if case == "bound-key":
        # A real run: a stage token issued as run.sh issues it, the hub precheck stubbed. The shipped config binds
        # its job to keys/jobs/<job>.recipient; this run's job key is a throwaway, so it is not that recipient.
        import gate

        env = {k: v for k, v in env.items() if k not in ("BELLA_DRY_RUN", "BELLA_RECIPIENT_FILE")}
        os.environ["BELLA_SHM_ROOT"], os.environ["BELLA_JOB"] = env["BELLA_SHM_ROOT"], env["BELLA_JOB"]
        try:
            from crypto import job_dir

            env["BELLA_STAGE_TOKEN"] = str(gate.issue_token(job_dir()))
        finally:
            del os.environ["BELLA_SHM_ROOT"], os.environ["BELLA_JOB"]
        return [sys.executable, "-B", "-c", NO_HUB.format(bella=str(BELLA)), "--config", str(SHIPPED),
                "--out", str(out), "--upload-wait", "5"], env
    raise AssertionError(case)


# Every nonzero exit of lora.py: (case, exit, tag). 143 is the module fixture's own run.
LORA_EXITS = [("config", 2, "lora-config"), ("token", 5, "lora-token"), ("bound-key", 8, "lora-bound-key"),
              ("record-fingerprint", 2, "lora-fingerprint"), ("checkpoint-fingerprint", 2, "lora-fingerprint"),
              ("crash", 1, "lora-crash"), ("halt", 143, "stopped")]


@pytest.mark.parametrize("case,code,tag", LORA_EXITS, ids=[c for c, _, _ in LORA_EXITS])
def test_lora_exit_table(case, code, tag, lora_killed, tmp_path, fresh_run, subreaper, capsys):
    """Each nonzero exit of lora.py, triggered for real (the hub precheck is the one stub): the (refuse:TAG) is on its
    last stderr line, and launch.py's cell line for that exit of run.sh names the registry reason."""
    keys, killed, rc, got_tag, tail = lora_killed
    if case != "halt":
        cmd, env = _lora_case(case, keys, killed, tmp_path)
        rc = launch.relay(cmd, env=env)
        got_tag, tail = launch._RUN["tag"], list(launch._RUN["tail"])
    assert rc == code and got_tag == tag, (rc, got_tag, tail)
    assert tail and tail[-1].endswith(f"(refuse:{tag})"), tail
    assert heartbeat.EXIT_REASONS[tag][0] == code
    launch._RUN.update(tag=got_tag, phase="run.sh")
    launch._RUN["tail"].clear()
    launch._RUN["tail"].extend(tail)
    capsys.readouterr()
    launch._last(rc)
    shown = capsys.readouterr().out.splitlines()
    assert shown[-2] == f"launch: exit {code} at run.sh: {heartbeat.EXIT_REASONS[tag][1]}", shown
    assert shown[-1].startswith(f"launch: exit {code}; session time left "), shown


class FakeLog:
    """The panel as say() sees it: everything that is not a progress line."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def add(self, line: str) -> None:
        self.lines.append(line)

    def flush(self) -> None:
        pass


def test_in_a_kernel_the_exit_line_is_followed_by_the_redacted_log_block(monkeypatch, capsys, fresh_run, subreaper):
    """E1: in a kernel, the exit line, then the last LOG_TAIL stderr lines as `launch: log:` lines (stdout lines and
    progress lines are not in it), a secret-pattern hit withheld, non-ASCII replaced, long lines cut; then the session
    line. The whole cell passes heartbeat.cell_problem and preflight's text checks."""
    import preflight

    import base64

    from pyrage import x25519

    tok = "hf" + "_" + "Zq8" * 12
    age = str(x25519.Identity.generate())  # a fresh throwaway identity, never a real key
    blob_text = base64.b64encode(b'{"hf' + b'_token": "x", "job_key": "y"}').decode()  # redact() does not know it
    # Shorter than redact()'s patterns: only the secret scan sees them.
    hf_part, age_part = "hf" + "_Zq8", "AGE-SECRET" + "-KEY-"
    log = FakeLog()
    child = ("echo 'run: on stdout, not in the block'; for i in $(seq 1 25); do echo \"run: noise $i\" >&2; done; "
             f"echo 'run: token {tok}' >&2; echo 'run: key {age}' >&2; echo 'run: token part {hf_part}' >&2; "
             f"echo 'run: key part {age_part}' >&2; echo 'run: blob {blob_text}' >&2; echo 'run: café ½' >&2; "
             "printf 'run: %0400d\\n' 0 >&2; "
             "echo 'run: no session venv at /x; run session_setup.sh (refuse:venv-missing)' >&2; exit 5")

    def fake_main(argv, pasted=None):
        launch._RUN["phase"] = "run.sh"
        return launch.relay(["/bin/bash", "-c", child])

    monkeypatch.setattr(launch, "_main", fake_main)
    monkeypatch.setattr(launch, "_LOG", [log])
    assert launch._main_lined(["lora"], True) == 5
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "launch: exit 5 at run.sh: no session venv (session_setup.sh did not build it)", out
    block = out[1:-1]
    # The last LOG_TAIL stderr lines. The tail is scanned unredacted (a key split across lines may have a half redact()
    # masks), so a whole token or identity is withheld with the lines that could continue it (an hf_ token has no fixed
    # length) rather than shown as [REDACTED]: five lines in a row stand as one counted marker, then the rest.
    assert len(block) == heartbeat.LOG_TAIL - 4 and out[-1].startswith("launch: exit 5; session time left ")
    assert block[-4] == "launch: log: [5 lines withheld: secret pattern]", block[-4]
    assert block[-3:] == ["launch: log: run: caf? ?",
                          ("launch: log: run: " + "0" * 400)[:heartbeat.LOG_MAX],
                          "launch: log: run: no session venv at /x; run session_setup.sh (refuse:venv-missing)"]
    assert block[0] == "launch: log: run: noise 14" and not any("stdout" in ln for ln in block)
    text = "\n".join(out)
    assert heartbeat.cell_problem(out) is None and tok not in text and age not in text and age.lower() not in text
    assert hf_part not in text and age_part not in text.upper() and blob_text[:12] not in text
    assert not any(preflight.text_hazard(ln) for ln in out)
    assert "run: on stdout, not in the block" in log.lines  # the panel log still gets every line


def test_outside_a_kernel_there_is_no_log_block(monkeypatch, capsys, fresh_run, subreaper):
    monkeypatch.setattr(launch, "_main", lambda argv, pasted=None: launch.relay(["/bin/bash", "-c",
                                                                                "echo 'x y' >&2; exit 5"]))
    monkeypatch.setattr(launch, "_LOG", [])
    assert launch._main_lined(["lora"], True) == 5
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2] == launch.exit_line(5, "run.sh", None) and lines[-3] == "x y"
    assert not any(ln.startswith(heartbeat.LOG_PREFIX) for ln in lines)


@pytest.mark.parametrize("rc", [0, 75])
def test_no_exit_line_on_0_or_75(monkeypatch, capsys, fresh_run, rc):
    monkeypatch.setattr(launch, "_main", lambda argv, pasted=None: rc)
    monkeypatch.setattr(launch, "_LOG", [FakeLog()])
    launch._RUN["tail"].append("run: something")
    assert launch._main_lined(["lora"], True) == rc
    [line] = capsys.readouterr().out.splitlines()
    assert line.startswith(f"launch: exit {rc}; ")


def test_a_shell_exit_preceded_by_an_unknown_or_stale_tag_is_untagged(fresh_run, subreaper):
    rc = launch.relay(["/bin/bash", "-c", "echo 'x (refuse:not-a-tag)' >&2; exit 5"])
    assert rc == 5 and launch._RUN["tag"] is None
    rc = launch.relay(["/bin/bash", "-c", "echo 'x (refuse:usage)' >&2; exit 5"])  # usage is exit 2
    assert launch.exit_line(rc, "run.sh", launch._RUN["tag"]).startswith(
        f"launch: exit 5 at run.sh: {heartbeat.UNTAGGED}; exit row: | 5 |")
    assert shutil.which("bash")


def _split_keys() -> tuple[str, str]:
    import secrets
    import string

    bech32, alnum = "qpzry9x8gf2tvdw0s3jn54khce6mua7l", string.ascii_letters + string.digits
    age = "AGE-SECRET-" + "KEY-1" + "".join(secrets.choice(bech32) for _ in range(58)).upper()
    gh = "gh" + "p_" + "".join(secrets.choice(alnum) for _ in range(36))
    return age, gh


def test_a_key_split_across_two_stderr_lines_is_withheld_from_the_log_block(monkeypatch, capsys, fresh_run, subreaper):
    """Review 2026-11-03: log_line scans one line at a time, so a key whose halves arrive as two relayed stderr lines
    (the contract suite's -q output through heartbeat.run_with_heartbeat) reached the cell in two clean lines. The
    block is also scanned across lines; every line in a cross-line hit is withheld, its neighbours are not, and each
    run of withheld lines stands as one counted marker, so the exit line and the gate's line naming the test stay."""
    age, gh = _split_keys()
    log = FakeLog()
    fail = "gate: FAIL tests/test_stub.py::test_age (output withheld: secret pattern)"
    child = ("echo 'run: before' >&2; printf 'E   %s\\n' \"$H1\" >&2; printf '%s\\n' \"$H2\" >&2; "
             "echo 'run: between' >&2; printf '%s\\n' \"$G1\" \"$G2\" >&2; "
             f"echo '{fail}' >&2; echo 'run: after (refuse:contract-suite)' >&2; exit 3")
    env = os.environ | {"H1": age[:30], "H2": age[30:], "G1": gh[:2], "G2": gh[2:]}

    def fake_main(argv, pasted=None):
        launch._RUN["phase"] = "run.sh"
        return launch.relay(["/bin/bash", "-c", child], env=env)

    monkeypatch.setattr(launch, "_main", fake_main)
    monkeypatch.setattr(launch, "_LOG", [log])
    assert launch._main_lined(["lora"], True) == 3
    out = capsys.readouterr().out.splitlines()
    assert out[0] == launch.exit_line(3, "run.sh", "contract-suite"), out[0]
    block = out[1:-1]
    w = heartbeat.LOG_PREFIX + "[2 lines withheld: secret pattern]"
    assert block == [heartbeat.LOG_PREFIX + "run: before", w, heartbeat.LOG_PREFIX + "run: between", w,
                     heartbeat.LOG_PREFIX + fail, heartbeat.LOG_PREFIX + "run: after (refuse:contract-suite)"], block
    low = "\n".join(out).lower()
    leaked = [k[:4] for k in (age, gh) if any(k[i:i + 12].lower() in low for i in range(len(k) - 11))]
    assert leaked == [] and heartbeat.cell_problem(out) is None


def test_a_relayed_progress_line_that_trips_the_scan_goes_to_the_panel_not_the_cell(monkeypatch, capsys, fresh_run, subreaper):
    """A relayed line that fullmatches PROGRESS_RE was printed to the cell unscanned: `hb NAME job=JOB t=Ns` takes any
    [\\w.-] run as NAME, and redact() does not know a GitHub token."""
    _, gh = _split_keys()
    log = FakeLog()
    env = os.environ | {"G": gh}

    def fake_main(argv, pasted=None):
        launch._RUN["phase"] = "run.sh"
        return launch.relay(["/bin/bash", "-c", "echo 'hb lora job=j1 t=5s'; echo \"hb $G job=j1 t=6s\"; exit 5"],
                            env=env)

    monkeypatch.setattr(launch, "_main", fake_main)
    monkeypatch.setattr(launch, "_LOG", [log])
    assert launch._main_lined(["lora"], True) == 5
    out = capsys.readouterr().out
    assert "hb lora job=j1 t=5s" in out.splitlines() and gh not in out


def test_a_key_split_after_redacts_minimum_is_withheld_from_the_log_block(monkeypatch, capsys, fresh_run, subreaper):
    """Review 2026-11-04: redact() masks a key once 20 characters of it sit on one line, so with the redacted tail the
    first half became `[REDACTED]`, no cross-line match remained, and the second half was shown. The tail keeps the
    relayed text as it came, and the block is scanned on it as well."""
    age, _ = _split_keys()
    hf = "hf" + "_" + "a1" * 20
    log = FakeLog()
    child = "printf 'E   %s\\n' \"$H1\" >&2; printf '%s\\n' \"$H2\" >&2; echo 'run: between' >&2; " \
            "printf '%s\\n' \"$F1\" \"$F2\" >&2; echo '- after (refuse:contract-suite)' >&2; exit 3"
    env = os.environ | {"H1": age[:36], "H2": age[36:], "F1": hf[:27], "F2": hf[27:]}

    def fake_main(argv, pasted=None):
        launch._RUN["phase"] = "run.sh"
        return launch.relay(["/bin/bash", "-c", child], env=env)

    monkeypatch.setattr(launch, "_main", fake_main)
    monkeypatch.setattr(launch, "_LOG", [log])
    assert launch._main_lined(["lora"], True) == 3
    out = capsys.readouterr().out.splitlines()
    w = heartbeat.LOG_PREFIX + "[2 lines withheld: secret pattern]"
    assert out[1:-1] == [w, heartbeat.LOG_PREFIX + "run: between", w,
                         heartbeat.LOG_PREFIX + "- after (refuse:contract-suite)"], out
    low = "\n".join(out).lower()
    assert age[36:].lower() not in low and hf[27:] not in low
