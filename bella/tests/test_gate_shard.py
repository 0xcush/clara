"""gate_shard runs the contract suite the way gate.run does, and fails what the node would fail.

No nested run of the real suite: the probe is one tiny contract file in a throwaway bella tree.
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

import gate

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "gate_shard.py"
sys.path.insert(0, str(ROOT / "tools"))
import gate_shard  # noqa: E402

PASS = """\
import os

import pytest

pytestmark = pytest.mark.contract


def test_probe():
    bad = [k for k in os.environ if k in {"VIRTUAL_ENV", "PYTHONPATH"} or k.startswith("HARNESS_")]
    assert bad == [], bad
    tmp = os.environ["TMPDIR"]
    assert tmp.startswith(("/run/user/", "/dev/shm/")) and len(tmp) <= 40, tmp
    assert os.environ["CLARA_TMP"] == tmp
    assert "BELLA_TEST_TIME_SCALE" in os.environ
"""

SKIP = """\
import pytest

pytestmark = pytest.mark.contract


def test_probe():
    pytest.skip("plain skip")
"""

XFAIL = """\
import pytest

pytestmark = pytest.mark.contract


@pytest.mark.xfail
def test_probe():
    assert False
"""

XPASS = """\
import pytest

pytestmark = pytest.mark.contract


@pytest.mark.xfail
def test_probe():
    assert True
"""


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.append(node.module)
    return out


def copy_gate(src: Path, dest: Path) -> None:
    """gate.py and the local modules it imports, so the probe is a bella tree."""
    queue = ["gate"]
    seen = set()
    while queue:
        top = queue.pop().split(".", 1)[0]
        if top in seen or top in sys.stdlib_module_names or top == "tests":
            continue
        file = src / f"{top}.py"
        pkg = src / top
        if file.is_file():
            paths = [file]
        elif pkg.is_dir():
            paths = [p for p in pkg.rglob("*.py") if "__pycache__" not in p.parts and ".venv" not in p.parts]
        else:
            continue
        seen.add(top)
        for path in paths:
            target = dest / path.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            queue.extend(_imports(path))


def _probe(tmp_path: Path, source: str) -> subprocess.CompletedProcess:
    bella = tmp_path / "bella"
    bella.mkdir()
    copy_gate(ROOT, bella)
    (bella / "RUN_CONTRACT.md").write_text("# probe\n")
    (bella / "tests").mkdir()
    (bella / "tests" / "test_probe.py").write_text(source)
    return subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), "--bella", str(bella), "run", "1", "1"],
                          capture_output=True, text=True, timeout=360, cwd=tmp_path)


def test_cover_10_puts_every_contract_file_in_one_shard():
    r = subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), "cover", "10"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "gate_shard: every contract file in exactly one shard" in r.stdout


def test_run_argv_is_pytest_cmd_with_only_the_tests_dir_replaced():
    xml, base = Path("/dev/shm/gate.xml"), Path("/dev/shm/pytest")
    files = [str(ROOT / "tests" / "test_crypto.py"), str(ROOT / "tests" / "test_sealed.py")]
    got = gate_shard.pytest_argv(ROOT, xml, base, files)
    cmd = gate.pytest_cmd(ROOT, xml, base)
    assert got == [*cmd[:-1], *files]


def test_suite_env_is_gate_env_plus_tmpdir_clara_tmp_and_the_time_scale(monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", "/opt/venv")
    monkeypatch.setenv("PYTHONPATH", "/tmp/harness")
    monkeypatch.setenv("HARNESS_ROLE", "worker")
    monkeypatch.setenv("HARNESS_TASK", "gate-shard")
    tmp = Path("/dev/shm/bgs-abcdefgh/tmp")
    env = gate_shard.suite_env(tmp, 1.5)
    assert set(env) == set(gate.gate_env()) | {"TMPDIR", "CLARA_TMP", gate.TIME_SCALE_ENV}
    assert env["TMPDIR"] == env["CLARA_TMP"] == str(tmp)
    assert env[gate.TIME_SCALE_ENV] == "1.50"
    assert "VIRTUAL_ENV" not in env and "PYTHONPATH" not in env
    assert not any(k.startswith("HARNESS_") for k in env)


def test_scale_takes_the_larger_of_calibration_and_the_inherited_value():
    assert gate_shard.applied_scale(1.67, 1.67, None) == 1.0
    assert gate_shard.applied_scale(1.67, 1.67, "2.5") == 2.5
    assert gate_shard.applied_scale(1.67, 1.67, "9") == 4.0
    assert gate_shard.applied_scale(8.0, 1.67, "2") == 4.0
    assert gate_shard.applied_scale(1.67, 1.67, "nope") == 1.0


def test_refuses_a_bad_shard_and_a_long_tmpdir():
    assert gate_shard.main(["run", "0", "10"]) == 2
    assert gate_shard.main(["run", "11", "10"]) == 2
    assert gate_shard.main(["run", "100", "100"]) == 2
    long = Path("/dev/shm") / ("bgs-" + "x" * 30) / "tmp"
    assert gate_shard.tmp_refused(long)
    assert not gate_shard.tmp_refused(Path("/dev/shm/bgs-abcdefgh/tmp"))


def test_scratch_is_a_tmpfs_outside_dev():
    """bwrap's `--dev /dev` hides /dev/shm, so the bwrap tests need their tmp_path elsewhere."""
    assert gate_shard.SCRATCH_ROOTS[0] == Path(f"/run/user/{os.getuid()}")
    root = gate_shard.scratch_root()
    assert root is not None
    assert gate_shard._fstype(root) == "tmpfs"
    if root == gate_shard.SCRATCH_ROOTS[0]:
        assert not str(root.resolve()).startswith("/dev/")


def test_remove_scratch_touches_only_its_own_dirs(tmp_path):
    victim = tmp_path / "bgs-keep"
    victim.mkdir()
    gate_shard._remove_scratch(victim)
    assert victim.is_dir()
    root = gate_shard.scratch_root()
    mine = Path(tempfile.mkdtemp(prefix=gate_shard.SCRATCH_PREFIX, dir=root))
    other = Path(tempfile.mkdtemp(prefix="other-", dir=root))
    try:
        gate_shard._remove_scratch(other)
        assert other.is_dir()
        gate_shard._remove_scratch(mine)
        assert not mine.exists()
    finally:
        shutil.rmtree(other, ignore_errors=True)
        shutil.rmtree(mine, ignore_errors=True)


@pytest.mark.parametrize("source,ok", [(PASS, True), (SKIP, False), (XFAIL, False), (XPASS, False)])
def test_probe_run_fails_a_skip_an_xfail_and_an_xpass(tmp_path, source, ok):
    assert (ROOT / "gate.py").is_file()
    r = _probe(tmp_path, source)
    text = r.stdout + r.stderr
    assert (tmp_path / "bella" / "gate.py").is_file()
    assert (tmp_path / "bella" / "crypto.py").is_file()
    assert (tmp_path / "bella" / "keys" / "blob.py").is_file()
    if ok:
        assert r.returncode == 0, text
        assert "gate_shard: shard 1 of 1 passed" in r.stdout
    else:
        assert r.returncode != 0, text
        assert "gate_shard: shard 1 of 1 failed" in r.stdout
