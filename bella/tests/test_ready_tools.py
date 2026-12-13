"""tools/ready.sh and tools/bundle_recipient.py, offline: bundles and git repos are built in tmp at test time, the
recipients are throwaway public keys, and rehearse.sh is a stub committed at COMMIT, so a pass proves ready.sh ran
the commit's copy and not the working tree's."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest
from pyrage import x25519

import bella_testlib as lib

TOOLS = lib.BELLA / "tools"
JOB = "lora-test-job"
REL = f"keys/jobs/{JOB}.recipient"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def recipient() -> str:
    return str(x25519.Identity.generate().to_public())


def make_bundle(path: Path, files: dict[str, bytes], listed: dict[str, bytes] | None = None, mtime: int = 0) -> Path:
    """A tarball shaped like manifest.write_bundle's: bella/ prefix, BUNDLE.json listing `listed` (default: files)."""
    listed = files if listed is None else listed
    info = {"commit": COMMIT, "dirty": False, "bundle_sha256": "0" * 64,
            "files": [{"path": p, "size": len(d), "sha256": hashlib.sha256(d).hexdigest()}
                      for p, d in sorted(listed.items())]}
    payload = {**files, "BUNDLE.json": (json.dumps(info, indent=1) + "\n").encode()}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for rel, data in sorted(payload.items()):
            ti = tarfile.TarInfo(f"bella/{rel}")
            ti.size, ti.mtime, ti.mode = len(data), 1_700_000_000, 0o644
            tar.addfile(ti, io.BytesIO(data))
    with open(path, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=mtime, filename="") as gz:
        gz.write(buf.getvalue())
    return path


def run_br(tgz: Path, job: str = JOB) -> subprocess.CompletedProcess:
    return subprocess.run(["python3", "-I", str(TOOLS / "bundle_recipient.py"), str(tgz), job],
                          capture_output=True, text=True, timeout=lib.T(60))


def assert_miss(r: subprocess.CompletedProcess, what: str) -> None:
    assert r.returncode == 1, r.stdout + r.stderr
    assert r.stdout.startswith("MISS: ") and what in r.stdout, r.stdout
    assert "Traceback" not in r.stdout + r.stderr


def test_bundle_recipient_good_bundle(tmp_path):
    rec = recipient()
    raw = (rec + "\n").encode()
    r = run_br(make_bundle(tmp_path / "b.tar.gz", {REL: raw, "run.sh": b"#!/bin/sh\n"}))
    assert r.returncode == 0, r.stdout + r.stderr
    kid = hashlib.sha256(rec.encode("ascii")).hexdigest()[:16]
    assert r.stdout.splitlines() == [
        f"bundle commit {COMMIT}",
        f"recipient {rec}",
        f"key id {kid}",
        f"file sha256 {hashlib.sha256(raw).hexdigest()} (listed in BUNDLE.json)",
    ]


def test_bundle_recipient_checks_bech32_and_key_id(tmp_path):
    import sys
    sys.path.insert(0, str(TOOLS))
    import bundle_recipient

    rec = recipient()
    assert bundle_recipient.is_recipient(rec)
    assert not bundle_recipient.is_recipient(rec[:-1] + ("q" if rec[-1] != "q" else "p"))
    assert not bundle_recipient.is_recipient(str(x25519.Identity.generate()).lower())
    assert bundle_recipient.key_id(rec) == hashlib.sha256(rec.encode()).hexdigest()[:16]


def test_bundle_recipient_miss_absent(tmp_path):
    assert_miss(run_br(make_bundle(tmp_path / "b.tar.gz", {"run.sh": b"x\n"})), f"{REL} is not in the bundle")


def test_bundle_recipient_miss_unlisted(tmp_path):
    raw = (recipient() + "\n").encode()
    r = run_br(make_bundle(tmp_path / "b.tar.gz", {REL: raw, "run.sh": b"x\n"}, listed={"run.sh": b"x\n"}))
    assert_miss(r, "listed 0 times in BUNDLE.json")


def test_bundle_recipient_miss_sha_mismatch(tmp_path):
    raw = (recipient() + "\n").encode()
    r = run_br(make_bundle(tmp_path / "b.tar.gz", {REL: raw}, listed={REL: (recipient() + "\n").encode()}))
    assert_miss(r, "differs from BUNDLE.json")


def test_bundle_recipient_miss_two_lines(tmp_path):
    raw = (recipient() + "\n" + recipient() + "\n").encode()
    assert_miss(run_br(make_bundle(tmp_path / "b.tar.gz", {REL: raw})), "not exactly one age recipient line")


def test_bundle_recipient_miss_not_a_recipient(tmp_path):
    rec = recipient()
    for raw in [(rec[:-1] + ("q" if rec[-1] != "q" else "p") + "\n").encode(), b"PLACEHOLDER\n", b"",
                (" " + rec + "\n").encode()]:
        assert_miss(run_br(make_bundle(tmp_path / "b.tar.gz", {REL: raw})), "not exactly one age recipient line")


def test_bundle_recipient_miss_not_a_tarball(tmp_path):
    bad = tmp_path / "b.tar.gz"
    bad.write_bytes(b"not gzip")
    assert_miss(run_br(bad), "cannot read")


# ready.sh against a tmp repo.

STUB = """#!/usr/bin/env bash
# Stub rehearse.sh committed at COMMIT: COMMIT OUTDIR [--second TARBALL].
set -eu
here="$(dirname -- "$(realpath -e -- "$0")")"
out="$2"
rm -rf -- "$out"; mkdir -p -- "$out"
if [ "${3:-}" = --second ]; then cp -- "$here/fixture-2.tar.gz" "$out/a.tar.gz"; else cp -- "$here/fixture-1.tar.gz" "$out/a.tar.gz"; fi
echo "stub rehearse from commit"
echo "lora: resumed from step 150"
echo "REHEARSAL: @VERDICT@"
[ @VERDICT@ = PASS ]
"""

TOML = """[job]
name = "{job}"
allowed_models = ["google/gemma-2-2b"]
bound_recipient = true

[model]
id = "google/gemma-2-2b"
"""


def git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    r = subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                        "-c", "commit.gpgsign=false", *args], capture_output=True, text=True, env=env, check=True)
    return r.stdout.strip()


OPERATOR_REL = "bella/keys/recipient.txt"


# A stand-in for uv on PATH: records its working directory and arguments, and runs nothing but a look at the kernel
# test file it was pointed at (relative to its working directory: the tool worktree of COMMIT).
FAKE_UV = """#!/usr/bin/env bash
printf '%s\\n' "$PWD" "$@" > "$FAKE_UV_LOG"
f=bella/tests/test_launcher_kernel.py
[ -f "$f" ] || { echo "ERROR: file not found: $f"; exit 4; }
head -1 "$f"
case "${FAKE_UV_MODE:-pass}" in
  pass) echo "2 passed in 0.01s" ;;
  warn) echo "2 passed, 1 warning in 0.01s" ;;
  fail) echo "1 failed, 1 passed in 0.01s"; exit 1 ;;
  skip) echo "1 passed, 1 skipped in 0.01s" ;;
  silent) ;;
esac
"""
KERNEL_STUB = "# stub kernel test from commit\n"


def make_repo(tmp_path: Path, verdict: str = "PASS", differ: bool = False, record: bool = True,
              operator: int = 1, kernel: bool = True) -> tuple[Path, str]:
    """A repo whose COMMIT holds the stub rehearse.sh, the real bundle_recipient.py, two fixture cuts, the job
    files, unless kernel is False a stub tests/test_launcher_kernel.py and, unless operator is 0, a operator recipient.txt with
    `operator` fresh public recipient lines under a comment; HEAD is a later commit that deletes the stubs and
    bundle_recipient.py from the working tree."""
    repo = tmp_path / "repo"
    t = repo / "bella" / "tools"
    t.mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    rec = recipient()
    raw = (rec + "\n").encode()
    files = {REL: raw, "run.sh": b"#!/bin/sh\n"}
    make_bundle(t / "fixture-1.tar.gz", files)
    make_bundle(t / "fixture-2.tar.gz", files, mtime=1 if differ else 0)
    (t / "rehearse.sh").write_text(STUB.replace("@VERDICT@", verdict))
    shutil.copy(TOOLS / "bundle_recipient.py", t / "bundle_recipient.py")
    shutil.copy(TOOLS / "ready.sh", t / "ready.sh")
    (repo / "bella" / "jobs").mkdir()
    (repo / "bella" / "jobs" / f"{JOB}.toml").write_text(TOML.format(job=JOB))
    if kernel:
        (repo / "bella" / "tests").mkdir()
        (repo / "bella" / "tests" / "test_launcher_kernel.py").write_text(KERNEL_STUB)
    (repo / "bella" / "keys" / "jobs").mkdir(parents=True)
    if record:
        (repo / "bella" / REL).write_bytes(raw)
    if operator:
        lines = "".join(f"{recipient()}\n" for _ in range(operator))
        (repo / OPERATOR_REL).write_text(f"# the operator host age recipient (test fixture, public)\n{lines}")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "commit under test")
    commit = git(repo, "rev-parse", "HEAD")
    git(repo, "rm", "-q", "bella/tools/rehearse.sh", "bella/tools/bundle_recipient.py",
        *(["bella/tests/test_launcher_kernel.py"] if kernel else []))
    git(repo, "commit", "-q", "-m", "later commit without the tools")
    assert not (t / "rehearse.sh").exists() and not (t / "bundle_recipient.py").exists()
    assert not (repo / "bella" / "tests" / "test_launcher_kernel.py").exists()
    return repo, commit


def run_ready(repo: Path, commit: str, home: Path, uv_mode: str = "pass") -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["HOME"] = str(home)
    fake = home.parent / "fakebin"
    fake.mkdir(exist_ok=True)
    (fake / "uv").write_text(FAKE_UV)
    (fake / "uv").chmod(0o755)
    env.update(PATH=f"{fake}:{env['PATH']}", FAKE_UV_LOG=str(home.parent / "uv.log"), FAKE_UV_MODE=uv_mode)
    return subprocess.run(["bash", str(repo / "bella" / "tools" / "ready.sh"), JOB, commit], capture_output=True,
                          text=True, env=env, timeout=lib.T(120))


def worktrees(repo: Path) -> list[str]:
    return [ln for ln in git(repo, "worktree", "list", "--porcelain").splitlines() if ln.startswith("worktree ")]


def test_ready_runs_rehearse_from_commit(tmp_path):
    repo, commit = make_repo(tmp_path)
    home = tmp_path / "home"
    r = run_ready(repo, commit, home)
    out = r.stdout
    assert r.returncode == 0, out + r.stderr
    assert out.rstrip().splitlines()[-1] == "READY: PASS"
    assert "stub rehearse from commit" in out and "MISS" not in out
    assert f"== commit {commit}" in out and f"== tools from {commit}" in out
    assert "== drill: resumed from step 150" in out
    # The kernel test ran from the worktree of COMMIT (its stub is gone from HEAD), locked, on Python 3.11.
    assert "== kernel test: 2 passed in 0.01s (exit 0)" in out
    assert "# stub kernel test from commit" in (home / ".cache" / "clara-rehearse.kernel.log").read_text()
    cwd, *args = (tmp_path / "uv.log").read_text().splitlines()
    assert cwd == str(home / ".cache" / "clara-rehearse" / "tool")
    assert args == ["run", "--locked", "--project", "bella", "--python", "3.11", "pytest",
                    "bella/tests/test_launcher_kernel.py", "-q"]
    a = hashlib.sha256((repo / "bella/tools/fixture-1.tar.gz").read_bytes()).hexdigest()
    assert f"== bundle sha256 cut1 {a}" in out and f"== bundle sha256 cut2 {a}" in out
    rec = git(repo, "show", f"{commit}:bella/{REL}")
    assert f"== recipient {rec}" in out
    assert f"== key id {hashlib.sha256(rec.encode()).hexdigest()[:16]}" in out
    operator = [ln for ln in git(repo, "show", f"{commit}:{OPERATOR_REL}").splitlines() if ln and not ln.startswith("#")]
    assert len(operator) == 1 and operator[0].startswith("age1")
    kid = [ln for ln in out.splitlines() if ln.startswith("== operator recipient key id ")]
    assert kid == [f"== operator recipient key id {hashlib.sha256(operator[0].encode()).hexdigest()[:16]}"], out
    assert len(worktrees(repo)) == 1, "the tool worktree was not removed"


@pytest.mark.parametrize("which", ["fail", "differ", "miss_record", "miss_operator", "two_operator"])
def test_ready_fail(tmp_path, which):
    repo, commit = make_repo(tmp_path, verdict="FAIL" if which == "fail" else "PASS", differ=which == "differ",
                             record=which != "miss_record", operator={"miss_operator": 0, "two_operator": 2}.get(which, 1))
    r = run_ready(repo, commit, tmp_path / "home")
    out = r.stdout
    assert r.returncode == 1, out + r.stderr
    assert out.rstrip().splitlines()[-1] == "READY: FAIL"
    assert "stub rehearse from commit" in out
    expect = {"fail": "MISS: rehearsal 1", "differ": "MISS: cuts differ",
              "miss_record": f"MISS: bella/{REL} not committed at {commit}",
              "miss_operator": f"MISS: no operator recipient in {OPERATOR_REL} at {commit}",
              "two_operator": f"MISS: no operator recipient in {OPERATOR_REL} at {commit}"}[which]
    assert expect in out, out
    if which == "fail":
        assert "MISS: rehearsal 2" in out
    if which == "miss_record":
        assert "MISS: embedded recipient differs" in out
    if which in ("miss_operator", "two_operator"):
        assert "== operator recipient key id" not in out
        assert [ln for ln in out.splitlines() if ln.startswith("MISS")] == [expect], out
    assert "Traceback" not in out + r.stderr
    assert len(worktrees(repo)) == 1, "the tool worktree was not removed"


def test_ready_miss_unknown_commit(tmp_path):
    repo, _ = make_repo(tmp_path)
    r = run_ready(repo, "f" * 40, tmp_path / "home")
    assert r.returncode == 1
    assert r.stdout.rstrip().splitlines()[-2:] == [f"MISS: no commit {'f' * 40}", "READY: FAIL"]


def test_ready_miss_tools_absent_at_commit(tmp_path):
    repo, _ = make_repo(tmp_path)
    head = git(repo, "rev-parse", "HEAD")
    r = run_ready(repo, head, tmp_path / "home")
    assert r.returncode == 1
    assert "MISS: bella/tools/rehearse.sh not committed at" in r.stdout
    assert r.stdout.rstrip().splitlines()[-1] == "READY: FAIL"
    assert len(worktrees(repo)) == 1


@pytest.mark.parametrize("mode", ["fail", "skip", "silent", "absent"])
def test_ready_misses_without_a_passing_kernel_test(tmp_path, mode):
    repo, commit = make_repo(tmp_path, kernel=mode != "absent")
    r = run_ready(repo, commit, tmp_path / "home", uv_mode="pass" if mode == "absent" else mode)
    out = r.stdout
    assert r.returncode == 1 and out.rstrip().splitlines()[-1] == "READY: FAIL", out + r.stderr
    misses = [ln for ln in out.splitlines() if ln.startswith("MISS")]
    if mode == "absent":
        assert misses == [f"MISS: bella/tests/test_launcher_kernel.py not committed at {commit}"], out
    else:
        assert misses == ["MISS: kernel test"], out
    assert len(worktrees(repo)) == 1


def test_ready_accepts_warnings_in_the_kernel_test_summary(tmp_path):
    repo, commit = make_repo(tmp_path)
    r = run_ready(repo, commit, tmp_path / "home", uv_mode="warn")
    assert r.returncode == 0 and r.stdout.rstrip().splitlines()[-1] == "READY: PASS", r.stdout + r.stderr
