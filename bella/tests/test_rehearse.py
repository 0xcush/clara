"""tools/rehearse.sh, the READY-TO-LAUNCH rehearsal: a second cut that differs from the first (one byte flipped)
exits 1 naming the mismatch, and a cut carrying a key-shaped string (built at test time, never a literal in the
repo) exits 1 with the secret-grep miss."""

import gzip
import io
import os
import random
import shlex
import shutil
import string
import subprocess
import sys
import tarfile

import bella_testlib as lib

sys.path.insert(0, str(lib.BELLA))
import manifest  # noqa: E402

# One cut of HEAD for every test in this module. write_bundle reads the commit, not the test's
# tmp dir, and each test only mutates its own copy of the bytes.
_GOOD_TARBALL: bytes | None = None


def _good_tarball(dest) -> None:
    global _GOOD_TARBALL
    if _GOOD_TARBALL is None:
        manifest.write_bundle(lib.BELLA, dest)
        _GOOD_TARBALL = dest.read_bytes()
    else:
        dest.write_bytes(_GOOD_TARBALL)


def test_rehearsal_refuses_a_tampered_second_cut(tmp_path):
    head = subprocess.run(["git", "-C", str(lib.BELLA), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    good = tmp_path / "good.tar.gz"
    _good_tarball(good)
    raw = bytearray(good.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    bad = tmp_path / "bad.tar.gz"
    bad.write_bytes(bytes(raw))
    r = subprocess.run(["bash", str(lib.BELLA / "tools" / "rehearse.sh"), head, str(tmp_path / "out"), "--second",
                        str(bad), "--fail-fast"], capture_output=True, text=True, timeout=lib.T(600))
    assert r.returncode == 1, r.stdout[-2000:] + r.stderr[-1000:]
    # A flipped byte fails gzip's CRC: cut 2 is refused before any compare.
    assert "MISS: cut 2 does not unpack" in r.stdout and "REHEARSAL: FAIL" in r.stdout


def test_rehearsal_finds_a_key_shaped_string_in_a_cut(tmp_path):
    head = subprocess.run(["git", "-C", str(lib.BELLA), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    good = tmp_path / "good.tar.gz"
    _good_tarball(good)
    rng = random.Random(11)
    key = "AGE-SECRET-" + "KEY-1" + "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(58))
    planted = tmp_path / "planted.tar.gz"
    with tarfile.open(good) as src, tarfile.open(planted, "w:gz") as dst:
        for m in src.getmembers():
            dst.addfile(m, src.extractfile(m) if m.isfile() else None)
        data = f"left behind\n{key}\n".encode()
        ti = tarfile.TarInfo("bella/notes.md")
        ti.size = len(data)
        dst.addfile(ti, io.BytesIO(data))
    r = subprocess.run(["bash", str(lib.BELLA / "tools" / "rehearse.sh"), head, str(tmp_path / "out"), "--second",
                        str(planted), "--fail-fast"], capture_output=True, text=True, timeout=lib.T(600))
    assert r.returncode == 1, r.stdout[-2000:] + r.stderr[-1000:]
    assert "secret grep: 1 key-shaped matches" in r.stdout and "MISS: key-shaped match" in r.stdout


def _uv_skipping_the_drill(tmp_path):
    """rehearse.sh full mode keeps going after the compare and runs the job's CPU drill (180 throttled steps, resume
    from 150). That drill is run.sh plus the job toml, and this test never reads it: the assertions are the compare
    and REHEARSAL: FAIL, which the script prints only after the drill command returns. Under harness load the drill
    does not return inside this test's own timeout. A uv ahead of PATH returns when the command is that drill and
    otherwise is the real uv, so the worktree, both cuts, the secret grep and the compare still run."""
    real = shlex.quote(shutil.which("uv"))
    exe = tmp_path / "bin" / "uv"
    exe.parent.mkdir()
    exe.write_text("#!/bin/sh\n"
                   "for a in \"$@\"; do\n"
                   "  case \"$a\" in\n"
                   "    *run.sh*) exit 0 ;;\n"
                   "  esac\n"
                   "done\n"
                   f"exec {real} \"$@\"\n")
    exe.chmod(0o755)
    return f"{exe.parent}:{os.environ['PATH']}"


def test_full_mode_always_compares_the_two_cuts(tmp_path):
    """Full mode (what READY runs): cut 2 holds the same files as cut 1, so every scan passes, but it is gzipped with
    another header time, so its sha256 differs. The compare still runs and fails."""
    head = subprocess.run(["git", "-C", str(lib.BELLA), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    good = tmp_path / "good.tar.gz"
    _good_tarball(good)
    other = tmp_path / "other.tar.gz"
    with open(other, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=1, filename="") as gz:
        gz.write(gzip.decompress(good.read_bytes()))
    env = {**os.environ, "PATH": _uv_skipping_the_drill(tmp_path)}
    r = subprocess.run(["bash", str(lib.BELLA / "tools" / "rehearse.sh"), head, str(tmp_path / "out"), "--second",
                        str(other)], capture_output=True, text=True, timeout=lib.T(590), env=env)
    assert "mode: full" in r.stdout
    assert r.returncode == 1, r.stdout[-2000:] + r.stderr[-1000:]
    assert "secret grep: 0 key-shaped matches" in r.stdout and "MISS: cuts differ" in r.stdout
    assert "REHEARSAL: FAIL" in r.stdout


def test_a_reader_that_goes_first_cannot_fail_the_cut(tmp_path):
    """Under pipefail, a pipe into `tail` or `head` fails the step when that reader exits before the writer is done
    (a harness under load gave exit 141 at the cut once). With stand-ins for both that exit without reading, the
    rehearsal still reaches the cut-2 check: nothing it needs reads through such a pipe."""
    import os

    stubs = tmp_path / "stubs"
    stubs.mkdir()
    for name in ("tail", "head"):
        p = stubs / name
        p.write_text("#!/bin/sh\nexec 0<&-\nexit 0\n")
        p.chmod(0o755)
    head = subprocess.run(["git", "-C", str(lib.BELLA), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    good = tmp_path / "good.tar.gz"
    _good_tarball(good)
    raw = bytearray(good.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    bad = tmp_path / "bad.tar.gz"
    bad.write_bytes(bytes(raw))
    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}"}
    r = subprocess.run(["bash", str(lib.BELLA / "tools" / "rehearse.sh"), head, str(tmp_path / "out"), "--second",
                        str(bad), "--fail-fast"], capture_output=True, text=True, timeout=lib.T(600), env=env)
    assert r.returncode == 1, (r.returncode, r.stdout[-2000:] + r.stderr[-1000:])
    assert "MISS: cut 2 does not unpack" in r.stdout and "REHEARSAL: FAIL" in r.stdout
