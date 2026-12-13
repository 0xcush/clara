"""manifest.py bundle cuts from git: exactly the files tracked under bella/ at HEAD, read from the
commit, checked as that set, in a byte-reproducible tarball whose BUNDLE.json names the commit. A
tree with any untracked, modified or staged path is refused, with no override."""

import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

BELLA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BELLA))
import manifest  # noqa: E402

GIT_ID = ["-c", "user.name=t", "-c", "user.email=t@t"]


def git(top: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(top), *GIT_ID, *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def commit(top: Path, msg: str = "t") -> str:
    git(top, "add", "-A", "--", "bella")
    git(top, "commit", "-q", "--allow-empty", "-m", msg)
    return git(top, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    """A repo with bella/ in it, as in ours, committed clean; its root also holds a file outside bella/."""
    top = tmp_path / "repo"
    root = top / "bella"
    (root / "tests").mkdir(parents=True)
    (root / "run.sh").write_text("#!/usr/bin/env bash\necho ok\n")
    (root / "run.sh").chmod(0o755)
    (root / "tests" / "test_x.py").write_text("def test_x():\n    assert True\n")
    (root / "README.md").write_text("# bella\n")
    (root / ".gitignore").write_text("__pycache__/\n")
    (root / "keys").mkdir()
    (root / "keys" / "recipient.txt").write_text((BELLA / "keys" / "recipient.txt").read_text())
    (top / "elsewhere.md").write_text("not bella\n")
    subprocess.run(["git", "init", "-q", str(top)], check=True)
    git(top, "add", "-A")
    git(top, "commit", "-q", "-m", "init")
    return top


def cut(top: Path, out: Path) -> dict:
    return manifest.write_bundle(top / "bella", out)


def members(tarball: Path) -> dict[str, tarfile.TarInfo]:
    with tarfile.open(tarball) as tar:
        return {m.name: m for m in tar.getmembers()}


def test_clean_tree_bundles_exactly_the_tracked_files_with_the_commit(repo, tmp_path):
    head = git(repo, "rev-parse", "HEAD")
    info = cut(repo, tmp_path / "b.tar.gz")
    assert info["commit"] == head and info["dirty"] is False
    assert sorted(members(tmp_path / "b.tar.gz")) == [
        "bella/.gitignore", "bella/BUNDLE.json", "bella/README.md", "bella/keys/recipient.txt", "bella/run.sh",
        "bella/tests/test_x.py"]
    with tarfile.open(tmp_path / "b.tar.gz") as tar:
        stamped = json.loads(tar.extractfile("bella/BUNDLE.json").read())
    assert stamped == info and stamped["commit"] == head


@pytest.mark.parametrize("change", ["modified", "untracked", "staged", "deleted"])
def test_uncommitted_change_refuses_naming_the_path(repo, tmp_path, change):
    root = repo / "bella"
    if change == "modified":
        (root / "README.md").write_text("# changed\n")
    elif change == "untracked":
        (root / "new.py").write_text("x = 1\n")
    elif change == "staged":
        (root / "new.py").write_text("x = 1\n")
        git(repo, "add", "bella/new.py")
    else:
        (root / "README.md").unlink()
    out = tmp_path / "b.tar.gz"
    with pytest.raises(SystemExit, match="uncommitted changes") as e:
        cut(repo, out)
    assert ("README.md" if change in ("modified", "deleted") else "new.py") in str(e.value)
    assert not out.exists()
    r = subprocess.run([sys.executable, str(BELLA / "manifest.py"), "bundle", str(out), "--root", str(root)],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "uncommitted changes" in r.stderr and not out.exists()


def test_ignored_and_outside_files_are_never_bundled_and_do_not_refuse(repo, tmp_path):
    (repo / "bella" / "__pycache__").mkdir()
    (repo / "bella" / "__pycache__" / "m.pyc").write_bytes(b"\x00")
    (repo / "elsewhere.md").write_text("changed outside bella/\n")
    cut(repo, tmp_path / "b.tar.gz")
    names = members(tmp_path / "b.tar.gz")
    assert not any("__pycache__" in n for n in names)


def test_content_comes_from_the_commit_objects_only(repo, tmp_path, monkeypatch):
    """The tarball holds the commit's blob bytes: a refs/replace substitution and a GIT_INDEX_FILE
    pointing at a clean alternate index change nothing."""
    head_bytes = git(repo, "show", "HEAD:bella/README.md").encode() + b"\n"
    other = subprocess.run(["git", "-C", str(repo), "hash-object", "-w", "--stdin"], input=b"# swapped\n",
                           capture_output=True, check=True).stdout.decode().strip()
    git(repo, "replace", git(repo, "rev-parse", "HEAD:bella/README.md"), other)
    out = tmp_path / "b.tar.gz"
    cut(repo, out)
    with tarfile.open(out) as tar:
        assert tar.extractfile("bella/README.md").read() == head_bytes
    (repo / "bella" / "new.py").write_text("x = 1\n")
    git(repo, "add", "bella/new.py")
    alt = tmp_path / "alt-index"
    subprocess.run(["git", "-C", str(repo), "read-tree", "HEAD"], env={**os.environ, "GIT_INDEX_FILE": str(alt)},
                   check=True)
    monkeypatch.setenv("GIT_INDEX_FILE", str(alt))
    with pytest.raises(SystemExit, match="uncommitted changes"):
        cut(repo, tmp_path / "c.tar.gz")


def test_two_cuts_of_one_commit_are_byte_identical(repo, tmp_path):
    a, b = tmp_path / "a.tar.gz", tmp_path / "b.tar.gz"
    cut(repo, a)
    os.utime(repo / "bella" / "run.sh", (0, 12345))
    (repo / "bella" / "README.md").chmod(0o600)  # not a git-visible change with fileMode off
    git(repo, "config", "core.fileMode", "false")
    cut(repo, b)
    assert a.read_bytes() == b.read_bytes()


def test_committed_change_changes_the_sha256(repo, tmp_path):
    a, b = tmp_path / "a.tar.gz", tmp_path / "b.tar.gz"
    cut(repo, a)
    (repo / "bella" / "README.md").write_text("# bella, v2\n")
    commit(repo)
    info = cut(repo, b)
    assert hashlib.sha256(a.read_bytes()).digest() != hashlib.sha256(b.read_bytes()).digest()
    assert info["commit"] == git(repo, "rev-parse", "HEAD")


def test_archive_is_normalised(repo, tmp_path):
    out = tmp_path / "b.tar.gz"
    cut(repo, out)
    when = int(git(repo, "show", "-s", "--format=%ct", "HEAD"))
    raw = out.read_bytes()
    assert raw[:3] == b"\x1f\x8b\x08" and raw[3] == 0 and raw[4:8] == b"\x00\x00\x00\x00"  # no name, mtime 0
    tar_bytes = gzip.decompress(raw)
    assert b"PaxHeader" not in tar_bytes and b"ustar  \x00" in tar_bytes  # GNU format, no pax records
    ms = members(out)
    assert [n for n in ms] == sorted(ms, key=str.encode)
    for name, m in ms.items():
        assert (m.mtime, m.uid, m.gid, m.uname, m.gname) == (when, 0, 0, "", ""), name
        assert m.isfile() and m.mode == (0o755 if name == "bella/run.sh" else 0o644), name


@pytest.mark.parametrize("target", ["../elsewhere.md", "README.md"])
def test_symlink_refused(repo, tmp_path, target):
    """bella refuses every symlink (walk() does in the tree too), the outside one first of all."""
    (repo / "bella" / "link.md").symlink_to(target)
    commit(repo)
    with pytest.raises(SystemExit, match="link.md: symlink"):
        cut(repo, tmp_path / "b.tar.gz")


def test_gitlink_refused(repo, tmp_path):
    sub = tmp_path / "sub"
    subprocess.run(["git", "init", "-q", str(sub)], check=True)
    git(sub, "commit", "-q", "--allow-empty", "-m", "s")
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{git(sub, 'rev-parse', 'HEAD')},bella/vendored")
    git(repo, "commit", "-q", "-m", "gitlink")
    (repo / "bella" / "vendored").mkdir()  # an uninitialised submodule, as a clone leaves it
    with pytest.raises(SystemExit, match="vendored: submodule"):
        cut(repo, tmp_path / "b.tar.gz")


def test_planted_key_in_a_committed_file_refuses(repo, tmp_path):
    """The content gate runs on the committed set: a fake identity generated here, committed into a
    tracked file, stops the cut."""
    from pyrage import x25519

    (repo / "bella" / "notes.md").write_text(f"left here by mistake\n{x25519.Identity.generate()}\n")
    commit(repo)
    out = tmp_path / "b.tar.gz"
    with pytest.raises(SystemExit, match="check failed on the committed files") as e:
        cut(repo, out)
    assert "notes.md:2: age identity" in str(e.value) and not out.exists()


def test_not_a_git_tree_refused(tmp_path):
    root = tmp_path / "bella"
    root.mkdir()
    (root / "run.sh").write_text("echo ok\n")
    with pytest.raises(SystemExit, match="refusing to bundle, git rev-parse failed"):
        manifest.write_bundle(root, tmp_path / "b.tar.gz")
