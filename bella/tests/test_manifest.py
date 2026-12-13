import base64
import hashlib
import json
import os
import random
import re
import shutil
import string
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

BELLA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BELLA))
import manifest  # noqa: E402

# Every fake secret is built at runtime and written only into a tmp dir: the bundle scan has no
# allowlist, so this file must pass it like any other.
_rng = random.Random(7)


def _rand(n: int) -> str:
    return "".join(_rng.choice(string.ascii_letters + string.digits) for _ in range(n))


def pem(kind: str = "OPENSSH ", tail: str = "") -> str:
    return f"-----BEGIN {kind}PRIVATE KEY{tail}-----\nAAAA\n"


def age_id() -> str:
    from pyrage import x25519

    return str(x25519.Identity.generate())


RECIPIENT = "age1nuhvx7armrs73aqgllleanmmkel34mwg4rf4czzdyzfrznndzv3qxqkr97"
REMOTE_HOST = "gitlab.example.org"
SK = "sk-" + _rand(24)
HF = "hf_" + _rand(34)
GLPAT = "glpat-" + _rand(20)
ENTROPY = _rand(40)


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "bella"
    (root / "tests").mkdir(parents=True)
    (root / "run.sh").write_text("#!/usr/bin/env bash\necho ok\n")
    (root / "tests" / "test_x.py").write_text("def test_x():\n    assert True\n")
    (root / "keys").mkdir()
    (root / "keys" / "recipient.txt").write_text(f"# operator recipient\n{RECIPIENT}\n")
    (root / "README.md").write_text("# bella\nCUBLAS_WORKSPACE_CONFIG and HF_HUB_DISABLE_IMPLICIT_TOKEN.\n")
    digest = hashlib.sha256(b"x").hexdigest()
    (root / "uv.lock").write_text(
        f'wheels = [{{ url = "https://files.pythonhosted.org/packages/ab/cd/{digest}/torch-2.11.0-cp312.whl", '
        f'hash = "sha256:{digest}" }}]\n')
    return root


def test_clean_tree_passes(tree):
    assert manifest.check(tree) == []
    assert manifest.main(["check", "--root", str(tree)]) == 0


# Ids are the planted path, never the content: a generated fake key or token must not end up in a test id or log.
PLANTED = [
    (".env", "X=1\n", "secret-like name"),
    ("sub/deep/.env.local", "X=1\n", "secret-like name"),
    ("server.pem", "x\n", "secret-like name"),
    ("api_key.txt", "nothing here\n", "secret-like name"),
    ("notes.md", pem(), "private key header"),
    ("job.txt", age_id() + "\n", "age identity"),
    ("keys/job-x.key.age", "AGE-SECRET-KEY-1 not encrypted\n", "wrapped job key without an age header"),
    ("tools/new_key.py", "x = 1\n", "secret-like name"),
    ("conf.py", f'TOKEN = "{SK}"\n', "sk- token"),
    ("hub.txt", f"token: {HF}\n", "hf_ token"),
    ("ci.cfg", f"pat = {GLPAT}\n", "GitLab token"),
    ("cfg.json", f'{{"k": "{ENTROPY}"}}\n', "high-entropy string"),
    ("remote.md", f"origin https://{REMOTE_HOST}/x/y.git\n", "GitLab URL"),
    ("model.safetensors", b"\x00" * 64, "weights/data file name"),
    ("adapter.bin", b"\x00" * 64, "weights/data file name"),
    ("train.jsonl", '{"a": 1}\n', "weights/data file name"),
    ("table.csv", "a,b\n1,2\n", "weights/data file name"),
    ("weights.json", b"PK\x03\x04" + b"\x00" * 64, "binary content (zip"),
    ("state.txt", b"\x80\x04\x95" + b"\x00" * 16, "binary content (pickle)"),
    ("blob.txt", b"abc\x00def", "binary content (NUL"),
    ("latin.md", "caf\xe9".encode("latin-1"), "not UTF-8"),
    ("big.txt", "a" * (manifest.MAX_BYTES + 1), "bytes >"),
    ("notebook.ipynb", "{}\n", "not on allowlist"),
    ("Makefile", "all:\n", "not on allowlist"),
]


@pytest.mark.parametrize("i", range(len(PLANTED)), ids=[rel for rel, _, _ in PLANTED])
def test_planted_bad_file_fails(tree, i):
    # By index: a failing traceback prints the test's arguments, and the content may be a generated fake key.
    rel, content, reason = PLANTED[i]
    p = tree / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        p.write_bytes(content)
    else:
        p.write_text(content)
    problems = manifest.check(tree)
    assert any(reason in pr and pr.startswith(rel) for pr in problems), problems
    assert manifest.main(["check", "--root", str(tree)]) == 1


def test_symlinks_fail(tree, tmp_path):
    (tmp_path / "outside.txt").write_text("x\n")
    (tree / "link.txt").symlink_to(tmp_path / "outside.txt")
    (tree / "linkdir").symlink_to(tmp_path)
    problems = manifest.check(tree)
    assert "link.txt: symlink" in problems and "linkdir: symlink" in problems


def test_local_build_dirs_are_skipped(tree):
    venv = tree / ".venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").symlink_to("/usr/bin/python3")
    (tree / "__pycache__").mkdir()
    (tree / "__pycache__" / "m.cpython-312.pyc").write_bytes(b"\x00\x01")
    assert manifest.check(tree) == []
    assert all(not e.path.startswith((".venv", "__pycache__")) for e in manifest.entries(tree))


def test_list_hashes_every_file(tree, capsys):
    assert manifest.main(["list", "--root", str(tree)]) == 0
    rows = [ln.split("\t") for ln in capsys.readouterr().out.splitlines() if not ln.startswith("#")]
    assert sorted(r[0] for r in rows) == ["README.md", "keys/recipient.txt", "run.sh", "tests/test_x.py", "uv.lock"]
    for path, size, digest in rows:
        raw = (tree / path).read_bytes()
        assert int(size) == len(raw) and digest == hashlib.sha256(raw).hexdigest()


def commit(tree: Path) -> None:
    """Commit the tree into a repo at its parent, as bella/ sits in the real one: bundle cuts from git."""
    top = tree.parent
    if not (top / ".git").exists():
        subprocess.run(["git", "init", "-q", str(top)], check=True)
    subprocess.run(["git", "-C", str(top), "add", "--", tree.name], check=True)
    subprocess.run(["git", "-C", str(top), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
                    "--allow-empty", "-m", "t"], check=True)


def test_bundle_is_deterministic_and_exact(tree, tmp_path):
    commit(tree)
    a, b = tmp_path / "a.tar.gz", tmp_path / "b.tar.gz"
    manifest.write_bundle(tree, a)
    os.utime(tree / "run.sh", (0, 12345))  # mtimes must not leak into the archive
    manifest.write_bundle(tree, b)
    assert a.read_bytes() == b.read_bytes()
    with tarfile.open(a) as tar:
        names = tar.getnames()
        assert tar.getmember("bella/run.sh").mode == 0o644
    assert names == sorted(f"bella/{p}" for p in ["BUNDLE.json", "README.md", "keys/recipient.txt", "run.sh",
                                                  "tests/test_x.py", "uv.lock"])


def test_bundle_refuses_a_failing_tree(tree, tmp_path):
    (tree / ".env").write_text("X=1\n")
    commit(tree)
    with pytest.raises(SystemExit, match="refusing to bundle"):
        manifest.write_bundle(tree, tmp_path / "x.tar.gz")
    assert not (tmp_path / "x.tar.gz").exists()


def test_real_bundle_passes():
    assert manifest.check(BELLA) == []


def test_grpo_job_ships_in_the_bella_walk():
    """The job is a bella entry point. The math and the agent loop it imports are already evalpack sources."""
    rels = {e.path for e in manifest.entries(BELLA)}
    assert "grpo_job.py" in rels and "jobs/grpo-gemma-4-e4b-gov.toml" in rels
    for rel in ("grpo_job.py", "jobs/grpo-gemma-4-e4b-gov.toml"):
        assert manifest.check_file(BELLA / rel, rel) == [], rel
    assert ("training/clara_train", "*.py") in manifest.EVALPACK_SOURCES
    assert ("evals/agent", "*.py") in manifest.EVALPACK_SOURCES


def test_scan_has_no_fixture_exemption(tree):
    """The literal fakes that tests/test_manifest.py and tests/test_preflight.py held were exempt from
    the scan by path and sha256. They are built at test time now and the exemption is gone: the
    test files pass the scan as they are, and the same fakes in any bundle file fail it."""
    assert not hasattr(manifest, "FIXTURE_EXEMPT")
    for rel in ("tests/test_manifest.py", "tests/test_preflight.py", "tests/test_keys.py", "tests/test_blob.py"):
        assert manifest.check_file(BELLA / rel, rel) == [], rel
    p = tree / "tests" / "test_manifest.py"
    p.write_text(f"{pem()}{age_id()}\nTOKEN = '{SK}'\nurl = 'https://{REMOTE_HOST}/x'\n")
    found = {pr.split(": ", 1)[1] for pr in manifest.check(tree) if pr.startswith("tests/test_manifest.py:")}
    assert {"private key header", "age identity", "OpenAI-style sk- token", "GitLab URL"} <= found, found


SPLIT_MSG = "(split by whitespace or characters outside printable ASCII)"


def split_hit(problems: list[str], what: str) -> bool:
    """A split token is refused: inside one line at its line number (the ascii-only projection),
    across lines by the joined scan, with its message."""
    return f"notes.md: {what} {SPLIT_MSG}" in problems or any(
        pr.startswith("notes.md:") and pr[9:10].isdigit() and pr.endswith(f": {what}") for pr in problems)


def _recase(s: str, how: str) -> str:
    if how == "lower":
        return s.lower()
    return "".join(c.lower() if i % 2 else c.upper() for i, c in enumerate(s))


@pytest.mark.contract
@pytest.mark.parametrize("prefix", ["", "x"])
@pytest.mark.parametrize("how", ["lower", "mixed"])
def test_recased_age_identity_refused(tree, how, prefix):
    """The age pattern was [0-9A-Z] only and the entropy check skips text without an uppercase
    letter, so a lowercased real identity passed. Bech32 is case-insensitive; so is the scan now."""
    from pyrage import x25519

    key = str(x25519.Identity.generate())
    if how == "lower":
        assert str(x25519.Identity.from_str(key.lower())) == key  # pyrage takes it: a usable secret
    body = f"identity = {prefix}{_recase(key, how)}\n"
    for rel in ("notes.md", "tools/cfg.py"):
        p = tree / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
        assert any(pr.startswith(f"{rel}:1: age identity") for pr in manifest.check(tree)), manifest.check(tree)
        p.unlink()
    assert manifest.check(tree) == []


@pytest.mark.contract
@pytest.mark.parametrize("what, at", [("Hugging Face hf_ token", 21), ("GitHub token", 22), ("age identity", 8)])
@pytest.mark.parametrize("sep", ["\n", "\r\n", "\n    ", " "])
def test_token_split_by_whitespace_refused(tree, what, at, sep):
    """check_file scanned line by line, so a token broken across two lines passed. The text with all
    whitespace removed is scanned for the token patterns too. The age identity is split inside its
    prefix, before the '1', where no fragment matches on its own line: only the joined scan sees it."""
    from pyrage import x25519

    token = {"Hugging Face hf_ token": "hf_" + _rand(34), "GitHub token": "ghp_" + _rand(36),
             "age identity": str(x25519.Identity.generate())}[what]
    p = tree / "notes.md"
    p.write_text(f"see below\n{token[:at]}{sep}{token[at:]}\nend\n")
    problems = manifest.check_file(p, "notes.md")
    assert split_hit(problems, what), problems
    assert not any(pr.startswith("notes.md:") and pr[9:10].isdigit() for pr in problems), problems
    assert manifest.main(["check", "--root", str(tree)]) == 1


@pytest.mark.contract
def test_joined_scan_leaves_prose_and_urls_alone(tree):
    """The joined scan uses the token patterns only: prose about tokens, a URL followed by the word
    gitlab on a later line, and the PEM pattern's own spaces never form a match."""
    (tree / "notes.md").write_text("The hf_ token is read from the\nenvironment. See https://pypi.org/x\n"
                                   "for wheels; the CEDIA gitlab push is separate.\n")
    assert manifest.check(tree) == []


@pytest.mark.contract
def test_age_prefix_refused_with_any_body(tree):
    """The age pattern wanted 58 Bech32 characters after the prefix, so a truncated or mangled
    identity passed. Any AGE-SECRET-KEY- string followed by a letter or digit is refused now, in any
    case, Bech32 or not; the bare prefix and the prefix with '1' before a non-alphanumeric (a regex,
    prose) are not key material."""
    key = age_id()
    head, body = key[:16], key[16:]
    blob = base64.b64encode(random.Random(5).randbytes(48)).decode()
    p = tree / "notes.md"
    for k in (key, key.lower(), _recase(key, "mixed"), head + body[:5], head + blob, head.lower() + "bogus",
              head[:-1] + "QQQ"):
        p.write_text(f"id: {k}\n")
        assert "notes.md:1: age identity" in manifest.check_file(p, "notes.md"), k
    for text in (f"ends in the bare prefix {head[:-1]}", f"pattern {head}[0-9A-Z]{{20,}}", f"a {head}... line"):
        p.write_text(text + "\n")
        assert not any("age identity" in x for x in manifest.check_file(p, "notes.md")), text


def test_no_false_positives_on_the_real_tree_and_bundles(tmp_path):
    """The whitespace-stripped and Bech32 scans flag nothing legitimate: every file of bella/ as
    manifest.py walks it, the copied bundle, and the bundle unpacked from the tarball (BUNDLE.json
    included) as the README's session layout leaves it."""
    import bella_testlib as lib

    files, links = manifest.walk(BELLA)
    assert files and not links
    found = {}
    for f in files:
        rel = f.relative_to(BELLA).as_posix()
        if problems := manifest.check_file(f, rel):
            found[rel] = problems
    assert not found, found
    assert manifest.check(BELLA) == []
    assert manifest.check(lib.copy_bundle(tmp_path / "copy")) == []
    bundle = lib.session_home(tmp_path / "home")
    assert (bundle / "BUNDLE.json").is_file()
    assert manifest.check(bundle) == []


@pytest.mark.contract
@pytest.mark.parametrize("sep", ["\\\n", "\\\r\n", "\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\u00ad"])
@pytest.mark.parametrize("what", ["age identity", "Hugging Face hf_ token"])
def test_token_split_by_continuation_or_format_char_refused(tree, sep, what):
    """The joined scan removed whitespace only, so a backslash-newline or an invisible format character
    (zero-width space or joiner, word joiner, BOM, soft hyphen: category Cf) inside a token hid it."""
    from pyrage import x25519

    token = str(x25519.Identity.generate()) if what == "age identity" else "hf_" + _rand(34)
    p = tree / "notes.md"
    at = 8 if what == "age identity" else 20  # inside the age prefix: no fragment matches alone
    p.write_text(f"see below\n{token[:at]}{sep}{token[at:]}\nend\n")
    problems = manifest.check_file(p, "notes.md")
    # A continuation joins its logical line and a format character is dropped on the ascii-only pass:
    # either way the hit is reported at line 2, where the token starts.
    assert f"notes.md:2: {what}" in problems, problems
    assert manifest.main(["check", "--root", str(tree)]) == 1


def test_each_jobs_launcher_is_allowlisted_and_no_other_notebook_is(tree):
    """preflight.LAUNCHERS, one per job, are the bundle's only notebooks: each at its exact path, nowhere else."""
    import preflight

    assert set(preflight.LAUNCHERS) <= manifest.ALLOWED_PATHS
    nb = (BELLA / "bella-launcher.ipynb").read_text()
    for name in preflight.LAUNCHERS:
        (tree / name).write_text(nb)
    (tree / "jobs").mkdir(exist_ok=True)
    for rel in ("bella-launcher-gemma-4-27b.ipynb", "jobs/bella-launcher-gemma-4-12b.ipynb"):
        (tree / rel).write_text(nb)
    problems = manifest.check(tree)
    assert not any(pr.startswith(name + ":") for name in preflight.LAUNCHERS for pr in problems), problems
    for rel in ("bella-launcher-gemma-4-27b.ipynb", "jobs/bella-launcher-gemma-4-12b.ipynb"):
        assert any(pr.startswith(rel) and "not on allowlist" in pr for pr in problems), problems


# --- evalpack: the eval job's code, copied into the cut from the same commit -------------------------------------------

def with_sources(tree: Path) -> Path:
    """One file per EVALPACK_SOURCES entry beside bella/, as the repo holds them, plus a file no pattern takes."""
    top = tree.parent
    for d, pattern in manifest.EVALPACK_SOURCES:
        name = pattern[0] if isinstance(pattern, tuple) else pattern.replace("*", "mod")
        p = top / d / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {d}/{name}\n" if name.endswith(".py") else "{}\n")
    (top / "core" / "clara_core" / "lp").mkdir()
    (top / "core" / "clara_core" / "lp" / "solve.py").write_text("X = 1\n")
    (top / "receipts" / "clara_receipts" / "keys.py").write_text("# signing, never packed\n")
    (top / "evals" / "agent" / "notes.txt").write_text("not packed\n")
    return top


def commit_all(top: Path) -> None:
    if not (top / ".git").exists():
        subprocess.run(["git", "init", "-q", str(top)], check=True)
    dirs = [d for d in ("bella", "evals", "training", "core", "receipts") if (top / d).exists()]
    subprocess.run(["git", "-C", str(top), "add", "--", *dirs], check=True)
    subprocess.run(["git", "-C", str(top), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
                    "--allow-empty", "-m", "t"], check=True)


def cut_and_unpack(tree: Path, dst: Path) -> tuple[dict, Path]:
    tarball = dst.with_suffix(".tar.gz")
    info = manifest.write_bundle(tree, tarball)
    with tarfile.open(tarball) as t:
        t.extractall(dst, filter="data")
    return info, dst / "bella"


def test_evalpack_is_cut_from_the_commit_and_recorded_in_bundle_json(tree, tmp_path):
    import gate

    commit_all(with_sources(tree))
    info, bundle = cut_and_unpack(tree, tmp_path / "u")
    pack = info["evalpack"]
    want = sorted([f"{d}/{p[0] if isinstance(p, tuple) else p.replace('*', 'mod')}"
                   for d, p in manifest.EVALPACK_SOURCES]
                  + ["core/clara_core/lp/solve.py"])
    assert [f["path"] for f in pack["files"]] == want and pack["commit"] == info["commit"]
    for f in pack["files"]:
        assert hashlib.sha256((bundle / "evalpack" / f["path"]).read_bytes()).hexdigest() == f["sha256"]
        assert hashlib.sha256((tree.parent / f["path"]).read_bytes()).hexdigest() == f["sha256"]
    assert pack["sha256"] == gate.evalpack_digest(pack["files"])
    assert json.loads((bundle / "BUNDLE.json").read_text()) == info
    assert not (bundle / "evalpack" / "receipts" / "clara_receipts" / "keys.py").exists()
    assert gate.bundle_problems(bundle) == [] and gate.evalpack_problems(bundle) == []


def test_the_pack_carries_every_template_pin_file_training_reads():
    """A clara_train module that holds a chat template to a pin file (gemma4.py, qwen35.py: `MANIFEST = HERE /
    "sources" / NAME`) needs that file in the pack, or the eval job on that format cannot load its template in a cut."""
    pinned = dict(manifest.EVALPACK_SOURCES)["training/sources"]
    src = BELLA.parent / "training" / "clara_train"
    if not src.is_dir():
        pytest.skip("needs a checkout: training/ sits beside bella/ only there")
    named = {m[1] for f in sorted(src.glob("*.py"))
             for m in re.finditer(r'(?m)^MANIFEST = HERE / "sources" / "([A-Za-z0-9_.-]+)"$', f.read_text())}
    assert {"gemma4_it.json", "qwen35.json"} <= named
    assert named <= set(pinned)
    assert all((BELLA.parent / "training" / "sources" / n).is_file() for n in pinned)


def test_a_changed_source_file_changes_its_hash_and_the_pack_digest(tree, tmp_path):
    top = with_sources(tree)
    commit_all(top)
    a, _ = cut_and_unpack(tree, tmp_path / "a")
    (top / "training" / "clara_train" / "mod.py").write_text("# changed\n")
    commit_all(top)
    b, _ = cut_and_unpack(tree, tmp_path / "b")
    sha = lambda info: {f["path"]: f["sha256"] for f in info["evalpack"]["files"]}  # noqa: E731
    changed = {p for p in sha(a) if sha(a)[p] != sha(b)[p]}
    assert changed == {"training/clara_train/mod.py"}
    assert a["evalpack"]["sha256"] != b["evalpack"]["sha256"]
    bella_files = lambda info: [f for f in info["files"] if not f["path"].startswith("evalpack/")]  # noqa: E731
    assert bella_files(a) == bella_files(b)


def test_the_gate_refuses_a_pack_whose_hashes_do_not_match(tree, tmp_path):
    import gate

    commit_all(with_sources(tree))
    _, bundle = cut_and_unpack(tree, tmp_path / "u")
    src = bundle / "evalpack" / "evals" / "agent" / "mod.py"
    bj = bundle / "BUNDLE.json"
    shipped_json = bj.read_bytes()

    # Changed in place: both BUNDLE.json's listing and the pack record refuse it.
    src.write_text("# planted\n")
    assert any("evalpack/evals/agent/mod.py: differs from its source" in p for p in gate.bundle_problems(bundle))
    # Changed with BUNDLE.json's listing rewritten to match: the pack record still refuses it.
    info = json.loads(shipped_json)
    for f in info["files"]:
        if f["path"] == "evalpack/evals/agent/mod.py":
            f["sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
    bj.write_text(json.dumps(info))
    problems = gate.evalpack_problems(bundle)
    assert any("lists other files or hashes" in p for p in problems)
    assert any("evals/agent/mod.py: differs from its source" in p for p in problems)
    # The record rewritten too, but not its digest.
    for f in info["evalpack"]["files"]:
        if f["path"] == "evals/agent/mod.py":
            f["sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
    bj.write_text(json.dumps(info))
    assert any("do not hash to its sha256" in p for p in gate.evalpack_problems(bundle))

    bj.write_bytes(shipped_json)
    src.write_text("# evals/agent/mod.py\n")
    assert gate.bundle_problems(bundle) == []
    (bundle / "evalpack" / "evals" / "agent" / "extra.py").write_text("X = 1\n")
    assert any("evalpack/evals/agent/extra.py: not a recorded source" in p for p in gate.evalpack_problems(bundle))
    (bundle / "evalpack" / "evals" / "agent" / "extra.py").unlink()
    (bundle / "evalpack" / "core" / "clara_core" / "lp" / "solve.py").unlink()
    assert any("lp/solve.py: recorded source missing" in p for p in gate.evalpack_problems(bundle))
    # A pack without its record, and a record without its pack.
    info = json.loads(shipped_json)
    del info["evalpack"]
    bj.write_text(json.dumps(info))
    assert gate.evalpack_problems(bundle) == ["evalpack/: present, but BUNDLE.json records no evalpack"]
    shutil.rmtree(bundle / "evalpack")
    assert gate.evalpack_problems(bundle) == []
    bj.write_bytes(shipped_json)
    assert any("recorded source missing" in p for p in gate.evalpack_problems(bundle))


def test_a_cut_refuses_partial_dirty_or_tracked_evalpack_sources(tree, tmp_path):
    top = with_sources(tree)
    shutil.rmtree(top / "core")
    commit_all(top)
    with pytest.raises(SystemExit, match="some evalpack sources but not these:\n  core/clara_core\n  core/schemas"):
        manifest.write_bundle(tree, tmp_path / "x.tar.gz")
    with_sources_core = top / "core" / "clara_core"
    with_sources_core.mkdir(parents=True)
    (with_sources_core / "mod.py").write_text("X = 1\n")
    commit_all(top)
    with pytest.raises(SystemExit, match="some evalpack sources but not these:\n  core/schemas$"):
        manifest.write_bundle(tree, tmp_path / "x.tar.gz")
    (top / "core" / "schemas").mkdir()
    (top / "core" / "schemas" / "mod.json").write_text("{}\n")
    commit_all(top)
    (top / "evals" / "agent" / "mod.py").write_text("# uncommitted\n")
    with pytest.raises(SystemExit, match="evalpack sources have uncommitted changes"):
        manifest.write_bundle(tree, tmp_path / "x.tar.gz")
    (top / "evals" / "agent" / "mod.py").write_text("# evals/agent/mod.py\n")
    (tree / "evalpack").mkdir()
    (tree / "evalpack" / "x.py").write_text("X = 1\n")
    commit_all(top)
    with pytest.raises(SystemExit, match="generated at cut time, never tracked"):
        manifest.write_bundle(tree, tmp_path / "x.tar.gz")
    assert not (tmp_path / "x.tar.gz").exists()
