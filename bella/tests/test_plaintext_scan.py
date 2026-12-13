"""R7: encrypt at rest. After a dry run and a SIGTERM, every file in the synced home and in
CLARA_OUT is an age file or on the cleartext allowlist, and no non-age file carries checkpoint or
log content."""

import hashlib
import importlib.metadata as md
import json
import os
import re
import signal
import stat
from pathlib import Path

import pytest

import bella_testlib as lib
import pack
import preflight

# The allowlist lives in pack-policy.toml and nowhere else; this pins its exact contents. Bundle
# files (code, lock files, RUN_CONTRACT.md, ...) are cleartext only at their exact path with the
# sha256 BUNDLE.json lists.
EXPECTED_SYNC = {".gitignore", "proyectos/*/bella-launcher.ipynb",
                 "proyectos/*/.ipynb_checkpoints/bella-launcher-checkpoint.ipynb"}
EXPECTED_OUT = {"env-summary.txt"}
CONTENT = [
    ("torch zip archive", re.compile(rb"\APK\x03\x04")),
    ("safetensors header", re.compile(rb"\A[\s\S]{8}\{\"(__metadata__|[\w.]+)\":\s*\{\"dtype\"")),
    ("pickle", re.compile(rb"\A\x80[\x02-\x05]")),
    ("json log line", re.compile(rb"\{\"step\": \d+, \"loss\": -?\d")),
    ("progress log line", re.compile(rb"step \d+/\d+ loss \d+\.\d+")),
    ("eval result", re.compile(rb"eval loss \d+\.\d+")),
]
# Bundle files that must hold log-like fixtures to test the checks above, by exact bundle-relative
# path; the content grep skips them there and nowhere else. preflight still holds them to the
# sha256 BUNDLE.json lists, so the exemption covers only the reviewed fixture text.
FIXTURE_FILES = {
    "tests/test_preflight.py": "R4/R7 fixtures: plaintext logs, eval results and launcher progress lines that must be refused",
    "tests/test_plaintext_scan.py": "the log-like line its own allowlist test plants in other bundle files",
}


def content_problems(f, bundle):
    rel = os.path.relpath(f, bundle) if bundle is not None else None
    if rel in FIXTURE_FILES:
        return []
    raw = open(f, "rb").read()
    return [f"{f}: {what}" for what, rx in CONTENT if rx.search(raw)]


def all_files(root):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        out += [os.path.join(dirpath, f) for f in filenames]
    return sorted(out)


def scan(home, outs, bundle):
    """preflight's verdict on the synced home and each run dir, then every file walked (git-ignored
    ones included) with an age header check and, for the cleartext ones, the content grep. The bundle
    is walked too when it sits off the home (on local disk beside the venv), named relative to home."""
    problems = preflight.scan_sync(home, bundle=bundle) + [p for o in outs for p in preflight.scan_out(o)]
    cleartext = []
    roots = [(r, r) for r in (home, *outs)]
    if bundle is not None and Path(home).resolve() not in Path(bundle).resolve().parents:
        roots.append((bundle, home))
    for root, base in roots:
        for f in all_files(root):
            if preflight.is_age(f):
                continue
            problems += content_problems(f, bundle)
            cleartext.append(os.path.relpath(f, base))
    return problems, cleartext


def assert_policy():
    pol = preflight.load_policy()
    assert {r.path for r in pol.scope("sync")} == EXPECTED_SYNC
    assert {r.path for r in pol.scope("out")} == EXPECTED_OUT
    assert "exact bundle-relative path with the sha256 listed in BUNDLE.json" in pol.bundle_reason


@pytest.mark.contract
def test_plaintext_scan_after_sigterm_run_sh(dry_session):
    assert_policy()
    s = dry_session
    assert s["codes"][:2] == [0, 143], "\n".join(s["texts"])
    problems, cleartext = scan(s["home"], s["outs"][:2], s["bundle"])
    assert problems == []
    bundle_rel = os.path.relpath(s["bundle"], s["home"])
    allowed = {".gitignore", "proyectos/p/bella-launcher.ipynb",
               "proyectos/p/.ipynb_checkpoints/bella-launcher-checkpoint.ipynb", "env-summary.txt"}
    assert {c for c in cleartext if not c.startswith(bundle_rel + "/")} == allowed
    assert f"{bundle_rel}/run.sh" in cleartext and f"{bundle_rel}/BUNDLE.json" in cleartext  # bundle scanned
    for out in s["outs"][:2]:
        assert any(p.suffix == ".age" for p in (out / "lora" / "ckpt").iterdir())
    assert re.search(r"checkpoint step-\d{6}\.age (already )?written,? [\d.]+ s after the signal", s["texts"][2])
    assert not s["keys"].job_dir.exists()  # run.sh wiped the job's tmpfs dir


@pytest.mark.contract
def test_plaintext_scan_after_sigterm(dry_session, tmp_path):
    # The notebook path: launch.py -> run.sh -> lora, SIGTERM mid-run, key placed in tmpfs.
    s = dry_session
    out = s["outs"][2]
    assert s["codes"][2] == 143, s["texts"][2]
    assert re.search(r"^hb lora job=none t=\d+s", s["texts"][2], re.M)
    problems, cleartext = scan(s["home"], [out], s["bundle"])
    assert problems == [] and [c for c in cleartext if os.path.dirname(c) == ""] == [".gitignore", "env-summary.txt"]
    assert not (s["keys"].shm / "clara-scan3").exists()  # job.key and scratch wiped on SIGTERM
    # Sealed on the way out: the operator host can verify and decrypt everything.
    dest = tmp_path / "operator"
    assert pack.unpack(out, s["keys"].operator, dest, bundle=s["bundle"]) == []
    stopped = sorted((dest / "lora" / "ckpt").iterdir())[-1]
    assert 0 < int(stopped.name[5:11]) < lib.STEPS  # the SIGTERM checkpoint, mid-run
    assert stopped.read_bytes()[:4] == b"PK\x03\x04"
    assert (dest / "env-summary.txt").read_text().startswith("python: 3.11.")


@pytest.mark.contract
def test_r7_fixture_allowlist_is_path_exact(tmp_path):
    """The fixture exemption is one exact bundle path; a log-like line anywhere else in the bundle,
    or the same file name elsewhere, is still flagged."""
    assert set(FIXTURE_FILES) == {"tests/test_preflight.py", "tests/test_plaintext_scan.py"}
    for rel in FIXTURE_FILES:
        assert (lib.BELLA / rel).is_file()
        assert any(rx.search((lib.BELLA / rel).read_bytes()) for _, rx in CONTENT)  # the entry is needed
    bundle = lib.copy_bundle(tmp_path / "bella")
    assert content_problems(bundle / "tests" / "test_preflight.py", bundle) == []
    line = "lora: step 10/200 loss 1.9876 tok/s 4100\neval loss 1.23\n"
    for rel in ("tests/test_crypto.py", "README.md", "tests/sub/test_preflight.py", "test_preflight.py"):
        p = bundle / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a") as fh:
            fh.write(line)
        found = content_problems(p, bundle)
        assert f"{p}: progress log line" in found and f"{p}: eval result" in found, (rel, found)
    other = tmp_path / "home" / "tests" / "test_preflight.py"
    other.parent.mkdir(parents=True)
    other.write_text(line)
    assert content_problems(other, bundle) != []


PINNED_RE = re.compile(r'^(MODEL|MODEL_REV|DATA|DATA_REV) = "([^"]+)"', re.M)


def pinned_hf() -> dict[str, str]:
    """{hub cache dir name: pinned revision} for the public model and dataset lora_smoke.py loads."""
    c = dict(PINNED_RE.findall((lib.BELLA / "lora_smoke.py").read_text()))
    return {"models--" + c["MODEL"].replace("/", "--"): c["MODEL_REV"],
            "datasets--" + c["DATA"].replace("/", "--"): c["DATA_REV"]}


def hf_file_ok(rel: str, path: str) -> bool:
    parts = rel.split("/")
    if len(parts) < 4 or parts[0] != "hub" or parts[1] not in pinned_hf():
        return False
    rev = pinned_hf()[parts[1]]
    if parts[2] == "snapshots":
        return parts[3] == rev
    if parts[2:] == ["refs", "main"]:
        return open(path).read().strip() == rev
    if parts[2] == "blobs" and len(parts) == 4:
        data = open(path, "rb").read()
        git = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        return parts[3] in (hashlib.sha256(data).hexdigest(), git)
    return False


def home_offences(home, bundle):
    """Every file under $HOME (not .git) that is neither an age file nor on the exact allowlist."""
    import install
    import node_check

    cache = home / ".cache" / "clara"
    venv = cache / "venv"
    site = venv / node_check.SITE_REL
    # As gate.py verify-site holds it: against the bundle's image.toml session_venv. Without it, the image site dir on
    # the node (/tmp/venv-sesion/..., a scratch root) is refused and every venv file counted.
    venv_ok = node_check.venv_problems(venv, None, node_check.image_session_venv(bundle / "image.toml")) == []
    tree = json.loads((venv / node_check.VENV_RECORD).read_text())["tree"] if venv_ok else {}
    lock = install.read_lock()
    wheel_files = set()  # installed by a locked wheel at its locked version, hash intact
    for d in md.distributions(path=[str(site)]):
        name = install.norm(d.metadata["Name"] or "")
        if name in lock and d.version == lock[name][0]:
            wheel_files |= {os.path.normpath(str(d.locate_file(f))) for f in d.files or []
                            if node_check.record_hash_ok(d, f) is not False}
    listed = {f["path"]: f["sha256"] for f in json.loads((bundle / "BUNDLE.json").read_text())["files"]}
    locked = {h for _, hashes in lock.values() for h in hashes}
    launcher = (lib.BELLA / "bella-launcher.ipynb").read_bytes()
    exact = {".gitignore": None, "proyectos/p/bella-launcher.ipynb": launcher,
             "proyectos/p/.ipynb_checkpoints/bella-launcher-checkpoint.ipynb": launcher,
             ".cache/clara/out/env-summary.txt": None}
    bad = []
    for f in all_files(home):
        rel = os.path.relpath(f, home)
        sha = hashlib.sha256(open(f, "rb").read()).hexdigest() if not os.path.islink(f) else None
        if os.path.islink(f) and not rel.startswith(".cache/clara/venv/") and not rel.startswith(".cache/clara/hf/"):
            bad.append(f"{rel}: symlink")
            continue
        if preflight.is_age(f):
            continue
        if rel in exact and (exact[rel] is None or open(f, "rb").read() == exact[rel]):
            continue
        brel = os.path.relpath(f, bundle)
        if not brel.startswith("..") and (brel == "BUNDLE.json" or listed.get(brel) == sha):
            continue
        vrel = os.path.relpath(f, venv)
        if venv_ok and not vrel.startswith(".."):
            if vrel == node_check.VENV_RECORD or os.path.normpath(f) in wheel_files:
                continue
            if vrel == f"{node_check.SITE_REL}/{node_check.IMAGE_PTH}":
                continue  # venv_problems: exactly the recorded image site dirs
            if vrel == f"{node_check.SITE_REL}/{install.RECORD_NAME}":
                continue  # install.py's record: versions and wheel sha256s
            want = tree.get(vrel)
            if want == (f"link:{os.readlink(f)}" if os.path.islink(f) else f"file:{sha}"):
                continue
        if f.endswith(".whl") and sha in locked:
            continue
        hrel = os.path.relpath(f, cache / "hf")
        if not hrel.startswith("..") and hf_file_ok(hrel, f):
            continue
        bad.append(rel)
    return bad


@pytest.mark.contract
def test_real_layout_home_holds_no_plaintext_of_ours(keys):
    """The real layout: CLARA_OUT is $HOME/.cache/clara/out; the session venv and the bundle sit on local disk,
    BELLA_VENV_ROOT/clara-<uid>/{venv,bella}, off $HOME (a testbed run). After a run SIGTERMed
    mid-lora (exit 143) and a normal run that resumes and finishes, every file under $HOME is ciphertext, public
    (locked wheels, pinned HF revisions) or one of the few cleartext files policy allows. The job's tmpfs dir was
    0700 while the run was alive and is gone after each run."""
    home = keys.root / "home"
    bundle = lib.session_home(home)
    lib.make_session_venv(keys.venv)
    env = lib.make_env(keys, key_mode="file", CLARA_OUT=str(keys.real_out))
    script = str(bundle / "run.sh")
    modes = []
    for args, signalled in ((["lora", "--dry-run", lib.ASSISTANT_OFF], True),
                            (["all", "--dry-run", lib.ASSISTANT_OFF], False)):
        keys.place_keyfile()
        live = lib.Live(["bash", script, *args], env)
        live.wait_for(r"lora: step \d+/" if signalled else r"^run: bench$")
        st = os.lstat(keys.job_dir)
        modes.append((stat.S_IMODE(st.st_mode), st.st_uid, stat.S_ISDIR(st.st_mode)))
        if signalled:
            live.proc.send_signal(signal.SIGTERM)
        rc = live.finish(timeout=600)
        assert rc == (143 if signalled else 0), live.text()
        assert not keys.job_dir.exists(), live.text()  # job.key and scratch wiped on this exit path
    assert modes == [(0o700, os.getuid(), True)] * 2
    assert any((keys.real_out / "lora" / "ckpt").glob("step-*.age"))
    assert (keys.real_out / "state" / "report.done.age").exists()
    assert home_offences(home, bundle) == []


@pytest.mark.contract
def test_scan_holds_the_venv_to_image_toml_s_session_venv_under_a_scratch_dir(keys):
    """The node layout: the image venv sits under /tmp (image.toml session_venv), so the session venv's image site dir
    is under a scratch root. The scan takes session_venv from the bundle's image.toml, as gate.py verify-site does, and
    counts no venv file as ours; without it every venv file was an offence."""
    import shutil
    import subprocess
    import sys
    import tempfile

    import node_check

    home = keys.root / "home"
    bundle = lib.session_home(home)
    img = Path(tempfile.mkdtemp(prefix="bella-r7-", dir="/tmp"))
    try:
        site = img / "lib" / "python3.11" / "site-packages"
        site.mkdir(parents=True)
        (img / "pyvenv.cfg").write_text("home = /usr/bin\n")
        venv = keys.cache / "venv"
        subprocess.run([sys.executable, "-I", "-m", "venv", "--without-pip", str(venv)], check=True, timeout=lib.T(120))
        assert node_check.seal_venv(venv, [str(site)], sys.executable, str(img)) == []
        toml = bundle / "image.toml"
        toml.write_text(re.sub(r'(?m)^session_venv = ".*"$', f'session_venv = "{img}"', toml.read_text()))
        lib.stamp_bundle(bundle)
        assert node_check.venv_problems(venv, None, str(img)) == []
        assert home_offences(home, bundle) == []
    finally:
        shutil.rmtree(img)


def test_real_layout_scan_catches_plaintext(keys):
    """The allowlist is exact: our plaintext anywhere under $HOME is named, .cache included; with the bundle on local
    disk, a file under an earlier layout's ~/.cache/clara/bella is plaintext like any other, and so is a bundle file
    under $HOME that differs from BUNDLE.json."""
    home = keys.root / "home"
    bundle = lib.session_home(home)
    lib.make_session_venv(keys.cache / "venv")
    plants = [".cache/clara/out/lora/adapter/adapter_model.safetensors", ".cache/clara/out/commands.log",
              ".cache/clara/tmp/eval.json", ".cache/clara/venv/lib/python3.11/site-packages/notes.txt",
              ".cache/clara/hf/hub/models--Qwen--Qwen2.5-0.5B/snapshots/0000/config.json",
              ".cache/clara/bella/tests/leak.txt", ".cache/clara/pip/x.whl", "proyectos/p/eval.txt"]
    for rel in plants:
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_text("step 1 loss 2.3\n")
    assert home.resolve() not in bundle.resolve().parents
    assert sorted(home_offences(home, bundle)) == sorted(plants)
    # A bundle under $HOME (the layout up to a testbed launch) is admitted only file by file at its BUNDLE.json hashes.
    import shutil

    old = home / ".cache" / "clara" / "bella"
    shutil.copytree(bundle, old, dirs_exist_ok=True)
    with open(old / "README.md", "a") as fh:
        fh.write("changed\n")
    assert sorted(home_offences(home, old)) == sorted(plants + [".cache/clara/bella/README.md"])
