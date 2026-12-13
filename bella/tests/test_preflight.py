"""R4: nothing over 100 MB and nothing in cleartext outside pack-policy.toml under the remote store-synced
root, checked before every run and before any push; CLARA_OUT is age only, with no size limit."""

import json
import os
import re
import shutil
import subprocess
import sys

import pytest

import bella_testlib as lib
import manifest
import preflight

AGE = preflight.AGE_MAGIC
BIG = 110_000_000  # a real-model LoRA checkpoint is ~106 MB


def sparse(path, size, head=None):
    """A sparse file; without `head`, a structurally valid age file of that size."""
    if head is None and size > 1024:
        return lib.age_sized(path, size)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(AGE if head is None else head)
    os.truncate(path, size)


def bare(probs: list[str]) -> list[str]:
    """Problems without the launcher refusal's reason, which check_sync_file appends."""
    return [p.split(" (launcher: ", 1)[0] for p in probs]


def cli(*args, env=None):
    return subprocess.run([sys.executable, str(lib.BELLA / "preflight.py"), *args], capture_output=True, text=True,
                          timeout=lib.T(60), env=env)


@pytest.mark.contract
def test_preflight_rejects_large(tmp_path):
    root = tmp_path / "home"
    sparse(root / "ckpt" / "ok.age", preflight.MAX_BYTES)
    assert preflight.scan_sync(root, bundle=None) == []
    sparse(root / "ckpt" / "big.age", preflight.MAX_BYTES + 1)
    sparse(root / "adapter" / "big.age", preflight.MAX_BYTES + 1)
    probs = preflight.scan_sync(root, bundle=None)
    assert len(probs) == 2 and all("> 100000000" in p for p in probs), probs
    r = cli("--sync-root", str(root))
    assert r.returncode == 1 and "ckpt/big.age" in r.stderr and "adapter/big.age" in r.stderr


@pytest.mark.contract
@pytest.mark.parametrize("rel, content", [
    ("ckpt/step-000004.pt", b"PK\x03\x04" + b"\x00" * 64),
    ("adapter/adapter_model.safetensors", b"\x10\x00\x00\x00\x00\x00\x00\x00{\"w\": {}}"),
    ("lora/log.jsonl", b'{"step": 1, "loss": 2.3}\n'),
    ("train.log", b"step 1 loss 2.3\n"),
    ("report.md", b"# bella run report\n"),
    ("results.json", b"{}\n"),
    ("notes.txt", b"x\n"),
    ("Untitled.ipynb", b"{}\n"),
])
def test_preflight_rejects_plaintext(tmp_path, rel, content):
    home = tmp_path / "home"
    bundle = lib.session_home(home)
    (home / "proyectos" / "p" / "bench.json.age").write_bytes(lib.age_header() + bytes(32))
    assert preflight.scan_sync(home, bundle=bundle) == []  # the documented layout passes
    p = home / "proyectos" / "p" / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)
    assert preflight.scan_sync(home, bundle=bundle) == [f"{p}: cleartext, not on pack-policy.toml"]


def test_git_root_skips_ignored_files(tmp_path):
    root = tmp_path / "home"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / ".gitignore").write_text(".cache/\n")
    sparse(root / ".cache" / "clara" / "hf" / "model.safetensors", preflight.MAX_BYTES + 1, b"\x10" * 8)
    assert preflight.scan_sync(root, bundle=None) == []  # ignored: never pushed
    (root / "stray.log").write_text("loss 1\n")
    assert preflight.scan_sync(root, bundle=None) == [f"{root / 'stray.log'}: cleartext, not on pack-policy.toml"]


@pytest.mark.contract
def test_large_or_plaintext_file_in_home_fails(keys, tmp_path):
    env = lib.make_env(keys)
    work = tmp_path / "run" / "home" / "proyectos" / "p"
    work.mkdir(parents=True)
    for bad in (work / "train.log", work / "ckpt.age"):
        if bad.suffix == ".age":
            sparse(bad, preflight.MAX_BYTES + 1)
        else:
            bad.write_text("step 1 loss 2.3\n")
        r = lib.run_sh(env, "bench", "--dry-run", lib.ASSISTANT_OFF)
        assert r.returncode == 6, r.stdout + r.stderr
        assert str(bad) in r.stderr
        assert not (tmp_path / "run" / "out" / "bench.json.age").exists()  # refused before any stage
        bad.unlink()
    r = lib.run_sh(env, "bench", "--dry-run", lib.ASSISTANT_OFF)
    assert r.returncode == 0, r.stdout + r.stderr


def test_allowlist_is_exact_path_and_hash(tmp_path):
    home = tmp_path / "home"
    bundle = lib.session_home(home)
    out = tmp_path / "out"
    out.mkdir()
    assert preflight.scan_sync(home, bundle=bundle) == [] and preflight.scan_out(out) == []
    # Names of allowlisted files elsewhere are not allowlisted.
    work = home / "proyectos" / "p"
    for name in ("run.sh", "README.md", "uv.lock", "env-summary.txt", "RUN_CONTRACT.md", ".gitignore"):
        (work / name).write_text("step 1 loss 2.3\n")
    probs = preflight.scan_sync(home, bundle=bundle)
    assert sorted(probs) == sorted(f"{work / n}: cleartext, not on pack-policy.toml" for n in
                                   ("run.sh", "README.md", "uv.lock", "env-summary.txt", "RUN_CONTRACT.md", ".gitignore"))
    for n in ("run.sh", "README.md", "uv.lock", "env-summary.txt", "RUN_CONTRACT.md", ".gitignore"):
        (work / n).unlink()
    # A bundle file at its exact path but with other content fails on its sha256 (a walked root,
    # here the unpacked bundle's parent; the git-ignored copy in home is never pushed).
    cache = bundle.parent
    assert preflight.scan_sync(cache, bundle=bundle) == []
    (bundle / "uv.lock").write_text("step 1 loss 2.3\n")
    (bundle / "tests" / "run.sh").write_text("#!/bin/sh\n")
    assert sorted(preflight.scan_sync(cache, bundle=bundle)) == [
        f"{bundle / 'tests' / 'run.sh'}: cleartext, not on pack-policy.toml",
        f"{bundle / 'uv.lock'}: bundle file differs from BUNDLE.json"]
    # In a run dir only env-summary.txt at the top, holding version lines, may be cleartext.
    for rel, text in (("lora/env-summary.txt", "python: 3.11.17\n"), ("run.sh", "#!/bin/sh\n"),
                      ("env-summary.txt", "step 1 loss 2.3 {\"loss\": 1}\n")):
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    assert sorted(preflight.scan_out(out)) == sorted(f"{out / r}: cleartext in a run dir, must be age" for r in
                                                      ("lora/env-summary.txt", "run.sh", "env-summary.txt"))
    (out / "env-summary.txt").write_text("python: 3.11.17\ntorch: 2.11.0+cu128\n")
    assert len(preflight.scan_out(out)) == 2


def test_size_limit_applies_to_synced_tree_only(tmp_path):
    out, home = tmp_path / "out", tmp_path / "home"
    sparse(out / "lora" / "ckpt" / "step-000050.age", BIG)
    home.mkdir()
    assert preflight.scan_out(out) == []
    r = cli("--sync-root", str(home), "--out", str(out))
    assert r.returncode == 0, r.stderr
    shutil.copyfile(out / "lora" / "ckpt" / "step-000050.age", home / "step-000050.age")
    probs = preflight.scan_sync(home, bundle=None)
    assert probs == [f"{home / 'step-000050.age'}: {BIG} bytes > {preflight.MAX_BYTES} (remote store drops it)"]
    assert cli("--sync-root", str(home), "--out", str(out)).returncode == 1


@pytest.mark.contract
def test_documented_session_layout(keys, tmp_path):
    home = keys.root / "home"
    bundle = lib.session_home(home)
    work = home / "proyectos" / "p"
    env = lib.make_env(keys)
    r = lib.run_sh(env, "all", "--dry-run", lib.ASSISTANT_OFF, script=bundle / "run.sh")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "preflight: 0 problems" in r.stdout
    assert subprocess.run([sys.executable, str(bundle / "preflight.py")], env=env, capture_output=True).returncode == 0

    # Progress lines the launcher cell leaves in the notebook keep it allowlisted while the job runs (--live), the
    # checkpoint (written on an explicit save, so it may lag) held to the same check on its own. The Stop check (no
    # --live) refuses both until TESTBED.md step 23 has cleared the outputs.
    nb = json.loads((work / "bella-launcher.ipynb").read_text())
    nb["cells"][0]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": ["hb lora job=none t=60s\n"]}]
    (work / "bella-launcher.ipynb").write_bytes(preflight.notebook_bytes(nb))
    ckpt = work / ".ipynb_checkpoints" / "bella-launcher-checkpoint.ipynb"
    assert preflight.scan_sync(home, bundle=bundle, live=True) == []
    shutil.copyfile(work / "bella-launcher.ipynb", ckpt)
    assert preflight.scan_sync(home, bundle=bundle, live=True) == []
    stop = preflight.scan_sync(home, bundle=bundle)
    assert sorted(bare(stop)) == sorted(f"{p}: cleartext, not on pack-policy.toml" for p in (
        work / "bella-launcher.ipynb", ckpt)), stop
    assert all(preflight.STOP_OUTPUTS in p for p in stop), stop

    # Not allowlisted: a second cell, a rich output, the tarball left behind.
    extra = dict(nb, cells=nb["cells"] + [{"cell_type": "code", "source": "print(1)", "metadata": {}, "outputs": [],
                                           "execution_count": None}])
    rich = json.loads(json.dumps(nb))
    rich["cells"][0]["outputs"] = [{"output_type": "display_data", "data": {"image/png": "iVBOR"}, "metadata": {}}]
    tarball = work / "bella.tar.gz"
    lib.cut_bella(tarball)
    for body in (extra, rich):
        (work / "Copy-bella-launcher.ipynb").write_text("{}")  # never allowlisted, whatever it holds
        (work / "bella-launcher.ipynb").write_bytes(preflight.notebook_bytes(body))
        probs = preflight.scan_sync(home, bundle=bundle)
        assert f"{work / 'bella-launcher.ipynb'}: cleartext, not on pack-policy.toml" in bare(probs)
        assert any("Copy-bella-launcher.ipynb" in p for p in probs)
        assert f"{tarball}: the upload bundle; unpack it outside the synced tree and delete it (README.md)" in probs
    r = lib.run_sh(env, "bench", "--dry-run", "--force", lib.ASSISTANT_OFF, script=bundle / "run.sh")
    assert r.returncode == 6 and "bella.tar.gz: the upload bundle" in r.stderr


def test_every_symlink_in_synced_tree_fails(tmp_path):
    root, outside = tmp_path / "home", tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "plain.log").write_text("step 1 loss 2.3\n")
    root.mkdir()
    (root / "linkdir").symlink_to(outside)
    (root / "link.age").symlink_to(outside / "plain.log")
    probs = preflight.scan_sync(root, bundle=None)
    assert sorted(probs) == [f"{root / 'link.age'}: symlink", f"{root / 'linkdir'}: symlink"]
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    assert sorted(preflight.scan_sync(root, bundle=None)) == [f"{root / 'link.age'}: symlink",
                                                              f"{root / 'linkdir'}: symlink"]
    out = tmp_path / "out"
    out.mkdir()
    (out / "x.age").symlink_to(outside / "plain.log")
    assert preflight.scan_out(out) == [f"{out / 'x.age'}: symlink"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads mode-000 files")
def test_bad_names_unreadable_and_missing_roots(keys, tmp_path):
    root, out = tmp_path / "home", tmp_path / "out"
    root.mkdir()
    out.mkdir()
    bad = os.fsdecode(b"bad\xff.log")
    (root / bad).write_text("x\n")
    locked = root / "locked.age"
    sparse(locked, 64)
    os.chmod(locked, 0)
    (out / bad).write_text("x\n")
    sparse(out / "locked.age", 64)
    os.chmod(out / "locked.age", 0)
    try:
        r = cli("--sync-root", str(root), "--out", str(out))
        assert r.returncode == 1 and "Traceback" not in r.stderr, r.stderr
        assert r.stderr.count("bad\\xff.log") == 2 and r.stderr.count("locked.age: unreadable") == 2, r.stderr
        r = subprocess.run([sys.executable, str(lib.BELLA / "manifest.py"), "check", "--staged", str(out)],
                           capture_output=True, text=True, timeout=lib.T(60))
        assert r.returncode == 1 and "Traceback" not in r.stderr, r.stderr
        assert "bad\\xff.log: cleartext" in r.stdout and "locked.age: unreadable" in r.stdout
    finally:
        os.chmod(locked, 0o600)
        os.chmod(out / "locked.age", 0o600)
    for args in (["--sync-root", str(tmp_path / "nope")], ["--sync-root", str(root), "--out", str(tmp_path / "nope")]):
        r = cli(*args)
        assert r.returncode == 1 and "does not exist" in r.stderr
    r = subprocess.run([sys.executable, str(lib.BELLA / "manifest.py"), "check", "--staged", str(tmp_path / "nope")],
                       capture_output=True, text=True, timeout=lib.T(60))
    assert r.returncode == 1 and "does not exist" in r.stdout


PROGRESS = ["hb lora job=none t=60s phase=train step=4 loss=2.3456 tok_s=1200\n", "launch: alive t=61s\n",
            "lora: step 10/200 loss 1.9876 tok/s 4100\n"]


@pytest.mark.contract
@pytest.mark.parametrize("variant", ["progress", "arbitrary-text", "secret-in-output", "extra-metadata",
                                     "cell-metadata", "extra-output-key", "oversized"])
def test_launcher_outputs_and_metadata_checked(tmp_path, variant):
    home = tmp_path / "home"
    bundle = lib.session_home(home)
    work = home / "proyectos" / "p"
    nb = json.loads((work / "bella-launcher.ipynb").read_text())
    out = {"output_type": "stream", "name": "stdout", "text": list(PROGRESS)}
    nb["cells"][0]["outputs"] = [out]
    nb["cells"][0]["execution_count"] = 1
    if variant == "arbitrary-text":
        out["text"].append("node: python 3.11.17 /home/jovyan/data/private.csv\n")
    elif variant == "secret-in-output":
        out["text"].append(f"hb lora job=hf_{'Ab3' * 12} t=60s\n")  # well-formed, but a token
    elif variant == "extra-metadata":
        nb["metadata"]["clara_notes"] = {"text": "results: eval loss 1.23"}
    elif variant == "cell-metadata":
        nb["cells"][0]["metadata"] = {"tags": ["eval loss 1.23"]}
    elif variant == "extra-output-key":
        out["metadata"] = {"note": "x"}
    elif variant == "oversized":
        out["text"] = PROGRESS[:1] * 1000  # every line well-formed, 66 KB in all
    for p in (work / "bella-launcher.ipynb", work / ".ipynb_checkpoints" / "bella-launcher-checkpoint.ipynb"):
        p.write_bytes(preflight.notebook_bytes(nb))
    probs = preflight.scan_sync(home, bundle=bundle, live=True)
    if variant == "progress":
        assert probs == []
        assert preflight.launcher_problem(work / "bella-launcher.ipynb", LAUNCHER_SHA) is None
        # Before the session ends (no --live) the outputs must be cleared (TESTBED.md step 23).
        assert preflight.launcher_problem(work / "bella-launcher.ipynb", LAUNCHER_SHA,
                                          live=False) == preflight.STOP_OUTPUTS
        assert len(preflight.scan_sync(home, bundle=bundle)) == 2
        return
    assert sorted(bare(probs)) == sorted(f"{p}: cleartext, not on pack-policy.toml" for p in (
        work / "bella-launcher.ipynb", work / ".ipynb_checkpoints" / "bella-launcher-checkpoint.ipynb")), probs


LAUNCHER_SHA = preflight.launcher_sha256()
DUP_OUTPUTS = '"outputs": [{"name": "stdout", "output_type": "stream", "text": "eval loss 1.23 on gold set\\n"}], '


def crafted_launcher(variant: str) -> bytes:
    """The committed launcher with one crafted change of the kind json.loads hides or a key-only
    allowlist lets through."""
    raw = (lib.BELLA / "bella-launcher.ipynb").read_bytes()
    nb = json.loads(raw)
    cell = nb["cells"][0]
    if variant == "duplicate-key":  # json.loads keeps the last "outputs"; remote store gets both
        return raw.replace(b'   "outputs": [],', b"   " + DUP_OUTPUTS.encode() + b'"outputs": [],', 1)
    if variant == "u-escape":  # spells hf_ past the secret scan
        return raw.replace(b'"display_name": "Python 3"', b'"display_name": "\\u0068f_Ab3Ab3Ab3Ab3Ab3Ab3Ab3Ab3Ab3Ab3"', 1)
    if variant == "not-canonical":
        return json.dumps(nb).encode()
    if variant == "kernelspec-text":
        nb["metadata"]["kernelspec"]["display_name"] = "eval loss 1.23 on the private gold set"
    elif variant == "kernelspec-nested":
        nb["metadata"]["kernelspec"]["env"] = {"note": "results"}
    elif variant == "language-info-extra":
        nb["metadata"]["language_info"] = {"name": "python", "version": "3.11.17", "notes": "anything"}
    elif variant == "execution-count-text":
        cell["execution_count"] = "eval loss 1.23"
    elif variant == "cell-id":
        cell["id"] = "eval loss 1.23"
    elif variant == "nbformat-text":
        nb["nbformat_minor"] = "eval loss 1.23"
    elif variant == "nbformat-major":
        nb["nbformat"] = 5
    return preflight.notebook_bytes(nb)


@pytest.mark.contract
@pytest.mark.parametrize("variant", ["duplicate-key", "u-escape", "not-canonical", "kernelspec-text",
                                     "kernelspec-nested", "language-info-extra", "execution-count-text", "cell-id",
                                     "nbformat-text", "nbformat-major"])
def test_launcher_raw_bytes_and_values_checked(tmp_path, variant):
    home = tmp_path / "home"
    bundle = lib.session_home(home)
    work = home / "proyectos" / "p"
    assert preflight.launcher_problem(work / "bella-launcher.ipynb", LAUNCHER_SHA) is None
    body = crafted_launcher(variant)
    for p in (work / "bella-launcher.ipynb", work / ".ipynb_checkpoints" / "bella-launcher-checkpoint.ipynb"):
        p.write_bytes(body)
    assert preflight.launcher_problem(work / "bella-launcher.ipynb", LAUNCHER_SHA) is not None
    assert sorted(bare(preflight.scan_sync(home, bundle=bundle))) == sorted(
        f"{p}: cleartext, not on pack-policy.toml" for p in (
            work / "bella-launcher.ipynb", work / ".ipynb_checkpoints" / "bella-launcher-checkpoint.ipynb"))


@pytest.mark.contract
@pytest.mark.parametrize("split", ["hf-token", "age-identity", "across-outputs"])
def test_secret_split_across_stream_items_refused(tmp_path, split):
    """Each item of a stream text list is a progress line fragment and holds no whole secret, so the
    raw-bytes scan missed it; the joined text is scanned too."""
    nb = json.loads((lib.BELLA / "bella-launcher.ipynb").read_text())
    if split == "hf-token":
        outs = [{"output_type": "stream", "name": "stdout", "text": ["hb lora job=hf_Ab3Ab3Ab3Ab3Ab3Ab3",
                                                                       "Ab3Ab3Ab3Ab3Ab3Ab3 t=60s\n"]}]
    elif split == "age-identity":
        outs = [{"output_type": "stream", "name": "stdout", "text": ["hb lora job=AGE-SECRET-",
                                                                       "KEY-1QQQQQQQQQQQQQQQQQQQQQQQQ t=60s\n"]}]
    else:
        outs = [{"output_type": "stream", "name": "stdout", "text": ["hb lora job=hf_Ab3Ab3Ab3Ab3Ab3Ab3"]},
                {"output_type": "stream", "name": "stdout", "text": ["Ab3Ab3Ab3Ab3Ab3Ab3 t=60s\n"]}]
    nb["cells"][0]["outputs"] = outs
    p = tmp_path / "bella-launcher.ipynb"
    p.write_bytes(preflight.notebook_bytes(nb))
    raw = p.read_bytes().decode()
    assert not any(pat.search(raw) for _, pat in manifest.SECRET_PATTERNS)  # invisible to the raw scan
    problem = preflight.launcher_problem(p, LAUNCHER_SHA)
    # Split across two outputs, the first fragment is no progress line on its own: refused earlier.
    assert problem is not None and (split == "across-outputs" or problem.startswith("secret pattern")), problem



PREFIXED_HF = "xhf_" + "Ab3" * 12


@pytest.mark.contract
@pytest.mark.parametrize("where", ["cell-id", "job-field", "name-field", "short-hf-in-job", "age-in-job"])
def test_prefixed_token_in_cell_id_or_progress_field_refused(tmp_path, where):
    """The token patterns (hf_..., ghp_...) began with a word boundary, so a token behind a word
    character ('xhf_...') in a cell id or a job= field passed the launcher check. They match anywhere now, and
    no cell id or progress-line field may hold hf_ or AGE-SECRET-KEY at any length."""
    from redact import redact

    assert any(pat.search(PREFIXED_HF) for _, pat in manifest.SECRET_PATTERNS)
    assert any(pat.search("xghp_" + "Ab3" * 11) for _, pat in manifest.SECRET_PATTERNS)
    assert redact(f"job={PREFIXED_HF}") == "job=x[REDACTED]"
    nb = json.loads((lib.BELLA / "bella-launcher.ipynb").read_text())
    nb["nbformat_minor"] = 5
    cell = nb["cells"][0]
    cell.update(id="a1b2c3d4-0001", execution_count=1)
    line = {"cell-id": None, "job-field": f"hb lora job={PREFIXED_HF} t=60s\n",
            "name-field": f"hb {PREFIXED_HF} job=none t=60s\n", "short-hf-in-job": "hb lora job=xhf_Ab3 t=60s\n",
            "age-in-job": "hb lora job=xage-secret-key-1 t=60s\n"}[where]
    if line is None:
        cell["id"] = PREFIXED_HF
    else:
        assert preflight.PROGRESS_RE.fullmatch(line.rstrip("\n"))  # well-formed: only the field gives it away
        cell["outputs"] = [{"output_type": "stream", "name": "stdout", "text": [PROGRESS[0], line]}]
    p = tmp_path / "bella-launcher.ipynb"
    p.write_bytes(preflight.notebook_bytes(nb))
    problem = preflight.launcher_problem(p, LAUNCHER_SHA)
    assert problem is not None and ("token prefix" in problem or problem.startswith("secret pattern")), problem
    cell["id"], cell["outputs"] = "a1b2c3d4-0001", [{"output_type": "stream", "name": "stdout", "text": list(PROGRESS)}]
    p.write_bytes(preflight.notebook_bytes(nb))
    assert preflight.launcher_problem(p, LAUNCHER_SHA) is None

def test_launcher_as_jupyter_saves_it_passes(tmp_path):
    """What JupyterLab writes after a run that printed progress lines: nbformat 4.5 with a cell id,
    ipykernel's kernelspec and language_info, an execution count."""
    nb = json.loads((lib.BELLA / "bella-launcher.ipynb").read_text())
    nb["nbformat_minor"] = 5
    nb["metadata"] = {"kernelspec": preflight.NB_KERNELSPECS[1],
                      "language_info": {**preflight.NB_LANGUAGE_INFO, "version": "3.11.9"}}
    nb["cells"][0].update(id="a1b2c3d4-0001", execution_count=3,
                          outputs=[{"output_type": "stream", "name": "stdout", "text": list(PROGRESS)}])
    p = tmp_path / "bella-launcher.ipynb"
    p.write_bytes(preflight.notebook_bytes(nb))
    assert preflight.launcher_problem(p, LAUNCHER_SHA) is None


@pytest.mark.contract
def test_post_run_preflight_beats_chunk_exit(keys):
    """A lora chunk that ends with exit 75 while the synced home picked up cleartext exits 6."""
    env = lib.make_env(keys)
    live = lib.Live(["bash", str(lib.BELLA / "run.sh"), "lora", "--dry-run", lib.ASSISTANT_OFF, "--max-minutes",
                     "0.001"], env)
    live.wait_for(r"^run: lora$")  # the pre-run preflight has passed
    (keys.root / "home" / "stray.log").write_text("step 1 loss 2.3\n")
    rc = live.finish(timeout=300)
    assert "finished a 0.001-min chunk" in live.text(), live.text()
    assert rc == 6 and "preflight fails after the run; do not push" in live.text(), live.text()


def readme_session_commands() -> list[str]:
    text = (lib.BELLA / "README.md").read_text().split("## In a testbed session")[1].split("\n## ")[0]
    return [ln.strip()[1:] for ln in text.splitlines() if ln.strip().startswith("!")]


def launcher_unpack() -> str:
    """The launcher cell from its first line to the line that sets BELLA_JOB: the job constant and the unpack."""
    cell = "".join(json.loads((lib.BELLA / "bella-launcher.ipynb").read_text())["cells"][0]["source"])
    return cell[:cell.index('os.environ["BELLA_JOB"] = BELLA_JOB')]


@pytest.mark.contract
def test_readme_session_steps_leave_nothing_to_push(tmp_path, monkeypatch):
    """The launcher cell's unpack, run as written in a fresh session home, leaves the bundle on local disk in
    BELLA_VENV_ROOT/clara-<uid>/bella (a testbed run: from the network-mounted home the contract suite outran a launch), the
    tarball's sha256 recorded in ~/.cache/clara, the tarball gone, nothing in ~/.cache/clara/bella and nothing
    preflight refuses; preflight's Stop scan and gate.py verify-bundle find the bundle there; the README's session
    commands run nothing from the synced tree or the home cache."""
    import hashlib

    cmds = readme_session_commands()
    assert not any("tar " in c for c in cmds), "the launcher cell unpacks; the README repeats no tar line"
    home = tmp_path / "home"
    work = home / "proyectos" / "p"
    work.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(home)], check=True)
    (home / ".gitignore").write_text(".cache/\n")
    lib.cut_bella(work / "bella.tar.gz")
    sha = hashlib.sha256((work / "bella.tar.gz").read_bytes()).hexdigest()
    shutil.copyfile(lib.BELLA / "bella-launcher.ipynb", work / "bella-launcher.ipynb")
    root = lib.venv_root(tmp_path)
    local = lib.session_venv(root).parent
    stale = local / "bella" / "stale.py"
    stale.parent.mkdir(parents=True)
    stale.write_text("x = 1\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("BELLA_VENV_ROOT", str(root))
    monkeypatch.chdir(work)
    exec(compile(launcher_unpack(), "launcher-unpack", "exec"), {})
    bundle = local / "bella"
    cache = home / ".cache" / "clara"
    assert not (work / "bella.tar.gz").exists() and (bundle / "BUNDLE.json").is_file()
    assert not stale.exists(), "the old bundle tree is removed before the fresh extract"
    assert (cache / "bundle.sha256").read_text() == sha + "\n" and not (cache / "bella").exists()
    assert preflight.scan_sync(home, bundle=bundle) == []
    shm = tmp_path / "shm"
    shm.mkdir()
    problems, scopes = preflight.after_wipe(home, cache, shm, bundle=bundle)
    assert problems == [] and any(ln.startswith(f"scanned {bundle.resolve()}: bundle on local disk, ")
                                  for ln in scopes), scopes
    r = subprocess.run([sys.executable, "-I", "-S", "-B", str(bundle / "gate.py"), "verify-bundle"],
                       capture_output=True, text=True,
                       timeout=lib.T(120), env={"PATH": os.environ["PATH"], "HOME": str(home)})
    assert r.returncode == 0 and "gate: bundle matches BUNDLE.json" in r.stdout, r.stdout + r.stderr
    # A rerun without the tarball reuses the unpacked bundle and keeps the record.
    exec(compile(launcher_unpack(), "launcher-unpack", "exec"), {})
    assert (bundle / "BUNDLE.json").is_file()
    assert (cache / "bundle.sha256").read_text() == sha + "\n"
    named = [c for c in cmds if "bella/" in c]
    assert named and all("/tmp/clara-$(id -u)/bella/" in c and "~/.cache/clara/bella" not in c for c in named), cmds
    assert any("/tmp/clara-$(id -u)/bella/session_setup.sh" in c for c in cmds)


@pytest.mark.contract
@pytest.mark.parametrize("line", ["hb lora job=\u65e5\u672c\u8a9e t=60s\n", "hb lora job=x t=\uff16\uff10s\n",
                                  "launch: alive t=\u0663s\n", "lora: step 1/\u0662 loss 1.2300 tok/s 4100\n",
                                  "hb l\u00f6ra job=x t=60s\n"])
def test_launcher_progress_lines_are_ascii(tmp_path, line):
    """\\d and \\w in a str pattern take any script's digits and letters, so a progress line could carry
    arbitrary non-ASCII text into the pushed notebook. The value checks are ASCII-only now."""
    import re

    import heartbeat
    import hub
    from crypto import TEMP_RE

    assert re.fullmatch(heartbeat.PROGRESS_RE.pattern, line.rstrip("\n"))  # what the old check let through
    assert not heartbeat.PROGRESS_RE.fullmatch(line.rstrip("\n"))
    home = tmp_path / "home"
    bundle = lib.session_home(home)
    work = home / "proyectos" / "p"
    nb = json.loads((work / "bella-launcher.ipynb").read_text())
    nb["cells"][0]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": list(PROGRESS) + [line]}]
    nb["cells"][0]["execution_count"] = 1
    for p in (work / "bella-launcher.ipynb", work / ".ipynb_checkpoints" / "bella-launcher-checkpoint.ipynb"):
        p.write_bytes(preflight.notebook_bytes(nb))
    probs = preflight.scan_sync(home, bundle=bundle)
    assert sorted(bare(probs)) == sorted(f"{p}: cleartext, not on pack-policy.toml" for p in (
        work / "bella-launcher.ipynb", work / ".ipynb_checkpoints" / "bella-launcher-checkpoint.ipynb")), probs
    for pat, name in ((hub.STEP_RE, "step-\uff10\uff10\uff10\uff10\uff10\uff11.age"),
                      (TEMP_RE, ".x.age.tmp-\u0661\u0662"), (preflight.TEMP_RE, ".x.age.tmp-\u0661\u0662"),
                      (preflight.NB_PY_VERSION, "3.11.\u0661\u0667")):
        assert not pat.fullmatch(name), (pat.pattern, name)


def plant(work, kind):
    """One file of a kind the synced home must not hold; returns the paths preflight must name."""
    launcher = work / "bella-launcher.ipynb"
    ckpt = work / ".ipynb_checkpoints" / "bella-launcher-checkpoint.ipynb"
    if kind == "launcher-with-output":
        # Progress lines are the run's expected state; any other text is not.
        nb = json.loads(launcher.read_text())
        nb["cells"][0]["outputs"] = [{"output_type": "stream", "name": "stdout",
                                      "text": [*PROGRESS, "eval loss 1.23 on the gold set\n"]}]
        for p in (launcher, ckpt):
            p.write_bytes(preflight.notebook_bytes(nb))
        return [launcher, ckpt]
    if kind == "checkpoint-differs":
        # The checkpoint is held to the launcher's check on its own: a count is fine, a source edit is not.
        nb = json.loads(launcher.read_text())
        nb["cells"][0]["execution_count"] = 2
        ckpt.write_bytes(preflight.notebook_bytes(nb))
        assert preflight.scan_sync(work.parent.parent, bundle=lib.session_bundle(work.parent.parent)) == []
        src = nb["cells"][0]["source"]
        nb["cells"][0]["source"] = ("".join(src) if isinstance(src, list) else src) + "\nprint(1)\n"
        ckpt.write_bytes(preflight.notebook_bytes(nb))
        return [ckpt]
    p = work / {"plaintext": "notes.txt", "other-notebook": "analysis.ipynb", "bundle-file-elsewhere": "run.sh",
                "malformed-age": "bench.json.age", "symlink": "data", "tarball": "bella.tar.gz",
                "nested-gitignore": ".gitignore", "job-key-part": "job.key"}[kind]
    if kind == "other-notebook":
        shutil.copyfile(launcher, p)
    elif kind == "bundle-file-elsewhere":
        shutil.copyfile(lib.BELLA / "run.sh", p)
    elif kind == "malformed-age":
        p.write_bytes(preflight.AGE_MAGIC + b"-> X25519 short\n")
    elif kind == "symlink":
        p.symlink_to(work / "bench.json.age")
    elif kind == "tarball":
        lib.cut_bella(p)
    elif kind == "nested-gitignore":
        p.write_text(".cache/\n")
    elif kind == "job-key-part":
        p.write_text("# public key: age1...\n")
    else:
        p.write_text("eval loss 1.23\n")
    return [p]


@pytest.mark.contract
@pytest.mark.parametrize("kind", ["plaintext", "launcher-with-output", "checkpoint-differs", "other-notebook",
                                  "bundle-file-elsewhere", "malformed-age", "symlink", "tarball", "nested-gitignore",
                                  "job-key-part"])
def test_synced_home_admits_only_age_cleared_launcher_and_bundle_files(tmp_path, kind):
    """Decision 7: under the synced home only age files, the launcher with cleared outputs (and
    JupyterLab's identical checkpoint of it), the bundle's own files at their BUNDLE.json hashes and
    the home's .gitignore pass; one planted file of each other kind is named."""
    home = tmp_path / "home"
    bundle = lib.session_home(home)
    work = home / "proyectos" / "p"
    (work / "bench.json.age").write_bytes(lib.age_header() + bytes(32))
    assert preflight.scan_sync(home, bundle=bundle) == []
    assert preflight.scan_sync(bundle.parent, bundle=bundle) == []  # the bundle files themselves
    bad = plant(work, kind)
    probs = preflight.scan_sync(home, bundle=bundle)
    assert sorted({p.split(": ", 1)[0] for p in probs}) == sorted(str(p) for p in bad), probs
    r = cli("--sync-root", str(home), "--bundle", str(bundle))
    assert r.returncode == 1 and all(str(p) in r.stderr for p in bad), r.stderr


@pytest.mark.contract
def test_synced_home_committed_file_refused(tmp_path):
    """Preflight read only untracked, modified and staged paths of a git home, so a committed file,
    which the push publishes, was never scanned. Every tracked file is scanned now."""
    from pyrage import x25519

    home = tmp_path / "home"
    bundle = lib.session_home(home)
    assert preflight.scan_sync(home, bundle=bundle) == []
    notes = home / "proyectos" / "p" / "notes.txt"
    notes.write_text(f"key {x25519.Identity.generate()}\n")
    git = ["git", "-C", str(home), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "add", "-f", str(notes)], check=True)
    subprocess.run([*git, "commit", "-qm", "notes"], check=True)
    assert "notes.txt" not in subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True).stdout
    assert f"{notes}: cleartext, not on pack-policy.toml" in preflight.scan_sync(home, bundle=bundle)
    r = cli("--sync-root", str(home), "--bundle", str(bundle))
    assert r.returncode == 1 and str(notes) in r.stderr, r.stderr


# --- --after-wipe: the Stop step's secret scan ----------------------------------------------------

def hf_token() -> str:
    """Token-shaped, built at run time: no literal in the bundle matches the scan."""
    import secrets
    import string

    alnum = string.ascii_letters + string.digits
    return "hf" + "_" + "".join(secrets.choice(alnum) for _ in range(34))


def wipe_layout(tmp_path):
    """The documented layout after a run and wipe-job: a git home, the bundle, out, tmp, the session
    venv's site-packages and the HF blob store in ~/.cache/clara, an empty tmpfs root."""
    home = tmp_path / "home"
    home.mkdir()
    subprocess.run(["git", "init", "-q", str(home)], check=True)
    (home / ".gitignore").write_text(".cache/\n")
    (home / "proyectos" / "p").mkdir(parents=True)
    cache = home / ".cache" / "clara"
    # The bundle's files as unpacked (lib.session_home cuts a tarball, which needs a clean tree).
    lib.copy_bundle(cache / "bella")
    (cache / "out").mkdir()
    lib.age_sized(cache / "out" / "lora" / "ckpt" / "step-000004.pt.age", 4096)
    (cache / "tmp").mkdir()
    site = cache / "venv" / "lib" / "python3.11" / "site-packages"
    site.mkdir(parents=True)
    (cache / "venv" / "bin").mkdir()
    (cache / "venv" / "bin" / "python").symlink_to(sys.executable)
    blobs = cache / "hf" / "hub" / "models--Qwen--Qwen2.5-0.5B" / "blobs"
    blobs.mkdir(parents=True)
    snap = blobs.parent / "snapshots" / "abc"
    snap.mkdir(parents=True)
    shm = tmp_path / "shm"
    shm.mkdir()
    (shm / "clara.lock").write_bytes(b"")  # the node lock is not a job dir
    return home, cache, shm, site, blobs


def wipe_cli(home, shm, *extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLARA_", "BELLA_"))}
    env.update(HOME=str(home), BELLA_SHM_ROOT=str(shm))
    return cli("--after-wipe", "--sync-root", str(home), *extra, env=env)


@pytest.mark.contract
def test_after_wipe_clean_tree_reports_zero_and_names_its_scopes(tmp_path):
    home, cache, shm, site, blobs = wipe_layout(tmp_path)
    # The two stores that are not scanned: a token there is not reported, and the report says so.
    tok = hf_token()
    (site / "vendored.py").write_text(f"EXAMPLE = '{tok}'\n")
    (blobs / "0123abcd").write_text(tok)
    (blobs.parent / "snapshots" / "abc" / "model.safetensors").symlink_to(blobs / "0123abcd")
    problems, scopes = preflight.after_wipe(home, cache, shm)
    assert problems == [], problems
    r = wipe_cli(home, shm)
    assert r.returncode == 0 and r.stdout.endswith("preflight: 0 problems\n"), (r.stdout, r.stderr)
    c, s = cache.resolve(), shm.resolve()
    for line in (f"preflight: after-wipe scanned {home.resolve()}: synced home,",
                 f"preflight: after-wipe scanned {c}: cache,",
                 f"preflight: after-wipe skipped {c}/venv/lib/python3.11/site-packages: session venv site-packages, not scanned\n",
                 f"preflight: after-wipe skipped {c}/hf/hub/*/blobs: HF hub blob store (binary model files), not scanned\n",
                 "preflight: after-wipe skipped symlinks: not followed\n",
                 f"preflight: after-wipe checked {s}/clara-*: must be gone\n"):
        assert line in r.stdout, (line, r.stdout)
    assert "Hugging Face hf_ token" in r.stdout and "age identity" in r.stdout
    assert tok not in r.stdout + r.stderr


@pytest.mark.contract
@pytest.mark.parametrize("where", ["out", "tmp", "bundle", "home", "home-committed"])
@pytest.mark.parametrize("secret", ["hf", "age"])
def test_after_wipe_finds_a_planted_secret_without_printing_it(tmp_path, where, secret):
    from pyrage import x25519

    home, cache, shm, _, _ = wipe_layout(tmp_path)
    value = hf_token() if secret == "hf" else str(x25519.Identity.generate())
    what = "Hugging Face hf_ token" if secret == "hf" else "age identity"
    target = {"out": cache / "out" / "lora" / "run.log",
              "tmp": cache / "tmp" / "pip-build" / "token",
              "bundle": cache / "bella" / "jobs" / "notes.txt",
              "home": home / "proyectos" / "p" / "scratch.txt",
              "home-committed": home / "proyectos" / "p" / "kept.txt"}[where]
    target.parent.mkdir(parents=True, exist_ok=True)
    # Binary around it, as in a crash dump or a pickled state: still found.
    target.write_bytes(b"\x00\x01step 3\n" + value.encode() + b"\n\xff\xfe")
    if where == "home-committed":
        git = ["git", "-C", str(home), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run([*git, "add", "-f", str(target)], check=True)
        subprocess.run([*git, "commit", "-qm", "kept"], check=True)
    problems, _ = preflight.after_wipe(home, cache, shm)
    hit = f"{target.resolve()}: secret pattern ({what})"
    assert hit in problems, problems
    assert not any(value in p for p in problems)
    r = wipe_cli(home, shm)
    assert r.returncode == 1 and f"preflight: FAIL {hit}" in r.stderr, r.stderr
    assert value not in r.stdout + r.stderr


@pytest.mark.contract
def test_after_wipe_finds_a_secret_across_a_chunk_boundary(tmp_path, monkeypatch):
    home, cache, shm, _, _ = wipe_layout(tmp_path)
    monkeypatch.setattr(preflight, "WIPE_CHUNK", 4096)
    monkeypatch.setattr(preflight, "WIPE_OVERLAP", 256)
    big = cache / "tmp" / "state.bin"
    big.write_bytes(b"\x00" * 4080 + hf_token().encode() + b"\x00" * 5000)
    assert f"{big.resolve()}: secret pattern (Hugging Face hf_ token)" in preflight.after_wipe(home, cache, shm)[0]


@pytest.mark.contract
def test_after_wipe_cache_outside_the_skips_is_scanned(tmp_path):
    """Only the venv's site-packages and the blob store are skipped: the venv's bin, the HF snapshot
    and refs dirs, and a blobs dir anywhere else are scanned."""
    home, cache, shm, _, blobs = wipe_layout(tmp_path)
    planted = [cache / "venv" / "bin" / "activate", blobs.parent / "refs" / "main",
               cache / "out" / "hub" / "x" / "blobs" / "b", cache / "pip" / "http" / "c"]
    for p in planted:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"x {hf_token()}\n")
    problems, _ = preflight.after_wipe(home, cache, shm)
    assert sorted(problems) == sorted(f"{p.resolve()}: secret pattern (Hugging Face hf_ token)" for p in planted)


@pytest.mark.contract
@pytest.mark.parametrize("kind", ["dir", "empty-dir", "file"])
def test_after_wipe_leftover_job_tmpfs_dir_is_a_problem(tmp_path, kind):
    home, cache, shm, _, _ = wipe_layout(tmp_path)
    left = shm / "clara-lora-gemma-2-2b-dolly"
    if kind == "file":
        left.write_bytes(b"")
    else:
        left.mkdir(mode=0o700)
        if kind == "dir":
            (left / "job.key").write_bytes(b"x")
    problems, _ = preflight.after_wipe(home, cache, shm)
    assert problems == [f"{left.resolve()}: job tmpfs dir left after wipe-job"], problems
    r = wipe_cli(home, shm)
    assert r.returncode == 1 and f"preflight: FAIL {left.resolve()}: job tmpfs dir left after wipe-job" in r.stderr


@pytest.mark.contract
def test_after_wipe_refuses_live(tmp_path):
    home, _, shm, _, _ = wipe_layout(tmp_path)
    r = wipe_cli(home, shm, "--live")
    assert r.returncode == 2 and "--after-wipe" in r.stderr


@pytest.mark.contract
@pytest.mark.parametrize("where", ["out", "tmp", "home"])
@pytest.mark.parametrize("wrap", ["bare", "base64", "base64-wrapped"])
def test_after_wipe_finds_the_operator_blob(tmp_path, where, wrap):
    """The blob's token and identity are base64: only the blob prefix and the decoded rescan see them. A pasted blob
    is text: the file holds no NUL (the binary case is test_after_wipe_binary_file_gets_patterns_not_base64)."""
    import base64
    import textwrap

    from pyrage import x25519
    from keys import blob

    home, cache, shm, _, _ = wipe_layout(tmp_path)
    value = blob.encode(str(x25519.Identity.generate()), hf_token())
    if wrap == "bare":
        planted = value
    elif wrap == "base64":
        planted = base64.b64encode(f"pasted: {value}\n".encode()).decode()
    else:  # line-wrapped at 76 columns, as `base64` and MIME write it
        planted = "\n".join(textwrap.wrap(base64.b64encode(f"pasted: {value}\n".encode()).decode(), 76))
    target = {"out": cache / "out" / "lora" / "cell.txt", "tmp": cache / "tmp" / "paste",
              "home": home / "proyectos" / "p" / "notes.txt"}[where]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"\x01x " + planted.encode() + b"\n\xff")
    problems, _ = preflight.after_wipe(home, cache, shm)
    mine = sorted(p for p in problems if p.startswith(f"{target.resolve()}:"))
    if wrap == "bare":
        assert f"{target.resolve()}: secret pattern (secrets blob)" in mine, problems
    assert f"{target.resolve()}: secret pattern (age identity)" in mine, problems
    assert f"{target.resolve()}: secret pattern (Hugging Face hf_ token)" in mine, problems
    r = wipe_cli(home, shm)
    assert r.returncode == 1 and f"preflight: FAIL {target.resolve()}: secret pattern" in r.stderr, r.stderr
    assert "secrets blob" in r.stdout
    for secret in (value, planted, blob.decode(value).hf_token, blob.decode(value).job_key):
        assert secret not in r.stdout + r.stderr and not any(secret in p for p in problems)


@pytest.mark.contract
def test_after_wipe_blob_prefix_alone_is_found(tmp_path):
    """The prefix on its own, too short to decode into anything, is still the blob."""
    import base64

    home, cache, shm, _, _ = wipe_layout(tmp_path)
    target = cache / "tmp" / "half"
    target.write_text("x " + base64.b64encode(b'{"hf_token":"').decode() + "\n")
    assert preflight.after_wipe(home, cache, shm)[0] == [f"{target.resolve()}: secret pattern (secrets blob)"]


@pytest.fixture
def locked_dirs():
    made = []
    yield made
    for d in made:
        os.chmod(d, 0o700)


@pytest.mark.contract
@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a mode-000 dir")
@pytest.mark.parametrize("where", ["cache", "home"])
def test_after_wipe_unreadable_dir_is_a_problem(tmp_path, locked_dirs, where):
    home, cache, shm, _, _ = wipe_layout(tmp_path)
    locked = (cache / "tmp" / "locked") if where == "cache" else (home / "proyectos" / "p" / "locked")
    locked.mkdir(parents=True)
    (locked / "token").write_text(hf_token())
    os.chmod(locked, 0)
    locked_dirs.append(locked)
    problems, _ = preflight.after_wipe(home, cache, shm)
    assert f"{locked.resolve()}: unreadable dir, not scanned for secrets (Permission denied)" in problems, problems
    r = wipe_cli(home, shm)
    assert r.returncode == 1 and f"{locked.resolve()}: unreadable dir, not scanned for secrets" in r.stderr


@pytest.mark.contract
@pytest.mark.parametrize("kind", ["missing", "file", "unlistable"])
def test_after_wipe_shm_root_must_be_listable(tmp_path, locked_dirs, kind):
    home, cache, _, _, _ = wipe_layout(tmp_path)
    shm = tmp_path / "shm2"
    if kind == "file":
        shm.write_bytes(b"")
    elif kind == "unlistable":
        if os.geteuid() == 0:
            pytest.skip("root lists a mode-000 dir")
        shm.mkdir()
        (shm / "clara-left").mkdir()
        os.chmod(shm, 0)
        locked_dirs.append(shm)
    problems, _ = preflight.after_wipe(home, cache, shm)
    want = f"shm root {shm.resolve() if kind == 'unlistable' else shm} missing or unreadable; cannot confirm clara-* gone"
    assert problems == [want], problems
    r = wipe_cli(home, shm)
    assert r.returncode == 1 and "missing or unreadable; cannot confirm clara-* gone" in r.stderr, r.stderr


@pytest.mark.contract
@pytest.mark.parametrize("name", [".hf_cache_note", ".local/share/jupyter/runtime/kernel.json", "ignored/scratch.log"])
def test_after_wipe_scans_git_ignored_home_files(tmp_path, name):
    """The push skips ignored files, but they sit on CEDIA's node: the scan reads the whole home."""
    home, cache, shm, _, _ = wipe_layout(tmp_path)
    (home / ".gitignore").write_text(".cache/\n.*\n!.gitignore\nignored/\n")
    target = home / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"token={hf_token()}\n")
    r = subprocess.run(["git", "-C", str(home), "check-ignore", "-q", name])
    assert r.returncode == 0, f"{name} must be git-ignored for this test"
    problems, scopes = preflight.after_wipe(home, cache, shm)
    assert problems == [f"{target.resolve()}: secret pattern (Hugging Face hf_ token)"], problems
    line = next(s for s in scopes if s.startswith(f"scanned {home.resolve()}: synced home,"))
    assert "the whole tree, git-ignored files included, less the cache" in line, line


@pytest.mark.contract
def test_after_wipe_age_ciphertext_skipped_malformed_scanned(tmp_path, monkeypatch):
    home, cache, shm, _, _ = wipe_layout(tmp_path)
    good = [cache / "out" / "lora" / "ckpt" / "step-000004.pt.age", cache / "out" / "lora" / "log.age"]
    lib.age_sized(good[1], 4096)
    # The magic, then a token and no valid header: age_check refuses it, so it is scanned.
    fake = cache / "out" / "lora" / "fake.age"
    fake.write_bytes(preflight.AGE_MAGIC + hf_token().encode() + b"\n")
    assert preflight.age_check(fake)[0] is None and preflight.age_check(good[0])[0] is not None
    scanned = []
    real = preflight.file_secrets
    monkeypatch.setattr(preflight, "file_secrets", lambda p, progress=None: scanned.append(p) or real(p, progress))
    problems, scopes = preflight.after_wipe(home, cache, shm)
    assert problems == [f"{fake.resolve()}: secret pattern (Hugging Face hf_ token)"], problems
    assert not any(p.resolve() in good for p in scanned) and fake.resolve() in scanned
    age_bytes = sum(p.stat().st_size for p in good)
    assert f"skipped 2 age ciphertext files, {age_bytes} bytes (header checked)" in scopes, scopes
    assert any(s.startswith("pattern-scanned ") and s.endswith(" bytes in all") for s in scopes), scopes
    r = wipe_cli(home, shm)
    assert f"preflight: after-wipe skipped 2 age ciphertext files, {age_bytes} bytes (header checked)\n" in r.stdout, r.stdout


# --- launch.py's panel display under --live --------------------------------------------------------------------------

KERNEL_ID = "0f8e6b52-9c1d-4a7e-b3f0-2d5c8a9e1b47"
MODEL_ID = "0123456789abcdef0123456789abcdef"
NEW_PROGRESS = ["launch: bundle sha256 " + "ab" * 32 + " verified\n",
                "launch: seal the blob to age1qypqxpq9qcrsszg2pvxq6rs0zqg3yyc5z5tpwxqergd3c8g7rusqmwn7f2 (key id "
                "0123456789abcdef); paste it into BELLA_SEALED and run this cell again\n",
                "launch: sealed blob refused: no live key in this kernel (restarted, or already used); nothing ran\n",
                "launch: exit 75; session time left ~1h02m of 4h (operator); bundle sha256 " + "ab" * 32 + "; rerun\n",
                "hub: upload of step-000020.age refused: repo storage full; checkpoints stay local-only until space is "
                "freed\n"]


def panel_output(kernel_id: str = KERNEL_ID) -> dict:
    """launch.py's panel display as JupyterLab and nbformat save it (both strings split into lists of lines)."""
    import heartbeat

    js = (lib.BELLA / heartbeat.PANEL_JS).read_text().replace(heartbeat.PANEL_SLOT, kernel_id)
    return {"output_type": "display_data", "metadata": {},
            "data": {"application/javascript": js.splitlines(True), "text/plain": [heartbeat.PANEL_TEXT]}}


def launcher_with(tmp_path, outputs: list, meta: dict | None = None):
    nb = json.loads((lib.BELLA / "bella-launcher.ipynb").read_text())
    nb["cells"][0].update(outputs=outputs, execution_count=2)
    nb["metadata"].update(meta or {})
    p = tmp_path / "bella-launcher.ipynb"
    p.write_bytes(preflight.notebook_bytes(nb))
    return p


def test_live_admits_the_panel_display(tmp_path):
    import heartbeat

    stream = {"output_type": "stream", "name": "stdout", "text": PROGRESS + NEW_PROGRESS}
    plain = panel_output("f" * 8 + "-ffff-4fff-8fff-" + "f" * 12)
    plain["data"]["text/plain"] = heartbeat.PANEL_TEXT  # a str as well as nbformat's list
    plain["data"]["application/javascript"] = "".join(plain["data"]["application/javascript"])
    p = launcher_with(tmp_path, [panel_output(), stream, plain])
    assert preflight.launcher_problem(p, LAUNCHER_SHA) is None
    assert preflight.launcher_problem(p, LAUNCHER_SHA, live=False) == preflight.STOP_OUTPUTS


def _refused_display(variant: str) -> dict:
    o = panel_output()
    js = "".join(o["data"]["application/javascript"])
    if variant == "other-text":
        o["data"]["text/plain"] = ["<IPython.core.display.Javascript object>"]
    elif variant == "extra-data-key":
        o["data"]["text/html"] = ["<b>x</b>"]
    elif variant == "no-text":
        del o["data"]["text/plain"]
    elif variant == "widget-view":
        o["data"] = {"application/vnd.jupyter.widget-view+json": {"model_id": MODEL_ID, "version_major": 2,
                                                                  "version_minor": 0},
                     "text/plain": o["data"]["text/plain"]}
    elif variant == "kernel-id-upper":
        o["data"]["application/javascript"] = js.replace(KERNEL_ID, KERNEL_ID.upper())
    elif variant == "kernel-id-text":
        o["data"]["application/javascript"] = js.replace(KERNEL_ID, "hf_" + "x" * 33)
    elif variant == "slot-unfilled":
        import heartbeat

        o["data"]["application/javascript"] = js.replace(KERNEL_ID, heartbeat.PANEL_SLOT)
    elif variant == "js-appended":
        o["data"]["application/javascript"] = js + "fetch('https://example.invalid/');\n"
    elif variant == "js-changed":
        o["data"]["application/javascript"] = js.replace("const LOG_LINES = 2000;", "const LOG_LINES = 2001;")
    elif variant == "js-two-ids":
        o["data"]["application/javascript"] = js.replace(KERNEL_ID, KERNEL_ID + '"; const X = "' + KERNEL_ID)
    elif variant == "metadata":
        o["metadata"] = {"note": "x"}
    elif variant == "output-extra-key":
        o["transient"] = {"display_id": "x"}
    elif variant == "execute-result":
        o.update(output_type="execute_result", execution_count=2)
    return o


@pytest.mark.parametrize("variant", ["other-text", "extra-data-key", "no-text", "widget-view", "kernel-id-upper",
                                     "kernel-id-text", "slot-unfilled", "js-appended", "js-changed", "js-two-ids",
                                     "metadata", "output-extra-key", "execute-result"])
def test_live_refuses_any_other_display(tmp_path, variant):
    p = launcher_with(tmp_path, [_refused_display(variant)])
    assert preflight.launcher_problem(p, LAUNCHER_SHA) is not None


def test_the_panel_is_pinned_to_the_bundles_own_js(tmp_path, monkeypatch):
    """The JavaScript a saved launcher may hold is the bundle's launch_panel.js: a bundle whose file differs refuses
    the same display, and a bundle without the file admits none."""
    p = launcher_with(tmp_path, [panel_output()])
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    import heartbeat

    (bundle / heartbeat.PANEL_JS).write_text((lib.BELLA / heartbeat.PANEL_JS).read_text() + "// changed\n")
    assert preflight.panel_display_problem(panel_output(), preflight.panel_template(bundle)) is not None
    assert preflight.panel_template(tmp_path / "nowhere") is None
    monkeypatch.setattr(preflight, "panel_template", lambda bundle=None: None)
    assert "launch_panel.js" in preflight.launcher_problem(p, LAUNCHER_SHA)


@pytest.mark.parametrize("live", [True, False])
def test_saved_widget_state_is_refused_with_or_without_live(tmp_path, live):
    state = {"application/vnd.jupyter.widget-state+json": {"state": {MODEL_ID: {"state": {"value": ""}}},
                                                           "version_major": 2, "version_minor": 0}}
    p = launcher_with(tmp_path, [], meta={"widgets": state})
    why = preflight.launcher_problem(p, LAUNCHER_SHA, live=live)
    assert why is not None and why.startswith("widget state saved in the notebook metadata"), why


# --- --after-wipe: the fast plain scan, binary files, progress and budget --------------------------------------------

def _fuzz_samples(n: int, seed: int = 11) -> list[str]:
    """Tokens of every WIPE_PATTERNS shape and the blob prefix, cut by the separators gate's projections treat
    differently (backslash-newline, CR, controls, non-ASCII, spaces, backslash runs), in random filler."""
    import base64
    import random
    import string

    rng = random.Random(seed)
    alnum = string.ascii_letters + string.digits

    def r(k: int, alphabet: str = alnum) -> str:
        return "".join(rng.choice(alphabet) for _ in range(k))

    # Assembled from fragments: this file ships in the bundle, which gate.py refuses with key material in it.
    hf, age = "HF_" + "TOKEN", "-".join(("AGE", "SECRET", "KEY", "1"))
    pk = "-" * 5 + "BEGIN OPENSSH PRIVATE KEY" + "-" * 5
    makers = [lambda: "hf_" + r(34), lambda: age + r(58, "qpzry9x8gf2tvdw0s3jn54khce6mua7l").upper(),
              lambda: hf + "=" + r(10), lambda: hf + " = '" + r(4) + "'", lambda: hf + "=\\\n",
              lambda: hf + "=$" + '"x"', lambda: pk, lambda: "sk-" + r(24),
              lambda: "ghp_" + r(36), lambda: "github_pat_" + r(32), lambda: "glpat-" + r(22),
              lambda: "AKIA" + r(16, string.ascii_uppercase + string.digits), lambda: "xoxb-" + r(12),
              lambda: "eyJ" + r(12) + ".eyJ" + r(12) + ".", lambda: base64.b64encode(b'{"hf_token":').decode() + r(8)]
    seps = ["\\\n", "\\\r\n", "\r", "\n", "\r\n", " ", "\t", "\x00", "\x0b", "\x85", "\xa0", "\\", "\\\\\n",
            "\\\\\\\n", "\x1b", "\xe9", "\\\x00\n", "\r\r\n"]
    filler = ["x", "word", "=", "'", '"', "$", "-", "_", "\n", " "] + seps
    out = []
    for _ in range(n):
        parts = []
        for _ in range(rng.randint(1, 3)):
            tok = rng.choice(makers)()
            if rng.random() < 0.2:
                tok = tok.lower()
            for _ in range(rng.choice([0, 0, 1, 2, 3])):
                i = rng.randrange(len(tok) + 1)
                tok = tok[:i] + rng.choice(seps) + tok[i:]
            if rng.random() < 0.15:
                tok = tok[:rng.randrange(1, len(tok))]
            parts += ["".join(rng.choice(filler) for _ in range(rng.randint(0, 4))), tok]
        out.append("".join(parts) + rng.choice(["", "\n", "\\", "\r", "\\\\"]))
    return out


def test_fast_plain_scan_gives_gate_secret_findings_names():
    """plain_findings is gate.secret_findings (names, WIPE_PATTERNS) plus the blob prefix check, on C-speed byte
    operations: the same names on adversarial text, never fewer and never more."""
    import re

    import gate

    def slow(text: str) -> set[str]:
        found = {w for _, w in gate.secret_findings(text, preflight.WIPE_PATTERNS)}
        if (preflight.BLOB_RE.search(text) or preflight.BLOB_RE.search(gate.joined(text))
                or preflight.BLOB_RE.search(re.sub(r"\s+", "", text))):
            found.add(preflight.BLOB_NAME)
        return found

    samples = _fuzz_samples(3000)
    hits = 0
    for text in samples:
        want = slow(text)
        hits += bool(want)
        assert preflight.plain_findings(text) == want, repr(text)
    assert hits > len(samples) // 3, hits  # the fuzz reaches the patterns, not only clean text


def test_after_wipe_binary_file_gets_patterns_not_base64(tmp_path):
    """A NUL in the first 8 KiB makes a file binary: its raw patterns are scanned (a token in a crash dump is still
    found), its base64 runs are not decoded, and a scope line says so with the assumption that a blob is text."""
    import base64

    home, cache, shm, _, _ = wipe_layout(tmp_path)
    tok = hf_token()
    wrapped = base64.b64encode(f"token {tok} and more padding to pass eighty characters\n".encode())
    raw_bin, b64_bin, b64_text = cache / "tmp" / "raw.bin", cache / "tmp" / "b64.bin", cache / "tmp" / "b64.txt"
    raw_bin.write_bytes(b"\x00dump " + tok.encode() + b"\n")
    b64_bin.write_bytes(b"\x00dump " + wrapped + b"\n")
    b64_text.write_bytes(b"note " + wrapped + b"\n")
    problems, scopes = preflight.after_wipe(home, cache, shm)
    assert sorted(problems) == sorted(f"{p.resolve()}: secret pattern (Hugging Face hf_ token)"
                                      for p in (raw_bin, b64_text)), problems
    line = next(s for s in scopes if s.startswith("binary files (a NUL in the first 8192 bytes): "))
    assert line.startswith("binary files (a NUL in the first 8192 bytes): 2 files, ") and \
        "patterns only, base64 not decoded; assumption: a pasted blob is text, in a file without a NUL" in line, line


def test_after_wipe_prints_start_progress_and_result(tmp_path, monkeypatch):
    import io
    import re

    home, cache, shm, _, _ = wipe_layout(tmp_path)
    for i in range(3):
        (cache / "tmp" / f"t{i}.txt").write_bytes(b"plain text line\n" * 20000)
    monkeypatch.setattr(preflight, "WIPE_PROGRESS_S", 0.0)
    out = io.StringIO()
    problems, scopes = preflight.after_wipe(home, cache, shm, out=out)
    assert problems == [], problems
    lines = out.getvalue().splitlines()
    m = re.fullmatch(r"preflight: after-wipe start (\d+) files, (\d+) bytes, budget 240 s", lines[0])
    assert m and int(m.group(2)) > 3 * 320000, lines[0]
    total = int(m.group(2))
    prog = [ln for ln in lines[1:] if re.fullmatch(rf"preflight: after-wipe progress \d+ of {total} bytes, \d+ s", ln)]
    assert prog and prog == lines[1:], lines
    assert any(re.fullmatch(r"took \d+\.\d s of a 240 s budget", s) for s in scopes), scopes
    r = wipe_cli(home, shm)
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("preflight: after-wipe start ") and r.stdout.endswith("preflight: 0 problems\n")


def test_after_wipe_budget_exhausted_is_a_problem_never_a_pass(tmp_path):
    import re

    home, cache, shm, _, _ = wipe_layout(tmp_path)
    problems, _ = preflight.after_wipe(home, cache, shm, budget_s=0)
    assert len(problems) == 1 and re.fullmatch(
        r"scan budget exhausted after \d+ of \d+ bytes; not shown clean", problems[0]), problems
    r = wipe_cli(home, shm, "--budget-s", "0")
    assert r.returncode == 1, r.stdout
    assert "preflight: FAIL scan budget exhausted after " in r.stderr and r.stdout.endswith("preflight: 1 problems\n")


def test_a_refused_launcher_says_why(tmp_path):
    home = tmp_path / "home"
    bundle = lib.session_home(home)
    work = home / "proyectos" / "p"
    nb = json.loads((work / "bella-launcher.ipynb").read_text())
    nb["metadata"]["widgets"] = {"application/vnd.jupyter.widget-state+json": {"state": {}}}
    (work / "bella-launcher.ipynb").write_bytes(preflight.notebook_bytes(nb))
    (work / ".ipynb_checkpoints" / "bella-launcher-checkpoint.ipynb").unlink()
    [p] = preflight.scan_sync(home, bundle=bundle, live=True)
    assert p.startswith(f"{work / 'bella-launcher.ipynb'}: cleartext, not on pack-policy.toml (launcher: widget state "
                        "saved in the notebook metadata"), p


# --- the sealed paste's slot (launch.py BELLA_SEALED) ----------------------------------------------------------------

def sealed_paste(job: str = "lora-gemma-2-2b-dolly") -> tuple[str, str, str]:
    """(armored paste as make_blob.py seal writes it, the clear blob inside, its token), sealed to a throwaway
    identity: ciphertext to a key nobody holds, as the paste is once the kernel has dropped its key."""
    import make_blob
    import sealed
    from keys import blob

    tok = hf_token()
    good = blob.encode(make_blob.new_identity()[0], tok)
    e = sealed.Ephemeral()
    return make_blob.seal(blob.seal_envelope(job, e.key_id, good), e.recipient), good, tok


def with_slot(text: str) -> dict:
    nb = json.loads((lib.BELLA / "bella-launcher.ipynb").read_text())
    src = "".join(nb["cells"][0]["source"])
    start = src.index('BELLA_SEALED = """') + len('BELLA_SEALED = """')
    nb["cells"][0]["source"] = src[:start] + text + src[src.index('"""', start):]
    return nb


def slot_file(tmp_path, text: str, outputs: list | None = None):
    nb = with_slot(text)
    nb["cells"][0]["outputs"] = outputs or []
    p = tmp_path / "bella-launcher.ipynb"
    p.write_bytes(preflight.notebook_bytes(nb))
    return p


sys.path.insert(0, str(lib.BELLA / "keys"))


@pytest.mark.contract
@pytest.mark.parametrize("variant", ["between", "on-the-quotes-line", "into-the-closing-quotes", "crlf"])
def test_sealed_slot_is_admitted_live_and_refused_at_stop(tmp_path, variant):
    """While the run reads it (run.sh's --live checks under autosave) the slot may hold one age-armored file, however
    the paste landed; the cell is compared with the slot as shipped and the secret scans skip the block but still read
    the outputs. The Stop check (no --live) refuses a filled slot and any output until TESTBED.md step 23 has cleared
    both: the push carries the launcher as shipped."""
    paste, good, tok = sealed_paste()
    text = {"between": "\n" + paste, "on-the-quotes-line": paste, "into-the-closing-quotes": "\n" + paste.rstrip("\n"),
            "crlf": "\n" + paste.replace("\n", "\r\n")}[variant]
    progress = [{"output_type": "stream", "name": "stdout", "text": PROGRESS[:1]}]
    p = slot_file(tmp_path, text, progress)
    assert preflight.launcher_problem(p, LAUNCHER_SHA, live=True) is None
    assert preflight.launcher_problem(p, LAUNCHER_SHA, live=False) == preflight.STOP_SLOT
    p = slot_file(tmp_path, text)
    assert preflight.launcher_problem(p, LAUNCHER_SHA, live=True) is None
    why = preflight.launcher_problem(p, LAUNCHER_SHA, live=False)
    assert why == preflight.STOP_SLOT and "TESTBED.md step 23" in why, why
    assert paste.splitlines()[1] not in why and good not in why
    p = slot_file(tmp_path, "\n", progress)
    assert preflight.launcher_problem(p, LAUNCHER_SHA, live=True) is None
    assert preflight.launcher_problem(p, LAUNCHER_SHA, live=False) == preflight.STOP_OUTPUTS
    p = slot_file(tmp_path, "\n")
    for live in (True, False):
        assert preflight.launcher_problem(p, LAUNCHER_SHA, live=live) is None
    # A secret in the outputs is still found next to a filled slot under --live, and named without its value.
    bad = [{"output_type": "stream", "name": "stdout", "text": [f"hb lora job=x{tok} t=60s\n"]}]
    why = preflight.launcher_problem(slot_file(tmp_path, text, bad), LAUNCHER_SHA, live=True)
    assert why is not None and tok not in why and good not in why, why


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("kind", ["clear blob", "identity", "token", "not armor", "no x25519", "text after"])
def test_sealed_slot_never_admits_a_clear_secret_or_anything_but_age(tmp_path, live, kind):
    from pyrage import x25519

    import make_blob
    from keys import blob

    paste, good, tok = sealed_paste()
    plain = blob.armor(b"age-encryption.org/v1\n-> scrypt " + blob.b64_raw(os.urandom(16)).encode() + b" 18\n" +
                       blob.b64_raw(os.urandom(32)).encode() + b"\n--- " + blob.b64_raw(os.urandom(32)).encode() +
                       b"\n" + os.urandom(40))
    text = {"clear blob": "\n" + good + "\n", "identity": "\n" + str(x25519.Identity.generate()) + "\n",
            "token": "\n" + tok + "\n", "not armor": "\n" + paste.replace("AGE ENCRYPTED", "PGP MESSAGE"),
            "no x25519": "\n" + plain, "text after": "\n" + paste + "print('x')\n"}[kind]
    why = preflight.launcher_problem(slot_file(tmp_path, text), LAUNCHER_SHA, live=live)
    assert why is not None and why.startswith("BELLA_SEALED holds"), why
    for secret in (good, tok):
        assert secret not in why
    del make_blob


def test_sealed_block_is_ciphertext_to_the_after_wipe_scan(tmp_path):
    """The paste in the history db (binary), a text copy (an RTC or autosave file) and the saved notebook: no pattern
    and no blob in the block or its decoded base64, so the scan passes it; the clear blob in the same places is
    found."""
    home, cache, shm, _, _ = wipe_layout(tmp_path)
    paste, good, tok = sealed_paste()
    hist = home / ".ipython" / "profile_default" / "history.sqlite"
    hist.parent.mkdir(parents=True)
    hist.write_bytes(b"SQLite format 3\x00" + b"\x00" * 100 + paste.encode() + b"\x00")
    (home / "proyectos" / "p" / "rtc.txt").write_text(paste)
    (cache / "tmp" / "autosave.ipynb").write_bytes(preflight.notebook_bytes(with_slot("\n" + paste)))
    assert preflight.text_secrets(paste) == set()
    problems, _ = preflight.after_wipe(home, cache, shm)
    assert problems == [], problems
    (home / "proyectos" / "p" / "clear.txt").write_text(good + "\n")
    problems, _ = preflight.after_wipe(home, cache, shm)
    assert problems and all(str(home / "proyectos" / "p" / "clear.txt") in p for p in problems), problems


def test_live_fails_closed_without_the_images_cryptography(tmp_path, monkeypatch, capsys):
    import sealed

    monkeypatch.setattr(sealed, "runtime_problem", lambda: "cryptography does not import (ImportError)")
    root = tmp_path / "home"
    root.mkdir()
    assert preflight.main(["--live", "--sync-root", str(root)]) == 1
    err = capsys.readouterr().err
    assert "sealed path: cryptography does not import (ImportError); the launcher cannot open a sealed paste" in err
    assert preflight.main(["--sync-root", str(root)]) == 0  # the Stop check does not need it


# --- exit reasons in the cell --------------------------------------------------------------

EXIT_AT = "launch: exit 5 at session_setup: node_check: torch is not the pinned series"
SESSION = "launch: exit 5; session time left ~3h10m of 4h (operator); bundle sha256 none; stop"


@pytest.mark.contract
@pytest.mark.parametrize("variant, ok", [
    ("after-exit", True), ("split-outputs", True), ("withheld", True), ("alone", False), ("after-session", False),
    ("21-lines", False), ("non-ascii", False), ("too-long", False), ("token-prefix", False)])
def test_launch_log_block_is_admitted_only_after_an_exit_line(tmp_path, variant, ok):
    """--live admits launch.py's `launch: log:` lines only as the block (at most 20) right after its exit line; one
    anywhere else, or one that is not printable ASCII within 300 chars or trips the saved launcher's scans, refuses
    the launcher."""
    log = ["launch: log: node: FAIL torch 2.10.0, need 2.11.x (never reinstall torch on the node)",
           "launch: log: node: refusing to run (fail closed) (refuse:node-torch)"]
    text = [EXIT_AT, *log, SESSION]
    if variant == "withheld":
        text = [EXIT_AT, "launch: log: [line withheld: secret pattern]", SESSION]
    elif variant == "alone":
        text = [*log, SESSION]
    elif variant == "after-session":
        text = [EXIT_AT, SESSION, *log]
    elif variant == "21-lines":
        text = [EXIT_AT, *(["launch: log: run: x"] * 21), SESSION]
    elif variant == "non-ascii":
        text = [EXIT_AT, "launch: log: café", SESSION]
    elif variant == "too-long":
        text = [EXIT_AT, "launch: log: " + "x" * 288, SESSION]
    elif variant == "token-prefix":
        text = [EXIT_AT, "launch: log: precheck: HF" + "_TOKEN is not set", SESSION]
    outs = [{"output_type": "stream", "name": "stdout", "text": [ln + "\n" for ln in text]}]
    if variant == "split-outputs":  # Jupyter may keep a cell's stream output in several pieces
        outs = [{"output_type": "stream", "name": "stdout", "text": [text[0] + "\n", text[1][:20]]},
                {"output_type": "stream", "name": "stdout",
                 "text": [text[1][20:] + "\n", *(t + "\n" for t in text[2:])]}]
    nb = json.loads((lib.BELLA / "bella-launcher.ipynb").read_text())
    nb["cells"][0].update(execution_count=2, outputs=outs)
    p = tmp_path / "bella-launcher.ipynb"
    p.write_bytes(preflight.notebook_bytes(nb))
    why = preflight.launcher_problem(p, LAUNCHER_SHA)
    assert (why is None) == ok, why
    assert len("launch: log: " + "x" * 287) == 300


def compile_pyc(src, pyc) -> None:
    import py_compile

    py_compile.compile(str(src), cfile=str(pyc), doraise=True)


@pytest.mark.contract
def test_after_wipe_scans_the_bundle_on_local_disk_as_its_own_scope(tmp_path):
    """a testbed run moved the unpacked bundle off the network-mounted home to BELLA_VENV_ROOT/clara-<uid>/bella. The Stop
    scan still covers it: its files are a scope of their own (--bundle, default preflight.py's own dir), a secret in
    it is named, bytecode of its own source is the bytecode problem; the cache scope no longer claims the bundle. A
    development checkout (no BUNDLE.json) is named and not scanned."""
    import importlib.util

    home, cache, shm, _, _ = wipe_layout(tmp_path)
    shutil.rmtree(cache / "bella")  # this layout keeps no bundle in the cache
    bundle = lib.copy_bundle(lib.session_venv(lib.venv_root(tmp_path)).parent / "bella")
    lib.stamp_bundle(bundle)
    problems, scopes = preflight.after_wipe(home, cache, shm, bundle=bundle)
    n = sum(1 for p in bundle.rglob("*") if p.is_file())
    assert problems == [], problems
    assert f"scanned {bundle.resolve()}: bundle on local disk, {n} files" in scopes, scopes
    assert f"scanned {cache.resolve()}: cache, " in "\n".join(scopes) and "(out, tmp and the rest of the cache)" in \
        "\n".join(scopes)
    r = wipe_cli(home, shm, "--bundle", str(bundle))
    assert r.returncode == 0 and r.stdout.endswith("preflight: 0 problems\n"), (r.stdout, r.stderr)
    assert f"preflight: after-wipe scanned {bundle.resolve()}: bundle on local disk, {n} files\n" in r.stdout

    tok = hf_token()
    planted = bundle / "keys" / "planted.py"
    planted.write_text(f"TOKEN = '{tok}'\n")
    src = bundle / "keys" / "blob.py"
    pyc = type(src)(importlib.util.cache_from_source(str(src)))
    compile_pyc(src, pyc)
    problems, _ = preflight.after_wipe(home, cache, shm, bundle=bundle)
    assert sorted(problems) == sorted([f"{planted.resolve()}: secret pattern (Hugging Face hf_ token)",
                                       f"{pyc.resolve()}: bytecode under the bundle: delete it"]), problems
    assert tok not in "".join(problems)
    (bundle / "BUNDLE.json").unlink()
    problems, scopes = preflight.after_wipe(home, cache, shm, bundle=bundle)
    assert problems == [] and f"skipped {bundle.resolve()}: development checkout (no BUNDLE.json), not scanned" in \
        scopes, (problems, scopes)


@pytest.mark.contract
def test_bundle_bytecode_is_its_own_problem_only_when_it_compiles_from_the_source(tmp_path):
    """A testbed launch: keys/__pycache__/blob.cpython-311.pyc under the unpacked bundle gave two secret-pattern hits
    (the literals age-secret-key- and hf_token). A pyc that compiles from the bundle's own source at its path is now
    one problem of its own; one of other source stays under the secret scan; preflight itself writes no bytecode."""
    import importlib.util

    home, cache, shm, _, _ = wipe_layout(tmp_path)
    bundle = cache / "bella"
    src = bundle / "keys" / "blob.py"
    pyc = type(src)(importlib.util.cache_from_source(str(src)))
    compile_pyc(src, pyc)
    assert preflight.secret_problems([pyc])[0], "the bytecode itself trips the scan (a testbed launch's two hits)"
    assert preflight.bundle_bytecode(pyc, bundle)
    problems, _ = preflight.after_wipe(home, cache, shm)
    assert problems == [f"{pyc.resolve()}: bytecode under the bundle: delete it"], problems

    # Other source compiled to that name: not the bundle's bytecode, so the secret scan decides.
    other = tmp_path / "other.py"
    other.write_text(src.read_text() + "\nEXTRA = 1\n")
    compile_pyc(other, pyc)
    assert not preflight.bundle_bytecode(pyc, bundle)
    problems, _ = preflight.after_wipe(home, cache, shm)
    assert problems and all(p.startswith(f"{pyc.resolve()}: secret pattern (") for p in problems), problems
    # Bytecode outside the bundle is never unmarshalled: the secret scan decides there too.
    outside = cache / "tmp" / "__pycache__" / pyc.name
    outside.parent.mkdir()
    compile_pyc(src, outside)
    assert not preflight.bundle_bytecode(outside, bundle)
    # A real secret is caught wherever it sits: in a bundle .py (its matching .pyc is then the bytecode problem, the
    # .py the secret), in a home file, and in a .pyc outside the bundle.
    from pyrage import x25519

    # Both kinds of secret, built at run time: a token-shaped value and a fresh throwaway age identity.
    tok, age = hf_token(), str(x25519.Identity.generate())
    planted = bundle / "keys" / "planted.py"
    planted.write_text(f"TOKEN = '{tok}'\nKEY = '{age}'\n")
    planted_pyc = type(src)(importlib.util.cache_from_source(str(planted)))
    compile_pyc(planted, planted_pyc)
    compile_pyc(planted, outside)
    (home / "proyectos" / "p" / "notes.txt").write_text(f"token {tok}\nkey {age}\n")
    pyc.unlink()
    problems, _ = preflight.after_wipe(home, cache, shm)
    both = [f"{p.resolve()}: secret pattern ({what})" for p in (planted, outside, home / "proyectos" / "p" / "notes.txt")
            for what in ("Hugging Face hf_ token", "age identity")]
    assert sorted(problems) == sorted([f"{planted_pyc.resolve()}: bytecode under the bundle: delete it", *both]), \
        problems
    assert tok not in "".join(problems) and age not in "".join(problems).upper()
    for p in (planted, planted_pyc, outside, home / "proyectos" / "p" / "notes.txt"):
        p.unlink()
    for d in (planted_pyc.parent, outside.parent):
        d.rmdir()

    # The Stop step's command without -B: preflight writes no __pycache__ under the bundle itself.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLARA_", "BELLA_", "PYTHONDONTWRITE"))}
    env.update(HOME=str(home), BELLA_SHM_ROOT=str(shm))
    r = subprocess.run([sys.executable, str(bundle / "preflight.py"), "--after-wipe", "--sync-root", str(home)],
                       capture_output=True, text=True, timeout=lib.T(120), env=env)
    assert r.returncode == 0 and r.stdout.endswith("preflight: 0 problems\n"), r.stdout + r.stderr
    assert not list(bundle.rglob("__pycache__")) and not list(bundle.rglob("*.pyc"))


def test_every_entry_point_stops_bytecode_before_its_first_bella_import():
    """A direct `python bella/X.py` writes no pyc beside the bundle: sys.dont_write_bytecode is set at module level
    before any bella module is imported, at top level or inside a function. The flag set in the imported module
    itself is too late, its own pyc is written before its body runs."""
    import ast

    bella = lib.BELLA
    ours = {p.stem for p in (*bella.glob("*.py"), *bella.glob("jobs/*.py"), *bella.glob("keys/*.py"))}
    late = []
    for path in sorted((*bella.glob("*.py"), *bella.glob("jobs/*.py"))):
        name = str(path.relative_to(bella))
        src = path.read_text()
        if "__main__" not in src:
            continue
        tree = ast.parse(src)
        flag = min((n.lineno for n in tree.body if isinstance(n, ast.Assign) and
                    ast.unparse(n.targets[0]) == "sys.dont_write_bytecode" and
                    isinstance(n.value, ast.Constant) and n.value.value is True), default=None)
        imports = [n.lineno for n in ast.walk(tree)
                   if (isinstance(n, ast.Import) and any(a.name.split(".")[0] in ours for a in n.names)) or
                   (isinstance(n, ast.ImportFrom) and not n.level and (n.module or "").split(".")[0] in ours)]
        if imports and (flag is None or flag > min(imports)):
            late.append(f"{name}: flag at {flag}, first bella import at {min(imports)}")
    assert late == [], "\n".join(late)


# Every entry point the bundle runs or the operator types, and its cheapest no-op: argparse's --help, which comes
# after every module-level import.
ENTRY_POINTS = ["install.py", "lora.py", "lora_smoke.py", "crypto.py", "gate.py", "pack.py", "report.py",
                "launch_receipt.py", "manifest.py", "preflight.py", "node_check.py", "jobs/precheck.py", "launch.py",
                "heartbeat.py", "assistant.py"]


def test_entry_points_write_no_bytecode_under_the_bundle(tmp_path):
    """Each entry point, run by a fresh interpreter without -B or PYTHONDONTWRITEBYTECODE from a copy of the bundle in
    a temp HOME, leaves no .pyc and no __pycache__ under that copy (a testbed launch's keys/__pycache__ hit)."""
    home = tmp_path / "home"
    bundle = lib.copy_bundle(home / ".cache" / "clara" / "bella")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "CLARA_", "BELLA_"))}
    env["HOME"] = str(home)
    failed = []
    for name in ENTRY_POINTS:
        r = subprocess.run([sys.executable, str(bundle / name), "--help"], env=env, cwd=home, capture_output=True,
                           text=True, timeout=lib.T(120))
        if r.returncode != 0:
            failed.append(f"{name}: exit {r.returncode}: {r.stderr[-300:]}")
    assert failed == [], "\n".join(failed)
    left = sorted(str(p.relative_to(bundle)) for p in bundle.rglob("*") if p.suffix == ".pyc" or p.name == "__pycache__")
    assert left == [], left


LEGACY_HOME = {  # the kinds of file a testbed launch's preflight listed (contents are stand-ins)
    "platform": [".jupyter/lab/user-settings/@jupyterlab/apputils-extension/themes.jupyterlab-settings",
                 ".jupyter/lab/workspaces/default-37a8.jupyterlab-workspace", ".jupyter/migrated",
                 ".nv/ComputeCache/index"],
    "bella": ["bella_check.sh", "bella_report.txt", "proyectos/futuros-smoke-test/bella.tar.gz",
              "proyectos/futuros-smoke-test/bella-launcher.ipynb",
              "proyectos/futuros-smoke-test/.ipynb_checkpoints/bella-launcher-checkpoint.ipynb",
              "proyectos/sin-proyecto/bella-launcher.ipynb"],
    "operator": ["perfil.json", "perfil.md"],  # the portal's profile: platform files (a testbed run)
}


CLEANUP_CELL = '''# bella one-time cleanup: bella's own leftovers from earlier sessions, nothing else
import os
_home = os.path.expanduser("~")
for _rel in ("bella_check.sh", "bella_report.txt",
             "proyectos/futuros-smoke-test/bella.tar.gz",
             "proyectos/futuros-smoke-test/bella-launcher.ipynb",
             "proyectos/futuros-smoke-test/.ipynb_checkpoints/bella-launcher-checkpoint.ipynb",
             "proyectos/sin-proyecto/bella-launcher.ipynb",
             "proyectos/sin-proyecto/.ipynb_checkpoints/bella-launcher-checkpoint.ipynb"):
    _p = os.path.join(_home, _rel)
    if os.path.isfile(_p) and not os.path.islink(_p):
        os.remove(_p)
        print("removed ~/" + _rel)
for _rel in ("perfil.json", "perfil.md"):
    if os.path.lexists(os.path.join(_home, _rel)):
        print("left in place, a platform-written file: ~/" + _rel)
'''


def runbook_cleanup() -> str:
    """The cleanup cell an operator typed into a console to clear leftovers of earlier test launches (it is no longer
    part of the testbed guide; the checks below keep what it did and did not touch)."""
    return CLEANUP_CELL


@pytest.mark.contract
def test_legacy_home_cleanup_and_platform_allowlist(tmp_path):
    """A home with earlier test launches' leftovers: the one-time cleanup cell removes bella's leftovers and only those, names the platform's
    notes and leaves them; after they are moved, preflight reports 0 problems and every platform file as a note. An
    hf_ token planted under ~/.jupyter is still a problem: the allowlist never hides a secret pattern."""
    home = tmp_path / "home"
    home.mkdir()
    subprocess.run(["git", "init", "-q", str(home)], check=True)
    old_launcher = json.dumps({"cells": [{"cell_type": "code", "source": "print('old launcher')", "outputs": [],
                                          "metadata": {}, "execution_count": None}], "metadata": {},
                               "nbformat": 4, "nbformat_minor": 5})
    for kind, rels in LEGACY_HOME.items():
        for rel in rels:
            p = home / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(old_launcher if rel.endswith(".ipynb") else f"{kind} file {rel}\n")
    keep = home / "proyectos" / "sin-proyecto" / "notes.txt"  # anything else in those folders is not the cleanup's
    keep.write_text("not bella's\n")
    # A listed name that is not a regular file is never touched: a symlink (nor its target) and a directory.
    target = tmp_path / "elsewhere.ipynb"
    target.write_text("{}")
    link = home / "proyectos" / "sin-proyecto" / ".ipynb_checkpoints" / "bella-launcher-checkpoint.ipynb"
    link.parent.mkdir(parents=True)
    link.symlink_to(target)
    before = preflight.scan_sync(home, bundle=None)
    assert len(before) == len(LEGACY_HOME["bella"]) + 2, before

    env = {"PATH": os.environ["PATH"], "HOME": str(home)}
    r = subprocess.run([sys.executable, "-I", "-B", "-c", runbook_cleanup()], capture_output=True, text=True,
                       timeout=lib.T(60), env=env)
    assert r.returncode == 0 and r.stderr == "", r.stderr
    assert r.stdout.splitlines() == [*(f"removed ~/{rel}" for rel in LEGACY_HOME["bella"]),
                                     *(f"left in place, a platform-written file: ~/{rel}"
                                       for rel in LEGACY_HOME["operator"])], r.stdout
    assert all((home / rel).exists() for rel in LEGACY_HOME["platform"] + LEGACY_HOME["operator"])
    assert keep.exists() and not any((home / rel).exists() for rel in LEGACY_HOME["bella"])
    assert link.is_symlink() and target.read_text() == "{}"
    # Only names on the cell's explicit list, as literals: no glob, walk or directory removal.
    code = runbook_cleanup()
    assert not re.search(r"glob|walk|rmtree|rmdir|listdir|scandir|unlink|shutil", code), code
    assert code.count("os.remove(") == 1
    again = subprocess.run([sys.executable, "-I", "-B", "-c", runbook_cleanup()], capture_output=True, text=True,
                           timeout=lib.T(60), env=env)
    assert again.stdout.splitlines() == r.stdout.splitlines()[-2:]  # nothing left to remove

    # The profile moved out leaves the platform list as a testbed launch's; the unrelated file is the operator's to decide.
    for rel in LEGACY_HOME["operator"]:
        (home / rel).rename(tmp_path / rel)
    keep.unlink()
    link.unlink()
    notes: list[str] = []
    assert preflight.scan_sync(home, bundle=None, notes=notes) == []
    resolved = home.resolve()
    assert sorted(notes) == sorted(f"{resolved / rel}: platform file (not bella's)"
                                   for rel in LEGACY_HOME["platform"])
    r = cli("--sync-root", str(home), env=env)
    assert r.returncode == 0 and r.stdout.endswith("preflight: 0 problems\n"), r.stdout + r.stderr
    assert r.stdout.count("platform file (not bella's)") == len(LEGACY_HOME["platform"])

    tok = hf_token()
    (home / ".jupyter" / "x").write_text(f"token = {tok}\n")
    problems = preflight.scan_sync(home, bundle=None)
    assert problems == [f"{resolved / '.jupyter' / 'x'}: secret pattern (Hugging Face hf_ token)"], problems
    assert tok not in "".join(problems)
    # Exactly those two trees: a file named like them elsewhere is a problem as before.
    (home / ".jupyter" / "x").unlink()
    (home / "proyectos" / ".jupyter").mkdir(parents=True)
    (home / "proyectos" / ".jupyter" / "y").write_text("x\n")
    (home / ".nvx").write_text("x\n")
    assert len(preflight.scan_sync(home, bundle=None)) == 2


def step_23(nb: dict) -> dict:
    """TESTBED.md step 23 as the operator does it in JupyterLab: every line between the slot's quotes deleted (the slot
    as shipped), Edit > Clear All Outputs, then Save, which writes the checkpoint too."""
    out = json.loads(json.dumps(nb))
    out["cells"][0]["source"] = with_slot("\n")["cells"][0]["source"]
    out["cells"][0].update(outputs=[], execution_count=None)
    return out


@pytest.mark.contract
def test_post_paste_launcher_live_and_refused_at_stop_until_step_23(tmp_path):
    """The Stop, after the one-time cleanup cell removed a testbed launch's leftovers. run.sh's --live checks
    admit the launcher as a paste and a run leave it, and its checkpoint on its own, all secret-scanned. The Stop
    check (--after-wipe, no --live) refuses (a) a filled slot, (b) the exit line's log block of child stderr, (c) a
    checkpoint still holding the paste, each naming TESTBED.md step 23; after step 23 it reports 0 problems with no
    flag. A source edit is refused either way, as is a token in the outputs."""
    import heartbeat

    home = tmp_path / "home"
    bundle = lib.session_home(home)
    work = home / "proyectos" / "p"
    launcher, ckpt = work / "bella-launcher.ipynb", work / ".ipynb_checkpoints" / "bella-launcher-checkpoint.ipynb"
    shipped = launcher.read_bytes()
    paste, good, tok = sealed_paste()
    exit_block = [*PROGRESS, "launch: exit 5 at session_setup: " + heartbeat.EXIT_REASONS["seal-venv"][1] + "\n",
                  heartbeat.LOG_PREFIX + "session_setup: gate.py seal-venv refused the venv (refuse:seal-venv)\n"]
    ran = with_slot("\n" + paste)
    ran["cells"][0].update(execution_count=3, outputs=[
        panel_output(), {"output_type": "stream", "name": "stdout", "text": exit_block}])
    for rel in LEGACY_HOME["bella"] + LEGACY_HOME["platform"]:
        f = home / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("{}" if rel.endswith(".ipynb") else f"left {rel}\n")
    env = {"PATH": os.environ["PATH"], "HOME": str(home)}
    r = subprocess.run([sys.executable, "-I", "-B", "-c", runbook_cleanup()], capture_output=True, text=True,
                       timeout=lib.T(60), env=env)
    assert r.returncode == 0, r.stderr
    shm = tmp_path / "shm"
    shm.mkdir()

    pasted = with_slot("\n" + paste)
    logged = with_slot("\n")
    logged["cells"][0].update(execution_count=2, outputs=[{"output_type": "stream", "name": "stdout",
                                                           "text": exit_block}])
    states = {  # (launcher, checkpoint) as saved; None is the bundle's launcher as shipped
        "filled slot": (pasted, None), "log block": (logged, None), "checkpoint holds the paste": (None, pasted),
        "as the run left both": (ran, pasted)}
    for state, (lnb, cnb) in states.items():
        for target, body in ((launcher, lnb), (ckpt, cnb)):
            target.write_bytes(shipped if body is None else preflight.notebook_bytes(body))
        assert preflight.scan_sync(home, bundle=bundle, live=True) == [], state
        stop = preflight.scan_sync(home, bundle=bundle)
        refused = [t for t, b in ((launcher, lnb), (ckpt, cnb)) if b is not None]
        assert sorted(bare(stop)) == sorted(f"{t}: cleartext, not on pack-policy.toml" for t in refused), (state, stop)
        assert all("TESTBED.md step 23" in p for p in stop), stop
        w = wipe_cli(home, shm)
        assert w.returncode == 1 and w.stdout.endswith(f"preflight: {len(refused)} problems\n"), (state, w.stdout)
        for t, b in ((launcher, lnb), (ckpt, cnb)):
            if b is not None:
                why = preflight.STOP_SLOT if b is not logged else preflight.STOP_OUTPUTS
                assert f"{t.resolve()}" in w.stderr and why in w.stderr, (state, w.stderr)
        assert paste.splitlines()[1] not in w.stdout + w.stderr and "seal-venv refused" not in w.stdout + w.stderr

    # TESTBED.md step 23 on the launcher as the run left it; Save writes the checkpoint too.
    for target in (launcher, ckpt):
        target.write_bytes(preflight.notebook_bytes(step_23(ran)))
    assert preflight.scan_sync(home, bundle=bundle) == []
    w = wipe_cli(home, shm)
    assert w.returncode == 0 and w.stdout.endswith("preflight: 0 problems\n"), w.stdout + w.stderr

    edited = json.loads(json.dumps(ran))
    edited["cells"][0]["source"] = "".join(edited["cells"][0]["source"]) + "\nprint(1)\n"
    for target in (launcher, ckpt):
        saved = target.read_bytes()
        target.write_bytes(preflight.notebook_bytes(edited))
        for live in (True, False):
            assert bare(preflight.scan_sync(home, bundle=bundle, live=live)) == [
                f"{target.resolve()}: cleartext, not on pack-policy.toml"], (target, live)
        target.write_bytes(saved)
    leaky = json.loads(json.dumps(ran))
    leaky["cells"][0]["outputs"][1]["text"].append(f"hb lora job=x{tok} t=60s\n")
    launcher.write_bytes(preflight.notebook_bytes(leaky))
    probs = preflight.scan_sync(home, bundle=bundle, live=True)
    assert probs and tok not in "".join(probs) and good not in "".join(probs), probs


@pytest.mark.contract
def test_cedia_portal_files_are_platform_files(tmp_path):
    """a testbed run: preflight --live refused the synced home on the portal's own profile, project index and
    project scaffolds. They are platform files, notes and not problems; a secret pattern in one is still a problem, and
    the same names one level deeper, or bella's output under a project, still are."""
    home = tmp_path / "home"
    home.mkdir()
    subprocess.run(["git", "init", "-q", str(home)], check=True)
    rels = ["perfil.json", "perfil.md", "proyectos/indice.json", "proyectos/futuros-full-run1/proyecto.json",
            "proyectos/futuros-full-run1/notas.md", "proyectos/futuros-full-run1/resultados.md",
            "proyectos/sin-proyecto/.chats/.gitkeep", "proyectos/sin-proyecto/latex/.gitkeep"]
    for rel in rels:
        p = home / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("" if rel.endswith(".gitkeep") else "{\"titulo\": \"x\"}\n")
    notes: list[str] = []
    assert preflight.scan_sync(home, bundle=None, notes=notes) == []
    resolved = home.resolve()
    assert sorted(notes) == sorted(f"{resolved / rel}: platform file (not bella's)" for rel in rels)
    tok = hf_token()
    with open(home / "proyectos/futuros-full-run1/notas.md", "a") as fh:
        fh.write(f"HF_TOKEN {tok}\n")
    problems = preflight.scan_sync(home, bundle=None)
    assert problems == [f"{resolved / 'proyectos/futuros-full-run1/notas.md'}: secret pattern (Hugging Face hf_ token)"]
    assert tok not in "".join(problems)
    for rel in ("proyectos/a/b/proyecto.json", "proyectos/a/notas.txt", "proyectos/a/results.json", "notas.md"):
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_text("x\n")
    assert len(preflight.scan_sync(home, bundle=None)) == 5


@pytest.mark.contract
def test_jupyter_and_ipython_runtime_are_platform_files(tmp_path):
    """The Stop: the live server's and kernel's runtime files are platform files (pack-policy [[platform]];
    wiping them would break the session), notes and not problems; a secret pattern in one is still a problem."""
    home = tmp_path / "home"
    home.mkdir()
    subprocess.run(["git", "init", "-q", str(home)], check=True)
    rels = [".local/share/jupyter/runtime/kernel-0b1c.json", ".local/share/jupyter/runtime/jpserver-7.json",
            ".local/share/jupyter/jupyter_cookie_secret", ".local/share/jupyter/notebook_secret",
            ".local/share/jupyter/nbsignatures.db", ".ipython/profile_default/history.sqlite",
            ".ipython/profile_default/startup/README"]
    for rel in rels:
        p = home / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"SQLite format 3\0\x01\x02" if rel.endswith((".db", ".sqlite")) else b"{\"key\": \"a1b2\"}\n")
    notes: list[str] = []
    assert preflight.scan_sync(home, bundle=None, notes=notes) == []
    resolved = home.resolve()
    assert sorted(notes) == sorted(f"{resolved / rel}: platform file (not bella's)" for rel in rels)
    tok = hf_token()
    for rel in (".local/share/jupyter/runtime/kernel-0b1c.json", ".ipython/profile_default/history.sqlite"):
        with open(home / rel, "ab") as fh:
            fh.write(f"\nHF_TOKEN {tok}\n".encode())
    problems = preflight.scan_sync(home, bundle=None)
    assert sorted(problems) == sorted(f"{resolved / rel}: secret pattern (Hugging Face hf_ token)" for rel in (
        ".local/share/jupyter/runtime/kernel-0b1c.json", ".ipython/profile_default/history.sqlite")), problems
    assert tok not in "".join(problems)
    # Exactly those trees: .local/share elsewhere, or a sibling named like them, is a problem as before.
    (home / ".local" / "share" / "other").mkdir()
    (home / ".local" / "share" / "other" / "x").write_text("x\n")
    (home / ".ipythonx").write_text("x\n")
    assert len(preflight.scan_sync(home, bundle=None)) == 4


@pytest.mark.contract
def test_jupyters_save_temp_of_the_launcher_is_admitted_live_only_as_the_launcher(tmp_path):
    """Jupyter saves atomically: .~bella-launcher.ipynb next to the launcher, then a rename. run.sh's --live checks
    can list it mid-save (a kernel test's autosave hit it); it passes as the launcher would, while still being
    written with no secret pattern, or once gone. Anything else, and every such file without --live, is refused."""
    home = tmp_path / "home"
    bundle = lib.session_home(home)
    work = home / "proyectos" / "p"
    nb = json.loads((work / "bella-launcher.ipynb").read_text())
    nb["cells"][0].update(execution_count=1, outputs=[{"output_type": "stream", "name": "stdout",
                                                       "text": list(PROGRESS)}])
    raw = preflight.notebook_bytes(nb)
    temp = work / ".~bella-launcher.ipynb"
    for content, live_ok in ((raw, True), (raw[:len(raw) // 2], True),
                             (raw[:40] + f" {hf_token()} ".encode(), False),
                             (raw.replace(b"hb lora", b"node: /data/private.csv hb lora", 1), False)):
        temp.write_bytes(content)
        live = preflight.scan_sync(home, bundle=bundle, live=True)
        assert (live == []) == live_ok, live
        assert any(str(temp) in p for p in preflight.scan_sync(home, bundle=bundle))
    temp.unlink()
    other = home / "proyectos" / "p" / ".~notes.ipynb"
    other.write_bytes(raw)
    assert preflight.scan_sync(home, bundle=bundle, live=True) == [f"{other}: cleartext, not on pack-policy.toml"]


# -- one launcher per job (testbed, Nov 2026) -------------------------------------------------------------

def launcher_for(name: str, job: str | None = None) -> bytes:
    """The bundle's launcher `name`, its BELLA_JOB set to `job` when given (an operator's edit)."""
    raw = (lib.BELLA / name).read_bytes()
    if job is None:
        return raw
    nb = json.loads(raw)
    src = "".join(nb["cells"][0]["source"])
    line = next(ln for ln in src.splitlines(keepends=True) if ln.startswith("BELLA_JOB = "))
    nb["cells"][0]["source"] = src.replace(line, f'BELLA_JOB = "{job}"\n', 1).splitlines(keepends=True)
    return preflight.notebook_bytes(nb)


@pytest.mark.contract
def test_the_bundle_ships_one_launcher_per_job_and_each_is_admitted_as_the_pushed_launcher(tmp_path):
    """The 12B job's launcher, uploaded as bella-launcher.ipynb, passes the Stop check (--after-wipe's launcher rule)
    and the live check, with its checkpoint; a copy edited to name another job, or the 12B launcher pushed under its
    own name, refuses as before."""
    assert preflight.LAUNCHERS == ("bella-launcher.ipynb", "bella-launcher-gemma-4-12b.ipynb",
                                   "bella-launcher-gemma-4-e4b-gov.ipynb", "bella-launcher-gemma-4-12b-gov.ipynb",
                                   "bella-launcher-gemma-4-e4b-gov-eval.ipynb",
                                   "bella-launcher-gemma-4-12b-gov-eval.ipynb",
                                   "bella-launcher-gemma-4-e4b-grpo-eval.ipynb",
                                   "bella-launcher-gemma-4-e4b-fidelity.ipynb",
                                   "bella-launcher-gemma-4-12b-fidelity.ipynb",
                                   "bella-launcher-qwen3-5-9b-gov.ipynb",
                                   "bella-launcher-qwen3-5-9b-gov-eval.ipynb",
                                   "bella-launcher-gemma-4-e4b-grpo.ipynb",
                                   "bella-launcher-qwen35-27b-teacher.ipynb",
                                   "bella-launcher-qwen35-sweep.ipynb",
                                   "bella-launcher-qwen3-5-9b-gov-lr2.ipynb",
                                   "bella-launcher-qwen3-5-9b-gov-lr2-eval.ipynb",
                                   "bella-launcher-qwen3-5-9b-gov-lr2v-eval.ipynb",
                                   "bella-launcher-gemma-4-e4b-gov-lr2.ipynb",
                                   "bella-launcher-gemma-4-e4b-gov-lr2-eval.ipynb",
                                   "bella-launcher-qwen3-5-4b-gov-lr2.ipynb",
                                   "bella-launcher-qwen3-5-4b-gov-lr2-eval.ipynb",
                                   "bella-launcher-gemma-4-e4b-gov-v2.ipynb",
                                   "bella-launcher-gemma-4-e4b-gov-v2-eval.ipynb",
                                   "bella-launcher-qwen3-5-9b-gov-v3.ipynb",
                                   "bella-launcher-qwen3-5-9b-gov-v3-eval.ipynb",
                                   "bella-launcher-qwen3-5-9b-gov-v4.ipynb",
                                   "bella-launcher-qwen3-5-9b-gov-v4-eval.ipynb")
    shas = preflight.launcher_sha256s()
    assert len(shas) == 27 and preflight.launcher_sha256() in shas
    home = tmp_path / "home"
    bundle = lib.session_home(home)
    work = home / "proyectos" / "p"
    pushed = (work / "bella-launcher.ipynb", work / ".ipynb_checkpoints" / "bella-launcher-checkpoint.ipynb")
    assert {e.path for e in __import__("manifest").entries(bundle)} >= set(preflight.LAUNCHERS)
    for name in preflight.LAUNCHERS:
        for p in pushed:
            p.write_bytes(launcher_for(name))
        assert preflight.launcher_problem(pushed[0], live=False) is None
        assert preflight.scan_sync(home, bundle=bundle) == [] and preflight.scan_sync(home, bundle=bundle,
                                                                                    live=True) == []
    for job in ("lora-gemma-2-9b-dolly", "smoke"):
        for p in pushed:
            p.write_bytes(launcher_for("bella-launcher-gemma-4-12b.ipynb", job))
        assert preflight.launcher_problem(pushed[0], live=False) == "cells differ from the launcher"
        assert sorted(bare(preflight.scan_sync(home, bundle=bundle))) == sorted(
            f"{p}: cleartext, not on pack-policy.toml" for p in pushed)
    for p in pushed:
        p.write_bytes(launcher_for("bella-launcher.ipynb"))
    own_name = work / "bella-launcher-gemma-4-12b.ipynb"
    own_name.write_bytes(launcher_for("bella-launcher-gemma-4-12b.ipynb"))
    assert bare(preflight.scan_sync(home, bundle=bundle)) == [f"{own_name}: cleartext, not on pack-policy.toml"]


@pytest.mark.contract
def test_an_explicit_sources_hash_still_admits_that_launcher_only(tmp_path):
    p = tmp_path / "bella-launcher.ipynb"
    p.write_bytes(launcher_for("bella-launcher-gemma-4-12b.ipynb"))
    assert preflight.launcher_problem(p, LAUNCHER_SHA) == "cells differ from the launcher"
    assert preflight.launcher_problem(p, preflight.notebook_sources_sha256(p)) is None
    assert preflight.launcher_problem(p, preflight.launcher_sha256s()) is None


@pytest.mark.parametrize("name", ["bella-launcher-gemma-4-e4b-gov.ipynb", "bella-launcher-gemma-4-12b-gov.ipynb",
                                  "bella-launcher-qwen3-5-9b-gov.ipynb", "bella-launcher-qwen3-5-9b-gov-lr2.ipynb",
                                  "bella-launcher-gemma-4-e4b-gov-lr2.ipynb", "bella-launcher-qwen3-5-4b-gov-lr2.ipynb",
                                  "bella-launcher-gemma-4-e4b-gov-v2.ipynb", "bella-launcher-qwen3-5-9b-gov-v3.ipynb",
                                  "bella-launcher-qwen3-5-9b-gov-v4.ipynb"])
def test_a_gov_launcher_is_admitted_as_the_pushed_launcher_and_refused_under_its_own_name(tmp_path, name):
    home = tmp_path / "home"
    bundle = lib.session_home(home)
    work = home / "proyectos" / "p"
    pushed = work / "bella-launcher.ipynb"
    pushed.write_bytes(launcher_for(name))
    assert preflight.launcher_problem(pushed, live=False) is None
    assert preflight.scan_sync(home, bundle=bundle) == [] == preflight.scan_sync(home, bundle=bundle, live=True)
    pushed.write_bytes(launcher_for(name, "sft-gemma-4-27b-gov"))
    assert preflight.launcher_problem(pushed, live=False) == "cells differ from the launcher"
    pushed.write_bytes(launcher_for("bella-launcher.ipynb"))
    (work / name).write_bytes(launcher_for(name))
    assert bare(preflight.scan_sync(home, bundle=bundle)) == [f"{work / name}: cleartext, not on pack-policy.toml"]
