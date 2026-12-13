"""The launcher cell picks jobs/<BELLA_JOB>.toml from the unpacked bundle and refuses any other name before
`import launch`; after the exit code launch.py prints the session-time line that decides rerun or Stop
(TESTBED.md, exit 75)."""

import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
import types
from datetime import datetime, timezone
from pathlib import Path

import pytest

import bella_testlib as lib
import heartbeat

sys.path.insert(0, str(lib.BELLA))
import launch  # noqa: E402

JOB1, JOB2 = "lora-gemma-2-2b-dolly", "lora-gemma-2-9b-dolly"
# Every staged launch, dry runs too, before the sealed open (launch.subreaper_check).
PREFLIGHT_REAPER = "launch: preflight reaper: "  # a prefix: where orphans go is measured (launch.reaper_probe)
SUBREAPER_OK = "launch: preflight subreaper ok (0.0s)"
NOW = 1_800_000_000.0


def seal_paste_or_decrypt_line(line: str) -> bool:
    return line.startswith("launch: seal the blob to ") or line.startswith("launch: sealed blob ")


def line_index(lines: list[str], want: str) -> int:
    """Index of the line `want`, or of the first line starting with it when it is a prefix (ends in ': ')."""
    return next(i for i, ln in enumerate(lines) if ln == want or (want.endswith(": ") and ln.startswith(want)))


def reaper_as_prefix(lines: list[str]) -> list[str]:
    return [PREFLIGHT_REAPER if ln.startswith(PREFLIGHT_REAPER) else ln for ln in lines]


def assert_subreaper_before_seal(lines: list[str]) -> None:
    assert any(ln.startswith(PREFLIGHT_REAPER) for ln in lines) and SUBREAPER_OK in lines, lines
    assert line_index(lines, PREFLIGHT_REAPER) < lines.index(SUBREAPER_OK), lines
    ok = lines.index(SUBREAPER_OK)
    for i, ln in enumerate(lines):
        if seal_paste_or_decrypt_line(ln):
            assert ok < i, lines


def assert_lines_in_order(lines: list[str], *want: str) -> None:
    idx = [line_index(lines, w) for w in want]
    assert idx == sorted(idx), (want, lines)


def cell() -> str:
    nb = json.loads((lib.BELLA / "bella-launcher.ipynb").read_text())
    assert len(nb["cells"]) == 1 and nb["cells"][0]["outputs"] == []
    return "".join(nb["cells"][0]["source"])


def cell_for(job: str) -> str:
    """The committed cell with its job constant set to `job`, as a bundle for that job would ship it."""
    src = cell()
    line = f'BELLA_JOB = "{JOB1}"\n'
    assert src.count(line) == 1
    return src.replace(line, f"BELLA_JOB = {job!r}\n")


@pytest.fixture
def bundle_home(tmp_path, monkeypatch):
    jobs = lib.session_venv(lib.venv_root(tmp_path)).parent / "bella" / "jobs"  # BELLA_VENV_ROOT/clara-<uid>/bella
    jobs.mkdir(parents=True)
    for name in (JOB1, JOB2):
        (jobs / f"{name}.toml").write_text(f"# {name}\n")
    (jobs.parent.parent / "outside.toml").write_text("")
    work = tmp_path / "proyectos" / "p"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)  # no bella.tar.gz here: a rerun that reuses the unpacked bundle
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BELLA_VENV_ROOT", str(lib.venv_root(tmp_path)))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)
    calls = []
    fake = types.ModuleType("launch")
    fake.main = lambda argv, sealed=None: calls.append((os.environ.get("BELLA_JOB"), argv, sealed)) or 0
    monkeypatch.setitem(sys.modules, "launch", fake)
    return jobs, calls


def run_cell(job: str, monkeypatch, server_job: str | None = None) -> dict:
    """The whole cell as written, its job constant set to `job`; `server_job` is a BELLA_JOB the server set."""
    if server_job is None:
        monkeypatch.delenv("BELLA_JOB", raising=False)
    else:
        monkeypatch.setenv("BELLA_JOB", server_job)
    ns: dict = {}
    exec(compile(cell_for(job), "launcher-cell", "exec"), ns)
    return ns


def test_cell_names_its_job_prompts_for_nothing_and_guards_before_import_launch():
    src = cell()
    assert src.splitlines()[3] == f'BELLA_JOB = "{JOB1}"' and src.count(JOB1) == 1
    guard = src[src.index('_job = os.environ["BELLA_JOB"]'):src.index("import launch")]
    assert "raise SystemExit" in guard and src.index("raise SystemExit") < src.index("import launch")
    assert 'os.environ["BELLA_JOB"] = BELLA_JOB' in src
    for never in ("input(", "getpass", "getenv", "setdefault"):
        assert never not in src, never
    assert not any(ln.lstrip().startswith("!") for ln in src.splitlines()), "no shell line"


def test_guard_runs_before_import_launch_and_never_names_a_default_job():
    """The guard refuses before `import launch`; the one job named is the cell's own constant, and no other name or
    a bare stage is ever a fallback."""
    src = cell()
    guard = src[src.index('_job = os.environ["BELLA_JOB"]'):src.index("import launch")]
    assert "raise SystemExit" in guard and src.index("raise SystemExit") < src.index("import launch")
    assert src.count(JOB1) == 1 and JOB2 not in src and '"all"' not in src


@pytest.mark.parametrize("job", [JOB1, JOB2])
def test_job_names_resolve_to_their_own_configs(job, bundle_home, monkeypatch):
    jobs, calls = bundle_home
    ns = run_cell(job, monkeypatch)
    assert ns["_config"] == str(jobs / f"{job}.toml")
    assert calls == [(job, ["lora", "--secrets", "--setup", "--assistant-disabled-confirmed", "--config",
                            str(jobs / f"{job}.toml"), "--max-minutes", "40"], "\n")]  # the slot, empty as shipped


JOB12B = "lora-gemma-4-12b-dolly"
GOV_E4B, GOV_12B = "sft-gemma-4-e4b-gov", "sft-gemma-4-12b-gov"
EVAL_E4B, EVAL_12B = "eval-gemma-4-e4b-gov", "eval-gemma-4-12b-gov"
FID_E4B, FID_12B = "fidelity-gemma-4-e4b", "fidelity-gemma-4-12b"
GOV_Q9B = "sft-qwen3-5-9b-gov"
EVAL_Q9B = "eval-qwen3-5-9b-gov"
GOV_Q9B_LR2, EVAL_Q9B_LR2 = "sft-qwen3-5-9b-gov-lr2", "eval-qwen3-5-9b-gov-lr2"
EVAL_Q9B_LR2V = "eval-qwen3-5-9b-gov-lr2v"
GOV_E4B_LR2, EVAL_E4B_LR2 = "sft-gemma-4-e4b-gov-lr2", "eval-gemma-4-e4b-gov-lr2"
GOV_Q4B_LR2, EVAL_Q4B_LR2 = "sft-qwen3-5-4b-gov-lr2", "eval-qwen3-5-4b-gov-lr2"
GOV_E4B_V2, EVAL_E4B_V2 = "sft-gemma-4-e4b-gov-v2", "eval-gemma-4-e4b-gov-v2"
GOV_Q9B_V3, EVAL_Q9B_V3 = "sft-qwen3-5-9b-gov-v3", "eval-qwen3-5-9b-gov-v3"
GOV_Q9B_V4, EVAL_Q9B_V4 = "sft-qwen3-5-9b-gov-v4", "eval-qwen3-5-9b-gov-v4"
GRPO_E4B = "grpo-gemma-4-e4b-gov"
EVAL_GRPO_E4B = "eval-gemma-4-e4b-grpo"
TEACHER_Q27B = "teacher-qwen35-27b-gov"
SWEEP_Q4B = "sweep-qwen35-gov"


# Placeholders the maintainer fills from an SFT run's record once it exists (lora.PIN in [adapter]).
UNPINNED: dict[str, list[str]] = {EVAL_Q9B_V4: ["adapter.step is PIN-BY-MAINTAINER: the maintainer fills it",
                                                "adapter.sha256 is PIN-BY-MAINTAINER: the maintainer fills it"]}


CHUNK_ARG = re.compile(r'"--max-minutes", "(\d+)"\], sealed=BELLA_SEALED\)')
CHUNK_NOTE = re.compile(r"# The job's config inside the verified bundle, .*?(?=_exit_code = )", re.S)


def launcher_shape(src: str) -> tuple[str, str, int]:
    """(the cell with its job, chunk note and chunk length blanked, its job, its --max-minutes)."""
    job = re.fullmatch(r'BELLA_JOB = "([a-z0-9.-]+)"', src.splitlines()[3]).group(1)
    minutes = int(CHUNK_ARG.search(src).group(1))
    assert len(CHUNK_ARG.findall(src)) == 1 and len(CHUNK_NOTE.findall(src)) == 1
    blank = CHUNK_NOTE.sub("# NOTE\n", CHUNK_ARG.sub('"--max-minutes", "N"], sealed=BELLA_SEALED)', src))
    return blank.replace(f'BELLA_JOB = "{job}"\n', 'BELLA_JOB = "JOB"\n', 1), job, minutes


def test_each_shipped_launcher_is_the_first_with_only_its_job_and_chunk_changed():
    """One launcher per job (preflight.LAUNCHERS): the same notebook but for the BELLA_JOB line, which names a
    jobs/<job>.toml whose [job] name is that job, and --max-minutes, which is that config's chunk_minutes (with its
    comment); no two launchers name one job. Every config validates under the validator lora_smoke.py hands it to
    (grpo_job.py's for a GRPO job, teacher_job.py's for a teacher job, fidelity_job.py's for a fidelity job,
    sweep_job.py's for a sweep job, eval_job.py's for an eval job, lora.py's otherwise) with no TODO-maintainer left.
    The one exception is UNPINNED: an eval whose SFT run has not finished, refused for its [adapter] pins alone and
    valid for a dry run."""
    import eval_job
    import fidelity_job
    import grpo_job
    import lora
    import preflight
    import sweep_job
    import teacher_job

    first = json.loads((lib.BELLA / preflight.LAUNCHERS[0]).read_text())
    shape0 = launcher_shape(cell())[0]
    jobs = []
    for name in preflight.LAUNCHERS:
        raw = (lib.BELLA / name).read_bytes()
        nb = json.loads(raw)
        assert preflight.notebook_bytes(nb) == raw and len(nb["cells"]) == 1 and nb["cells"][0]["outputs"] == []
        src = "".join(nb["cells"][0]["source"])
        shape, job, minutes = launcher_shape(src)
        assert shape == shape0 and src.count(job) == 1
        assert {k: v for k, v in nb["cells"][0].items() if k != "source"} == \
            {k: v for k, v in first["cells"][0].items() if k != "source"}
        assert {k: v for k, v in nb.items() if k != "cells"} == {k: v for k, v in first.items() if k != "cells"}
        path = lib.BELLA / "jobs" / f"{job}.toml"
        cfg = tomllib.loads(path.read_text())
        validate = (grpo_job.validate if grpo_job.is_grpo_config(path)
                    else teacher_job.validate if teacher_job.is_teacher_config(path)
                    else fidelity_job.validate if fidelity_job.is_fidelity_config(path)
                    else sweep_job.validate if sweep_job.is_sweep_config(path)
                    else eval_job.validate if eval_job.is_eval_config(path) else lora.validate)
        assert validate(cfg) == UNPINNED.get(job, []) and lora.TODO not in path.read_text()
        if job in UNPINNED:
            assert validate(cfg, dry=True) == []
        assert cfg["job"]["name"] == job and cfg["checkpoint"]["chunk_minutes"] == minutes
        assert f"{minutes}-min" in src
        jobs.append((job, minutes))
    assert jobs == [(JOB1, 40), (JOB12B, 270), (GOV_E4B, 270), (GOV_12B, 270), (EVAL_E4B, 270), (EVAL_12B, 270),
                    (EVAL_GRPO_E4B, 270),
                    (FID_E4B, 270), (FID_12B, 270), (GOV_Q9B, 270), (EVAL_Q9B, 270), (GRPO_E4B, 270),
                    (TEACHER_Q27B, 270), (SWEEP_Q4B, 360), (GOV_Q9B_LR2, 380), (EVAL_Q9B_LR2, 270),
                    (EVAL_Q9B_LR2V, 270), (GOV_E4B_LR2, 270), (EVAL_E4B_LR2, 270),
                    (GOV_Q4B_LR2, 380), (EVAL_Q4B_LR2, 270), (GOV_E4B_V2, 270), (EVAL_E4B_V2, 270),
                    (GOV_Q9B_V3, 380), (EVAL_Q9B_V3, 270), (GOV_Q9B_V4, 380), (EVAL_Q9B_V4, 270)]


@pytest.mark.parametrize("job, notebook", [(GOV_E4B, "bella-launcher-gemma-4-e4b-gov.ipynb"),
                                           (GOV_12B, "bella-launcher-gemma-4-12b-gov.ipynb"),
                                           (GOV_Q9B, "bella-launcher-qwen3-5-9b-gov.ipynb"),
                                           (EVAL_E4B, "bella-launcher-gemma-4-e4b-gov-eval.ipynb"),
                                           (EVAL_12B, "bella-launcher-gemma-4-12b-gov-eval.ipynb"),
                                           (EVAL_GRPO_E4B, "bella-launcher-gemma-4-e4b-grpo-eval.ipynb"),
                                           (EVAL_Q9B, "bella-launcher-qwen3-5-9b-gov-eval.ipynb"),
                                           (EVAL_Q9B_LR2, "bella-launcher-qwen3-5-9b-gov-lr2-eval.ipynb"),
                                           (EVAL_Q9B_LR2V, "bella-launcher-qwen3-5-9b-gov-lr2v-eval.ipynb"),
                                           (GOV_E4B_LR2, "bella-launcher-gemma-4-e4b-gov-lr2.ipynb"),
                                           (EVAL_E4B_LR2, "bella-launcher-gemma-4-e4b-gov-lr2-eval.ipynb"),
                                           (EVAL_Q4B_LR2, "bella-launcher-qwen3-5-4b-gov-lr2-eval.ipynb"),
                                           (GOV_E4B_V2, "bella-launcher-gemma-4-e4b-gov-v2.ipynb"),
                                           (EVAL_E4B_V2, "bella-launcher-gemma-4-e4b-gov-v2-eval.ipynb"),
                                           (EVAL_Q9B_V3, "bella-launcher-qwen3-5-9b-gov-v3-eval.ipynb"),
                                           (EVAL_Q9B_V4, "bella-launcher-qwen3-5-9b-gov-v4-eval.ipynb"),
                                           (FID_E4B, "bella-launcher-gemma-4-e4b-fidelity.ipynb"),
                                           (FID_12B, "bella-launcher-gemma-4-12b-fidelity.ipynb"),
                                           (GRPO_E4B, "bella-launcher-gemma-4-e4b-grpo.ipynb"),
                                           (TEACHER_Q27B, "bella-launcher-qwen35-27b-teacher.ipynb")])
def test_each_gov_launcher_runs_its_own_job_in_one_270_min_chunk(job, notebook, bundle_home, monkeypatch):
    jobs, calls = bundle_home
    (jobs / f"{job}.toml").write_text(f"# {job}\n")
    nb = json.loads((lib.BELLA / notebook).read_text())
    monkeypatch.setenv("BELLA_JOB", JOB12B)  # a server variable never picks another job
    ns: dict = {}
    exec(compile("".join(nb["cells"][0]["source"]), "launcher-cell", "exec"), ns)
    assert ns["_config"] == str(jobs / f"{job}.toml") and os.environ["BELLA_JOB"] == job
    assert calls == [(job, ["lora", "--secrets", "--setup", "--assistant-disabled-confirmed", "--config",
                            str(jobs / f"{job}.toml"), "--max-minutes", "270"], "\n")]
    assert launch.chunk_seconds(launcher_argv(notebook)) == 270 * 60


def test_the_12b_launcher_runs_its_own_job_in_one_270_min_chunk(bundle_home, monkeypatch):
    jobs, calls = bundle_home
    (jobs / f"{JOB12B}.toml").write_text(f"# {JOB12B}\n")
    nb = json.loads((lib.BELLA / "bella-launcher-gemma-4-12b.ipynb").read_text())
    monkeypatch.setenv("BELLA_JOB", JOB1)  # a server variable never picks another job
    ns: dict = {}
    exec(compile("".join(nb["cells"][0]["source"]), "launcher-cell", "exec"), ns)
    assert ns["_config"] == str(jobs / f"{JOB12B}.toml") and os.environ["BELLA_JOB"] == JOB12B
    assert calls == [(JOB12B, ["lora", "--secrets", "--setup", "--assistant-disabled-confirmed", "--config",
                               str(jobs / f"{JOB12B}.toml"), "--max-minutes", "270"], "\n")]


@pytest.mark.parametrize("job, notebook, minutes", [(SWEEP_Q4B, "bella-launcher-qwen35-sweep.ipynb", 360),
                                                    (GOV_Q9B_LR2, "bella-launcher-qwen3-5-9b-gov-lr2.ipynb", 380),
                                                    (GOV_Q4B_LR2, "bella-launcher-qwen3-5-4b-gov-lr2.ipynb", 380),
                                                    (GOV_Q9B_V3, "bella-launcher-qwen3-5-9b-gov-v3.ipynb", 380),
                                                    (GOV_Q9B_V4, "bella-launcher-qwen3-5-9b-gov-v4.ipynb", 380)])
def test_the_8h_launchers_run_their_own_job_in_their_own_chunk(job, notebook, minutes, bundle_home, monkeypatch):
    jobs, calls = bundle_home
    (jobs / f"{job}.toml").write_text(f"# {job}\n")
    nb = json.loads((lib.BELLA / notebook).read_text())
    monkeypatch.setenv("BELLA_JOB", JOB12B)  # a server variable never picks another job
    ns: dict = {}
    exec(compile("".join(nb["cells"][0]["source"]), "launcher-cell", "exec"), ns)
    assert ns["_config"] == str(jobs / f"{job}.toml") and os.environ["BELLA_JOB"] == job
    assert calls == [(job, ["lora", "--secrets", "--setup", "--assistant-disabled-confirmed", "--config",
                            str(jobs / f"{job}.toml"), "--max-minutes", str(minutes)], "\n")]
    assert launch.chunk_seconds(launcher_argv(notebook)) == minutes * 60


@pytest.mark.parametrize("server_job", [JOB2, "smoke", "../outside", ""])
def test_a_server_bella_job_never_picks_another_job(server_job, bundle_home, monkeypatch):
    """The kernel's environment may already hold BELLA_JOB (a server variable, an earlier %env): the cell always
    sets it from its constant."""
    jobs, calls = bundle_home
    run_cell(JOB1, monkeypatch, server_job=server_job)
    assert os.environ["BELLA_JOB"] == JOB1
    assert calls and calls[0][0] == JOB1 and calls[0][1][5] == str(jobs / f"{JOB1}.toml")


@pytest.mark.parametrize("job", ["smoke", "lora-gemma-2-2b", "../outside", "../jobs/" + JOB1, "", ".", "..",
                                 JOB1 + "/", "a b", JOB1 + ".toml"])
def test_unknown_names_refuse_before_import_launch(job, bundle_home, monkeypatch):
    _, calls = bundle_home
    with pytest.raises(SystemExit) as e:
        run_cell(job, monkeypatch)
    assert str(e.value) == f"launcher: unknown job {job}: no jobs/{job}.toml in the bundle"
    assert calls == []


def test_unknown_when_no_bundle_is_unpacked(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BELLA_VENV_ROOT", str(lib.venv_root(tmp_path)))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "launch", None)  # an import would raise ImportError, not SystemExit
    with pytest.raises(SystemExit, match=f"^launcher: unknown job {JOB1}: no jobs/{JOB1}.toml in the bundle$"):
        run_cell(JOB1, monkeypatch)


def test_unknown_symlink_out_of_jobs_refuses(bundle_home, monkeypatch):
    jobs, calls = bundle_home
    (jobs / "escape.toml").symlink_to(jobs.parent.parent / "outside.toml")
    with pytest.raises(SystemExit, match="unknown job escape"):
        run_cell("escape", monkeypatch)
    assert calls == []


def tiny_bundle(tarball: Path, job: str = JOB1) -> str:
    """A bella.tar.gz holding bella/jobs/<job>.toml and one more file (the cell checks no content; launch.py does).
    Returns its sha256."""
    import hashlib
    import io
    import tarfile

    with tarfile.open(tarball, "w:gz") as tar:
        for name, body in ((f"bella/jobs/{job}.toml", f"# {job}\n"), ("bella/launch_stub.py", "")):
            ti = tarfile.TarInfo(name)
            ti.size, ti.mode = len(body), 0o644
            tar.addfile(ti, io.BytesIO(body.encode()))
    return hashlib.sha256(tarball.read_bytes()).hexdigest()


def tarball_home(tmp_path, monkeypatch):
    """A session home with bella.tar.gz uploaded next to the launcher, HOME and BELLA_VENV_ROOT set, a stand-in
    launch module. Returns (home, work, root, sha, calls)."""
    home, root = tmp_path / "home", lib.venv_root(tmp_path)
    work = home / "proyectos" / "p"
    work.mkdir(parents=True)
    sha = tiny_bundle(work / "bella.tar.gz")
    monkeypatch.chdir(work)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("BELLA_VENV_ROOT", str(root))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)
    calls = []
    fake = types.ModuleType("launch")
    fake.main = lambda argv, sealed=None: calls.append(argv) or 0
    monkeypatch.setitem(sys.modules, "launch", fake)
    return home, work, root, sha, calls


@pytest.mark.parametrize("exists", [True, False])
def test_cell_unpacks_onto_local_disk_and_records_in_the_home_cache(exists, tmp_path, monkeypatch):
    """a testbed run: from the network-mounted home the contract suite outran a launch. The cell unpacks into
    BELLA_VENV_ROOT/clara-<uid>/bella, the dir env.sh holds for the venv (runlock.session_venv's parent), made 0700
    when missing; the sha256 record stays ~/.cache/clara/bundle.sha256; nothing lands in ~/.cache/clara/bella; the old
    tree goes first; a rerun without the tarball reuses the local bundle."""
    import runlock

    home, work, root, sha, calls = tarball_home(tmp_path, monkeypatch)
    local = root / f"clara-{os.getuid()}"
    if exists:
        (local / "bella").mkdir(mode=0o700, parents=True)
        local.chmod(0o700)
        (local / "bella" / "stale.py").write_text("x = 1\n")
    ns = run_cell(JOB1, monkeypatch)
    assert ns["_local"] == str(local) == str(runlock.session_venv(os.environ).parent)
    assert os.stat(local).st_mode & 0o777 == 0o700
    bundle = local / "bella"
    assert (bundle / "jobs" / f"{JOB1}.toml").is_file() and not (bundle / "stale.py").exists()
    assert not (work / "bella.tar.gz").exists()
    assert (home / ".cache" / "clara" / "bundle.sha256").read_text() == sha + "\n"
    assert not (home / ".cache" / "clara" / "bella").exists() and not (local / "bundle.sha256").exists()
    assert ns["_config"] == os.path.realpath(bundle / "jobs" / f"{JOB1}.toml") and sys.path[0] == str(bundle)
    assert calls and calls[-1][5] == ns["_config"]
    run_cell(JOB1, monkeypatch)
    assert len(calls) == 2 and (bundle / "jobs" / f"{JOB1}.toml").is_file()
    assert (home / ".cache" / "clara" / "bundle.sha256").read_text() == sha + "\n"


@pytest.mark.parametrize("case", ["symlink", "foreign", "group-bits", "file", "relative"])
def test_cell_refuses_a_foreign_or_linked_bundle_dir_before_extracting(case, tmp_path, monkeypatch):
    """BELLA_VENV_ROOT/clara-<uid> must be a real dir of this user's with no group or other bits, as env.sh holds it:
    on a shared /tmp anything else could hand the kernel another user's code. The cell refuses with one launcher line
    before it records, removes or extracts anything, and never reaches `import launch`."""
    home, work, root, sha, calls = tarball_home(tmp_path, monkeypatch)
    uid = os.getuid()
    local = root / f"clara-{uid}"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    if case == "symlink":
        local.symlink_to(elsewhere)
        why = "is a symlink"
    elif case == "foreign":
        # Another user's dir under this user's name: seen from a uid that does not own it.
        uid += 1
        monkeypatch.setattr(os, "getuid", lambda: uid)
        local = root / f"clara-{uid}"
        local.mkdir(mode=0o700)
        why = f"is owned by uid {uid - 1}, not this user ({uid})"
    elif case == "group-bits":
        local.mkdir()
        local.chmod(0o755)
        why = "has mode 755, not 700"
    elif case == "file":
        local.write_text("")
        why = "is not a directory"
    else:
        monkeypatch.setenv("BELLA_VENV_ROOT", "venvroot")
        local = Path("venvroot") / f"clara-{uid}"
        why = "is not an absolute path"
    with pytest.raises(SystemExit) as e:
        run_cell(JOB1, monkeypatch)
    assert str(e.value) == (f"launcher: refusing: the bundle's dir {local} {why}; nothing extracted or ran "
                            "(refuse:bundle-place)")
    assert (work / "bella.tar.gz").read_bytes() and calls == []
    assert not (home / ".cache" / "clara" / "bundle.sha256").exists()
    assert list(elsewhere.iterdir()) == [] and not (work / "venvroot").exists()


def test_bundle_record_is_in_the_home_cache_not_beside_the_bundle(cut, tmp_path, monkeypatch, capsys):
    """launch.py reads the cell's record from ~/.cache/clara/bundle.sha256 by default, wherever the bundle runs from
    (HERE.parent is BELLA_VENV_ROOT/clara-<uid> on the node, not the cache)."""
    assert launch.BUNDLE_RECORD is None
    assert launch.bundle_record({"HOME": "/h"}) == Path("/h/.cache/clara/bundle.sha256")
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    lib.record_bundle(cut, "2f" * 32, home)
    (cut.parent / "bundle.sha256").write_text("ab" * 32 + "\n")  # beside the bundle: not the record
    assert launch.bundle_check(dry=False) == (0, "2f" * 32)
    assert capsys.readouterr().out.splitlines() == [f"launch: bundle sha256 {'2f' * 32} verified"]


# --- session-time line ---------------------------------------------------------------------------------------------


def fake_proc(root, starts_s_after_boot: list[float], btime: int = 1_799_000_000):
    """A /proc with this uid's processes started at the given seconds after boot."""
    hz = os.sysconf("SC_CLK_TCK")
    root.mkdir()
    (root / "stat").write_text(f"cpu  1 2 3\nbtime {btime}\nprocesses 9\n")
    (root / "self").mkdir()
    for i, s in enumerate(starts_s_after_boot, start=100):
        d = root / str(i)
        d.mkdir()
        fields = ["S"] + ["0"] * 18 + [str(int(s * hz))] + ["0"] * 30
        (d / "stat").write_text(f"{i} (py) (x) {' '.join(fields)}\n")
    return root


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).isoformat().replace("+00:00", "Z")


def started_left(minutes_left: float, hours: float = 4) -> float:
    return NOW - hours * 3600 + minutes_left * 60


# The rerun margin without a suite record: 40 + 20 + 5 + 10 min (test_rerun_margin_is_chunk_suite_run1_and_stop_...).
@pytest.mark.parametrize("left,verdict", [(76, "rerun"), (74, "stop")])
def test_margin_operator_source(left, verdict, tmp_path):
    env = {"BELLA_SESSION_START_UTC": iso(started_left(left))}
    line = launch.session_line(75, env, now=NOW, proc=tmp_path / "noproc")
    assert line == (f"launch: exit 75; session time left ~1h{left - 60:02d}m of 4h (operator); bundle sha256 none; "
                    f"{verdict}")


@pytest.mark.parametrize("left,verdict", [(76, "rerun"), (74, "stop")])
def test_margin_heuristic_source_takes_the_oldest_own_process(left, verdict, tmp_path):
    btime = 1_799_000_000
    oldest = started_left(left) - btime
    proc = fake_proc(tmp_path / "proc", [oldest + 600, oldest, oldest + 3000], btime)
    line = launch.session_line(75, {}, now=NOW, proc=proc)
    assert line == (f"launch: exit 75; session time left ~1h{left - 60:02d}m of 4h (heuristic); bundle sha256 none; "
                    f"{verdict}")


def test_margin_operator_value_wins_over_the_heuristic(tmp_path):
    proc = fake_proc(tmp_path / "proc", [NOW - 1_799_000_000 - 60], 1_799_000_000)  # heuristic: 3h59m left
    env = {"BELLA_SESSION_START_UTC": iso(started_left(30))}
    assert launch.session_line(75, env, now=NOW, proc=proc).endswith(
        "~0h30m of 4h (operator); bundle sha256 none; stop")


def test_margin_hours_and_naive_iso(tmp_path):
    start = datetime.fromtimestamp(NOW - 3600, timezone.utc).replace(tzinfo=None).isoformat()
    env = {"BELLA_SESSION_START_UTC": start, "BELLA_SESSION_HOURS": "8"}
    assert launch.session_line(75, env, now=NOW, proc=tmp_path) == \
        "launch: exit 75; session time left ~7h00m of 8h (operator); bundle sha256 none; rerun"


# The 12B job runs its epoch in one 270-min launch (jobs/lora-gemma-4-12b-dolly.toml chunk_minutes). What that launch
# needs before the portal's limit: the chunk, the suite (default), run 1 and the Stop steps.
NEED_270_MIN = 270 + launch.SUITE_DEFAULT_S // 60 + launch.RUN1_S // 60 + launch.STOP_S // 60


def launcher_argv(name: str) -> list[str]:
    """The argv a shipped launcher hands launch.main, its --config placeholder aside."""
    src = "".join(json.loads((lib.BELLA / name).read_text())["cells"][0]["source"])
    call = src[src.index("launch.main([") + len("launch.main(["):]
    return [a or "CONFIG" for a in re.findall(r'"([^"]*)"|_config', call[:call.index("]")])]


ARGV_2B, ARGV_12B = launcher_argv("bella-launcher.ipynb"), launcher_argv("bella-launcher-gemma-4-12b.ipynb")


def test_the_chunk_is_the_cells_max_minutes():
    assert ARGV_2B[-2:] == ["--max-minutes", "40"] and ARGV_12B[-2:] == ["--max-minutes", "270"]
    assert launch.chunk_seconds(ARGV_2B) == launch.CHUNK_S == 40 * 60
    assert launch.chunk_seconds(ARGV_12B) == 270 * 60
    for argv in (["lora"], ["lora", "--max-minutes"], ["lora", "--max-minutes", "x"], ["lora", "--max-minutes", "0"],
                 ["lora", "--max-minutes", "-5"], ["lora", "--max-minutes", "nan"]):
        assert launch.chunk_seconds(argv) == launch.CHUNK_S, argv
    assert launch.chunk_seconds(["lora", "--max-minutes", "40", "--max-minutes", "90"]) == 90 * 60  # run.sh: the last
    assert launch.rerun_margin_s({}, launch.chunk_seconds(ARGV_12B)) == NEED_270_MIN * 60
    assert launch.rerun_margin_s({}, launch.chunk_seconds(ARGV_2B)) == launch.RERUN_MARGIN_S == 75 * 60


@pytest.mark.parametrize("used_min, left", [(0, "~8h00m"), (57, "~7h03m")])
def test_a_270_min_launch_is_accepted_at_the_start_of_an_8_h_session(used_min, left, tmp_path):
    """Run 1's check at the start of an 8 h session, and after the ~57 min a launch costs before it on the node:
    no session-short refusal; a chunk that ends in exit 75 there still reruns."""
    env = {"BELLA_SESSION_START_UTC": iso(NOW - used_min * 60), "BELLA_SESSION_HOURS": "8"}
    chunk = launch.chunk_seconds(ARGV_12B)
    line, short = launch.run1_time(env, now=NOW, proc=tmp_path / "noproc", chunk_s=chunk)
    assert not short and line == f"launch: session time left {left} of 8h (operator); need ~{NEED_270_MIN}m for one chunk"
    assert launch.session_line(75, env, now=NOW, proc=tmp_path / "noproc", chunk_s=chunk).endswith("; rerun")


@pytest.mark.parametrize("left_min", [NEED_270_MIN - 1, 120])
def test_a_270_min_launch_is_refused_when_less_than_its_need_is_left(left_min, tmp_path):
    env = {"BELLA_SESSION_START_UTC": iso(started_left(left_min, hours=8)), "BELLA_SESSION_HOURS": "8"}
    chunk = launch.chunk_seconds(ARGV_12B)
    _, short = launch.run1_time(env, now=NOW, proc=tmp_path / "noproc", chunk_s=chunk)
    assert short
    assert launch.session_line(75, env, now=NOW, proc=tmp_path / "noproc", chunk_s=chunk).endswith("; stop")
    # The first job's 40-min launch with the same time left: as before.
    _, short40 = launch.run1_time(env, now=NOW, proc=tmp_path / "noproc", chunk_s=launch.chunk_seconds(ARGV_2B))
    assert not short40


@pytest.mark.parametrize("left_min, argv, refused", [
    (NEED_270_MIN - 5, ARGV_12B, True), (NEED_270_MIN + 5, ARGV_12B, False),
    (NEED_270_MIN - 5, ARGV_2B, False), (70, ARGV_2B, True)])
def test_run_1_sizes_the_session_short_refusal_from_the_cells_chunk(left_min, argv, refused, monkeypatch, capsys):
    """pre_seal, as run 1 calls it with the cell's run.sh options: refuse:session-short (exit 5) when less than the
    chunk's margin is left, the 12B launcher's 270 min and the first launcher's 40 min each by their own."""
    import a100_check

    monkeypatch.setattr(launch, "kernel_python", lambda dry: None)
    monkeypatch.setattr(a100_check, "preflight", lambda *a, **k: None)
    env = {"BELLA_SESSION_START_UTC": iso(time.time() - 8 * 3600 + left_min * 60), "BELLA_SESSION_HOURS": "8"}
    rest = [a for a in argv[1:] if a not in launch.LAUNCH_FLAGS]
    rc = launch.pre_seal(env, rest, dry=False)
    out = capsys.readouterr().out
    assert (rc, launch.SESSION_SHORT_LINE in out) == ((5, True) if refused else (None, False)), out
    need = NEED_270_MIN if argv is ARGV_12B else 75
    assert f"need ~{need}m for one chunk" in out


@pytest.mark.parametrize("env", [{}, {"BELLA_SESSION_START_UTC": "this morning"},
                                 {"BELLA_SESSION_START_UTC": iso(NOW + 3600)},
                                 {"BELLA_SESSION_START_UTC": iso(NOW - 600), "BELLA_SESSION_HOURS": "four"}])
def test_unknown_start_gives_stop(env, tmp_path):
    proc = fake_proc(tmp_path / "proc", [])  # no process of ours readable
    line = launch.session_line(75, env, now=NOW, proc=proc)
    assert line.startswith("launch: exit 75; session time left unknown of 4h (unknown)") and line.endswith("; stop")


@pytest.mark.parametrize("rc", [0, 143, 5])
def test_stop_on_any_exit_but_75(rc, tmp_path):
    env = {"BELLA_SESSION_START_UTC": iso(NOW - 600)}
    assert launch.session_line(rc, env, now=NOW, proc=tmp_path) == \
        f"launch: exit {rc}; session time left ~3h50m of 4h (operator); bundle sha256 none; stop"


def test_stop_when_the_session_is_over(tmp_path):
    env = {"BELLA_SESSION_START_UTC": iso(NOW - 5 * 3600)}
    assert launch.session_line(75, env, now=NOW, proc=tmp_path).endswith(
        "~0h00m of 4h (operator); bundle sha256 none; stop")


def test_stop_line_follows_the_exit_code_of_a_stage_run(monkeypatch, capsys):
    monkeypatch.setattr(launch, "_main", lambda argv, pasted=None: 75)
    monkeypatch.setenv("BELLA_SESSION_START_UTC", iso(time.time() - 3600))
    assert launch.main(["lora", "--dry-run"]) == 75
    last = capsys.readouterr().out.splitlines()[-1]
    assert last.startswith("launch: exit 75; session time left ~2h5") and \
        last.endswith("(operator); bundle sha256 none; rerun"), last
    monkeypatch.setattr(launch, "_main", lambda argv, pasted=None: 0)
    assert launch.main(["check-job", "x.py"]) == 0 and "session time" not in capsys.readouterr().out


@pytest.mark.parametrize("code", [143, 130])
def test_stop_line_follows_a_stop_signal(code, monkeypatch, capsys):
    """_stop raises SystemExit(128 + signum): the line still prints, says stop, and the exit code survives."""
    def stopped(argv, pasted=None):
        raise SystemExit(code)
    monkeypatch.setattr(launch, "_main", stopped)
    monkeypatch.setenv("BELLA_SESSION_START_UTC", iso(time.time() - 3600))
    with pytest.raises(SystemExit) as e:
        launch.main(["lora", "--dry-run"])
    assert e.value.code == code
    last = capsys.readouterr().out.splitlines()[-1]
    assert last.startswith(f"launch: exit {code}; ") and last.endswith("; stop"), last


def test_stop_line_follows_a_crash_and_a_non_int_exit(monkeypatch, capsys):
    def crash(argv, pasted=None):
        raise RuntimeError("boom")
    monkeypatch.setattr(launch, "_main", crash)
    with pytest.raises(RuntimeError, match="boom"):
        launch.main(["lora"])
    last = capsys.readouterr().out.splitlines()[-1]
    assert last.startswith("launch: exit 1; ") and last.endswith("; stop"), last

    def refuse(argv, pasted=None):
        raise SystemExit("launch: no list in run.sh")
    monkeypatch.setattr(launch, "_main", refuse)
    with pytest.raises(SystemExit, match="no list"):
        launch.main(["bench"])
    last = capsys.readouterr().out.splitlines()[-1]
    assert last.startswith("launch: exit 1; ") and last.endswith("; stop"), last
    with pytest.raises(SystemExit):
        launch.main(["check-job", "x.py"])
    assert "session time" not in capsys.readouterr().out


def test_heuristic_reads_this_box(tmp_path):
    """The real /proc: this test's own processes give a start in the past."""
    t = launch.oldest_own_process_start()
    assert t is not None and t <= time.time()


def test_session_line_carries_the_verified_bundle_sha256(tmp_path):
    import heartbeat

    sha = "0f" * 32
    env = {"BELLA_SESSION_START_UTC": iso(started_left(80))}
    line = launch.session_line(75, env, now=NOW, proc=tmp_path, bundle=sha)
    assert line == f"launch: exit 75; session time left ~1h20m of 4h (operator); bundle sha256 {sha}; rerun"
    assert launch.session_line(75, env, now=NOW, proc=tmp_path, bundle="not-a-sha").endswith(
        "; bundle sha256 none; rerun")
    for rc, start, hours in [(75, iso(started_left(80)), "4"), (143, "x", "4"), (-9, iso(NOW), "8.5"),
                             (0, iso(NOW), "0.00001"), (3, iso(NOW), "999.9")]:
        for b in (sha, None):
            ln = launch.session_line(rc, {"BELLA_SESSION_START_UTC": start, "BELLA_SESSION_HOURS": hours},
                                     now=NOW, proc=tmp_path, bundle=b)
            assert heartbeat.PROGRESS_RE.fullmatch(ln), ln


# --- key entry, the panel's kernel side, output routing ----------------------------------------------------------------

KID = "0f8e6b52-9c1d-4a7e-b3f0-2d5c8a9e1b47"


class FakeKernel:
    """What launch.py reads of an ipykernel kernel: its log, its session and its comm manager."""

    def __init__(self, log=None) -> None:
        self.log = log
        self.session = types.SimpleNamespace(debug=False)
        self.targets: dict = {}
        self.comm_manager = types.SimpleNamespace(register_target=self.targets.__setitem__)


class FakeComm:
    """A comm as ipykernel hands it to a target's open handler: what it sends, and its message handlers."""

    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.on_msg_cb = self.on_close_cb = None

    def send(self, data):
        self.sent.append(json.loads(json.dumps(data)))

    def on_msg(self, cb):
        self.on_msg_cb = cb

    def on_close(self, cb):
        self.on_close_cb = cb

    def msg(self, data) -> dict:
        """The frontend's comm_msg, as ipykernel passes it to the handler."""
        m = {"content": {"comm_id": "c", "data": data}, "header": {"msg_type": "comm_msg"}}
        self.on_msg_cb(m)
        return m

    def statuses(self) -> list[str]:
        return [d["status"] for d in self.sent if "status" in d]

    def lines(self) -> list[str]:
        return [ln for d in self.sent if "line" in d for ln in d["line"].split("\n")]


@pytest.fixture
def entry(monkeypatch):
    """launch.operator_delivered with a fake kernel (or none) and a recording getpass."""
    from keys import blob

    rec = {"getpass": [], "kernel": None}
    monkeypatch.setenv("BELLA_JOB", JOB1)
    monkeypatch.setattr(launch, "_kernel", lambda: rec["kernel"])
    monkeypatch.setattr(launch, "_HELD", {})
    good = blob.encode(str(__import__("pyrage").x25519.Identity.generate()), "hf_" + "Ab3" * 12)
    monkeypatch.setattr("getpass.getpass", lambda prompt="": rec["getpass"].append(prompt) or good)
    rec["good"] = good
    return rec


def test_key_entry_takes_held_secrets_first_and_once(entry):
    from keys import blob

    entry["kernel"] = FakeKernel()
    held = blob.decode(entry["good"])
    launch._HELD[JOB1] = held
    launch._HELD[JOB2] = held
    assert launch.operator_delivered() is held
    assert entry["getpass"] == [] and JOB1 not in launch._HELD and JOB2 in launch._HELD
    with pytest.raises(launch.EntryPending):  # consumed: the next launch asks the panel again
        launch.operator_delivered()


def test_key_entry_in_a_kernel_is_the_panel_and_never_getpass(entry, monkeypatch):
    entry["kernel"] = FakeKernel()
    monkeypatch.setattr(launch, "masked_prompt", lambda: True)  # with or without stdin, a terminal or not
    with pytest.raises(launch.EntryPending):
        launch.operator_delivered()
    assert entry["getpass"] == []
    assert not hasattr(launch, "kernel_has_stdin")


def test_key_entry_on_a_terminal_is_getpass(entry, monkeypatch):
    monkeypatch.setattr(launch, "masked_prompt", lambda: True)
    assert launch.operator_delivered().hf_token == "hf_" + "Ab3" * 12
    assert entry["getpass"] == ["secrets blob: "]


def test_entry_pending_returns_none_prints_the_seal_line_and_no_session_line(monkeypatch, capsys):
    import heartbeat

    def pending():
        raise launch.EntryPending

    ran = []
    monkeypatch.setenv("BELLA_JOB", JOB1)
    monkeypatch.setattr(launch, "key_entry", pending)
    monkeypatch.setattr(launch, "_SEALED", {"key": None})
    monkeypatch.setattr(launch, "relay", lambda *a, **k: ran.append(a) or 0)
    assert launch.main(["report", "--dry-run", "--assistant-disabled-confirmed", "--secrets"]) is None
    lines = capsys.readouterr().out.splitlines()
    assert_subreaper_before_seal(lines)
    key = launch._SEALED["key"]
    line = launch.SEAL_LINE.format(recipient=key.recipient, key_id=key.key_id)
    assert_lines_in_order(lines, PREFLIGHT_REAPER, SUBREAPER_OK, line)
    assert line == lines[-1] and key.live
    assert heartbeat.PROGRESS_RE.fullmatch(line) and ran == []


class Shown:
    """Captures what launch.py displays."""

    def __init__(self) -> None:
        self.items: list = []

    def __call__(self, obj, raw=False):
        assert raw is True
        self.items.append(obj)


@pytest.fixture
def panel(monkeypatch):
    """A fresh kernel-side panel in a fake kernel with id KID; displays are captured, getpass and run.sh refused."""
    import IPython.display

    shown, kernel = Shown(), FakeKernel()
    monkeypatch.setattr(IPython.display, "display", shown)
    monkeypatch.setattr(launch, "_kernel", lambda: kernel)
    monkeypatch.setattr(launch, "kernel_id", lambda: KID)
    monkeypatch.setattr(launch, "_PANEL", launch.Panel())
    monkeypatch.setattr(launch, "_LOG", [])
    monkeypatch.setattr(launch, "_HELD", {})
    monkeypatch.setattr(launch, "LOG_PUSH_S", 0.0)
    monkeypatch.setattr("getpass.getpass", lambda prompt="": pytest.fail("getpass in a kernel"))
    monkeypatch.setenv("BELLA_JOB", JOB1)
    return types.SimpleNamespace(shown=shown, kernel=kernel)


def open_comm(panel) -> FakeComm:
    comm = FakeComm()
    panel.kernel.targets[launch.PANEL_MSG["target"]](comm, {"content": {"data": {}}})
    return comm


def test_the_panel_display_is_the_js_with_the_kernel_id_and_a_fixed_text(panel):
    import heartbeat
    import preflight

    assert launch._open_panel(panel.kernel) is None
    [view] = panel.shown.items
    assert set(view) == {"application/javascript", "text/plain"} and view["text/plain"] == heartbeat.PANEL_TEXT
    js = (lib.BELLA / heartbeat.PANEL_JS).read_text()
    assert view["application/javascript"] == js.replace(heartbeat.PANEL_SLOT, KID)
    out = {"output_type": "display_data", "metadata": {}, "data": view}
    assert preflight.panel_display_problem(out) is None
    assert list(panel.kernel.targets) == ["bella_launch"]


def test_a_kernel_logging_debug_or_without_an_id_exits_5_before_the_panel(panel, monkeypatch, capsys):
    import logging

    log = logging.getLogger("bella-test-kernel")
    log.setLevel(logging.DEBUG)
    handler = logging.StreamHandler()
    log.addHandler(handler)
    monkeypatch.setattr(log, "propagate", False)
    try:
        panel.kernel.log = log
        assert launch.main(["lora", "--secrets", "--assistant-disabled-confirmed"]) == launch.BLOB_EXIT == 5
        out = capsys.readouterr().out.splitlines()
        assert out[0] == launch.PANEL_DEBUG_LINE and out[2].startswith("launch: exit 5; ") and len(out) == 3
        assert out[1] == "launch: exit 5 at env: the kernel logs at DEBUG (TESTBED.md step 0)"
        handler.setLevel(logging.WARNING)  # traitlets' setup: the logger at DEBUG, its handler at WARN
        monkeypatch.setattr(launch, "kernel_id", lambda: None)
        assert launch.main(["lora", "--secrets", "--assistant-disabled-confirmed"]) == 5
        out = capsys.readouterr().out.splitlines()
        assert out[:2] == [launch.PANEL_NO_ID_LINE, "launch: exit 5 at env: no kernel id in the connection file "
                           "(TESTBED.md step 0)"] and out[2].startswith("launch: exit 5; ")
    finally:
        log.removeHandler(handler)
    assert panel.shown.items == [] and panel.kernel.targets == {}


def test_without_a_comm_the_seal_line_and_the_same_key_until_used_then_the_panel_still_works(panel, monkeypatch,
                                                                                               capsys):
    """No panel comm never refuses a launch: every run without held secrets offers the same kernel key until it is
    used. A panel that does connect and holds the secrets still launches."""
    import heartbeat
    from keys import blob

    ran = []
    monkeypatch.setattr(launch, "_SEALED", {"key": None})
    monkeypatch.setattr(launch, "relay", lambda *a, **k: ran.append(a) or 0)
    monkeypatch.setattr(launch, "run_with_secrets", lambda cmd, env, secrets, job: ran.append(job) or 0)
    argv = ["report", "--dry-run", "--assistant-disabled-confirmed", "--secrets"]
    assert launch.main(argv) is None and launch.main(argv) is None
    out = capsys.readouterr().out.splitlines()
    key = launch._SEALED["key"]
    line = launch.SEAL_LINE.format(recipient=key.recipient, key_id=key.key_id)
    assert reaper_as_prefix(out) == [PREFLIGHT_REAPER, SUBREAPER_OK, line, PREFLIGHT_REAPER, SUBREAPER_OK, line], out
    assert all(heartbeat.PROGRESS_RE.fullmatch(ln) for ln in out) and ran == []
    comm = open_comm(panel)
    assert comm.statuses() == [f"ready: paste the {JOB1} secrets blob and Submit, then run the cell again"]
    good = blob.encode(str(__import__("pyrage").x25519.Identity.generate()), "hf_" + "Qw7" * 12)
    comm.msg({"blob": good})
    assert launch.main(argv) == 0 and ran == [JOB1] and launch._HELD == {}
    assert len(panel.shown.items) == 3  # every run shows a fresh panel: a rerun clears the last one's output


def sealed_for(key, job: str = JOB1, token: str = "hf_" + "Sx4" * 12) -> tuple[str, str]:
    """(armored paste, its blob) for `key`, as make_blob.py seal writes it."""
    from keys import blob

    import make_blob

    good = blob.encode(make_blob.new_identity()[0], token)
    return make_blob.seal(blob.seal_envelope(job, key.key_id, good), key.recipient), good


def test_sealed_paste_launches_once_and_any_refusal_is_one_line_and_a_fresh_key(panel, monkeypatch, capsys):
    """A set slot always takes the sealed path, held secrets or not. Success drops the key and says so on a cell line:
    the same paste again (a replay) is refused. Every refusal is exit 5, one line naming the check, a fresh recipient,
    the exit line at the sealed phase, its log block and the session line; none echoes the paste."""
    import heartbeat
    from keys import blob

    sys.path.insert(0, str(lib.BELLA / "keys"))
    ran = []
    monkeypatch.setattr(launch, "_SEALED", {"key": None})
    monkeypatch.setattr(launch, "run_with_secrets", lambda cmd, env, secrets, job: ran.append(secrets) or 0)
    monkeypatch.setattr(launch, "relay", lambda *a, **k: pytest.fail("run.sh without secrets"))
    argv = ["report", "--dry-run", "--assistant-disabled-confirmed", "--secrets"]
    assert launch.main(argv) is None
    capsys.readouterr()
    key = launch._SEALED["key"]
    paste, good = sealed_for(key)
    launch._HELD[JOB1] = blob.decode(blob.encode(str(__import__("pyrage").x25519.Identity.generate()),
                                                 "hf_" + "Hd1" * 12))
    assert launch.main(argv, sealed=paste) == 0
    [secrets] = ran
    assert (secrets.job_key, secrets.hf_token) == (blob.decode(good).job_key, blob.decode(good).hf_token)
    assert JOB1 in launch._HELD  # the slot won; the held secrets wait for a launch without one
    assert launch._SEALED["key"] is None and not key.live
    out = capsys.readouterr().out
    assert paste not in out and good not in out
    assert launch.SEALED_OPENED.format(job=JOB1, key_id=key.key_id) in out.splitlines()

    def refused(sealed_text: str, why: str) -> None:
        before = launch._SEALED["key"]
        assert launch.main(argv, sealed=sealed_text) == launch.BLOB_EXIT
        lines = capsys.readouterr().out.splitlines()
        fresh = launch._SEALED["key"]
        assert fresh is not None and fresh.live and fresh is not before
        refused_line = launch.SEALED_REFUSED.format(why=why)
        seal_line = launch.SEAL_LINE.format(recipient=fresh.recipient, key_id=fresh.key_id)
        exit_sealed = "launch: exit 5 at sealed: the sealed paste was refused (the line above names the check)"
        assert_subreaper_before_seal(lines)
        assert_lines_in_order(lines, PREFLIGHT_REAPER, SUBREAPER_OK, refused_line, seal_line, exit_sealed)
        assert lines[-1].startswith("launch: exit 5; "), lines
        log_start = lines.index(exit_sealed) + 1
        assert lines[log_start:-1] and all(ln.startswith("launch: log: ") for ln in lines[log_start:-1]), lines
        assert heartbeat.cell_problem(lines) is None
        assert sealed_text.strip() not in "\n".join(lines)

    refused(paste, launch.NO_LIVE_KEY)  # replay: the key that opened it is gone
    old = launch._SEALED["key"]
    refused(paste, "not sealed to this kernel's key")  # sealed to an earlier key
    assert not old.live
    other = sealed_for(launch._SEALED["key"], job="lora-gemma-2-9b-dolly")[0]
    refused(other, "sealed for another job")
    refused("-----BEGIN AGE ENCRYPTED FILE-----\nnot base64 at all\n-----END AGE ENCRYPTED FILE-----", "not age armor")
    refused(good, "not age armor")  # a clear blob in the slot is never decoded
    tampered, _ = sealed_for(launch._SEALED["key"])
    raw = bytearray(blob.dearmor(tampered))
    raw[-1] ^= 1
    refused(blob.armor(bytes(raw)), "payload does not authenticate")
    monkeypatch.setattr(launch, "_SEALED", {"key": None})  # a kernel restart
    refused(paste, launch.NO_LIVE_KEY)
    assert len(ran) == 1


def test_output_outside_a_kernel_is_unchanged(monkeypatch, capsys):
    monkeypatch.setattr(launch, "_LOG", [])
    launch.say("run: anything at all")
    launch.say("launch: refusing: x", err=True)
    launch.say("launch: alive t=3s")
    out, err = capsys.readouterr()
    assert out == "run: anything at all\nlaunch: alive t=3s\n" and err == "launch: refusing: x\n"


def test_in_a_kernel_only_progress_lines_are_cell_output_and_the_rest_goes_to_the_panel(panel, monkeypatch, capsys,
                                                                                        subreaper):
    import heartbeat

    # Split in the source: the bundle's plaintext scan refuses a log-shaped line outside its fixture files.
    lora = "lora: step 1/2" + " loss 1.2345 tok/s 10"

    def fake_main(argv, pasted=None):
        launch.say("launch: bundle sha256 " + "ab" * 32 + " verified")
        launch.say("gate: bundle matches BUNDLE.json", err=True)
        rc = launch.relay(["/bin/bash", "-c", "echo 'hb lora job=none t=1s'; echo 'run: image interpreter /x'; "
                           "echo 'node: python 3.11' >&2; for i in $(seq 1 2100); do echo \"pip: line $i\"; done; "
                           f"echo '{lora}'"])
        launch.say(f"launch: refusing: {argv}", err=True)
        return rc

    monkeypatch.setattr(launch, "_main", fake_main)
    assert launch.main(["lora", "--dry-run"]) == 0  # no comm yet: the log waits in kernel memory
    out, err = capsys.readouterr()
    lines = out.splitlines()
    assert err == "" and all(heartbeat.PROGRESS_RE.fullmatch(ln) for ln in lines), lines
    assert lines[:3] == ["launch: bundle sha256 " + "ab" * 32 + " verified", "hb lora job=none t=1s",
                         lora] and lines[3].startswith("launch: exit 0; ")
    assert launch._LOG == []  # routing ends with the launch
    comm = open_comm(panel)  # the backlog, bounded, follows the ready status
    log = comm.lines()
    assert len(log) == launch.LOG_LINES == 2000
    assert log[-1] == "launch: refusing: ['lora', '--dry-run']" and log[-2] == "pip: line 2100" and \
        log[0] == "pip: line 102", log[:3]  # 2,104 lines in all: gate, run, node, 2,100 pip, refusing
    # With the comm open the next launch's lines go straight to it, never to the stream.
    assert launch.main(["lora", "--dry-run"]) == 0
    assert comm.lines()[-1] == "launch: refusing: ['lora', '--dry-run']" and len(comm.lines()) == 2000 + 2104
    assert all(heartbeat.PROGRESS_RE.fullmatch(ln) for ln in capsys.readouterr().out.splitlines())
    assert len(panel.shown.items) == 2


def test_panel_submit_holds_the_secrets_and_never_echoes_the_blob(panel, capsys, caplog):
    from keys import blob

    ident, tok = str(__import__("pyrage").x25519.Identity.generate()), "hf_" + "Zx9" * 12
    good = blob.encode(ident, tok)
    launch._open_panel(panel.kernel)
    comm = open_comm(panel)
    comm.msg({"blob": "not a blob"})
    refused = comm.statuses()[-1]
    assert refused.startswith("refused: secrets blob refused") and "not a blob" not in refused
    for bad in ({"blob": good, "extra": 1}, {"value": good}, {"blob": 1}, "x"):
        comm.msg(bad)
        assert comm.statuses()[-1] == "refused: not a panel message; paste the blob again"
    assert launch._HELD == {}
    sent = comm.msg({"blob": good})
    assert sent["content"]["data"] == {}  # the handler dropped the message's reference to the blob
    assert launch._HELD[JOB1].hf_token == tok and launch._HELD[JOB1].job_key == ident
    assert comm.statuses()[-1] == f"held: secrets in kernel memory for {JOB1}; run the cell again"
    # A comm opened after the paste is told the secrets are held; no BELLA_JOB is refused.
    assert open_comm(panel).statuses() == [f"held: secrets in kernel memory for {JOB1}; run the cell again"]
    os.environ.pop("BELLA_JOB")
    comm.msg({"blob": good})
    assert comm.statuses()[-1] == "refused: no BELLA_JOB; run the launcher cell"
    everything = json.dumps(comm.sent) + "".join(capsys.readouterr()) + caplog.text
    assert tok not in everything and ident not in everything and good not in everything
    assert caplog.records == []
    # The next launch of that job takes them once.
    os.environ["BELLA_JOB"] = JOB1
    assert launch.operator_delivered().hf_token == tok and launch._HELD == {}


def test_a_closed_comm_stops_taking_the_log(panel):
    launch._open_panel(panel.kernel)
    comm = open_comm(panel)
    comm.on_close_cb({})
    assert not launch._PANEL.connected()
    launch._PANEL.add("run: a line")
    assert comm.lines() == [] and list(launch._PANEL.lines) == ["run: a line"]


# --- the bundle check ------------------------------------------------------------------------------------------------

@pytest.fixture
def cut(tmp_path, monkeypatch):
    """A copy of the bundle as unpacked on the node (BUNDLE.json stamped), with launch.HERE pointed at it."""
    bundle = lib.copy_bundle(tmp_path / "cache" / "bella")
    lib.stamp_bundle(bundle)
    monkeypatch.setattr(launch, "HERE", bundle)
    monkeypatch.setattr(launch, "_LOG", [])
    return bundle


def test_bundle_check_verifies_and_prints_the_recorded_sha256(cut, capsys):
    sha = "1e" * 32
    record = lib.record_bundle(cut, sha)
    assert launch.bundle_check(dry=False, record=record) == (0, sha)
    out, err = capsys.readouterr()
    assert out.splitlines() == [f"launch: bundle sha256 {sha} verified"] and "gate: bundle matches BUNDLE.json" in err


@pytest.mark.parametrize("case", ["no-record", "bad-record", "linked-record", "changed-file", "extra-file",
                                  "changed-file-dry", "bad-record-dry"])
def test_bundle_check_hard_stop_is_exit_3_with_one_stop_line(cut, case, capsys):
    record = cut.parent / "bundle.sha256"
    dry = case.endswith("-dry")
    case = case.removesuffix("-dry")
    if case != "no-record":
        lib.record_bundle(cut, "ab" * 32)
    if case == "bad-record":
        record.write_text("ab" * 31 + "\n")
    elif case == "linked-record":
        (cut.parent / "elsewhere").write_text("ab" * 32 + "\n")
        record.unlink()
        record.symlink_to(cut.parent / "elsewhere")
    elif case == "changed-file":
        (cut / "run.sh").write_text((cut / "run.sh").read_text() + "\n# planted\n")
    elif case == "extra-file":
        (cut / "tests" / "conftest_extra.py").write_text("x = 1\n")
    assert launch.bundle_check(dry=dry, record=record) == (launch.BUNDLE_EXIT, None) == (3, None)
    err = capsys.readouterr().err
    stop = [ln for ln in err.splitlines() if ln.startswith("launch: bundle not verified")]
    assert len(stop) == 1 and stop[0].endswith(
        "; Stop the server and upload a fresh bella.tar.gz in a new session"), err


def test_a_dry_run_may_lack_the_record_but_not_a_verified_bundle(cut, capsys):
    """Drills from a cut unpacked by hand have no tarball to record: verify-bundle still runs and passes, and no sha256
    is shown. The launcher cell never passes --dry-run, so a launch always needs the record."""
    record = cut.parent / "bundle.sha256"
    assert launch.bundle_check(dry=True, record=record) == (0, None)
    out, err = capsys.readouterr()
    assert out == "" and "gate: bundle matches BUNDLE.json" in err
    assert "dry run without a bundle record: bundle verified, its tarball sha256 unknown" in err
    assert launch.bundle_check(dry=False, record=record) == (3, None)


def test_bundle_mismatch_stops_main_before_key_entry(cut, monkeypatch, capsys):
    asked = []
    monkeypatch.setenv("BELLA_JOB", JOB1)
    monkeypatch.setattr(launch, "BUNDLE_RECORD", cut.parent / "bundle.sha256")  # never written
    monkeypatch.setattr(launch, "key_entry", lambda: asked.append(1))
    monkeypatch.setattr(launch, "relay", lambda *a, **k: asked.append(a) or 0)
    assert launch.main(["lora", "--secrets", "--assistant-disabled-confirmed"]) == 3
    assert asked == []
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("launch: exit 3; ") and last.endswith("; bundle sha256 none; stop"), last


def test_a_development_checkout_is_left_to_run_sh(capsys):
    """No BUNDLE.json: a development checkout, never an unpacked bundle. launch.py says so; run.sh skips the check on a
    dry run and refuses a real run with exit 3 before env.sh (test_runsh_gate.py::test_real_run_without_bundle_json_refuses_before_env_sh)."""
    assert not (lib.BELLA / "BUNDLE.json").exists()
    for dry in (True, False):
        assert launch.bundle_check(dry=dry) == (0, None)
        assert "development checkout (no BUNDLE.json): bundle not verified; run.sh refuses a real run" in \
            capsys.readouterr().err


def test_the_panel_still_offers_v1_first():
    """E5: this task leaves the panel alone. It offers the binary v1 kernel subprotocol first, as at 125f6a2 and as
    JupyterLab does (step 0 measured v1 comm=ok); a server without it selects none and the socket speaks legacy."""
    import re

    js = (lib.BELLA / "launch_panel.js").read_text()
    assert 'const BELLA_V1 = "v1.kernel.websocket.jupyter.org";' in js
    assert re.findall(r"^const PANEL_PROTOCOLS = (.*);$", js, re.M) == ["[BELLA_V1]"]
    assert "bellaConnect(KERNEL_ID, PANEL_PROTOCOLS, MSG.target" in js


def image_venv(root: Path, base: str | None = None) -> Path:
    """An image venv as /tmp/venv-sesion is on the node: a pyvenv.cfg whose home holds the base python3, and a site
    dir."""
    base = base or os.path.dirname(os.path.realpath(sys.executable))
    (root / "lib" / "python3.11" / "site-packages").mkdir(parents=True)
    (root / "pyvenv.cfg").write_text(f"home = {base}\ninclude-system-site-packages = false\nversion = 3.11.17\n")
    return root


def toml_with(tmp_path: Path, session_venv: str, python: str = "") -> Path:
    text = (lib.BELLA / "image.toml").read_text()
    text = re.sub(r'(?m)^session_venv = ".*"$', f'session_venv = "{session_venv}"', text)
    text = re.sub(r'(?m)^python = ".*"$', f'python = "{python}"', text)
    p = tmp_path / "image.toml"
    p.write_text(text)
    return p


def test_venv_layout_accepts_the_image_venv_and_names_each_mismatch(tmp_path):
    home = str(tmp_path / "home")
    good = image_venv(tmp_path / "venv-sesion")
    assert launch.venv_layout_problem(home, toml_with(tmp_path, str(good))) is None
    assert launch.venv_layout_problem(home, toml_with(tmp_path, str(good), sys.executable)) is None
    cases = {"missing": (str(tmp_path / "absent"), "", "not a venv directory with a pyvenv.cfg")}
    (tmp_path / "link").symlink_to(good)
    cases["symlink"] = (str(tmp_path / "link"), "", "not a venv directory")
    fake = tmp_path / "home" / "bin"
    fake.mkdir(parents=True)
    (fake / "python3").write_text("")
    cases["home-under-HOME"] = (str(image_venv(tmp_path / "v1", str(fake))), "", "under HOME or a scratch dir")
    cases["no-python3"] = (str(image_venv(tmp_path / "v2", str(tmp_path / "nobin"))), "", "holds no python3")
    other = tmp_path / "other" / "python3"
    other.parent.mkdir()
    other.write_text("")
    cases["other-pin"] = (str(good), str(other), "image.toml pins")
    nosite = image_venv(tmp_path / "v3")
    (nosite / "lib" / "python3.11" / "site-packages").rmdir()
    cases["no-site"] = (str(nosite), "", "not an absolute site-packages directory")
    for name, (sv, pin, want) in cases.items():
        why = launch.venv_layout_problem(home, toml_with(tmp_path, sv, pin))
        assert why is not None and want in why, (name, why)


def test_venv_layout_holds_the_pin_to_the_base_by_run_shs_rule_not_home_python3(tmp_path, monkeypatch):
    """a testbed run: /usr/bin/python3 is 3.10 beside the 3.11 base. An image venv whose pyvenv.cfg says version
    3.11.17 has home/python3.11 for its base (run.sh's and verify_image's rule); a pin of that base passes, a pin of
    home/python3 or of anything else is refused. Red at c915da9: home/python3 was the only base it compared. The
    stand-in /usr/bin sits under tmp_path, so the scratch rule (another test's) is off here."""
    import node_check

    monkeypatch.setattr(node_check, "SCRATCH_ROOTS", ("/nonexistent-scratch",))
    home = str(tmp_path / "home")
    bin_ = tmp_path / "usr" / "bin"
    bin_.mkdir(parents=True)
    base = bin_ / "python3.11"
    shutil.copyfile(os.path.realpath(sys._base_executable), base)
    base.chmod(0o755)
    (bin_ / "python3.10").write_text("#!/bin/sh\n")
    (bin_ / "python3.10").chmod(0o755)
    (bin_ / "python3").symlink_to("python3.10")
    sv = image_venv(tmp_path / "venv-sesion", str(bin_))
    assert launch.venv_layout_problem(home, toml_with(tmp_path, str(sv), str(base))) is None
    for pin in (bin_ / "python3", bin_ / "python3.10"):
        why = launch.venv_layout_problem(home, toml_with(tmp_path, str(sv), str(pin)))
        assert why == f"session_venv {sv}: pyvenv.cfg home resolves to {base}, image.toml pins {pin}", why


def test_venv_layout_mismatch_stops_before_the_paste_is_opened(cut, tmp_path, monkeypatch, capsys):
    """F1 before decryption: a real run of a cut whose image.toml session_venv is not the image venv exits 5 at env
    with the venv-layout reason, before the sealed path: no paste opened, no key read, nothing relayed."""
    import heartbeat

    text = (cut / "image.toml").read_text()
    (cut / "image.toml").write_text(re.sub(r'(?m)^session_venv = ".*"$',
                                           f'session_venv = "{tmp_path / "venv-sesion"}"', text))
    lib.stamp_bundle(cut)
    lib.record_bundle(cut, "2f" * 32)
    monkeypatch.setattr(launch, "BUNDLE_RECORD", cut.parent / "bundle.sha256")
    monkeypatch.setenv("BELLA_JOB", JOB1)
    touched = []
    for name in ("open_sealed", "read_secrets", "key_entry", "relay", "run_with_secrets", "_drop_slot"):
        monkeypatch.setattr(launch, name, lambda *a, _n=name, **k: touched.append(_n) or pytest.fail(_n))
    monkeypatch.setattr(launch, "_SEALED", {"key": None})
    argv = ["lora", "--secrets", "--assistant-disabled-confirmed"]
    assert launch.main(argv, sealed="-----BEGIN AGE ENCRYPTED FILE-----\nYWJj\n-----END AGE ENCRYPTED FILE-----\n") == 5
    assert touched == [] and launch._SEALED["key"] is None
    out, err = capsys.readouterr()
    lines = out.splitlines()
    reason = heartbeat.EXIT_REASONS["venv-layout"][1]
    i = lines.index(f"launch: exit 5 at env: {reason}")
    assert lines[i - 1] == f"launch: bundle sha256 {'2f' * 32} verified"
    assert lines[-1].startswith("launch: exit 5; "), lines
    assert "(refuse:venv-layout)" in err and "not a venv directory" in err
    # The same cut with its image venv in place goes on to the sealed path.
    image_venv(tmp_path / "venv-sesion")
    monkeypatch.setattr(launch, "_drop_slot", lambda: touched.append("_drop_slot"))
    monkeypatch.setattr(launch.sealed_box, "runtime_problem", lambda: None)
    monkeypatch.setattr(launch, "open_sealed", lambda *a: touched.append("open_sealed") or (None, "not age armor"))
    monkeypatch.setattr(launch, "seal_offer", lambda: "launch: seal offer")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("BELLA_VENV_ROOT", str(lib.venv_root(tmp_path)))
    assert launch.main(argv, sealed="x\n") == 5
    assert touched == ["_drop_slot", "open_sealed"]


# --- run 1: the pre-decrypt A100 check and the session's time, before the seal line ----------------------------------

def run1_cut(cut: Path, tmp_path: Path, monkeypatch) -> Path:
    """The cut with an image venv in place at session_venv (bin/python linked to this interpreter's base, whose
    site-packages hold no torch), a recorded tarball sha256 and a session started a minute ago."""
    sv = image_venv(tmp_path / "venv-sesion", os.path.dirname(os.path.realpath(sys._base_executable)))
    (sv / "bin").mkdir()
    (sv / "bin" / "python").symlink_to(os.path.realpath(sys._base_executable))
    text = (cut / "image.toml").read_text()
    (cut / "image.toml").write_text(re.sub(r'(?m)^session_venv = ".*"$', f'session_venv = "{sv}"', text))
    lib.stamp_bundle(cut)
    lib.record_bundle(cut, "4d" * 32)
    monkeypatch.setattr(launch, "BUNDLE_RECORD", cut.parent / "bundle.sha256")
    monkeypatch.setenv("BELLA_JOB", JOB1)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("BELLA_VENV_ROOT", str(lib.venv_root(tmp_path)))
    monkeypatch.setenv("BELLA_SESSION_START_UTC", iso(time.time() - 60))
    # A shm of its own: run 1's rerun margin reads the last suite time from <shm>/bella-suite-<job>.seconds, and on the
    # node gate the real /dev/shm holds the outer run's record for this very job (a 22-min suite made the
    # margin ~97 min and failed the short-session test).
    (tmp_path / "shm").mkdir(exist_ok=True)
    monkeypatch.setenv("BELLA_SHM_ROOT", str(tmp_path / "shm"))
    monkeypatch.setattr(launch, "_SEALED", {"key": None})
    # As in a kernel: only progress lines (and the exit line's log block) reach stdout, the rest goes to the panel log.
    monkeypatch.setattr(launch, "_LOG", [PanelLog()])
    return sv


def test_run1_cut_reads_no_suite_record_but_its_own(cut, tmp_path, monkeypatch):
    """A suite record for the job where the host's shm would hold it changes nothing in run 1's margin under run1_cut."""
    host = tmp_path / "host-shm"
    host.mkdir()
    monkeypatch.setenv("BELLA_SHM_ROOT", str(host))
    (host / launch.SUITE_RECORD.format(job=JOB1)).write_text("1341\n")
    assert launch.suite_seconds({"BELLA_JOB": JOB1, "BELLA_SHM_ROOT": str(host)}) == 1341
    run1_cut(cut, tmp_path, monkeypatch)
    assert os.environ["BELLA_SHM_ROOT"] == str(tmp_path / "shm") and launch.suite_seconds(dict(os.environ)) is None


class PanelLog:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def add(self, line: str) -> None:
        self.lines.append(line)

    def flush(self) -> None:
        pass


def stub_network(monkeypatch, calls: list, codes: dict | None = None):
    """a100_check.preflight as launch.py calls it, with a stub HTTP layer, the image query answered as the image
    would and a stub statvfs with room to spare: the order of calls is recorded."""
    import a100_check
    from test_a100_check import IMAGE, FakeHttp, plenty_of_disk, query_answer

    plenty_of_disk(monkeypatch)  # not the host's free space: the node gate's basetemp is a 4 GiB tmpfs (F10)
    real = a100_check.preflight

    def recorded(environ, config, dry, say, bundle=a100_check.HERE, **kw):
        calls.append(("preflight", dry, Path(config).name if config else None))
        # The config as the cell passes it on the node: the bundle's own jobs/<job>.toml (check_hub's in_bundle).
        config = Path(bundle) / "jobs" / Path(config).name if config else config
        return real(environ, config, dry, say, bundle=bundle, http=FakeHttp(codes or {"api/models/futuros": 401}),
                    run=query_answer(IMAGE), **({"tty": kw["tty"]} if "tty" in kw else {}))

    monkeypatch.setattr(a100_check, "preflight", recorded)


ARGV1 = ["lora", "--secrets", "--setup", "--assistant-disabled-confirmed", "--config",
         str(lib.BELLA / "jobs" / f"{JOB1}.toml"), "--max-minutes", "40"]


def no_key_path(monkeypatch, calls: list) -> None:
    """Every way to a key, a paste or a decrypt fails the test if reached while calls has no passing preflight."""
    def guard(name):
        def f(*a, **k):
            calls.append((name,))
            if not any(c[0] == "time" for c in calls):
                pytest.fail(f"{name} reached before the preflight and the time check passed")
            if name == "read_secrets":
                raise launch.EntryPending
            return (None, "stub") if name == "open_sealed" else None
        return f

    for name in ("read_secrets", "open_sealed", "_drop_slot", "run_with_secrets"):
        monkeypatch.setattr(launch, name, guard(name))
    eph = launch.sealed_box.Ephemeral
    monkeypatch.setattr(launch.sealed_box, "Ephemeral", lambda: eph() if any(c[0] == "time" for c in calls) else
                        pytest.fail("a kernel key made before the preflight and the time check passed"))
    real = launch.run1_time
    monkeypatch.setattr(launch, "run1_time", lambda environ, *a, **k: calls.append(("time",)) or real(environ, *a, **k))

    def relay(cmd, *a, **k):
        # The session install and node_check's hub check run after the preflight and the time check and before any key
        # entry; run.sh never.
        if not any(c[0] == "time" for c in calls):
            pytest.fail("session_setup.sh or the hub check before the preflight and the time check")
        if "--hub-check" in cmd:
            calls.append(("hub_check",))
        elif Path(cmd[1]).name == "session_setup.sh":
            calls.append(("session_setup",))
        else:
            pytest.fail("run.sh started")
        return 0

    monkeypatch.setattr(launch, "relay", relay)


@pytest.mark.contract
def test_run_1_runs_the_preflight_before_any_key_entry_and_a_failure_offers_no_seal_line(cut, tmp_path, monkeypatch,
                                                                                         capsys):
    """A real run 1 whose checkpoint repo reads anonymously (public): read_secrets, the sealed open and the kernel key
    are never reached; one tagged cell line, no seal line, exit 5 at preflight. (A GPU check failing in the child is
    tests/test_a100_check.py's.)"""
    run1_cut(cut, tmp_path, monkeypatch)
    calls: list = []
    stub_network(monkeypatch, calls, {"api/models/futuros": 200})
    no_key_path(monkeypatch, calls)
    assert launch.main(ARGV1) == launch.BLOB_EXIT == 5
    out, err = capsys.readouterr()
    lines = out.splitlines()
    assert calls == [("preflight", False, f"{JOB1}.toml")], calls
    refusal = next(ln for ln in lines if ln.startswith("launch: preflight ckpt-repo: "))
    assert refusal.endswith("; nothing ran; stop the server (refuse:ckpt-public)"), refusal
    assert [ln.split()[2] for ln in lines if " ok (" in ln] == ["subreaper", "image", "hub"], lines
    reason = heartbeat.EXIT_REASONS["ckpt-public"][1]
    assert lines[lines.index(refusal) + 1] == f"launch: exit 5 at preflight: {reason}"
    assert not any(ln.startswith("launch: seal the blob") for ln in lines) and launch._SEALED["key"] is None
    bundle = f"launch: bundle sha256 {'4d' * 32} verified"
    assert bundle in lines and lines.index(bundle) < line_index(lines, PREFLIGHT_REAPER) < lines.index(SUBREAPER_OK)
    assert lines[-1].startswith("launch: exit 5; ")
    assert heartbeat.cell_problem(lines) is None, lines


@pytest.mark.contract
def test_a_passing_preflight_then_the_time_line_then_key_entry_and_the_seal_line(cut, tmp_path, monkeypatch, capsys):
    """A dry run with --preflight (network, disk and image only, said in one line): every check passes, then the time
    line, then key entry; the kernel's key entry pends and the seal line follows. Without --preflight a dry run runs
    neither (test_a_dry_run_without_the_flag_reaches_key_entry_unchecked)."""
    run1_cut(cut, tmp_path, monkeypatch)
    calls: list = []
    stub_network(monkeypatch, calls)
    no_key_path(monkeypatch, calls)
    assert launch.main([*ARGV1, "--dry-run", "--preflight"]) is None
    lines = capsys.readouterr().out.splitlines()
    assert [c[0] for c in calls] == ["preflight", "time", "session_setup", "hub_check", "read_secrets"], calls
    assert line_index(lines, PREFLIGHT_REAPER) == 1 and lines[2] == SUBREAPER_OK, lines
    assert lines[3].startswith("launch: preflight GPU checks skipped (dry run")
    assert lines[-3].startswith("launch: preflight passed in ")
    assert re.fullmatch(r"launch: session time left ~3h5\dm of 4h \(operator\); need ~75m for one chunk", lines[-2])
    assert lines[-1].startswith("launch: seal the blob to age1"), lines
    assert heartbeat.cell_problem(lines) is None, lines


def recorded_reader(monkeypatch, calls: list, cmd: list[str] | None = None, detect_s: float | None = None) -> list:
    """a100_check.check_reader as preflight calls it, its call recorded; with `cmd`, a stand-in filter. Returns the
    list its Results are appended to."""
    import a100_check

    real = getattr(a100_check, "check_reader", None)
    results: list = []

    def rec(tty, bundle=a100_check.HERE, *a, **k):
        calls.append(("reader", tty))
        if cmd is not None:
            a, k = (cmd, detect_s or a100_check.READER_DETECT_S), {}
        results.append(real(tty, bundle, *a, **k))
        return results[-1]

    monkeypatch.setattr(a100_check, "check_reader", rec, raising=False)
    return results


@pytest.mark.contract
def test_run_1_probes_reader_death_after_disk_and_before_the_time_check_and_any_key_entry(cut, tmp_path,
                                                                                         monkeypatch, capsys):
    """The reader probe is a preflight check of its own: on a dry run with --preflight on this
    GPU-less host it runs the cut's redact.py --probe for real, over a pipe (stdout here is not a terminal), and its
    ok line comes after disk's and before the total, the time line and key entry."""
    run1_cut(cut, tmp_path, monkeypatch)
    calls: list = []
    stub_network(monkeypatch, calls)
    results = recorded_reader(monkeypatch, calls)
    no_key_path(monkeypatch, calls)
    assert launch.main([*ARGV1, "--dry-run", "--preflight"]) is None
    lines = capsys.readouterr().out.splitlines()
    assert [c[0] for c in calls] == ["preflight", "reader", "time", "session_setup", "hub_check", "read_secrets"], calls
    assert calls[1] == ("reader", False)
    oks = [ln.split()[2] for ln in lines if re.fullmatch(r"launch: preflight \S+ ok \(\d+\.\ds\)", ln)]
    assert oks == ["subreaper", "image", "hub", "ckpt-repo", "pypi", "disk", "reader"], lines
    ok = next(ln for ln in lines if ln.startswith("launch: preflight reader ok ("))
    assert heartbeat.PROGRESS_RE.fullmatch(ok) and float(ok.split("(")[1].rstrip("s)")) < 5, ok
    assert re.fullmatch(r"pipe \S+ in \d+\.\d\ds", results[0].detail), results
    assert lines.index(ok) < next(i for i, ln in enumerate(lines) if ln.startswith("launch: preflight passed in "))
    assert heartbeat.cell_problem(lines) is None, lines


@pytest.mark.contract
def test_run_1_refuses_when_the_filter_never_sees_its_reader_go(cut, tmp_path, monkeypatch, capsys):
    """A stand-in filter that writes its ready line and never reports the closed end: one tagged cell line, the exit
    line's reason, no time line, no seal line, no key entry; exit 5 at preflight."""
    run1_cut(cut, tmp_path, monkeypatch)
    calls: list = []
    stub_network(monkeypatch, calls)
    never = [sys.executable, "-c", 'import os, time\nos.write(1, b"redact: probe ready\\n")\ntime.sleep(30)\n']
    recorded_reader(monkeypatch, calls, never, 1.0)
    no_key_path(monkeypatch, calls)
    t = time.monotonic()
    assert launch.main(ARGV1 + ["--dry-run", "--preflight"]) == launch.BLOB_EXIT == 5
    assert time.monotonic() - t < 30
    lines = capsys.readouterr().out.splitlines()
    assert [c[0] for c in calls] == ["preflight", "reader"], calls
    refusal = next(ln for ln in lines if ln.startswith("launch: preflight reader: "))
    assert refusal == ("launch: preflight reader: the filter did not see its pipe reader go within 1s; nothing ran; "
                       "stop the server (refuse:reader-probe)"), refusal
    assert lines[lines.index(refusal) + 1] == f"launch: exit 5 at preflight: {heartbeat.EXIT_REASONS['reader-probe'][1]}"
    assert not any(ln.startswith(("launch: seal the blob", "launch: session time left ~", "launch: preflight passed"))
                   for ln in lines) and launch._SEALED["key"] is None
    assert heartbeat.cell_problem(lines) is None, lines


def test_a_dry_run_without_the_flag_reaches_key_entry_unchecked(cut, tmp_path, monkeypatch):
    run1_cut(cut, tmp_path, monkeypatch)
    import a100_check

    monkeypatch.setattr(a100_check, "preflight", lambda *a, **k: pytest.fail("preflight on a plain dry run"))
    monkeypatch.setattr(launch, "read_secrets", lambda environ: (_ for _ in ()).throw(launch.EntryPending))
    assert launch.main([*ARGV1, "--dry-run"]) is None


@pytest.mark.contract
def test_a_short_session_refuses_the_seal_line(cut, tmp_path, monkeypatch, capsys):
    """Run 1 with less time left than the rerun margin: the time line, the session-short line, no seal line, exit 5."""
    run1_cut(cut, tmp_path, monkeypatch)
    calls: list = []
    stub_network(monkeypatch, calls)
    no_key_path(monkeypatch, calls)
    monkeypatch.setattr(launch, "read_secrets", lambda environ: pytest.fail("key entry in a short session"))
    monkeypatch.setenv("BELLA_SESSION_START_UTC", iso(time.time() - 4 * 3600 + 74 * 60))
    assert launch.main([*ARGV1, "--dry-run", "--preflight"]) == 5
    lines = capsys.readouterr().out.splitlines()
    i = lines.index(launch.SESSION_SHORT_LINE)
    assert re.fullmatch(r"launch: session time left ~1h1[34]m of 4h \(operator\); need ~75m for one chunk",
                        lines[i - 1]), lines
    assert lines[i + 1] == f"launch: exit 5 at preflight: {heartbeat.EXIT_REASONS['session-short'][1]}"
    assert not any(ln.startswith("launch: seal the blob") for ln in lines)
    assert heartbeat.cell_problem(lines) is None, lines


# --- the rerun margin --------------------------------------------------------------------------------------------------

def suite_record(shm: Path, job: str, seconds: str) -> Path:
    import heartbeat as hb

    p = shm / hb.SUITE_RECORD.format(job=job)
    p.write_text(seconds)
    return p


@pytest.mark.contract
@pytest.mark.parametrize("recorded,margin", [(None, 75 * 60), ("1665\n", 2400 + 1665 + 300 + 600)])
def test_rerun_margin_is_chunk_suite_run1_and_stop_both_verdicts_at_the_boundary(tmp_path, recorded, margin):
    """Chunk 40 min + this session's last suite time (gate.py's record; 20 min without one) + 5 min for run 1 and
    the seal + 10 min for Stop. At the margin: rerun after exit 75 and the seal line offered; a second less: stop and
    session-short."""
    env = {"BELLA_JOB": JOB1, "BELLA_SHM_ROOT": str(tmp_path)}
    if recorded:
        suite_record(tmp_path, JOB1, recorded)
    assert launch.rerun_margin_s(env) == margin
    for left, verdict, short in ((margin, "rerun", False), (margin - 1, "stop", True)):
        e = {**env, "BELLA_SESSION_START_UTC": iso(NOW - 4 * 3600 + left)}
        assert launch.session_line(75, e, now=NOW, proc=tmp_path).endswith(f"; bundle sha256 none; {verdict}")
        line, is_short = launch.run1_time(e, now=NOW, proc=tmp_path)
        assert is_short is short and line.endswith(f"need ~{-(-margin // 60)}m for one chunk"), line
        assert heartbeat.PROGRESS_RE.fullmatch(line), line
    line, short = launch.run1_time({**env, "BELLA_SESSION_START_UTC": "this morning"}, now=NOW,
                                   proc=fake_proc(tmp_path / "proc", []))
    assert short and line.startswith("launch: session time left unknown of 4h (unknown)"), line


@pytest.mark.parametrize("content", ["99999999\n", "-5\n", "12.5\n", "x\n", "0\n"])
def test_a_suite_record_that_is_not_plausible_seconds_is_ignored(tmp_path, content):
    env = {"BELLA_JOB": JOB1, "BELLA_SHM_ROOT": str(tmp_path)}
    suite_record(tmp_path, JOB1, content)
    assert launch.suite_seconds(env) is None and launch.rerun_margin_s(env) == launch.RERUN_MARGIN_S


def test_a_linked_suite_record_is_ignored(tmp_path):
    import heartbeat as hb

    (tmp_path / "elsewhere").write_text("60\n")
    (tmp_path / hb.SUITE_RECORD.format(job=JOB1)).symlink_to(tmp_path / "elsewhere")
    assert launch.suite_seconds({"BELLA_JOB": JOB1, "BELLA_SHM_ROOT": str(tmp_path)}) is None


def test_run_1_with_a_live_run_of_the_job_refuses_before_the_preflight_and_any_key(cut, tmp_path, monkeypatch, shm,
                                                                                   capsys):
    """An orphan of this job (its run lock held, here by a stand-in in its own group): run 1 refuses before the
    preflight, any key entry or the seal line, exit 8 at preflight, the log block naming the live group and stop-job.
    Never stops it. Once the holder is gone, the same start goes on to the preflight."""
    run1_cut(cut, tmp_path, monkeypatch)
    monkeypatch.setenv("BELLA_SHM_ROOT", str(shm))  # a real tmpfs: the lock's job dir is crypto.job_dir's
    calls: list = []
    stub_network(monkeypatch, calls)
    no_key_path(monkeypatch, calls)
    holder = lib.hold_lock(shm / f"clara-{JOB1}")
    try:
        assert launch.main(ARGV1) == launch.KEY_EXIT == 8
        lines = capsys.readouterr().out.splitlines()
        assert calls == [] and holder.poll() is None, calls
        bundle = next(ln for ln in lines if ln.startswith("launch: bundle sha256 "))
        exit_live = f"launch: exit 8 at preflight: {heartbeat.EXIT_REASONS['job-live'][1]}"
        assert_lines_in_order(lines, bundle, PREFLIGHT_REAPER, SUBREAPER_OK, exit_live)
        live = [ln for ln in lines if f"process group {holder.pid} (run.sh pid {holder.pid})" in ln]
        assert len(live) == 1 and live[0].startswith(f"launch: log: launch: job {JOB1} still running"), lines
        assert "crypto.py stop-job" in live[0] and live[0].endswith("(refuse:job-live)"), live
        assert not any(ln.startswith("launch: seal the blob") for ln in lines) and launch._SEALED["key"] is None
        assert heartbeat.cell_problem(lines) is None, lines
    finally:
        holder.kill()
        holder.wait()
    # The host has no GPU: the preflight is reached, and refuses on its own (tests/test_a100_check.py).
    assert launch.main(ARGV1) == 5 and calls and calls[0][0] == "preflight", calls
    assert "job-live" not in capsys.readouterr().out


# -- the token's gated access, live, right after the sealed blob opens ------------------------

REV = "c5ebcd40d208330abc697524c919956e692655cf"
CONFIG_URL = f"https://huggingface.co/google/gemma-2-2b/resolve/{REV}/config.json"


class HubOpener:
    """The hub as urllib sees it: every request recorded (method, url, Authorization is `token`), answered `status`
    (an int; from 300 up as urllib's HTTPError with redirects not followed) with `headers` (default: X-Repo-Commit at
    the pin), or `status` raised when it is an exception. The error text quotes the token, as a careless hub or proxy
    might: no output may carry it."""

    def __init__(self, status, token: str, headers: dict | None = None) -> None:
        self.status, self.token, self.headers, self.log = status, token, headers, []

    def open(self, req, timeout=None):
        import email.message
        import urllib.error

        self.log.append((req.get_method(), req.full_url, req.get_header("Authorization") == f"Bearer {self.token}"))
        if isinstance(self.status, BaseException):
            raise self.status
        hdrs = email.message.Message()
        for k, v in ({"X-Repo-Commit": REV} if self.headers is None else self.headers).items():
            hdrs[k] = v
        if self.status >= 300:
            hdrs["X-Error-Code"] = "GatedRepo"
            raise urllib.error.HTTPError(req.full_url, self.status, f"restricted for Bearer {self.token}", hdrs, None)

        class R:
            status, headers = self.status, hdrs

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        return R()


def complete_setup(environ: dict, here: Path | None = None) -> None:
    """What session_setup.sh leaves once node_check passed: the install and venv records (a stand-in for either one
    the stub did not write), then its completion marker over the SETUP_INPUTS of `here` (launch.HERE: the bundle the
    start runs) and both records, in the format test_session_setup.py reads off the real script."""
    import hashlib

    import install
    import node_check

    def sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    venv = launch.venv_python(environ).parent.parent
    install_rec, venv_rec = venv / node_check.SITE_REL / install.RECORD_NAME, venv / node_check.VENV_RECORD
    for p in (install_rec, venv_rec):
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('{"packages": {}}\n')
    launch.setup_marker(environ).parent.mkdir(parents=True, exist_ok=True)
    launch.setup_marker(environ).write_text(json.dumps({
        "inputs": {n: sha((here or launch.HERE) / n) for n in launch.SETUP_INPUTS},
        "install_record": sha(install_rec), "venv_record": sha(venv_rec), "venv": str(venv)}))


def gated_cut(cut, tmp_path, monkeypatch, status: int, token: str) -> tuple[HubOpener, list, Path]:
    """run1_cut, plus what the earlier session held when the HF 403 case launched: config.json of the pinned sha
    already in HF_HOME's snapshot (an earlier licensed run's), and a hub answering `status` for any file of the gated
    repo. Every later step is recorded and never runs."""
    run1_cut(cut, tmp_path, monkeypatch)
    home = Path(os.environ["HOME"])
    cached = home / ".cache" / "clara" / "hf" / "hub" / "models--google--gemma-2-2b" / "snapshots" / REV / "config.json"
    cached.parent.mkdir(parents=True)
    cached.write_text('{"model_type": "gemma2"}')
    monkeypatch.setenv("HF_HOME", str(home / ".cache" / "clara" / "hf"))
    hub = HubOpener(status, token)
    monkeypatch.setattr(launch, "HUB_OPENER", hub, raising=False)
    # The access check's retry backoff, recorded instead of slept (the precheck module launch.py imports).
    monkeypatch.syspath_prepend(str(cut / "jobs"))
    import precheck

    monkeypatch.setattr(precheck, "_sleep", lambda s: hub.log.append(("sleep", s)), raising=False)
    monkeypatch.syspath_prepend(str(lib.BELLA / "keys"))  # make_blob, for sealed_for
    later: list = []
    monkeypatch.setattr(launch.assistant, "decide", lambda *a: later.append("assistant") or (True, "assistant: ok"))

    def relay(cmd, *a, **k):
        later.append("hub_check" if "--hub-check" in cmd else Path(cmd[1]).name)
        if Path(cmd[1]).name == "session_setup.sh":
            # As the real one leaves it: the session venv's interpreter in place and its completion marker written, so
            # a later start reuses the venv.
            py = launch.venv_python(dict(os.environ))
            py.parent.mkdir(parents=True, exist_ok=True)
            py.unlink(missing_ok=True)
            py.symlink_to(sys.executable)
            complete_setup(dict(os.environ))
        return 0

    monkeypatch.setattr(launch, "relay", relay)
    monkeypatch.setattr(launch, "run_with_secrets", lambda cmd, *a, **k: later.append("run_with_secrets") or 0)
    return hub, later, cached


@pytest.mark.contract
@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_refused_token_stops_right_after_the_sealed_open_with_a_cached_config(cut, tmp_path, monkeypatch, capsys,
                                                                               status):
    """HF 403: with config.json of the pinned sha in HF_HOME and a hub that refuses the token, the run
    stops at `access` right after the sealed open, within seconds: one live authenticated HEAD, then exit 5 with the
    gated tag. session_setup.sh (the session install) ran before the open; after it no assistant check, run.sh
    (contract suite, lora), key placed, checkpoint or download."""
    token = "hf_" + "Gt4" * 12
    hub, later, cached = gated_cut(cut, tmp_path, monkeypatch, status, token)
    key = launch.sealed_box.Ephemeral()
    launch._SEALED["key"] = key
    paste, _ = sealed_for(key, token=token)
    t = time.monotonic()
    assert launch.main(ARGV1, sealed=paste) == launch.BLOB_EXIT == 5
    assert time.monotonic() - t < 10
    lines = capsys.readouterr().out.splitlines()
    tag = {401: "gated-401", 403: "gated-403", 404: "gated-404"}[status]
    assert hub.log == [("HEAD", CONFIG_URL, True)], hub.log
    assert later == ["session_setup.sh", "hub_check"], later
    bundle = next(ln for ln in lines if ln.startswith("launch: bundle sha256 "))
    opened = launch.SEALED_OPENED.format(job=JOB1, key_id=key.key_id)
    exit_access = f"launch: exit 5 at access: {heartbeat.EXIT_REASONS[tag][1]}"
    assert_subreaper_before_seal(lines)
    assert_lines_in_order(lines, bundle, PREFLIGHT_REAPER, SUBREAPER_OK, opened, exit_access)
    assert any(ln.startswith("launch: log: launch: access: refused") and ln.endswith(f"(refuse:{tag})")
               for ln in lines), lines
    assert not any(ln.startswith("hb ") for ln in lines)
    assert heartbeat.cell_problem(lines) is None, lines
    assert token not in "\n".join(lines)
    home = Path(os.environ["HOME"])
    assert not (home / ".cache" / "clara" / "out").exists()
    assert not list(Path(os.environ["BELLA_SHM_ROOT"]).glob("clara-*"))
    assert cached.read_text() == '{"model_type": "gemma2"}'
    assert sorted(p.name for p in cached.parents[2].rglob("*") if p.is_file()) == ["config.json"]


@pytest.mark.contract
def test_an_accepted_token_is_checked_live_then_the_run_goes_on(cut, tmp_path, monkeypatch, capsys):
    token = "hf_" + "Ok7" * 12
    hub, later, _ = gated_cut(cut, tmp_path, monkeypatch, 200, token)
    key = launch.sealed_box.Ephemeral()
    launch._SEALED["key"] = key
    paste, _ = sealed_for(key, token=token)
    assert launch.main(ARGV1, sealed=paste) == 0
    assert hub.log == [("HEAD", CONFIG_URL, True)]
    assert later == ["session_setup.sh", "hub_check", "assistant", "run_with_secrets"], later


@pytest.mark.contract
def test_the_session_install_and_its_smoke_finish_before_any_key_material_is_read(cut, tmp_path, monkeypatch, capsys):
    """a testbed run: session_setup.sh (install.py, then node_check.py's hub smoke and
    Requires-Dist guard) runs before key entry, the sealed open or any blob read. Run 1 (the preflight's dry run): the
    preflight, the time line, the install, then key entry and the seal line."""
    run1_cut(cut, tmp_path, monkeypatch)
    calls: list = []
    stub_network(monkeypatch, calls)
    no_key_path(monkeypatch, calls)
    assert launch.main([*ARGV1, "--dry-run", "--preflight"]) is None
    assert [c[0] for c in calls] == ["preflight", "time", "session_setup", "hub_check", "read_secrets"], calls
    assert capsys.readouterr().out.splitlines()[-1].startswith("launch: seal the blob to age1")


@pytest.mark.contract
def test_a_sealed_start_without_a_session_venv_installs_before_the_slot_is_read(cut, tmp_path, monkeypatch, capsys):
    """Run 2 of test_the_session_install_and_its_smoke_finish_before_any_key_material_is_read: a sealed paste with no
    session venv yet installs first, then drops the slot and opens the paste."""
    hub, later, _ = gated_cut(cut, tmp_path, monkeypatch, 200, "hf_" + "Or8" * 12)
    for name in ("_drop_slot", "open_sealed", "read_secrets"):
        real = getattr(launch, name)
        monkeypatch.setattr(launch, name, lambda *a, _n=name, _r=real, **k: later.append(_n) or _r(*a, **k))
    key = launch.sealed_box.Ephemeral()
    launch._SEALED["key"] = key
    paste, _ = sealed_for(key, token="hf_" + "Or8" * 12)
    assert launch.main(ARGV1, sealed=paste) == 0
    assert later == ["session_setup.sh", "hub_check", "_drop_slot", "open_sealed", "assistant",
                     "run_with_secrets"], later
    assert hub.log == [("HEAD", CONFIG_URL, True)]


@pytest.fixture(scope="module")
def session_venv_template(tmp_path_factory) -> Path:
    """test_node_check.real_session_venv, built once for the module: the venv session_setup.sh leaves (its own prefix,
    the locked lib in its site-packages, _bella_image.pth naming an image dir that holds only the lock's image-side
    requirements). Each relaunch copies it; the image dir is shared and never written."""
    from test_node_check import real_session_venv

    venv, _, _ = real_session_venv(tmp_path_factory.mktemp("session-venv"))
    return venv


def locked_lib(template: Path, venv: Path, drop=()) -> Path:
    """The template session venv copied to `venv` (its interpreter links kept as links, so sys.prefix is the copy), its
    lib holding every locked distribution but `drop`: a dropped one's RECORD files go, as if install.py never put its
    wheel there."""
    import install
    import node_check

    shutil.copytree(template, venv, symlinks=True)
    pylib = venv / node_check.SITE_REL
    for name in drop:
        d = install.find_dist(name, [str(pylib)])
        assert d is not None, name
        for f in d.files or []:
            Path(d.locate_file(f)).unlink(missing_ok=True)
        for dirpath, _, _ in sorted(os.walk(pylib), key=lambda w: -len(w[0])):
            if Path(dirpath) != pylib and not any(Path(dirpath).iterdir()):
                Path(dirpath).rmdir()
        assert install.find_dist(name, [str(pylib)]) is None, name
    return pylib


def relaunch_cut(cut, tmp_path, monkeypatch, template: Path, setup_drop=(),
                 setup_rc: int = 0) -> tuple[list, callable]:
    """gated_cut (hub 200) with the hub check run for real (node_check.py --hub-check under the venv's python) and
    session_setup.sh stubbed as the real one runs: the marker and the old venv removed, then locked_lib(template,
    drop=setup_drop) left and exit setup_rc, as a failed or clean install would, the completion marker written only on
    exit 0. Records _drop_slot, open_sealed and read_secrets in `later`, and each hub check's argv in start.hub_cmds.
    Returns (later, start): start() is one sealed launch with a fresh kernel key, its exit code and lines;
    start.setup holds the stub's drop and rc for the next install."""
    real_relay = launch.relay
    hub, later, _ = gated_cut(cut, tmp_path, monkeypatch, 200, "hf_" + "Rl3" * 12)

    hub_cmds: list = []
    setup = {"drop": setup_drop, "rc": setup_rc}

    def relay(cmd, *a, **k):
        if "--hub-check" in cmd:
            later.append("hub_check")
            hub_cmds.append(list(cmd))
            return real_relay(cmd, *a, **k)
        later.append(Path(cmd[1]).name)
        assert Path(cmd[1]).name == "session_setup.sh", cmd
        environ = dict(os.environ)
        venv = launch.venv_python(environ).parent.parent
        launch.setup_marker(environ).unlink(missing_ok=True)
        shutil.rmtree(venv, ignore_errors=True)
        locked_lib(template, venv, setup["drop"])
        if setup["rc"] == 0:
            complete_setup(environ)
        return setup["rc"]

    monkeypatch.setattr(launch, "relay", relay)
    for name in ("_drop_slot", "open_sealed", "read_secrets"):
        real = getattr(launch, name)
        monkeypatch.setattr(launch, name, lambda *a, _n=name, _r=real, **k: later.append(_n) or _r(*a, **k))

    def start(capsys) -> tuple[int | None, list[str]]:
        key = launch.sealed_box.Ephemeral()
        launch._SEALED["key"] = key
        paste, _ = sealed_for(key, token="hf_" + "Rl3" * 12)
        rc = launch.main(ARGV1, sealed=paste)
        return rc, capsys.readouterr().out.splitlines()

    start.hub_cmds = hub_cmds
    start.setup = setup
    return later, start


def assert_refused_before_key(rc, lines, later, needle: str) -> None:
    assert rc == 5 and later == ["hub_check"], (rc, later)
    reason = next((ln for ln in lines if ln.startswith("launch: exit 5 at session_setup: ")), None)
    assert reason is not None, lines
    # The cell names the check that refused (6e): hub-check's own reason, not a node_check kind shared with the install.
    assert reason == f"launch: exit 5 at session_setup: {heartbeat.EXIT_REASONS['hub-check'][1]}", reason
    # The reason in the cell: node_check's FAIL line naming it (the log block's copy in a kernel) and the exit line.
    assert any(ln.removeprefix("launch: log: ").startswith("node: FAIL ") and needle in ln for ln in lines), \
        "\n".join(lines)
    assert not any(ln.startswith("launch: sealed blob opened") for ln in lines), lines


@pytest.mark.contract
def test_the_relaunch_hub_check_runs_under_the_session_venvs_own_python(cut, tmp_path, monkeypatch, capsys,
                                                                        session_venv_template):
    """The relaunch tests' hub check is launch.hub_check's argv under the layout session_setup.sh leaves
    (test_node_check.real_session_venv): the venv's own python with -I -B, sys.prefix the venv, the image reached only
    through _bella_image.pth, nothing of this env's site-packages on sys.path."""
    import subprocess

    import node_check

    later, start = relaunch_cut(cut, tmp_path, monkeypatch, session_venv_template)
    rc, lines = start(capsys)
    assert rc == 0 and later[:2] == ["session_setup.sh", "hub_check"], (rc, later, lines)
    venv = launch.venv_python(dict(os.environ)).parent.parent
    [cmd] = start.hub_cmds
    assert cmd[:3] == [str(venv / "bin" / "python"), "-I", "-B"] and "--hub-check" in cmd, cmd
    r = subprocess.run([*cmd[:3], "-c", "import json, sys; print(json.dumps([sys.prefix, sys.path]))"],
                       capture_output=True, text=True, timeout=lib.T(60), check=True, cwd="/")
    prefix, path = json.loads(r.stdout)
    assert os.path.realpath(prefix) == os.path.realpath(venv), (prefix, venv)
    pth = (launch.session_lib(dict(os.environ)) / node_check.IMAGE_PTH).read_text()
    image = re.findall(r"site\.addsitedir\('([^']*)'\)", pth)
    assert image and all(p in path for p in image), (image, path)
    dev = {os.path.realpath(s) for s in sys.path if s.endswith(("site-packages", "dist-packages"))}
    seen = {os.path.realpath(p) for p in path}
    assert dev and not dev & seen, sorted(dev & seen)


@pytest.mark.contract
def test_a_relaunch_after_a_refused_install_refuses_again_before_any_key(cut, tmp_path, monkeypatch, capsys,
                                                                          session_venv_template):
    """6d (i): the install refuses (its node_check's smoke: here the lib lacks httpx2) and leaves the venv's python
    behind, with no completion marker. The relaunch in the same session does not reuse that venv: it says why and runs
    session_setup.sh again, which refuses again before _drop_slot, open_sealed or read_secrets, the reason in the cell.
    Once the install passes (the wheelhouse fixed), the next start heals: rebuilt, hub check, then key entry."""
    later, start = relaunch_cut(cut, tmp_path, monkeypatch, session_venv_template, setup_drop=("httpx2",),
                                setup_rc=5)
    rc, lines = start(capsys)
    assert rc == 5 and later == ["session_setup.sh"], (rc, later)
    assert launch.venv_python(dict(os.environ)).exists()
    assert not launch.setup_marker(dict(os.environ)).exists()
    later.clear()
    rc, lines = start(capsys)
    assert rc == 5 and later == ["session_setup.sh"], (rc, later)
    assert any(ln.startswith("launch: exit 5 at session_setup: ") for ln in lines), lines
    assert not any(ln.startswith("launch: sealed blob opened") for ln in lines), lines
    rebuild = "launch: session venv not reusable: no completion marker (session_setup.sh did not finish); rebuilding"
    assert rebuild in launch._RUN["tail"], list(launch._RUN["tail"])
    start.setup.update(drop=(), rc=0)
    later.clear()
    rc, lines = start(capsys)
    assert rc == 0 and later == ["session_setup.sh", "hub_check", "_drop_slot", "open_sealed", "assistant",
                                 "run_with_secrets"], (rc, later, lines)
    assert launch.venv_reuse_problem(dict(os.environ)) is None


@pytest.mark.contract
@pytest.mark.parametrize("tamper", ["stale-hub-dist-info", "locked-dist-removed"])
def test_a_venv_tampered_after_a_clean_install_refuses_before_any_key(cut, tmp_path, monkeypatch, capsys, tamper,
                                                                      session_venv_template):
    """6d (ii): a clean install passes the hub check and the run goes on; then the lib is changed (a huggingface-hub
    1.4.1 dist-info put in beside the locked one, or httpx2 removed). The relaunch's hub check refuses before
    _drop_slot, open_sealed or read_secrets, naming it; the reused venv is then rebuilt once  and checked again, so a clean rebuild goes on to key entry, and one the hub check still refuses (here the
    rebuilt lib lacks httpx2) exits 5 at session_setup with hub_check's tag, still before any key."""
    later, start = relaunch_cut(cut, tmp_path, monkeypatch, session_venv_template)
    rc, lines = start(capsys)
    assert rc == 0 and later == ["session_setup.sh", "hub_check", "_drop_slot", "open_sealed", "assistant",
                                 "run_with_secrets"], (rc, later, lines)
    pylib = launch.session_lib(dict(os.environ))
    if tamper == "stale-hub-dist-info":
        di = pylib / "huggingface_hub-1.4.1.dist-info"
        di.mkdir()
        (di / "METADATA").write_text("Metadata-Version: 2.1\nName: huggingface-hub\nVersion: 1.4.1\n")
        needle = "huggingface-hub 1.4.1"
    else:
        shutil.rmtree(pylib / "httpx2")
        for d in pylib.glob("httpx2-*.dist-info"):
            shutil.rmtree(d)
        needle = "httpx2"
    later.clear()
    rc, lines = start(capsys)
    assert rc == 0 and later == ["hub_check", "session_setup.sh", "hub_check", "_drop_slot", "open_sealed",
                                 "assistant", "run_with_secrets"], (rc, later, lines)
    # The first hub check's refusal is in the stream, naming what changed; the rebuild says why it runs.
    assert any(ln.removeprefix("launch: log: ").startswith("node: FAIL ") and needle in ln for ln in lines), lines
    assert launch.REUSE_REBUILD in launch._RUN["tail"], list(launch._RUN["tail"])
    # The rebuild the hub check cannot pass: hub_check's exit, and nothing after it.
    shutil.rmtree(pylib / "httpx2")
    for d in pylib.glob("httpx2-*.dist-info"):
        shutil.rmtree(d)
    start.setup.update(drop=("httpx2",), rc=0)
    later.clear()
    rc, lines = start(capsys)
    assert rc == 5 and later == ["hub_check", "session_setup.sh", "hub_check"], (rc, later)
    reason = next((ln for ln in lines if ln.startswith("launch: exit 5 at session_setup: ")), None)
    assert reason == f"launch: exit 5 at session_setup: {heartbeat.EXIT_REASONS['hub-check'][1]}", (reason, lines)
    assert any(ln.removeprefix("launch: log: ").startswith("node: FAIL ") and "httpx2" in ln for ln in lines), \
        "\n".join(lines)
    assert not any(ln.startswith("launch: sealed blob opened") for ln in lines), lines


# How a session venv is left before the start, after a complete build; the reason the start gives for rebuilding.
STALE_VENV = {
    "no-marker": "no completion marker (session_setup.sh did not finish)",
    "no-install-record": "no .bella-install.json",
    "no-venv-record": "no bella-venv.json",
    "other-lock": "built for another lock (requirements-bella.txt changed)",
    "python-fails": "python exited 3",
    "python-hangs": "python hung past 1 s",
}


def record_key_steps(later: list, monkeypatch) -> None:
    """_drop_slot, open_sealed and read_secrets recorded in `later` (once per test: each call wraps again)."""
    for name in ("_drop_slot", "open_sealed", "read_secrets"):
        real = getattr(launch, name)
        monkeypatch.setattr(launch, name, lambda *a, _n=name, _r=real, **k: later.append(_n) or _r(*a, **k))


def sealed_start() -> tuple[int | None, list[str]]:
    """One sealed launch with a fresh kernel key: its exit code and the panel log's lines."""
    key = launch.sealed_box.Ephemeral()
    launch._SEALED["key"] = key
    paste, _ = sealed_for(key, token="hf_" + "Sv4" * 12)
    panel = launch._LOG[0] if launch._LOG else PanelLog()
    rc = launch.main(ARGV1, sealed=paste)
    return rc, panel.lines


@pytest.mark.contract
@pytest.mark.parametrize("how", list(STALE_VENV))
def test_an_unfinished_or_stale_session_venv_is_rebuilt_before_the_hub_check_and_any_key(cut, tmp_path, monkeypatch,
                                                                                          capsys, how):
    """the venv's python is in place, but setup did not finish (no marker, a record missing), it
    was built for another lock, or its python exits non-zero or hangs past VENV_PROBE_S. The start says why in one line,
    runs session_setup.sh (which rebuilds from scratch), then the hub check, then key entry; the venv is then reusable."""
    hub, later, _ = gated_cut(cut, tmp_path, monkeypatch, 200, "hf_" + "Sv4" * 12)
    record_key_steps(later, monkeypatch)
    environ = dict(os.environ)
    py = launch.venv_python(environ)
    venv = py.parent.parent
    py.parent.mkdir(parents=True)
    py.symlink_to(sys.executable)
    complete_setup(environ)
    assert launch.venv_reuse_problem(environ) is None
    import install
    import node_check

    if how == "no-marker":
        launch.setup_marker(environ).unlink()
    elif how == "no-install-record":
        (venv / node_check.SITE_REL / install.RECORD_NAME).unlink()
    elif how == "no-venv-record":
        (venv / node_check.VENV_RECORD).unlink()
    elif how == "other-lock":
        req = cut / "requirements-bella.txt"
        req.write_text(req.read_text() + "# another lock\n")
        lib.stamp_bundle(cut)
    else:
        py.unlink()
        py.write_text("#!/bin/sh\nexit 3\n" if how == "python-fails" else "#!/bin/sh\nexec sleep 30\n")
        py.chmod(0o755)
        monkeypatch.setattr(launch, "VENV_PROBE_S", 1)
    t = time.monotonic()
    rc, panel = sealed_start()
    out, err = capsys.readouterr()
    assert time.monotonic() - t < 20
    assert rc == 0 and later == ["session_setup.sh", "hub_check", "_drop_slot", "open_sealed", "assistant",
                                 "run_with_secrets"], (rc, later, out, err, panel)
    rebuild = f"launch: session venv not reusable: {STALE_VENV[how]}; rebuilding"
    assert [ln for ln in panel if ln.startswith("launch: session venv ")] == [rebuild], panel
    assert launch.venv_reuse_problem(dict(os.environ)) is None


@pytest.mark.contract
def test_a_complete_session_venv_is_reused_and_the_hub_check_still_runs(cut, tmp_path, monkeypatch, capsys):
    """Start 1 builds the venv (session_setup.sh, its marker last). Start 2 in the same session reuses it, says so,
    and runs no session_setup.sh, but the hub check still runs before _drop_slot, open_sealed and key use."""
    hub, later, _ = gated_cut(cut, tmp_path, monkeypatch, 200, "hf_" + "Sv4" * 12)
    record_key_steps(later, monkeypatch)
    rc, panel = sealed_start()
    assert rc == 0 and later[:2] == ["session_setup.sh", "hub_check"], (rc, later)
    assert "launch: session venv not reusable: no session venv at " + str(
        launch.venv_python(dict(os.environ)).parent.parent) + "; rebuilding" in panel, panel
    later.clear()
    capsys.readouterr()
    launch._LOG[:] = [PanelLog()]
    rc, panel = sealed_start()
    assert rc == 0 and later == ["hub_check", "_drop_slot", "open_sealed", "assistant", "run_with_secrets"], (rc, later)
    assert [ln for ln in panel if ln.startswith("launch: session venv ")] == [
        "launch: session venv reused: complete for this bundle's lock"], panel


def refusing_hub_check(monkeypatch, refusals: int) -> None:
    """launch.relay as gated_cut stubs it, except that the first `refusals` hub checks refuse as node_check's would (a
    locked package removed from the session lib after setup): exit 5, (refuse:hub-check)."""
    stub, left = launch.relay, [refusals]

    def relay(cmd, *a, **k):
        rc = stub(cmd, *a, **k)
        if "--hub-check" in cmd and left[0] > 0:
            left[0] -= 1
            launch.say("node: hub check: peft: not installed (refuse:hub-check)", err=True)
            launch._RUN["tag"] = "hub-check"
            return 5
        return rc

    monkeypatch.setattr(launch, "relay", relay)


@pytest.mark.contract
@pytest.mark.parametrize("refusals", [1, 2])
def test_a_reused_venv_that_fails_the_hub_check_is_rebuilt_once_before_any_key(cut, tmp_path, monkeypatch, capsys,
                                                                                refusals):
    """Start 2 reuses the venv start 1 built; its hub check refuses (a locked package gone after setup). The marker
    goes, session_setup.sh runs once and the hub check again, all before _drop_slot, open_sealed or key use. A second
    refusal exits 5 at session_setup with hub_check's tag; there is never a second rebuild in one start."""
    hub, later, _ = gated_cut(cut, tmp_path, monkeypatch, 200, "hf_" + "Sv4" * 12)
    record_key_steps(later, monkeypatch)
    rc, _ = sealed_start()
    assert rc == 0 and later[:2] == ["session_setup.sh", "hub_check"], (rc, later)
    later.clear()
    capsys.readouterr()
    launch._LOG[:] = [PanelLog()]
    refusing_hub_check(monkeypatch, refusals)
    rc, panel = sealed_start()
    out = capsys.readouterr().out.splitlines()
    head = ["hub_check", "session_setup.sh", "hub_check"]
    venv_lines = [ln for ln in panel if ln.startswith("launch: session venv ")]
    assert venv_lines == ["launch: session venv reused: complete for this bundle's lock", launch.REUSE_REBUILD,
                          "launch: session venv not reusable: no completion marker (session_setup.sh did not finish); "
                          "rebuilding"], panel
    if refusals == 1:
        assert rc == 0 and later == [*head, "_drop_slot", "open_sealed", "assistant", "run_with_secrets"], (rc, later)
        assert launch.venv_reuse_problem(dict(os.environ)) is None
    else:
        assert rc == 5 and later == head, (rc, later)
        assert f"launch: exit 5 at session_setup: {heartbeat.EXIT_REASONS['hub-check'][1]}" in out, out
        assert not any(seal_paste_or_decrypt_line(ln) for ln in out), out


@pytest.mark.contract
def test_a_freshly_built_venv_that_fails_the_hub_check_is_not_rebuilt(cut, tmp_path, monkeypatch, capsys):
    """Only a reused venv gets the rebuild: one session_setup.sh just built refuses at the hub check with its tag."""
    hub, later, _ = gated_cut(cut, tmp_path, monkeypatch, 200, "hf_" + "Sv4" * 12)
    record_key_steps(later, monkeypatch)
    refusing_hub_check(monkeypatch, 2)
    rc, panel = sealed_start()
    assert rc == 5 and later == ["session_setup.sh", "hub_check"], (rc, later)
    assert launch.REUSE_REBUILD not in panel
    assert f"launch: exit 5 at session_setup: {heartbeat.EXIT_REASONS['hub-check'][1]}" in capsys.readouterr().out


def test_the_venv_probe_runs_the_venvs_python_isolated_and_bounded(tmp_path, monkeypatch):
    """The reuse probe: `<venv python> -I -B -c "import sys"`, a minimal environment (no inherited preload or
    PYTHONPATH), cwd /, within VENV_PROBE_S."""
    import subprocess

    seen = {}
    real = subprocess.run

    def run(cmd, **kw):
        if cmd[1:] == ["-I", "-B", "-c", "import sys"]:
            seen.update(cmd=cmd, **kw)
        return real(cmd, **kw)

    environ = {"HOME": str(tmp_path / "home"), "LD_PRELOAD": "/x.so", "PYTHONPATH": "/x",
               "BELLA_VENV_ROOT": str(lib.venv_root(tmp_path))}
    py = launch.venv_python(environ)
    py.parent.mkdir(parents=True)
    py.symlink_to(sys.executable)
    monkeypatch.setattr(launch, "HERE", lib.BELLA)
    complete_setup(environ)
    monkeypatch.setattr(launch.subprocess, "run", run)
    assert launch.venv_reuse_problem(environ) is None
    assert seen["cmd"][0] == str(py) and seen["env"] == {"PATH": os.defpath} and seen["cwd"] == "/", seen
    assert seen["timeout"] == launch.VENV_PROBE_S == 30


def test_a_dry_run_asks_the_hub_nothing(cut, tmp_path, monkeypatch, capsys):
    token = "hf_" + "Dr9" * 12
    hub, later, _ = gated_cut(cut, tmp_path, monkeypatch, 403, token)
    key = launch.sealed_box.Ephemeral()
    launch._SEALED["key"] = key
    paste, _ = sealed_for(key, token=token)
    launch.main([*ARGV1, "--dry-run"], sealed=paste)
    assert hub.log == [] and "run_with_secrets" in later


@pytest.mark.contract
@pytest.mark.parametrize("status, rc, tag, heads", [
    (503, 12, "hub-unreachable", 3),
    (TimeoutError("timed out"), 12, "hub-unreachable", 3),
    (302, 5, "access-redirect", 1),
    (307, 5, "access-redirect", 1),
])
def test_an_unreachable_hub_is_12_at_access_after_3_attempts_and_a_redirect_is_refused(cut, tmp_path, monkeypatch,
                                                                                      capsys, status, rc, tag, heads):
    """5xx, timeout, connection or DNS failure: not a refusal of the token, so exit 12 (hub-unreachable) after 3
    attempts 2 s and 4 s apart; any 3xx is refused at once (5, access-redirect) and never followed. Nothing after the
    open runs either way (the session install ran before it)."""
    token = "hf_" + "Un5" * 12
    hub, later, _ = gated_cut(cut, tmp_path, monkeypatch, status, token)
    if isinstance(status, int) and 300 <= status < 400:
        hub.headers = {"X-Repo-Commit": REV, "Location": "https://cdn.example/x"}
    key = launch.sealed_box.Ephemeral()
    launch._SEALED["key"] = key
    paste, _ = sealed_for(key, token=token)
    assert launch.main(ARGV1, sealed=paste) == rc
    lines = capsys.readouterr().out.splitlines()
    head = ("HEAD", CONFIG_URL, True)
    want = [head] if heads == 1 else [head, ("sleep", 2.0), head, ("sleep", 4.0), head]
    assert hub.log == want, hub.log
    assert later == ["session_setup.sh", "hub_check"]
    exit_access = f"launch: exit {rc} at access: {heartbeat.EXIT_REASONS[tag][1]}"
    assert exit_access in lines
    assert line_index(lines, PREFLIGHT_REAPER) < lines.index(SUBREAPER_OK) < lines.index(exit_access), lines
    assert any(ln.endswith(f"(refuse:{tag})") for ln in lines) and heartbeat.cell_problem(lines) is None
    assert token not in "\n".join(lines) and "cdn.example" not in "\n".join(lines)


# A token no output may carry, on any way the access check can fail.
CANARY = "hf_ZqLeakCanary" + "7x" * 10


def _access_paths():
    import socket
    import urllib.error

    t = CANARY
    return [
        ("401", 401, None, 5), ("403", 403, None, 5), ("404", 404, None, 5),
        ("302 off-hub", 302, {"X-Repo-Commit": REV, "Location": f"https://cdn.example/x?sig={t}"}, 5),
        ("307 renamed", 307, {"X-Repo-Commit": REV, "Location": f"/google/gemma-2-2b-new/resolve/{REV}/c?t={t}"}, 5),
        ("500", 500, None, 12), ("503", 503, None, 12),
        ("timeout", TimeoutError(f"timed out sending Bearer {t}"), None, 12),
        ("dns", urllib.error.URLError(socket.gaierror(-2, f"Name or service not known for {t}")), None, 12),
        ("refused", urllib.error.URLError(ConnectionRefusedError(111, f"refused {t}")), None, 12),
        ("other exception", RuntimeError(f"boom with {t}"), None, 12),
        ("X-Repo-Commit mismatch", 200, {"X-Repo-Commit": "0" * 40}, 5),
        ("X-Repo-Commit missing", 200, {}, 5),
        ("X-Repo-Commit carries the token", 200, {"X-Repo-Commit": t}, 5),
    ]


@pytest.mark.contract
@pytest.mark.parametrize("name, status, headers, rc", _access_paths(), ids=[p[0] for p in _access_paths()])
def test_the_token_is_in_no_output_on_any_access_failure(cut, tmp_path, monkeypatch, capsys, name, status, headers,
                                                         rc):
    """CANARY, sealed in the blob, on every failure path of the access check, with the hub's error text, Location and
    X-Repo-Commit quoting it: not in the cell lines, the exit line's log block, stderr, the panel log, the run's tail,
    any file the launch left (commands.log, a receipt, outputs: none exist, nothing ran) or a traceback; and the
    secret scanner (preflight.text_hazard) flags none of those lines."""
    import preflight

    hub, later, _ = gated_cut(cut, tmp_path, monkeypatch, status, CANARY)
    hub.headers = headers
    key = launch.sealed_box.Ephemeral()
    launch._SEALED["key"] = key
    paste, _ = sealed_for(key, token=CANARY)
    panel_log = launch._LOG[0]  # main closes the panel log on its way out
    assert launch.main(ARGV1, sealed=paste) == rc
    out, err = capsys.readouterr()
    panel = panel_log.lines
    shown = out.splitlines() + err.splitlines() + panel + list(launch._RUN["tail"])
    assert later == ["session_setup.sh", "hub_check"] and shown
    assert all(h[2] for h in hub.log if h[0] == "HEAD")  # the token did go to the hub, and only there
    blob = "\n".join(shown)
    assert CANARY not in blob and CANARY[3:] not in blob and "Traceback" not in blob, name
    assert "cdn.example" not in blob and "gemma-2-2b-new" not in blob
    flagged = [ln for ln in shown if preflight.text_hazard(ln)]
    assert flagged == [], flagged
    home = Path(os.environ["HOME"])
    out_dir = home / ".cache" / "clara" / "out"
    assert not out_dir.exists()  # no commands.log.age, receipt or output was written
    for f in tmp_path.rglob("*"):
        if f.is_file() and not f.is_symlink():
            assert CANARY.encode() not in f.read_bytes(), f


@pytest.mark.contract
def test_a_token_revoked_between_two_launches_is_refused_at_access_on_the_relaunch(cut, tmp_path, monkeypatch,
                                                                                  capsys):
    """Same session, same kernel: launch 1 passes access (200) and its run writes a checkpoint, with the model's files
    in HF_HOME. The licence or the token is then revoked (the hub flips to 403). Launch 2, a fresh seal pasted again,
    resuming from that checkpoint with every weight cached: refused at access before the contract suite or training
    (the session venv is launch 1's, built before its key entry), and no new checkpoint is written."""
    hub, later, cached = gated_cut(cut, tmp_path, monkeypatch, 200, CANARY)
    home = Path(os.environ["HOME"])
    ckpt = home / ".cache" / "clara" / "out" / "lora" / JOB1 / "ckpt"
    snap = cached.parent
    runs = []

    def run(cmd, env, secrets, job):
        # Launch 1's run: one step, one checkpoint, the model's weights fetched into HF_HOME.
        runs.append(job)
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / f"step-{len(runs):06d}.age").write_bytes(b"age-encryption.org/v1\n")
        for f in ("model.safetensors", "tokenizer.json", "tokenizer_config.json"):
            (snap / f).write_bytes(b"cached")
        later.append("run_with_secrets")
        return launch.CHUNK_EXIT

    monkeypatch.setattr(launch, "run_with_secrets", run)
    for n in (1, 2):
        key = launch.sealed_box.Ephemeral()
        launch._SEALED["key"] = key
        paste, _ = sealed_for(key, token=CANARY)
        if n == 2:
            hub.status, later[:] = 403, []
            before = sorted(p.name for p in ckpt.iterdir())
        rc = launch.main(ARGV1, sealed=paste)
        lines = capsys.readouterr().out.splitlines()
        if n == 1:
            assert rc == launch.CHUNK_EXIT and runs == [JOB1], lines
    assert rc == 5, lines
    exit_access = f"launch: exit 5 at access: {heartbeat.EXIT_REASONS['gated-403'][1]}"
    assert_subreaper_before_seal(lines)
    assert exit_access in lines and line_index(lines, PREFLIGHT_REAPER) < lines.index(SUBREAPER_OK) < lines.index(exit_access), lines
    # Launch 2's venv is launch 1's: the hub check runs anyway, then the access refusal; nothing after it.
    assert later == ["hub_check"] and runs == [JOB1]
    assert sorted(p.name for p in ckpt.iterdir()) == before == ["step-000001.age"]
    assert [h for h in hub.log if h[0] == "HEAD"] == [("HEAD", CONFIG_URL, True)] * 2
    assert not any(ln.startswith("hb ") for ln in lines) and CANARY not in "\n".join(lines)


@pytest.mark.contract
def test_run_1_with_the_hub_unreachable_exits_12_at_preflight_not_5(cut, tmp_path, monkeypatch, capsys):
    """The preflight's tokenless hub check, unanswered (5xx): the tag's own code, 12, on the exit line, as at access;
    no seal line."""
    run1_cut(cut, tmp_path, monkeypatch)
    calls: list = []
    stub_network(monkeypatch, calls, {"api/models/futuros": 401, "/revision/": 503})
    no_key_path(monkeypatch, calls)
    assert launch.main(ARGV1) == 12
    lines = capsys.readouterr().out.splitlines()
    refusal = next(ln for ln in lines if ln.startswith("launch: preflight hub: "))
    assert refusal.endswith("(refuse:hub-unreachable)"), refusal
    reason = heartbeat.EXIT_REASONS["hub-unreachable"][1]
    assert lines[lines.index(refusal) + 1] == f"launch: exit 12 at preflight: {reason}"
    assert not any(ln.startswith("launch: seal the blob") for ln in lines)


@pytest.mark.contract
def test_offline_and_endpoint_variables_in_the_kernel_neither_skip_nor_move_the_access_check(cut, tmp_path,
                                                                                            monkeypatch, capsys):
    """The kernel's environment holds all four and the job config names another endpoint: the access check still asks
    huggingface.co itself (stdlib, the url fixed in precheck.config_url) and the 403 refuses."""
    for var, value in (("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"), ("HF_DATASETS_OFFLINE", "1"),
                       ("HF_ENDPOINT", "https://hub.example")):
        monkeypatch.setenv(var, value)
    hub, later, _ = gated_cut(cut, tmp_path, monkeypatch, 403, CANARY)
    jobs = cut / "jobs" / f"{JOB1}.toml"
    jobs.write_text(jobs.read_text() + '\n[env]\nHF_HUB_OFFLINE = "1"\nHF_ENDPOINT = "https://hub.example"\n')
    lib.stamp_bundle(cut)  # the edited config is the bundle's own: BUNDLE.json hashes it
    key = launch.sealed_box.Ephemeral()
    launch._SEALED["key"] = key
    paste, _ = sealed_for(key, token=CANARY)
    argv = [a if not a.endswith(f"{JOB1}.toml") else str(jobs) for a in ARGV1]
    assert launch.main(argv, sealed=paste) == 5
    lines = capsys.readouterr().out.splitlines()
    assert [h for h in hub.log if h[0] == "HEAD"] == [("HEAD", CONFIG_URL, True)]
    exit_access = f"launch: exit 5 at access: {heartbeat.EXIT_REASONS['gated-403'][1]}"
    assert_subreaper_before_seal(lines)
    assert exit_access in lines and lines.index(SUBREAPER_OK) < lines.index(exit_access)
    assert later == ["session_setup.sh", "hub_check"]


# -- the session venv on local disk -------------------------------------------------------

def test_the_session_venv_is_under_the_venv_root_and_env_sh_agrees(tmp_path):
    """BELLA_VENV_ROOT (default /tmp; never TMPDIR)/clara-<uid>/venv, as env.sh derives CLARA_VENV; the completion
    marker stays in the cache; run.sh passes BELLA_VENV_ROOT through its clean re-exec."""
    uid = os.getuid()
    assert launch.venv_python({"HOME": "/home/u", "TMPDIR": "/scratch"}) == Path(f"/tmp/clara-{uid}/venv/bin/python")
    root = lib.venv_root(tmp_path)
    environ = {"HOME": str(tmp_path / "home"), "BELLA_VENV_ROOT": str(root)}
    assert launch.venv_python(environ) == root / f"clara-{uid}" / "venv" / "bin" / "python"
    assert launch.setup_marker(environ) == tmp_path / "home" / ".cache" / "clara" / launch.SETUP_MARKER
    assert "BELLA_VENV_ROOT" in launch.run_keep()
    (tmp_path / "home").mkdir()
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path / "home"), "BELLA_VENV_ROOT": str(root),
           "TMPDIR": "/scratch", "CLARA_SYNC_ROOT": str(tmp_path / "home")}
    r = subprocess.run(["bash", "-c", f'source "{lib.BELLA}/env.sh" && echo "$CLARA_VENV"'], env=env,
                       capture_output=True, text=True, timeout=lib.T(60), cwd="/")
    assert r.returncode == 0 and r.stdout.strip() == str(launch.venv_python(environ).parent.parent), r.stdout + r.stderr


class _Writes:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def write(self, s: str) -> int:
        self.calls.append(("write", s))
        return len(s)

    def flush(self) -> None:
        self.calls.append(("flush",))


class _Log:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def add(self, line: str) -> None:
        self.lines.append(line)

    def flush(self) -> None:
        pass


def test_every_cell_line_is_one_write_then_a_flush(monkeypatch):
    """print() writes text and newline separately and ipykernel's flush timer can fire between them, leaving an
    output that starts with the newline: an empty cell line cell_problem refuses (shard 6, 2026-11-12). Every stdout
    line launch.py writes, in a kernel or not, goes out as one write of the line and its newline, then a flush."""
    out, err = _Writes(), _Writes()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    monkeypatch.setattr(launch, "_LOG", [])
    exit_ln = "launch: exit 5 at session_setup: why"
    launch.say(exit_ln)
    launch.say("launch: to stderr", err=True)
    launch.cell(exit_ln)
    log = _Log()
    monkeypatch.setattr(launch, "_LOG", [log])
    launch.cell("launch: log: x")
    hb = "hb eval job=none t=120s phase=eval step=3"
    assert heartbeat.PROGRESS_RE.fullmatch(hb)
    launch.say(hb)
    launch.say("not a progress line")
    assert out.calls == [("write", exit_ln + "\n"), ("flush",)] * 2 + [
        ("write", "launch: log: x\n"), ("flush",), ("write", hb + "\n"), ("flush",)], out.calls
    assert err.calls == [("write", "launch: to stderr\n"), ("flush",)], err.calls
    assert log.lines == ["not a progress line"]
