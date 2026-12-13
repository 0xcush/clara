"""image.toml and tools/verify_image.py: the image interpreter and the packages the job takes from it,
checked on copies of the interpreter running these tests (read-only, writable, under $HOME) with
fake dist-info RECORD files."""

import hashlib
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

import bella_testlib as lib

sys.path.insert(0, str(lib.BELLA / "tools"))
import verify_image  # noqa: E402

VERIFY = lib.BELLA / "tools" / "verify_image.py"
VERSION = "%d.%d.%d" % sys.version_info[:3]
SERIES = "%d.%d" % sys.version_info[:2]
FAKE = {"torch": "2.11.0+cu128", "transformers": "5.19.2", "numpy": "2.3.4"}
PINS = {"torch": "2.11.0+cu128", "transformers": "5.19.*", "numpy": "*"}

needs_uid = pytest.mark.skipif(os.geteuid() == 0, reason="root can write anything: every copy is writable")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_dist(site: Path, name: str, version: str) -> Path:
    d = site / f"{name}-{version}.dist-info"
    d.mkdir()
    (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    (d / "RECORD").write_text(f"{name}/__init__.py,sha256=AAAA,1\n{d.name}/METADATA,,\n{d.name}/RECORD,,\n")
    return d


def add_dist_unlocked(site: Path, name: str, version: str) -> Path:
    os.chmod(site, 0o755)
    return add_dist(site, name, version)


def toml_text(venv: Path, version: str = VERSION, accepted: list[str] = (), pins: dict | None = None) -> str:
    pkgs = "".join(f'{k} = "{v}"\n' for k, v in (PINS if pins is None else pins).items())
    acc = ", ".join(f'"{h}"' for h in accepted)
    return f'version = "{version}"\nsession_venv = "{venv}"\naccepted_sha256 = [{acc}]\n\n[packages]\n{pkgs}'


class Image:
    """As on the node: a base interpreter at root/py (binary copied, stdlib and libpython linked,
    no packages), the image's own venv at root/imgvenv holding the fake dists, and a session venv
    whose bin/python links to the base binary, whose pyvenv.cfg home is root/py/bin and whose
    _bella_image.pth adds the image venv's site dir. image.toml names the session venv."""

    def __init__(self, root: Path, home: Path, mode: str):
        self.root, self.home = root, home
        base = Path(sys.base_prefix)
        real = Path(os.path.realpath(sys.executable))
        py = root / "py"
        (py / "bin").mkdir(parents=True)
        self.binary = py / "bin" / f"python{SERIES}"
        shutil.copy2(real, self.binary)
        (py / "lib").mkdir()
        for e in (base / "lib").iterdir():
            if e.name != f"python{SERIES}":
                (py / "lib" / e.name).symlink_to(e)
        std = py / "lib" / f"python{SERIES}"
        std.mkdir()
        for e in (base / "lib" / f"python{SERIES}").iterdir():
            if e.name != "site-packages":
                (std / e.name).symlink_to(e)
        (std / "site-packages").mkdir()
        self.base_site = std / "site-packages"
        self.site = root / "imgvenv" / "lib" / f"python{SERIES}" / "site-packages"
        self.site.mkdir(parents=True)
        self.dists = {n: add_dist(self.site, n, v) for n, v in FAKE.items()}
        # pyvenv.cfg home through a link, as uv's minor-version dir is: the realpath is what counts.
        (root / "py-link").symlink_to(py)
        self.venv = root / "venv"
        self.venv_site = self.venv / "lib" / f"python{SERIES}" / "site-packages"
        self.venv_site.mkdir(parents=True)
        (self.venv_site / "_bella_image.pth").write_text(f"import site; site.addsitedir('{self.site}')\n")
        (self.venv / "pyvenv.cfg").write_text(f"home = {root / 'py-link' / 'bin'}\n"
                                              f"include-system-site-packages = false\nversion = {VERSION}\n")
        (self.venv / "bin").mkdir()
        self.job = self.venv / "bin" / "python"
        self.job.symlink_to(root / "py-link" / "bin" / self.binary.name)
        self.toml = root / "image.toml"
        self.write_toml()
        os.chmod(self.binary, 0o755 if mode == "writable" else 0o555)
        os.chmod(py / "bin", 0o755 if mode in ("writable", "writable-dir") else 0o555)
        os.chmod(self.site, 0o555)

    def write_toml(self, **kw) -> None:
        self.toml.write_text(toml_text(self.venv, **kw))

    def hashes(self) -> list[str]:
        return [sha(self.binary)] + [sha(d / "RECORD") for d in self.dists.values()]

    def run(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        e = {"PATH": os.environ["PATH"], "HOME": str(self.home), **env}
        return subprocess.run([sys.executable, "-I", "-S", str(VERIFY), "--image-toml", str(self.toml), *args],
                              env=e, capture_output=True, text=True, timeout=lib.T(120))

    def unlock(self) -> None:
        for p in (self.binary.parent, self.binary, self.site):
            if p.exists():
                os.chmod(p, os.stat(p).st_mode | stat.S_IWUSR)


@pytest.fixture
def image(tmp_path):
    made = []

    def make(mode: str = "read-only") -> Image:
        home = tmp_path / "home"
        home.mkdir(exist_ok=True)
        root = home / f"img-{len(made)}" if mode == "in-home" else tmp_path / f"img-{len(made)}"
        img = Image(root, home, "read-only" if mode == "in-home" else mode)
        made.append(img)
        return img

    yield make
    for img in made:
        img.unlock()


@needs_uid
def test_unpinned_prints_observed_values_as_tofu(image):
    img = image()
    r = img.run()
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert f"-> {img.binary}" in out, out
    assert f"image: version {VERSION} (pinned {VERSION})" in out
    assert f"image: sha256 {sha(img.binary)} {verify_image.TOFU}" in out
    for name, d in img.dists.items():
        assert (f"image: package {name} {FAKE[name]} (pinned {PINS[name]}) record_sha256 {sha(d / 'RECORD')} "
                f"{verify_image.TOFU}") in out, out
    assert out.rstrip().endswith(f"image: {verify_image.TOFU}: accepted_sha256 is empty, nothing above is pinned")


@needs_uid
def test_pinned_and_accepted(image):
    img = image()
    img.write_toml(accepted=img.hashes())
    r = img.run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert verify_image.TOFU not in r.stdout
    assert r.stdout.count(verify_image.PINNED) == 1 + len(FAKE), r.stdout


@needs_uid
def test_pinned_refuses_an_interpreter_not_accepted(image):
    img = image()
    img.write_toml(accepted=img.hashes()[1:])
    r = img.run()
    assert r.returncode == 5
    assert f"{img.binary}: sha256 {sha(img.binary)} not in accepted_sha256" in r.stderr, r.stderr
    assert f"image: version not run (pinned {VERSION})" in r.stdout


@needs_uid
def test_record_change(image):
    img = image()
    before = img.hashes()
    img.write_toml(accepted=before)
    rec = img.dists["torch"] / "RECORD"
    rec.write_text(rec.read_text() + "torch/_planted.py,sha256=BBBB,1\n")
    r = img.run()
    assert r.returncode == 5
    assert f"torch: RECORD sha256 {sha(rec)} not in accepted_sha256" in r.stderr, r.stderr
    assert sum("FAIL" in ln for ln in r.stderr.splitlines()) == 1, r.stderr
    # Unpinned, the change is only visible as a different printed hash.
    img.write_toml()
    r = img.run()
    assert r.returncode == 0 and sha(rec) in r.stdout and before[1] not in r.stdout


@needs_uid
@pytest.mark.parametrize("change, expect", [
    ({"version": "3.11.99"}, f"Python {VERSION}, image.toml pins 3.11.99"),
    ({"pins": {**PINS, "torch": "2.11.0+cu126"}}, "torch: 2.11.0+cu128 installed, image.toml pins 2.11.0+cu126"),
    ({"pins": {**PINS, "transformers": "5.20.*"}}, "transformers: 5.19.2 installed, image.toml pins 5.20.*"),
    ({"pins": {**PINS, "transformers": "5.1.*"}}, "transformers: 5.19.2 installed, image.toml pins 5.1.*"),
    ({"pins": {**PINS, "datasets": "*"}}, "datasets: not in job interpreter"),
])
def test_version_mismatch_refused(image, change, expect):
    img = image()
    img.write_toml(**change)
    r = img.run()
    assert r.returncode == 5 and expect in r.stderr, r.stderr


@needs_uid
def test_missing_record_and_duplicate_dist_refused(image):
    img = image()
    os.chmod(img.site, 0o755)
    (img.dists["numpy"] / "RECORD").unlink()
    add_dist(img.site, "torch", "2.10.0")
    os.chmod(img.site, 0o555)
    r = img.run()
    assert r.returncode == 5
    assert "numpy: RECORD: missing in its dist-info" in r.stderr, r.stderr
    assert "torch: 2 dist-info dirs in one site dir" in r.stderr, r.stderr


@needs_uid
@pytest.mark.parametrize("mode", ["writable", "writable-dir"])
def test_writable_interpreter_refused_and_never_run(image, mode):
    img = image(mode)
    r = img.run()
    assert r.returncode == 5
    assert f"{img.binary.parent}: writable by uid" in r.stderr, r.stderr
    assert (f"{img.binary}: writable by uid" in r.stderr) == (mode == "writable"), r.stderr
    assert "version not run" in r.stdout and "image: package" not in r.stdout


@needs_uid
def test_packages_only_in_the_session_venv_pass(image):
    """pyvenv.cfg home is the base interpreter; the image packages are in other trees the job
    interpreter reaches. The output says which environment was checked."""
    img = image()
    assert not list(img.base_site.glob("*.dist-info"))
    r = img.run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"image: job interpreter {img.job} sys.prefix {img.venv}" in r.stdout, r.stdout
    assert sha(img.dists["torch"] / "RECORD") in r.stdout


@needs_uid
def test_packages_only_in_the_base_prefix_fail(image):
    img = image()
    (img.venv_site / "_bella_image.pth").unlink()
    for n, v in FAKE.items():
        add_dist_unlocked(img.base_site, n, v)
    r = img.run()
    assert r.returncode == 5
    for n in FAKE:
        assert f"{n}: not in job interpreter {img.job}" in r.stderr, r.stderr


@needs_uid
def test_base_site_packages_reached_with_include_system_site(image):
    img = image()
    (img.venv_site / "_bella_image.pth").unlink()
    for n, v in FAKE.items():
        add_dist_unlocked(img.base_site, n, v)
    cfg = img.venv / "pyvenv.cfg"
    cfg.write_text(cfg.read_text().replace("include-system-site-packages = false",
                                           "include-system-site-packages = true"))
    r = img.run()
    assert r.returncode == 0, r.stdout + r.stderr


@needs_uid
def test_session_venv_missing_is_a_hard_fail_without_fallback(image):
    img = image()
    for n, v in FAKE.items():
        add_dist_unlocked(img.base_site, n, v)
    img.job.unlink()
    r = img.run()
    assert r.returncode == 5 and "no job interpreter" in r.stderr and "image: package" not in r.stdout, r.stderr
    shutil.rmtree(img.venv)
    r = img.run()
    assert r.returncode == 5 and "pyvenv.cfg: unreadable" in r.stderr, r.stderr


@needs_uid
def test_explicit_python_is_the_one_queried(image):
    img = image()
    other = img.root / "venv2"
    (other / "bin").mkdir(parents=True)
    (other / "bin" / "python").symlink_to(img.root / "py-link" / "bin" / img.binary.name)
    (other / "pyvenv.cfg").write_text(f"home = {img.root / 'py' / 'bin'}\n")
    r = img.run("--python", str(other / "bin" / "python"))
    assert r.returncode == 5 and f"torch: not in job interpreter {other / 'bin' / 'python'}" in r.stderr, r.stderr
    assert f"sys.prefix {other}" in r.stdout, r.stdout


@needs_uid
def test_swapped_job_python_never_runs(image):
    img = image()
    marker = img.root / "ran"
    swapped = img.venv / "bin" / "python"
    swapped.unlink()
    swapped.write_text(f"#!/bin/sh\ntouch {marker}\nexit 0\n")
    os.chmod(swapped, 0o755)
    r = img.run()
    assert r.returncode == 5 and "not a copy of it" in r.stderr, r.stderr
    assert not marker.exists() and "version not run" in r.stdout
    # A byte-identical copy of the base binary is accepted; with the wrong home it is not.
    swapped.unlink()
    shutil.copy2(img.binary, swapped)
    r = img.run()
    assert r.returncode == 0, r.stdout + r.stderr
    other = img.root / "venv3"
    (other / "bin").mkdir(parents=True)
    shutil.copy2(img.binary, other / "bin" / "python")
    (other / "pyvenv.cfg").write_text(f"home = {img.root}\n")
    r = img.run("--python", str(other / "bin" / "python"))
    assert r.returncode == 5 and "home is not the verified base's directory" in r.stderr, r.stderr
    assert not marker.exists()


@needs_uid
def test_job_interpreter_wins_when_both_trees_hold_a_package(image):
    img = image()
    add_dist(img.venv_site, "torch", "2.10.0")
    add_dist_unlocked(img.base_site, "torch", "2.11.0+cu128")
    r = img.run()
    assert r.returncode == 5 and "torch: 2.10.0 installed, image.toml pins 2.11.0+cu128" in r.stderr, r.stderr


@needs_uid
def test_interpreter_under_home_or_work_dir_refused(image):
    img = image("in-home")
    r = img.run()
    assert r.returncode == 5 and f"under {img.home}, not the image" in r.stderr, r.stderr
    assert "version not run" in r.stdout
    img = image()
    for args, env in (((), {"CLARA_SYNC_ROOT": str(img.root)}), (("--work-dir", str(img.root / "py")), {})):
        r = img.run(*args, **env)
        assert r.returncode == 5 and "not the image" in r.stderr, (args, env, r.stderr)


@needs_uid
@pytest.mark.parametrize("breakage, expect", [
    ("accepted", "accepted_sha256 must be a list"),
    ("series", "version must be a full release"),
    ("relative-venv", "session_venv must be an absolute path"),
    ("no-pyvenv", "pyvenv.cfg: unreadable"),
    ("two-homes", "need exactly one absolute `home`"),
    ("no-packages", "[packages] must map names"),
])
def test_malformed_config_refused(image, breakage, expect):
    img = image()
    text = img.toml.read_text()
    if breakage == "accepted":
        text = text.replace("accepted_sha256 = []", 'accepted_sha256 = ["abc"]')
    elif breakage == "series":
        text = text.replace(f'version = "{VERSION}"', f'version = "{SERIES}"')
    elif breakage == "relative-venv":
        text = text.replace(f'session_venv = "{img.venv}"', 'session_venv = "venv"')
    elif breakage == "no-pyvenv":
        (img.venv / "pyvenv.cfg").unlink()
    elif breakage == "two-homes":
        cfg = img.venv / "pyvenv.cfg"
        cfg.write_text(cfg.read_text() + "home = /usr/bin\n")
    elif breakage == "no-packages":
        text = text.split("[packages]")[0]
    img.toml.write_text(text)
    r = img.run()
    assert r.returncode == 5 and expect in r.stderr and "Traceback" not in r.stderr, r.stderr


@pytest.mark.contract
@pytest.mark.parametrize("pin, got, ok", [
    ("2.11.0+cu128", "2.11.0+cu128", True), ("2.11.0+cu128", "2.11.0", False), ("2.11.0+cu128", "2.11.0+cpu", False),
    ("5.19.*", "5.19.0", True), ("5.19.*", "5.19", True), ("5.19.*", "5.190.1", False), ("5.19.*", "5.1.9", False),
    ("1.15.*", "1.15.0rc1", False), ("1.15.*", "1.15.0+local", False), ("1.15.*", "1.15.", False),
    ("*", "0.0.1", True), ("*", None, False),
])
def test_version_matches(pin, got, ok):
    assert verify_image.version_matches(pin, got) is ok


@pytest.mark.contract
def test_committed_image_toml():
    cfg = verify_image.load(lib.BELLA / "image.toml")
    assert cfg["version"] == "3.11.17" and cfg["session_venv"] == "/tmp/venv-sesion"
    assert cfg["accepted_sha256"] == []
    # The node-fact pins; test_import_pin.py holds the rest of [packages] to the job's import closure.
    first = {"torch": "2.11.0+cu128", "transformers": "5.19.*", "accelerate": "1.15.*", "datasets": "5.1.*",
             "numpy": "*", "safetensors": "*", "tokenizers": "*"}
    assert {k: cfg["packages"][k] for k in first} == first
    assert set(cfg["cuda_only"]) < set(cfg["packages"])
    # run.sh still takes the last `version = "..."` line as a series it extends with ".<x>".
    text = (lib.BELLA / "image.toml").read_text()
    runsh = re.findall(r'(?m)^version = "([0-9.]+)"$', text)[-1]
    assert "3.11.17".startswith(runsh + ".")


# The base-interpreter rule, on every row of the shared table (tests/python_layouts.py): venv_base, then the job
# interpreter check and the version probe, in verify()'s order (its location, permission and sha256 checks need a
# real ELF base and sit between; the Image tests above hold them).

import python_layouts as layouts  # noqa: E402


@pytest.mark.parametrize("row", layouts.ROWS, ids=layouts.ids())
def test_venv_base_on_every_layout(row, tmp_path, monkeypatch):
    lay = layouts.build(tmp_path, row)
    for k, v in row.env.items():
        monkeypatch.setenv(k, v)
    vb = verify_image.venv_base(str(lay.venv), layouts.SERIES, lay.candidates)
    if not vb.kind and verify_image.job_python_problems(str(lay.job), vb.real, sha(Path(vb.real))):
        got = "link"
    else:
        got = vb.kind or verify_image.base_version_problem(vb, row.probe_s).kind or "ok"
    assert got == row.expect, (vb, vb.detail())
    named = [c for c in lay.candidates if os.path.exists(c) and os.path.realpath(c) == vb.real]
    assert vb.candidate == (named[0] if named and vb.real else None), vb  # also on a refusal: the layout names it
    if got == "ok":
        assert vb.path == lay.base and vb.real == os.path.realpath(lay.base), vb


def test_the_version_probe_scrubs_its_environment_and_kills_its_group(tmp_path, monkeypatch):
    """PYTHON* from the caller never reach the probe; past the timeout the stand-in and its child are gone and the
    reason names the timeout."""
    probe = tmp_path / "py"
    marker = tmp_path / "env"
    probe.write_text(f"#!/bin/sh\nenv > {marker}\n(sleep 30) &\nwait\n")
    probe.chmod(0o755)
    monkeypatch.setenv("PYTHONPATH", "/steer")
    monkeypatch.setenv("PYTHONSTARTUP", "/steer.py")
    vb = verify_image.VenvBase(str(tmp_path), real=str(probe), version="3.11.4")
    t = time.monotonic()
    verify_image.base_version_problem(vb, 0.5)
    assert time.monotonic() - t < 5 and vb.kind == "probe", vb
    assert vb.why == "the base's --version did not answer in 0.5 s", vb.why
    env = dict(ln.split("=", 1) for ln in marker.read_text().splitlines() if "=" in ln)
    assert not [k for k in env if k.startswith("PYTHON")] and env["PATH"] == "/usr/bin:/bin", env


@pytest.mark.contract
def test_the_attempt_6_image_meets_the_committed_packages():
    """verify_image's rule (node_check's too) on a testbed run's image: no hub-stack entry is pinned, so an image with
    huggingface-hub 1.x and no httpx2, httpcore2 or truststore has nothing to answer for; the lock provides them."""
    cfg = verify_image.load(lib.BELLA / "image.toml")
    assert not {"huggingface-hub", "httpx2", "httpcore2", "truststore", "h11", "anyio", "idna"} & set(cfg["packages"])
    pkgs = {n: {"version": "1.0" if p == "*" else p.rstrip("*").rstrip(".") + (".0" if p.endswith(".*") else ""),
                "record_sha256": "c" * 64} for n, p in cfg["packages"].items()}
    pkgs["huggingface-hub"] = {"version": "1.4.1", "record_sha256": "d" * 64}
    assert verify_image.package_problems(pkgs, cfg["packages"], [], cfg["cuda_only"], cfg["optional"]) == []


# -- the non-root image owner rule  ----------------------------------------------
# run.sh's functions extracted and run with `stat` and `id` replaced (tested via injected stat, not shown on a real node:
# no test here can own a file as a third uid). The binary is a real root-owned regular file outside every writable
# dir, so the real -w, -L, -f and sha256sum answer as on the node; its owner and mode come from the injected stat.

ME = "1000"
BIN = os.path.realpath(shutil.which("env") or "/usr/bin/env")
OWNER_FNS = ("above_trust_root", "ovf_ok", "sticky_ok", "ro_mount", "self_ro_ok", "owner_problem",
             "image_owner_problem", "file_sha256", "pin_hint", "owner_pins", "image_tag")


def runsh_fn(name: str) -> str:
    m = re.search(rf"(?ms)^    {name}\(\) \{{\n.*?^    \}}\n", (lib.BELLA / "run.sh").read_text())
    assert m, f"run.sh no longer defines {name}() where this test expects it"
    return m.group(0)


def mountinfo(mounts) -> str:
    """A /proc/self/mountinfo with one line per (mount point, per-mount options), in order: the shape run.sh reads."""
    return "".join(f"{i + 20} 1 0:{i + 20} / {mp.replace(' ', chr(92) + '040')} {opts},nosuid - ext4 /dev/x{i} rw\n"
                   for i, (mp, opts) in enumerate(mounts))


def owner_rule(path: str, stat_case: str, pin: str = "", accepted: tuple = (), want: str = "",
               mounts=(("/", "rw"),)) -> dict:
    """image_owner_problem PATH, then owner_pins when it admitted a non-root owner, then image_tag of any refusal.
    MOUNTS is the injected mount table (default: / read-write, where no node of this user's passes)."""
    acc = " ".join(f'"{h}"' for h in accepted)
    fd, mi = tempfile.mkstemp(prefix="mountinfo-")
    with os.fdopen(fd, "w") as fh:
        fh.write(mountinfo(mounts))
    script = (f'ovf=""\nhome_real=/home/jovyan\nowner_pin="{pin}"\naccepted=({acc})\nmountinfo_file={mi}\n'
              f'stat() {{\nlocal o\no="$(case "${{@: -1}}" in\n{stat_case}\nesac)"\n'
              '[ "$2" = %u ] && echo "${o%% *}" || echo "$o"\n}\n'
              f'id() {{ echo {ME}; }}\n'
              + "".join(runsh_fn(n) for n in OWNER_FNS) +
              f'image_owner_problem "$1" "" "{want}"\nwhy="$io_why" uid="$io_uid" label="" sha=""\n'
              'if [ -z "$why" ] && [ -n "$uid" ]; then owner_pins "$1" "$uid"; why="$pin_why" label="$io_label" '
              'sha="$io_sha"; fi\n'
              'printf "%s\\n" "$why" "$uid" "$label" "$sha" "$([ -z "$why" ] || image_tag "$why")"\n')
    try:
        r = subprocess.run(["bash", "-c", script, "t", path], capture_output=True, text=True, timeout=lib.T(30))
    finally:
        os.unlink(mi)
    assert not r.stderr, r.stderr
    why, uid, label, sha_, tag = r.stdout.split("\n")[:5]
    return {"why": why, "uid": uid, "label": label, "sha": sha_, "tag": tag}


def a7(owner: str = "1001", mode: str = "755", parent: str = "0 755") -> str:
    """A testbed launch's shape: the interpreter owned by another uid, its dirs root's."""
    return f'{BIN}) echo "{owner} {mode}" ;;\n{os.path.dirname(BIN)}) echo "{parent}" ;;\n*) echo "0 755" ;;'


@pytest.mark.contract
def test_non_root_owner_shape_is_accepted_trust_on_first_use_and_labelled():
    """Red on main: owner_problem, the whole rule there, refuses this path as not root-owned (image-owner); it still
    does, and image_owner_problem admits the uid, unpinned: `tofu` with the binary's sha256."""
    main_rule = subprocess.run(["bash", "-c", f'ovf=""\nhome_real=/home/jovyan\nstat() {{\ncase "${{@: -1}}" in\n{a7()}'
                                "\nesac\n}\n" + "".join(runsh_fn(n) for n in ("above_trust_root", "ovf_ok", "sticky_ok",
                                                                              "owner_problem")) + 'owner_problem "$1"\n',
                                "t", BIN], capture_output=True, text=True, timeout=lib.T(30)).stdout.strip()
    assert main_rule == f"{BIN} is not root-owned", main_rule
    got = owner_rule(BIN, a7())
    assert got == {"why": "", "uid": "1001", "label": "tofu", "sha": sha(Path(BIN)), "tag": ""}, got


@pytest.mark.contract
@pytest.mark.parametrize("case, kw, why, tag", [
    ("owner-is-run-user", {"stat_case": a7(owner=ME)}, f"{BIN} is not root-owned (uid {ME}, mode 755): owned by this "
     "user", "image-owner"),
    ("group-writable", {"stat_case": a7(mode="775")}, f"{BIN} is not root-owned (uid 1001, mode 775): group- or "
     "other-writable", "image-owner"),
    ("other-writable", {"stat_case": a7(mode="757")}, f"{BIN} is not root-owned (uid 1001, mode 757): group- or "
     "other-writable", "image-owner"),
    ("overflowuid", {"stat_case": a7(owner="65534")}, f"{BIN} is not root-owned (uid 65534, mode 755): the "
     "overflowuid, which an unmapped owner shows as", "image-overflowuid"),
    ("second-owner", {"stat_case": a7(parent="1002 755")}, f"{os.path.dirname(BIN)} is not root-owned (uid 1002, "
     "mode 755): a second non-root owner (uid 1001)", "image-owner"),
    ("pinned-owner-differs", {"stat_case": a7(), "pin": "1002"}, f"{BIN} is not root-owned (uid 1001, mode 755): "
     f"image.toml owner_uid is 1002, pins that accept it: owner_uid = 1001, accepted_sha256 entry '{{sha}}'",
     "image-owner-pin"),
    ("pinned-sha-differs", {"stat_case": a7(), "accepted": ("0" * 64,)}, f"{BIN}: sha256 {{sha}} not in "
     "accepted_sha256 (owner uid 1001, mode 755), pins that accept it: owner_uid = 1001, accepted_sha256 entry '{sha}'",
     "image-sha256"),
    ("venv-path-of-another-owner", {"stat_case": a7(), "want": "1003"}, f"{BIN} is not root-owned (uid 1001, mode "
     "755): the image interpreter's owner is uid 1003", "image-owner"),
])
def test_the_non_root_owner_rule_refuses_with_node_owner_and_mode(case, kw, why, tag):
    got = owner_rule(BIN, **kw)
    # A hash refusal comes after the owner rule admitted the uid (owner_pins); every other one is the owner rule's.
    uid = "1001" if tag == "image-sha256" else ""
    assert (got["why"], got["tag"], got["uid"]) == (why.format(sha=sha(Path(BIN))), tag, uid), got


@pytest.mark.contract
def test_a_parent_dir_writable_by_the_run_user_refuses(tmp_path):
    d = tmp_path / "img" / "bin"
    d.mkdir(parents=True)
    b = d / "python3.11"
    shutil.copy2(BIN, b)
    b.chmod(0o555)
    d.chmod(0o555)
    try:
        got = owner_rule(str(b), f'{b}) echo "1001 555" ;;\n*) echo "0 755" ;;')
    finally:
        d.chmod(0o755)
    assert got["why"] == f"{tmp_path / 'img'} is writable by this user" and got["tag"] == "image-writable", got


@pytest.mark.contract
def test_both_pins_matching_label_the_owner_pinned_and_root_owned_is_owner_problems_verdict():
    h = sha(Path(BIN))
    assert owner_rule(BIN, a7(), pin="1001", accepted=(h,))["label"] == "pinned"
    assert owner_rule(BIN, a7(), pin="1001")["label"] == "owner-pinned"
    assert owner_rule(BIN, a7(), accepted=(h,))["label"] == "sha256-pinned"
    root = owner_rule(BIN, '*) echo "0 755" ;;', pin="1001", accepted=("0" * 64,))
    assert root == {"why": "", "uid": "", "label": "", "sha": "", "tag": ""}, root  # pins never touch root's images


def test_run_sh_checks_ownership_and_pins_before_it_runs_a_candidate_and_records_the_owner():
    text = (lib.BELLA / "run.sh").read_text()
    loop = text[text.index('for cand in "${tried[@]}"; do'):text.index('if [ -z "$image_py" ]; then')]
    order = [loop.index(s) for s in ('image_owner_problem "$cand_real"', 'owner_pins "$cand_real" "$io_uid"',
                                     'base_version_problem "$cand_real"', 'image_problem "$cand" "$cand_real"')]
    assert order == sorted(order), order
    resume, log = text.index("owner-resume"), text.index('log "image interpreter $image_name realpath')
    assert text.index("crypto.py\" image-check") < resume < log < text.index('log "image-owner: $img_label uid=')
    m = re.search(r'log "image-owner: \$img_label uid=\$img_uid sha256=\$img_sha"', text)
    assert m and verify_image.OWNER_LINE.search(f"\timage-owner: tofu uid=1001 sha256={'ab' * 32}")


# -- owner-resume: the run record against this run's owner and hash ----------------------------------------------------

IMAGE_REC = "2026-11-05T20:19:00Z\timage interpreter /usr/bin/python3.11 realpath /usr/bin/python3.11 python 3.11.17 resolved\n"


def owner_rec(uid="1001", h="ab" * 32, label="tofu") -> str:
    return f"2026-11-05T20:19:01Z\timage-owner: {label} uid={uid} sha256={h}\n"


@pytest.mark.contract
@pytest.mark.parametrize("record, uid, h, rc", [
    (None, "1001", "ab" * 32, 0),                                   # first run: nothing to compare
    (IMAGE_REC + owner_rec(), "1001", "ab" * 32, 0),                 # the same owner and hash
    (IMAGE_REC + owner_rec(), "1002", "ab" * 32, 9),                 # another owner
    (IMAGE_REC + owner_rec(), "1001", "cd" * 32, 9),                 # another binary
    (IMAGE_REC, "1001", "ab" * 32, 9),                               # the job started on a root-owned interpreter
    (IMAGE_REC + owner_rec("1002") + IMAGE_REC + owner_rec(), "1001", "ab" * 32, 0),  # the last run counts
    (IMAGE_REC + owner_rec() + IMAGE_REC, "1001", "ab" * 32, 9),     # ... and it was root-owned
])
def test_a_resume_on_another_owner_or_hash_than_the_record_refuses(keys, tmp_path, record, uid, h, rc):
    out = tmp_path / "out"
    out.mkdir()
    log = out / "commands.log.age"
    if record is not None:
        keys.vault(out).append_text(log, record)
    r = subprocess.run([sys.executable, str(VERIFY), "owner-resume", str(log), uid, h], env=lib.make_env(keys),
                       capture_output=True, text=True, timeout=lib.T(60))
    assert r.returncode == rc, r.stdout + r.stderr
    assert (rc == 0) == ("(refuse:resume-image-owner)" not in r.stderr), r.stderr


def test_an_unreadable_record_refuses_the_resume(keys, tmp_path):
    log = tmp_path / "commands.log.age"
    log.write_bytes(b"not age")
    r = subprocess.run([sys.executable, str(VERIFY), "owner-resume", str(log), "1001", "ab" * 32],
                       env=lib.make_env(keys), capture_output=True, text=True, timeout=lib.T(60))
    assert r.returncode == 9 and "the run record could not be read" in r.stderr, r.stderr


@pytest.mark.parametrize("value, ok", [('""', True), ("1001", True), ("0", True), ('"1001"', False), ("-1", False),
                                       ("true", False)])
def test_owner_uid_is_empty_or_a_uid(tmp_path, value, ok):
    toml = tmp_path / "image.toml"
    toml.write_text((lib.BELLA / "image.toml").read_text().replace('owner_uid = ""', f"owner_uid = {value}"))
    if ok:
        assert verify_image.load(toml)["owner_uid"] == ("" if value == '""' else int(value))
    else:
        with pytest.raises(verify_image.ConfigError, match="owner_uid must be empty or a uid"):
            verify_image.load(toml)


# -- `run.sh image`: the real run's checks alone, the same line and exit -------------------------------------------------

def image_bundle(keys, tmp_path, owner_line: str | None = None):
    from test_image_resolve import configure
    from test_runsh_gate import probe_bundle

    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    configure(bundle, candidates=["/nonexistent/python3.11", sys.executable], series="3.11")
    if owner_line is not None:
        toml = bundle / "image.toml"
        toml.write_text(toml.read_text().replace('owner_uid = ""', owner_line))
        lib.stamp_bundle(bundle)
    return script, env, bundle


@pytest.mark.contract
def test_run_sh_image_refuses_with_the_real_runs_line_and_exit_and_touches_nothing(keys, tmp_path):
    """uv's 3.11 (owned by the run user): `run.sh image` and a real run refuse with the same last line and exit 5;
    the image mode writes no run record, opens no receipt and needs no key. On a node whose base interpreter is root's,
    another uid's or on a read-only mount (self-ro, a testbed run) there is no such owner to refuse: a node skip."""
    base = os.path.realpath(sys._base_executable)
    st = os.stat(base)
    if st.st_uid != os.getuid() or os.statvfs(base).f_flag & os.ST_RDONLY:
        lib.node_skip("image-owner", f"{base}: uid {st.st_uid}, not this user's on a writable mount")
    script, env, _ = image_bundle(keys, tmp_path)
    img = lib.run_sh({k: v for k, v in env.items() if k != "BELLA_AGE_KEY"}, "image", script=script)
    assert not keys.real_out.exists() or not any(keys.real_out.iterdir()), list(keys.real_out.iterdir())
    real = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    assert img.returncode == real.returncode == 5, img.stdout + img.stderr + real.stdout + real.stderr
    last = img.stderr.strip().splitlines()[-1]
    assert last == real.stderr.strip().splitlines()[-1] and last.endswith("(refuse:image-owner)"), last
    assert " first refused " in last and f"is not root-owned (uid {os.getuid()}, mode " in last, last
    assert "owned by this user" in last, last


def test_run_sh_image_takes_no_other_argument(keys, tmp_path):
    script, env, _ = image_bundle(keys, tmp_path)
    for extra in (["--dry-run"], ["--force"], ["lora"]):
        r = lib.run_sh(env, "image", *extra, script=script)
        assert r.returncode == 2 and "(refuse:usage)" in r.stderr, (extra, r.stderr)


@pytest.mark.parametrize("line", ['owner_uid = "1001"', "owner_uid = -1", "owner_uid = 10x"])
def test_a_malformed_owner_uid_refuses_the_run(keys, tmp_path, line):
    script, env, _ = image_bundle(keys, tmp_path, line)
    r = lib.run_sh(env, "image", script=script)
    assert r.returncode == 5 and r.stderr.strip().endswith("(refuse:image-toml)"), r.stderr


# -- a testbed run: a single-uid user namespace ---------------------------------------
# uid_map `1873 1873 1`: every file shows as the run user's, `/` is a read-only ext4 mount, /usr/bin/python3.11 is
# mode 700, and the session venv sits on a rw tmpfs of this user's. Tested via injected mountinfo, uid_map and stat;
# no real namespace is needed.

def a8(mode: str = "700", root: str = ME) -> str:
    """A testbed launch's shape: the interpreter and every dir above it owned by this user (`/` by ROOT)."""
    return f'{BIN}) echo "{ME} {mode}" ;;\n/) echo "{root} 755" ;;\n*) echo "{ME} 755" ;;'


TOP = "/" + BIN.split("/")[1]  # the first dir under / on BIN's path (/usr on a merged-/usr host)


@pytest.mark.contract
@pytest.mark.parametrize("root, mounts", [
    (ME, (("/", "ro"),)),
    (ME, (("/", "ro"), (TOP + "/nothing-here", "rw"))),
    (ME, (("/", "ro"), (TOP, "rw"), (TOP, "ro"))),
    ("0", (("/", "rw"), (TOP, "ro"))),
])
def test_single_uid_shape_on_a_read_only_mount_passes_as_self_ro(root, mounts):
    """Red at ef81938: refused as `owned by this user`. On a read-only mount (the longest mount point covering the
    node; the last of stacked ones), not writable and without a group or other write bit, this user's node passes;
    unpinned, the label is `self-ro` with the binary's sha256. A root-owned `/` is held as before, on any mount."""
    got = owner_rule(BIN, a8(root=root), mounts=mounts)
    assert got == {"why": "", "uid": ME, "label": "self-ro", "sha": sha(Path(BIN)), "tag": ""}, got


@pytest.mark.contract
@pytest.mark.parametrize("case, mode, mounts", [
    ("rw-mount", "700", (("/", "rw"),)),
    ("ro-root-rw-submount", "700", (("/", "ro"), (TOP, "rw"))),
    ("stacked-rw-on-ro", "700", (("/", "ro"), (TOP, "ro"), (TOP, "rw"))),
    ("rw-option-named-ro-like", "700", (("/", "rw,errors=remount-ro"),)),
    ("no-mountinfo-line", "700", ()),
    ("group-writable", "770", (("/", "ro"),)),
    ("other-writable", "707", (("/", "ro"),)),
])
def test_this_users_node_off_a_read_only_mount_or_with_a_write_bit_refuses_as_before(case, mode, mounts):
    got = owner_rule(BIN, a8(mode), mounts=mounts)
    assert (got["why"], got["tag"], got["uid"]) == (
        f"{BIN} is not root-owned (uid {ME}, mode {mode}): owned by this user", "image-owner", ""), got


@pytest.mark.contract
def test_this_users_node_writable_by_it_refuses_as_before_even_on_a_read_only_mount(tmp_path):
    """The real -w answers: a copy of the binary this user can write, under a mount table that calls it read-only."""
    b = tmp_path / "python3.11"
    shutil.copy2(BIN, b)
    b.chmod(0o700)
    got = owner_rule(str(b), f'*) echo "{ME} 700" ;;', mounts=(("/", "ro"),))
    assert (got["why"], got["tag"]) == (f"{b} is not root-owned (uid {ME}, mode 700): owned by this user",
                                        "image-owner"), got


@pytest.mark.contract
def test_the_pins_hold_a_self_ro_binary_as_a_non_root_owners():
    """image.toml's pins apply to a self-ro binary exactly as to a non-root owner's; the label says which."""
    h, ro = sha(Path(BIN)), (("/", "ro"),)
    got = owner_rule(BIN, a8(), accepted=("0" * 64,), mounts=ro)
    assert (got["why"], got["tag"], got["uid"]) == (
        f"{BIN}: sha256 {h} not in accepted_sha256 (owner uid {ME}, mode 700), pins that accept it: "
        f"owner_uid = {ME}, accepted_sha256 entry '{h}'", "image-sha256", ME), got
    got = owner_rule(BIN, a8(), pin="1873", mounts=ro)
    assert (got["why"], got["tag"]) == (
        f"{BIN} is not root-owned (uid {ME}, mode 700): image.toml owner_uid is 1873, pins that accept it: "
        f"owner_uid = {ME}, accepted_sha256 entry '{h}'", "image-owner-pin"), got
    assert owner_rule(BIN, a8(), accepted=(h,), mounts=ro)["label"] == "self-ro-sha256-pinned"
    assert owner_rule(BIN, a8(), pin=ME, mounts=ro)["label"] == "self-ro-owner-pinned"
    assert owner_rule(BIN, a8(), pin=ME, accepted=(h,), mounts=ro)["label"] == "self-ro-pinned"


def test_the_self_ro_labels_reach_the_record_and_the_preflight_line():
    import a100_check

    for label in ("self-ro", "self-ro-owner-pinned", "self-ro-sha256-pinned", "self-ro-pinned", "tofu", "pinned"):
        line = f"image-owner: {label} uid=1873 sha256={'e4' * 32}"
        assert verify_image.OWNER_LINE.search(f"\t{line}"), label
        m = a100_check.RUN_SH_OWNER.search(f"run: {line} (heuristic: ...)")
        assert m and m.group(1) == label, label
    for bad in ("self-rw", "self-ro-tofu", "ro"):
        assert not verify_image.OWNER_LINE.search(f"\timage-owner: {bad} uid=1873 sha256={'e4' * 32}"), bad
    text = (lib.BELLA / "run.sh").read_text()
    assert "heuristic: immutable from inside this mount namespace; the host's platform staff can change it" in text


GATE_FNS = ("above_trust_root", "ovf_ok", "sticky_ok", "ro_mount", "self_ro_ok", "single_uid_ns",
            "userns_venv_problem", "owner_problem", "image_owner_problem", "file_sha256", "pin_hint", "node_problem",
            "recorded_problem", "venv_cfg", "candidate_matched", "venv_base", "base_version_problem",
            "venv_job_problem", "cap_path", "link_line", "job_python_gate")


def own_base(tmp_path) -> str:
    """The image interpreter as a testbed launch's namespace shows /usr/bin/python3.11: a copy of this host's base Python,
    owned by this user, mode 755, beside a python3 that links to it. A copy, never the host's own: on the node its
    owner and its dir's python3 (/usr/bin/python3 is 3.10 there, a testbed run) are not the test's to choose."""
    base = tmp_path / "base"
    base.mkdir(parents=True, exist_ok=True)
    real = base / "python3.11"
    if not real.exists():
        shutil.copyfile(os.path.realpath(sys._base_executable), real)
        real.chmod(0o755)
        (base / "python3").symlink_to("python3.11")
    return str(real)


def venv_gate(tmp_path, uid_map: str, job: str = "link", bin_mode: int = 0o755) -> subprocess.CompletedProcess:
    """run.sh's job_python_gate on a session venv under tmp_path whose base is own_base's copy of this host's Python
    (owned by this user, as /usr/bin/python3.11 shows in a testbed launch's namespace), admitted as a self-ro image (img_uid
    this user), with the uid map injected and a mount table on which nothing is read-only."""
    real = own_base(tmp_path)
    sv = tmp_path / "venv-sesion"
    (sv / "bin").mkdir(parents=True)
    (sv / "pyvenv.cfg").write_text(f"home = {os.path.dirname(real)}\n")
    if job == "link":
        (sv / "bin" / "python").symlink_to(real)
    else:  # a file in the venv that is not the image interpreter
        (sv / "bin" / "python").write_text("#!/bin/sh\n")
        (sv / "bin" / "python").chmod(0o755)
    (sv / "bin").chmod(bin_mode)
    um, mi = tmp_path / "uid_map", tmp_path / "mountinfo"
    um.write_text(uid_map)
    mi.write_text(mountinfo((("/", "rw"),)))
    me = str(os.getuid())
    script = (f'session_venv={sv}\nhome_real=/home/jovyan\nhere=/nonexistent-bundle\nimage_source=resolved\n'
              f'img_uid={me}\nreal_image={real}\ncandidates=({real})\nimage_ver=3.11.17\nimage_full=3.11.17\n'
              f'version_probe_s=5\novf=""\nowner_pin=""\naccepted=()\nmountinfo_file={mi}\nuid_map_file={um}\n'
              + "".join(runsh_fn(n) for n in GATE_FNS) + 'job_python_gate\necho "label=$venv_label"\n')
    try:
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=lib.T(60))
    finally:
        (sv / "bin").chmod(0o755)


SINGLE = "userns-single-uid (heuristic: any process of this user can change it)"


@pytest.mark.contract
def test_the_session_venv_in_a_single_uid_namespace_passes_with_its_label(tmp_path):
    """Red at ef81938: the venv's this-user paths refused as `owned by this user`. In a single-uid namespace (one
    uid_map line `U U 1`, U this user) they pass; bin/python still resolves to the verified image interpreter."""
    me = os.getuid()
    r = venv_gate(tmp_path, f"{me:>10} {me:>10} {1:>10}\n")
    sv, real = tmp_path / "venv-sesion", own_base(tmp_path)
    assert r.returncode == 0 and not r.stderr, r.stdout + r.stderr
    assert f"run: image venv interpreter {sv}/bin/python ({real}), {SINGLE}" in r.stdout, r.stdout
    assert f"label={SINGLE}" in r.stdout, r.stdout
    text = (lib.BELLA / "run.sh").read_text()
    assert '[ -z "$venv_label" ] || log "image venv: $venv_label"' in text


@pytest.mark.contract
@pytest.mark.parametrize("uid_map", ["0 0 4294967295", "{me} {me} 1\n0 100000 1", "{me} {me} 2", "0 {me} 1",
                                     "{me} 0 1", ""])
def test_the_same_venv_outside_a_single_uid_namespace_refuses_as_before(tmp_path, uid_map):
    me = os.getuid()
    r = venv_gate(tmp_path, uid_map.format(me=me) + "\n")
    real = own_base(tmp_path)
    mode = oct(os.stat(real).st_mode & 0o777)[2:]
    assert r.returncode == 5, r.stdout + r.stderr
    assert (f"run: image venv interpreter {tmp_path / 'venv-sesion'}/bin/python: {real} is not root-owned (uid {me}, "
            f"mode {mode}): owned by this user (refuse:job-python-place)") in r.stderr, r.stderr
    assert SINGLE not in r.stdout + r.stderr


@pytest.mark.contract
def test_a_single_uid_namespace_keeps_the_link_rule_and_refuses_an_other_writable_venv_dir(tmp_path):
    """The namespace relaxes ownership only: bin/python that is not the image interpreter nor a copy still refuses
    (job-python-link), and a dir of this user's that anyone may write is refused."""
    me = os.getuid()
    r = venv_gate(tmp_path / "a", f"{me} {me} 1\n", job="file")
    assert r.returncode == 5 and "(refuse:job-python-link)" in r.stderr, r.stdout + r.stderr
    r = venv_gate(tmp_path / "b", f"{me} {me} 1\n", bin_mode=0o777)
    sv = tmp_path / "b" / "venv-sesion"
    assert r.returncode == 5, r.stdout + r.stderr
    assert f"run: image venv interpreter {sv}/bin/python: {sv}/bin is other-writable (refuse:job-python-place)" in \
        r.stderr, r.stderr
