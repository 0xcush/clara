"""The contract suite as the node runs it, reproduced on the operator host.

A testbed launch ran the suite to the end on the testbed for the first time: 33 failed and 3 errors, every one an
assumption the tests made about the operator host. This builds the node's conditions under a scratch root and runs test ids
there, so the harness sees those assumptions fail here first:

- the bundle is a cut (BUNDLE.json stamped), unpacked at <root>/venvroot/clara-<uid>/bella, with no sibling directory beside;
- the base interpreter is a copy owned by this user, off the scratch dirs, in a dir whose python3 is another Python
  (/usr/bin/python3 is 3.10 on the node), and the image venv <root>/venv-sesion (image.toml's session_venv in the
  cut) is a venv of it holding torch (linked from uv's env) and reaching the rest of uv's env through a .pth, with a
  jupyter_ai 3.1.3 dist-info in its site dir (the node's image holds the JupyterLab assistant);
- the suite's interpreter is a session venv built as session_setup.sh builds one, under the scratch root, sealed by
  the cut's gate.py, with one hash-locked wheel in its own lib;
- PATH holds every program of this host's PATH but bwrap;
- pytest runs as gate.py's pytest_cmd runs it: -I -B, no ini file, no plugin autoload, the cut's own rootdir.

    python bella/tests/node_like.py [--src DIR] [--root DIR] [--ids-from FILE] [TEST_ID...]  # one line per test
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
BELLA = HERE.parent
sys.path.insert(0, str(BELLA))
import manifest  # noqa: E402
import bella_testlib as lib  # noqa: E402

ASSISTANT_DIST = ("jupyter_ai", "3.1.3")
# A hash-locked wheel the suite's own lib holds, as install.py leaves it there on the node.
LIB_WHEEL = "iniconfig"
OTHER_PYTHON3 = "#!/bin/sh\necho 'Python 3.10.12'\n"


@dataclass(frozen=True)
class Node:
    root: Path
    base: Path
    bundle: Path
    python: Path
    image: Path
    env: dict


def _copy_bundle(src: Path, dst: Path) -> Path:
    for e in manifest.entries(src):
        p = dst / e.path
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / e.path, p)
    return dst


def _stamp(bundle: Path, src: Path) -> None:
    import bella_testlib as lib

    lib.stamp_bundle(bundle, src)


def _base(base: Path) -> Path:
    """A copy of this host's base interpreter, owned by this user, its stdlib reached through lib/, in BASE: outside
    the scratch dirs, as /usr/bin is (run.sh refuses an image interpreter under /tmp or /dev/shm)."""
    real = Path(os.path.realpath(sys._base_executable))
    (base / "bin").mkdir(parents=True)
    (base / "lib").symlink_to(real.parent.parent / "lib")
    py = base / "bin" / "python3.11"
    shutil.copyfile(real, py)
    py.chmod(0o755)
    (base / "bin" / "python3").write_text(OTHER_PYTHON3)
    (base / "bin" / "python3").chmod(0o755)
    return py


def _site(venv: Path) -> Path:
    return venv / "lib" / "python3.11" / "site-packages"


def _image(root: Path, base: Path) -> Path:
    image = root / "venv-sesion"
    subprocess.run([str(base), "-I", "-m", "venv", "--without-pip", str(image)], check=True, timeout=lib.T(120))
    uv_sites = [p for p in sys.path if p.endswith("site-packages") and Path(p).is_dir()]
    (_site(image) / "_uv_env.pth").write_text("".join(p + "\n" for p in uv_sites))
    # torch imports from the image venv's own site dir, as on the node; linked, not copied.
    for site in map(Path, uv_sites):
        for p in sorted(site.glob("torch")) + sorted(site.glob("torch-*.dist-info")):
            if not (_site(image) / p.name).exists():
                (_site(image) / p.name).symlink_to(p)
    name, version = ASSISTANT_DIST
    dist = _site(image) / f"{name}-{version}.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    (dist / "RECORD").write_text(f"{dist.name}/METADATA,,\n{dist.name}/RECORD,,\n")
    return image


def _session_venv(venv: Path, image: Path, bundle: Path) -> Path:
    """session_setup.sh's two steps without pip: a venv of the image interpreter, sealed with the image's site dirs;
    then LIB_WHEEL's files as install.py would have put them in its lib."""
    import importlib.metadata as md

    py = image / "bin" / "python"
    subprocess.run([str(py), "-I", "-m", "venv", "--without-pip", str(venv)], check=True, timeout=lib.T(120))
    sites = subprocess.run([str(py), "-I", "-c", "import sys; print('\\n'.join(p for p in sys.path if "
                            "p.endswith(('site-packages', 'dist-packages'))))"], check=True, capture_output=True,
                           text=True, timeout=lib.T(60)).stdout.split()
    subprocess.run([str(venv / "bin" / "python"), "-I", "-S", "-B", str(bundle / "gate.py"), "seal-venv",
                    "--image-python", str(py), str(venv), *sites], check=True, timeout=lib.T(120))
    d = md.distribution(LIB_WHEEL)
    for f in d.files or []:
        src = Path(d.locate_file(f))
        if src.is_file() and "__pycache__" not in f.parts:
            dst = _site(venv) / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    return venv / "bin" / "python"


def _path_without_bwrap(root: Path) -> str:
    out = root / "bin"
    out.mkdir()
    for d in os.environ.get("PATH", os.defpath).split(os.pathsep):
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            p, link = os.path.join(d, name), out / name
            if name == "bwrap" or link.exists() or link.is_symlink() or not os.access(p, os.X_OK):
                continue
            if os.path.isfile(p):
                link.symlink_to(p)
    return str(out)


def build(root: Path, src: Path = BELLA, base: Path | None = None) -> Node:
    """The node's layout under ROOT (a scratch dir: /tmp or /dev/shm, as on the node) from the bundle source SRC, the
    base interpreter in BASE (default: a new dir beside bella/, off the scratch dirs). remove() deletes both."""
    root.mkdir(parents=True, exist_ok=True)
    base = base or Path(tempfile.mkdtemp(prefix=".node-like-base-", dir=BELLA.parent))
    local = root / "venvroot" / f"clara-{os.getuid()}"
    local.mkdir(mode=0o700, parents=True)
    bundle = _copy_bundle(src, local / "bella")
    image = _image(root, _base(base))
    toml = bundle / "image.toml"
    toml.write_text(toml.read_text().replace('session_venv = "/tmp/venv-sesion"', f'session_venv = "{image}"'))
    _stamp(bundle, src)
    python = _session_venv(local / "venv", image, bundle)
    (root / "home").mkdir()
    (root / "tmp").mkdir(mode=0o700)
    env = {"PATH": _path_without_bwrap(root), "HOME": str(root / "home"), "LANG": "C.UTF-8",
           "TMPDIR": str(root / "tmp"), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    if lib.TIME_SCALE_ENV in os.environ:  # as gate.py passes it to the suite
        env[lib.TIME_SCALE_ENV] = os.environ[lib.TIME_SCALE_ENV]
    return Node(root, base, bundle, python, image, env)


def remove(node: Node) -> None:
    for d in (node.root, node.base):
        shutil.rmtree(d, ignore_errors=True)


def run(node: Node, ids: list[str], timeout: float = 1200) -> tuple[subprocess.CompletedProcess, Path]:
    """pytest on IDS (tests/<file>.py::<name>, relative to the bundle) as gate.py runs the suite. Returns the process
    and its JUnit report."""
    xml = node.root / f"junit-{os.getpid()}.xml"
    cmd = [str(node.python), "-I", "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-c", os.devnull,
           "--rootdir", str(node.bundle), "--confcutdir", str(node.bundle / "tests"), "-o", "xfail_strict=true",
           "--junitxml", str(xml), "--basetemp", str(node.root / "pytest"), *(str(node.bundle / i) for i in ids)]
    r = subprocess.run(cmd, env=node.env, cwd=node.bundle, capture_output=True, text=True, timeout=lib.T(timeout))
    return r, xml


def outcomes(xml: Path) -> dict[str, str]:
    """{tests/<file>.py::<name>: passed | failed | error | skipped: <reason>} from a JUnit report."""
    out = {}
    for case in ET.parse(xml).getroot().iter("testcase"):
        nid = case.get("classname", "").replace(".", "/") + ".py::" + case.get("name", "")
        if (el := case.find("skipped")) is not None:
            out[nid] = f"skipped: {el.get('message', '')}"
        elif case.find("failure") is not None:
            out[nid] = "failed"
        elif case.find("error") is not None:
            out[nid] = "error"
        else:
            out[nid] = "passed"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=BELLA, help="bundle source dir (default: this checkout's bella/)")
    ap.add_argument("--root", type=Path, default=None, help="scratch root (default: a new dir under /dev/shm)")
    ap.add_argument("--ids-from", type=Path, default=None, help="a file of test ids, one per line")
    ap.add_argument("ids", nargs="*")
    args = ap.parse_args(argv)
    ids = list(args.ids)
    if args.ids_from is not None:
        ids += [ln.split("[")[0].strip() for ln in args.ids_from.read_text().splitlines() if ln.strip()]
    ids = list(dict.fromkeys(ids))
    if not ids:
        ap.error("no test ids")
    root = args.root or Path(tempfile.mkdtemp(prefix="bella-node-", dir="/dev/shm"))
    node = build(root, args.src.resolve())
    r, xml = run(node, ids)
    sys.stdout.write(r.stdout[-4000:])
    sys.stderr.write(r.stderr[-2000:])
    for nid, what in outcomes(xml).items() if xml.exists() else ():
        print(f"node_like: {what} {nid}")
    print(f"node_like: root {root}, base {node.base}")
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
