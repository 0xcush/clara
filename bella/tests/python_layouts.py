"""Image venv layouts and what the base-interpreter rule makes of each: one table for its three callers
(a100_check.job_python, run.sh's venv_base / venv_job_problem, verify_image.venv_base with job_python_problems), so
they cannot drift. Not a test module: test_a100_check.py, test_runsh_gate.py and test_image_pin.py run every row.

A row builds a fake venv under ROOT: home is ROOT/usr/bin, holding shell-script stand-ins that print a fixed
`--version`, each with its own bytes (none of them is run as Python). `expect` is "ok" (the base is `base`) or the
refusal kind: verify_image.VENV_WHY's kinds (no-home, cfg, base, home, candidate, version, probe) or link (bin/python
is not the base nor a byte-identical copy of it inside the venv). {H} is home, {R} the root, {V} the venv.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

TOOLS = str(Path(__file__).resolve().parents[1] / "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

SERIES = "3.11"  # image.toml's
V310 = "echo 'Python 3.10.12'"
V311 = "echo 'Python 3.11.4'"
STEERED = "if [ -n \"$PYTHONPATH\" ]; then echo 'Python 3.11.4'; else echo 'Python 3.10.12'; fi"
# The default stand-ins: the suspected testbed (Ubuntu 22.04 with a 3.11 added): python3 is the system 3.10.
STAND_INS = {"{H}/python3.10": V310, "{H}/python3.11": V311, "{R}/opt/python3.11": V311,
             "{H}/python3.11-custom": V311}
LINKS = {"{H}/python3": "python3.10"}
CANDIDATES = ("/nonexistent/python3.11", "{H}/python3.11")
CEDIA = ("home = {H}", "include-system-site-packages = false", "version = 3.11.4",
         "executable = {H}/python3.11", "command = {H}/python3.11 -m venv {V}")
CEDIA_NO_EXE = CEDIA[:3]


@dataclass(frozen=True)
class Row:
    id: str
    cfg: tuple[str, ...] | None  # pyvenv.cfg lines; None: no pyvenv.cfg
    bin_python: str  # a path the venv's bin/python links to, or "copy:<path>" for a byte-identical copy
    expect: str
    base: str = ""  # the base as named, for an ok row
    candidates: tuple[str, ...] = CANDIDATES
    stand_ins: dict = field(default_factory=dict)  # added to (or replacing) STAND_INS
    links: dict = field(default_factory=dict)  # added to (or replacing) LINKS
    env: dict = field(default_factory=dict)  # set in the caller's environment while it runs
    probe_s: float | None = None  # the --version timeout for this row (None: the committed one)
    recorded: str = ""  # image.toml's `python` as run.sh sees it (image_recorded): never an admission source


ROWS = [
    # The suspected testbed shape: accepted with and without `executable`.
    Row("cedia-executable", CEDIA, "{H}/python3.11", "ok", "{H}/python3.11"),
    Row("cedia-version-only", CEDIA_NO_EXE, "{H}/python3.11", "ok", "{H}/python3.11"),
    # The same with no image.toml candidate: home/python<series> is a name the checks admitted before.
    Row("cedia-no-candidate", CEDIA, "{H}/python3.11", "ok", "{H}/python3.11", candidates=()),
    # Before this rule: no executable, no version (uv's venvs), home/python3 is the base.
    Row("python3-only", ("home = {H}",), "{H}/python3.11", "ok", "{H}/python3",
        links={"{H}/python3": "python3.11"}),
    Row("copy-in-venv", CEDIA, "copy:{H}/python3.11", "ok", "{H}/python3.11"),
    # Still refused: the three cases of the spec.
    Row("executable-not-bin-python", CEDIA, "{R}/opt/python3.11", "link"),
    Row("version-other-3.11", CEDIA_NO_EXE, "{R}/opt/python3.11", "link"),
    Row("no-home", ("include-system-site-packages = false", "version = 3.11.4"), "{H}/python3.11", "no-home"),
    Row("no-pyvenv-cfg", None, "{H}/python3.11", "no-home"),
    Row("python3-is-3.10", ("home = {H}",), "{H}/python3.11", "link"),
    # (a) the base is not in home.
    Row("executable-outside-home", ("home = {H}", "version = 3.11.4", "executable = {R}/opt/python3.11"),
        "{R}/opt/python3.11", "home", candidates=("{R}/opt/python3.11",)),
    Row("home-python3.11-links-out", CEDIA_NO_EXE, "{R}/opt/python3.11", "home",
        stand_ins={"{H}/python3.11": None},
        links={"{H}/python3": "python3.10", "{H}/python3.11": "{R}/opt/python3.11"}),
    # (b) admitted is exactly an image.toml candidate or home's python<series>/python3/python.
    Row("executable-not-a-candidate", ("home = {H}", "version = 3.11.4", "executable = {H}/python3.11-custom"),
        "{H}/python3.11-custom", "candidate"),
    Row("executable-python3.12-in-home", ("home = {H}", "version = 3.11.4", "executable = {H}/python3.12"),
        "{H}/python3.12", "candidate", stand_ins={"{H}/python3.12": V311}),
    Row("executable-python3.11-links-out-of-home", CEDIA, "{R}/opt/python3.11", "home",
        stand_ins={"{H}/python3.11": None},
        links={"{H}/python3": "python3.10", "{H}/python3.11": "{R}/opt/python3.11"}),
    # The image.toml `python` record is not a source: the base it names is still refused when nothing else admits it.
    Row("recorded-python-is-not-a-source", ("home = {H}", "version = 3.11.4", "executable = {H}/python3.11-custom"),
        "{H}/python3.11-custom", "candidate", recorded="{H}/python3.11-custom"),
    # (c) the base's own --version against pyvenv.cfg version.
    Row("executable-is-3.10", ("home = {H}", "version = 3.11.4", "executable = {H}/python3.10"), "{H}/python3.10",
        "version"),
    Row("version-3.10-executable-3.11", ("home = {H}", "version = 3.10.12", "executable = {H}/python3.11"),
        "{H}/python3.11", "version"),
    Row("home-python3.11-is-a-3.10", CEDIA_NO_EXE, "{H}/python3.11", "version", stand_ins={"{H}/python3.11": V310}),
    # 2b: the probe's environment is scrubbed and bounded.
    Row("answers-3.11-only-with-pythonpath", CEDIA, "{H}/python3.11", "version",
        stand_ins={"{H}/python3.11": STEERED},
        env={"PYTHONPATH": "/nonexistent/steer", "PYTHONHOME": "/nonexistent/steer"}),
    Row("version-probe-sleeps", CEDIA, "{H}/python3.11", "probe", stand_ins={"{H}/python3.11": "exec sleep 30"},
        probe_s=0.5),
    Row("version-probe-exits-3", CEDIA, "{H}/python3.11", "probe", stand_ins={"{H}/python3.11": "exit 3"}),
    Row("version-probe-says-nothing", CEDIA, "{H}/python3.11", "probe", stand_ins={"{H}/python3.11": "echo hello"}),
    # Malformed or missing.
    Row("executable-relative", ("home = {H}", "version = 3.11.4", "executable = python3.11"), "{H}/python3.11",
        "cfg"),
    Row("two-executables", CEDIA + ("executable = {H}/python3.10",), "{H}/python3.11", "cfg"),
    Row("version-not-a-version", ("home = {H}", "version = eleven"), "{H}/python3.11", "cfg"),
    Row("version-names-a-missing-base", ("home = {H}", "version = 3.12.1"), "{H}/python3.11", "base"),
]


@dataclass
class Layout:
    root: Path
    home: Path
    venv: Path
    candidates: list[str]
    base: str  # the expected base, as named ("" unless ok)

    @property
    def job(self) -> Path:
        return self.venv / "bin" / "python"


def build(root: Path, row: Row) -> Layout:
    home = root / "usr" / "bin"
    venv = root / "venv-sesion"

    def sub(s: str) -> str:
        return s.replace("{H}", str(home)).replace("{R}", str(root)).replace("{V}", str(venv))

    for rel, body in {**STAND_INS, **row.stand_ins}.items():
        if body is None:
            continue
        p = Path(sub(rel))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"#!/bin/sh\n# {rel}\n{body}\n")  # its own bytes: verify_image's copy rule compares sha256
        p.chmod(0o755)
    for rel, target in {**LINKS, **row.links}.items():
        Path(sub(rel)).symlink_to(sub(target))
    (venv / "bin").mkdir(parents=True)
    if row.bin_python.startswith("copy:"):
        shutil.copy2(sub(row.bin_python[5:]), venv / "bin" / "python")
    else:
        (venv / "bin" / "python").symlink_to(sub(row.bin_python))
    if row.cfg is not None:
        (venv / "pyvenv.cfg").write_text("".join(sub(ln) + "\n" for ln in row.cfg))
    return Layout(root, home, venv, [sub(c) for c in row.candidates], sub(row.base) if row.base else "")


def kind_of(why: str) -> str:
    """The kind behind a VENV_WHY text (run.sh prints the words, not the kind)."""
    import verify_image

    for kind, text in verify_image.VENV_WHY.items():
        head = text.split("{")[0]
        if why.startswith(head):
            return "probe" if kind.startswith("probe") else kind
    raise AssertionError(f"not a VENV_WHY text: {why!r}")


def ids(rows=ROWS) -> list[str]:
    return [r.id for r in rows]


assert len(set(ids())) == len(ROWS) and all(os.sep not in i for i in ids())
