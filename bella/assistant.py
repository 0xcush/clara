"""R6: refuse to run while a code assistant could read the repo or notebooks.

The platform's built-in assistant and the JupyterLab code assistant send what they read to a provider outside the testbed. We
cannot configure the testbed server, so this is a procedural check (obfuscation / procedural, not a
technical guarantee; THREAT_MODEL.md): it looks for assistant server or lab extensions in the
Jupyter config and data paths, assistant packages on sys.path, and assistant-related environment
variables. A real run needs --assistant-disabled-confirmed every time; a dry run needs it only
when something is detected. The flag is the only override: no environment variable, file or
default stands in for it.

    python bella/assistant.py [--assistant-disabled-confirmed] [--dry-run] [--log FILE.age]
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import re
import sys
import time
from pathlib import Path

# Before any bella import: no bytecode beside the unpacked bundle (preflight.py --after-wipe).
sys.dont_write_bytecode = True

FLAG = "--assistant-disabled-confirmed"
NAME_RE = re.compile(r"(^|[@/_.-])(jupyter[-_]ai|aria|assistant|copilot)([/_.-]|$)", re.I)
ENV_RE = re.compile(r"^(JUPYTER_AI|aria)(_|$)|ASSISTANT", re.I)  # "aria": the testbed portal's own assistant
MANUAL = ("Turn the code assistant (the portal's, JupyterLab AI) off for this session, close its panels, and only "
          f"then rerun with {FLAG}. README.md, 'Code assistants'.")


def _paths(var: str) -> list[Path]:
    return [Path(p) for p in os.environ.get(var, "").split(os.pathsep) if p]


def config_dirs() -> list[Path]:
    home = Path.home()
    dirs = _paths("JUPYTER_CONFIG_PATH")
    if os.environ.get("JUPYTER_CONFIG_DIR"):
        dirs.append(Path(os.environ["JUPYTER_CONFIG_DIR"]))
    dirs += [home / ".jupyter", Path(sys.prefix) / "etc/jupyter", Path("/usr/local/etc/jupyter"), Path("/etc/jupyter")]
    return dirs


def data_dirs() -> list[Path]:
    home = Path.home()
    dirs = _paths("JUPYTER_PATH")
    if os.environ.get("JUPYTER_DATA_DIR"):
        dirs.append(Path(os.environ["JUPYTER_DATA_DIR"]))
    dirs += [home / ".local/share/jupyter", Path(sys.prefix) / "share/jupyter", Path("/usr/local/share/jupyter"),
             Path("/usr/share/jupyter")]
    return dirs


def enabled_server_extensions(cfg_dir: Path) -> list[str]:
    files = [cfg_dir / f"{app}.json" for app in ("jupyter_server_config", "jupyter_notebook_config")]
    for d in ("jupyter_server_config.d", "jupyter_notebook_config.d"):
        files += sorted((cfg_dir / d).glob("*.json")) if (cfg_dir / d).is_dir() else []
    out = []
    for f in files:
        try:
            cfg = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        for app, key in (("ServerApp", "jpserver_extensions"), ("NotebookApp", "nbserver_extensions")):
            exts = cfg.get(app, {}).get(key, {}) if isinstance(cfg.get(app), dict) else {}
            out += [f"{name} ({f})" for name, on in exts.items() if on and NAME_RE.search(name)]
    return out


def detect() -> list[str]:
    hits = []
    for d in config_dirs():
        hits += [f"server extension {h}" for h in enabled_server_extensions(d)]
    for d in data_dirs():
        lab = d / "labextensions"
        if not lab.is_dir():
            continue
        for p in sorted(lab.iterdir()):
            names = [p.name] + ([f"{p.name}/{q.name}" for q in p.iterdir()] if p.name.startswith("@") and p.is_dir() else [])
            hits += [f"lab extension {n} ({lab})" for n in names if NAME_RE.search(n)]
    for dist in md.distributions():
        name = dist.metadata["Name"] or ""
        if NAME_RE.search(name):
            hits.append(f"package {name} {dist.version}")
    hits += [f"environment variable {k}" for k in sorted(os.environ) if ENV_RE.search(k)]
    return sorted(set(hits))


def decide(confirmed: bool, dry_run: bool, hits: list[str]) -> tuple[bool, str]:
    if confirmed:
        return True, f"assistant: operator confirmed disabled ({FLAG}); detected: {hits or 'nothing'}"
    if hits:
        return False, f"assistant: refusing, detected {hits}. {MANUAL}"
    if not dry_run:
        return False, f"assistant: refusing a real run without {FLAG}. {MANUAL}"
    return True, "assistant: nothing detected (dry run)"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(FLAG, dest="confirmed", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--log", type=Path, default=None, help="encrypted commands.log to append the decision to")
    args = ap.parse_args(argv)
    ok, msg = decide(args.confirmed, args.dry_run, detect())
    print(msg, file=sys.stdout if ok else sys.stderr, flush=True)
    if args.log is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from crypto import Vault

        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        Vault(args.log.parent).append_text(args.log, f"{stamp}\tassistant: {msg.replace(chr(9), ' ')}\n")
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
