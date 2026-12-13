"""Environment contracts between run.sh and the stages it runs, in one place.

BELLA_IMPORT_PINS names the job's tmpfs dir (run.sh exports `${BELLA_SHM_ROOT:-/dev/shm}/clara-$BELLA_JOB` on real
runs); node_check writes IMPORT_PINS_FILE into it and the launch receipt's seal reads it from there. A directory, never
the file path: tests/test_jobenv_contract.py runs both sides against run.sh's own export line.
"""

from __future__ import annotations

from pathlib import Path

IMPORT_PINS_ENV = "BELLA_IMPORT_PINS"
IMPORT_PINS_FILE = "import-pins.json"


def import_pins_path(env) -> Path | None:
    """The import-pins file for this environment, or None when the variable is unset."""
    d = env.get(IMPORT_PINS_ENV)
    return Path(d) / IMPORT_PINS_FILE if d else None
