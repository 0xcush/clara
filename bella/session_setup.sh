#!/usr/bin/env bash
# Rebuild the session venv at the start of every testbed session (R5), from the launcher cell:
#
#   bash bella/session_setup.sh [--wheelhouse URL_OR_DIR] [--budget SECONDS]
#
# The image's Python is itself a venv holding torch, transformers, accelerate, datasets and
# evaluate, and a nested venv's --system-site-packages would reach the base interpreter instead.
# So the new venv ($CLARA_VENV) gets one file, _bella_image.pth, that adds the image interpreter's
# site-packages behind its own: the same semantics, the image packages never reinstalled. Those
# site dirs and the venv's tree outside site-packages (pyvenv.cfg, bin/) go into
# $CLARA_VENV/bella-venv.json, which gate.py verify-site holds the venv to on every run. install.py
# then puts the hash-locked wheels in the venv's own site-packages ($PYLIB) with pip
# --require-hashes --only-binary=:all: --no-deps --no-cache-dir, within its time budget and under a
# heartbeat. pip's temp files go to the venv's own dir (local disk, outside the synced tree), after a free-space check
# (the node's /tmp is capped at 4 GB). node_check.py then fails closed on Python, torch, a package
# hash or any file in the venv no wheel installed.
#
# Last, and only after both passed, it writes $CLARA_CACHE/venv.bella-setup-ok atomically: the venv's path, the sha256
# of each file that built the venv (SETUP_INPUTS, launch.py) and of the two records. launch.py reuses the venv on a
# later start only when that marker names this venv and matches this bundle and both records; a missing or stale one
# means a rebuild (a new session's /tmp is empty, so every session rebuilds, in seconds on local disk). The marker is
# never in the venv: gate.py verify-site holds the venv's tree to bella-venv.json.
#
# Every refusal ends its stderr line with a tag, (refuse:TAG) (heartbeat.EXIT_REASONS), which launch.py's exit line
# turns into a fixed reason in the cell; node_check.py tags its own.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
py="${PYTHON:-python3}"
# Build exactly the venv run.sh uses: BELLA_VENV_ROOT/clara-<uid>/venv, on local disk (env.sh).
unset CLARA_VENV PYLIB
env_rc=0
# shellcheck source=/dev/null
source "$here/env.sh" || env_rc=$?
# 5: env.sh refused the session venv's dir (its own line says why); nothing below has removed or built anything.
[ "$env_rc" != 5 ] || { echo "session_setup: the session venv's dir is not this user's own (refuse:venv-place)" >&2; exit 5; }
[ "$env_rc" = 0 ] || { echo "session_setup: env.sh refused a cache path (refuse:env-paths)" >&2; exit 1; }

# pip --target unpacks every wheel into TMPDIR before moving it into the target: beside the venv, on the same local
# disk, never CLARA_TMP on the home (a network filesystem mount on CEDIA, a testbed launch).
export TMPDIR="${CLARA_VENV%/*}/tmp"
mkdir -p -m 0700 -- "$TMPDIR" ||
  { echo "session_setup: cannot create pip's temp dir $TMPDIR (refuse:tmp-unreadable)" >&2; exit 2; }
need_kb="${CLARA_TMP_MIN_FREE_KB:-1048576}"
free_kb="$(df -Pk "$TMPDIR" | awk 'NR == 2 {print $4}')"
case "$free_kb" in ''|*[!0123456789]*) echo "session_setup: cannot read free space of $TMPDIR (refuse:tmp-unreadable)" >&2; exit 2 ;; esac
if [ "$free_kb" -lt "$need_kb" ]; then
  echo "session_setup: $TMPDIR has ${free_kb} KiB free, need ${need_kb} KiB (node /tmp is capped at 4 GB)" \
    "(refuse:tmp-space)" >&2
  exit 2
fi

# The marker goes before the venv it vouches for: a run killed from here on leaves none, and the next start rebuilds.
marker="$CLARA_CACHE/venv.bella-setup-ok"
rm -f "$marker"
rm -rf "$CLARA_VENV"
"$py" -I -m venv --without-pip "$CLARA_VENV" ||
  { echo "session_setup: $py -m venv failed (refuse:venv-create)" >&2; exit 5; }
venv_py="$CLARA_VENV/bin/python"
site="$("$venv_py" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" || site=""
if [ "$site" != "$PYLIB" ]; then
  echo "session_setup: venv site-packages is $site, expected $PYLIB (Python 3.11 only) (refuse:venv-site)" >&2
  exit 5
fi
# The image interpreter's own site dirs, recorded with the venv's tree; run.sh's verify-site accepts
# that .pth, pyvenv.cfg and bin/ only as recorded here.
mapfile -t image_sites < <("$py" -I -c '
import sys
for p in sys.path:
    if p.endswith(("site-packages", "dist-packages")):
        print(p)
')
image_py="$(command -v -- "$py")" || { echo "session_setup: no interpreter $py (refuse:setup-no-python)" >&2; exit 5; }
"$venv_py" -I -S -B "$here/gate.py" seal-venv --image-python "$image_py" "$CLARA_VENV" "${image_sites[@]}" ||
  { echo "session_setup: gate.py seal-venv refused the venv (refuse:seal-venv)" >&2; exit 5; }

rc=0
"$venv_py" "$here/install.py" --target "$PYLIB" "$@" || rc=$?
if [ "$rc" != 0 ]; then
  echo "session_setup: install.py exited $rc (refuse:install)" >&2
  exit 5
fi
# Its exit and its tag are node_check.py's own.
"$venv_py" "$here/node_check.py" --target "$PYLIB" --no-record
# Same list as launch.SETUP_INPUTS (tests/test_session_setup.py holds them together).
setup_inputs=(requirements-bella.txt install.py node_check.py gate.py session_setup.sh env.sh)
ready="session_setup: session venv ready at $CLARA_VENV"
"$venv_py" -I -S -B - "$marker" "$here" "$CLARA_VENV" "$PYLIB" "${setup_inputs[@]}" <<'PY' ||
import hashlib, json, os, sys
marker, here, venv, pylib, names = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
rec = {"venv": venv, "inputs": {n: sha(os.path.join(here, n)) for n in names},
       "install_record": sha(os.path.join(pylib, ".bella-install.json")),
       "venv_record": sha(os.path.join(venv, "bella-venv.json"))}
tmp = f"{marker}.tmp.{os.getpid()}"
with open(tmp, "w") as f:
    f.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    f.flush()
    os.fsync(f.fileno())
os.replace(tmp, marker)
PY
  ready="session_setup: session venv ready (completion marker not written; the next start rebuilds the venv)"
echo "$ready"
