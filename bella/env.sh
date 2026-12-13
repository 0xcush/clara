# shellcheck shell=bash
# Source this before any bella stage: `source bella/env.sh`.
#
# The testbed home directory is a git repo that is committed and pushed to the testbed's remote store when a
# session stops, so every heavy or private path (outputs, HF cache, session lib, pip temp) must sit
# outside a git work tree or be git-ignored there. Outputs are encrypted anyway (crypto.py); this
# keeps even ciphertext and caches out of remote store.

(return 0 2>/dev/null) || { echo "env.sh: source this file, do not execute it" >&2; exit 2; }

BELLA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export BELLA_DIR

# Fixed, never inherited: the session venv and the bundle live here, and a CLARA_CACHE pointing at
# another venv would be the CLARA_VENV swap one level up. Tests set HOME instead.
export CLARA_CACHE="$HOME/.cache/clara"
export CLARA_OUT="${CLARA_OUT:-$CLARA_CACHE/out}"
export CLARA_TMP="${CLARA_TMP:-$CLARA_CACHE/tmp}"
export HF_HOME="${HF_HOME:-$CLARA_CACHE/hf}"
# The session venv (session_setup.sh): the image's interpreter plus the hash-locked wheels in its own
# site-packages, which is PYLIB. Real runs use its interpreter by absolute path; nothing goes on
# PYTHONPATH. It lives on local disk, in this user's own dir under BELLA_VENV_ROOT (default /tmp,
# never TMPDIR), not on the home: CEDIA's home is network filesystem, where one wheel took over 240 s to install
# against 0.9 s into /tmp (a testbed launch). launch.py and a100_check.py derive the same path
# (runlock.session_venv); the completion marker stays in CLARA_CACHE.
_clara_venv_home="${BELLA_VENV_ROOT:-/tmp}/clara-$UID"
export CLARA_VENV="${CLARA_VENV:-$_clara_venv_home/venv}"
export PYLIB="$CLARA_VENV/lib/python3.11/site-packages"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$CLARA_CACHE/pip}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CLARA_CACHE/triton}"
# What CEDIA pushes to remote store; preflight.py scans it.
export CLARA_SYNC_ROOT="${CLARA_SYNC_ROOT:-$HOME}"
export BELLA_JOB="${BELLA_JOB:-smoke}"

# Nothing writes bytecode next to the session lib: node_check.py fails on any file no wheel installed.
export PYTHONDONTWRITEBYTECODE=1

# Public model and dataset only: never pick up a token implicitly. hub.py passes the checkpoint
# store's token explicitly, from the variable CLARA_HF_TOKEN_ENV names.
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

# Thread pools sized to the CPUs this session may run on, not the host's: CEDIA's node reports 256 CPUs to a session
# pinned to 4, under other users' HPC load (2026-11-12), and BLAS or OpenMP pools sized to the host oversubscribe
# those 4. nproc counts the affinity mask, but honours OMP_NUM_THREADS and OMP_THREAD_LIMIT first, hence env -u.
# A value already set wins; gate.py hands these to the contract suite.
_clara_ncpu="$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2>/dev/null)"
case "$_clara_ncpu" in '' | 0 | *[!0-9]*) _clara_ncpu=1 ;; esac
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$_clara_ncpu}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$_clara_ncpu}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$_clara_ncpu}"
unset _clara_ncpu

export CLARA_SEED="${CLARA_SEED:-1234}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

# Prints why $1 would be synced, or nothing if it is safe.
_clara_synced_reason() {
  local path="$1" top home
  home="$(cd "$HOME" && pwd -P)"
  case "$path/" in
    "$home/proyectos/"*) echo "is under ~/proyectos (the synced testbed work folder)"; return ;;
    "$BELLA_DIR/"*) echo "is inside the bella bundle"; return ;;
  esac
  top="$(git -C "$path" rev-parse --show-toplevel 2>/dev/null)" || return 0
  if ! git -C "$top" check-ignore -q -- "$path/" 2>/dev/null; then
    echo "is inside git work tree $top and not ignored; add to $top/.gitignore: /${path#"$top"/}/"
  fi
}

_clara_check_paths() {
  local var path reason rc=0
  for var in CLARA_OUT CLARA_TMP HF_HOME CLARA_VENV PIP_CACHE_DIR TRITON_CACHE_DIR; do
    path="${!var}"
    mkdir -p "$path" || { echo "env.sh: cannot create $var=$path" >&2; rc=1; continue; }
    path="$(cd "$path" && pwd -P)"
    reason="$(_clara_synced_reason "$path")"
    [ -z "$reason" ] && continue
    echo "env.sh: refusing: $var=$path $reason" >&2
    rc=1
  done
  return "$rc"
}

# The session venv's own dir, before anything is created in it: made 0700 if missing, then it must be a real dir of
# this user's with no group or other bits (on a shared /tmp that is what keeps other users out of the venv; sticky
# /tmp stops them renaming it). Only the derived path: a dry run's CLARA_VENV is its own scratch dir.
_clara_venv_place() {
  local d="$_clara_venv_home" u m why=""
  [ "$CLARA_VENV" = "$d/venv" ] || return 0
  if [[ $d != /* ]]; then
    why="is not an absolute path"
  else
    [ -e "$d" ] || [ -L "$d" ] || mkdir -m 0700 -- "$d" 2>/dev/null || true
    if [ -L "$d" ]; then why="is a symlink"
    elif [ ! -d "$d" ]; then why="is not a directory"
    elif ! read -r u m < <(stat -c '%u %a' -- "$d"); then why="cannot be read"
    elif [ "$u" != "$UID" ]; then why="is owned by uid $u, not this user ($UID)"
    elif (( 8#$m & 8#077 )); then why="has mode $m, not 700"
    fi
  fi
  [ -z "$why" ] && return 0
  echo "env.sh: refusing: the session venv's dir $d $why (refuse:venv-place)" >&2
  return 5
}

_clara_venv_place || return 5
_clara_check_paths || return 1
