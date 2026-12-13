#!/usr/bin/env bash
# Stage runner. Long runs start from the launcher cell through launch.py, which relays this output.
#
#   bash bella/run.sh {bench|lora|report|all} [--dry-run] [--force] [--max-minutes N]
#        [--resume-from local|hf] [--hub SPEC] [--config FILE] [--dry-steps N] [--assistant-disabled-confirmed]
#   bash bella/run.sh image      # the image checks alone, no side effect: a100_check's preflight, before key entry
#
# A real run first re-executes itself once under env -i, keeping only the variables in _bella_keep
# below (exit 3 if anything else survives). Before any stage it fails closed in this order: the
# image interpreter (image.toml's recorded path, or resolved from its candidates; exit 5), the bundle against BUNDLE.json, checked by that
# interpreter before any bundle file is sourced (3; dry runs check it too), functions defined
# outside run.sh and env.sh (3), the session venv interpreter (5), session venv integrity, checked
# by the image interpreter (5), keys (8), a resume on another image interpreter than the job's record
# names (9) or with earlier state but no such record (10), the launch receipt not opened (11 for a secret, 8 for a key or crypto fault), assistant (4), the contract gate (3; gate.py), node_check
# (5), preflight (6), job declarations (7). A placeholder or malformed keys/recipient.txt stops it at
# the bundle check (8). Each stage then gets a one-use token proving the gate
# passed. Each finished stage leaves $CLARA_OUT/state/<stage>.done.age, so `all` resumes at the
# first unfinished stage and lora at its newest checkpoint; lora exits 75 at the end of a
# --max-minutes chunk. Every output is age-encrypted. SIGTERM, SIGINT and SIGHUP are forwarded to
# the running stage and waited for; then the run is sealed (pack.py), the job's tmpfs dir with the
# job key is wiped, and preflight runs again (exit 6 if it fails). All output, this script's
# included, passes through redact.py. Every refusal ends its stderr line with a tag, (refuse:TAG)
# (heartbeat.EXIT_REASONS), which launch.py's exit line turns into a fixed reason in the cell.
#
# `image` runs a real run's clean re-exec, the image interpreter's resolution and ownership rule and the image venv
# interpreter's checks, prints what it found and exits 0, or refuses with the same line and exit as a real run; it
# reads no key, verifies no bundle, writes nothing and runs no stage (a100_check.check_image_owner).
#
# --dry-run: CPU, tiny random model, fresh temp CLARA_OUT, throwaway keys unless BELLA_AGE_KEY or
# BELLA_AGE_KEYFILE and BELLA_RECIPIENT_FILE are set, lora paced at 0.25 s a step so a drill can
# interrupt it, and one simulated kill + resume of lora. With a job --config, --dry-steps N runs the
# same stages with N lora steps, the kill and checkpoint after N/2 (`resumed from step N/2`); without
# it the job's dry run is its config's (180 steps, kill at 150).
# First, before anything else runs: these make bash or the loader run code that is not ours.
# BASH_ENV has already been sourced by the time this line runs, so this stops the run, not that
# file; launch.py never passes it (THREAT_MODEL.md).
# Every value check below runs in the C locale: under en_US.UTF-8 a bracket range such as [0-9] is a
# collation range that also matches ½, ² or ０. Ranges are spelled out as well. An assignment, so no
# imported function can stand in for it; the re-exec passes it on.
LC_ALL=C
for _bella_v in BASH_ENV ENV LD_PRELOAD; do
  if [[ -n ${!_bella_v-} ]]; then
    echo "run: refusing: $_bella_v is set; a run never sources or preloads inherited code (refuse:env-inherited)" >&2
    builtin exit 3
  fi
done

usage() {
  echo "usage: $0 {bench|lora|report|all|image} [--dry-run] [--force] [--max-minutes N] [--resume-from local|hf]" \
    "[--hub SPEC] [--config FILE] [--dry-steps N] [--assistant-disabled-confirmed] (refuse:usage)" >&2
  builtin exit 2
}

main() {
  set -euo pipefail
  stage="" dry=0 force=0 confirmed=0 max_minutes=40 resume_from=local hub=""
  lora_config=() dry_steps=() argc=$#
  while [ $# -gt 0 ]; do
    case "$1" in
      bench|lora|report|all) [ -z "$stage" ] || usage; stage="$1" ;;
      image) [ -z "$stage" ] || usage; stage=image ;;
      --dry-run) dry=1 ;;
      --force) force=1 ;;
      --assistant-disabled-confirmed) confirmed=1 ;;
      --max-minutes) [ $# -ge 2 ] || usage; max_minutes="$2"; shift ;;
      --resume-from) [ $# -ge 2 ] || usage; resume_from="$2"; shift ;;
      --hub) [ $# -ge 2 ] || usage; hub="$2"; shift ;;
      --config) [ $# -ge 2 ] || usage; lora_config=(--config "$2"); shift ;;
      --dry-steps) [ $# -ge 2 ] || usage; dry_steps=(--dry-steps "$2"); shift ;;
      *) usage ;;
    esac
    shift
  done
  [ -n "$stage" ] || usage
  # The image checks take no other argument: never a dry run, a config or a stage's flags.
  [ "$stage" != image ] || [ "$argc" = 1 ] || usage
  case "$resume_from" in local|hf) ;; *) usage ;; esac
  # --dry-steps N: the same lora drill with N steps, killed and checkpointed after N/2 (lora.py); a job config only.
  if [ ${#dry_steps[@]} -gt 0 ]; then
    [ "$dry" = 1 ] && [ "$stage" = lora ] && [ ${#lora_config[@]} -gt 0 ] || usage
    case "${dry_steps[1]}" in ''|*[!0123456789]*) usage ;; esac
    [ "${dry_steps[1]}" -ge 2 ] || usage
  fi
  if [ "$dry" = 0 ] && [ "$_bella_clean" != 1 ]; then
    echo "run: a real run starts only through the clean re-exec; --dry-run must be its own argument" \
      "(refuse:not-clean-exec)" >&2
    builtin exit 3
  fi

  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
  # Decided from argv alone and frozen before any bundle file runs: a line in env.sh can neither turn
  # a dry run into a real one nor change which interpreter vouched for the bundle.
  readonly dry here _bella_clean

  # Before any bundle file is sourced or run, on every path: the bundle against BUNDLE.json. A real
  # run checks with the image interpreter image.toml names; a dry run with the caller's, and on an
  # uncut checkout (no BUNDLE.json: the operator host, the tests) it has nothing to check against.
  if [ "$dry" = 0 ]; then
    image_py="" image_ver="" session_venv="" candidates=() img_uid="" img_sha="" img_label="" owner_pin="" owner_line="" accepted=() in_acc=""
    # One quoted entry and what follows it; a quote is " or '.
    acc_re="^[^]\"']*[\"']([^\"']*)[\"'](.*)\$"
    while IFS= read -r line; do
      # accepted_sha256 on one line or many, as verify_image.py accept prints it: quoted hex, comments after #.
      if [ -z "$in_acc" ] && [[ $line =~ ^accepted_sha256\ =\ \[(.*)$ ]]; then in_acc=1 line="${BASH_REMATCH[1]}"; fi
      if [ "$in_acc" = 1 ]; then
        rest="${line%%#*}"
        while [[ $rest =~ $acc_re ]]; do
          if [[ ${BASH_REMATCH[1]} =~ ^[0123456789abcdef]{64}$ ]]; then accepted+=("${BASH_REMATCH[1]}")
          else accepted+=(malformed); fi
          rest="${BASH_REMATCH[2]}"
        done
        [[ $rest != *]* ]] || in_acc=done
        continue
      fi
      [[ $line =~ ^owner_uid\ =\ (.*)$ ]] && owner_line="${BASH_REMATCH[1]}"
      [[ $line =~ ^python\ =\ \"([^\"]*)\"$ ]] && image_py="${BASH_REMATCH[1]}"
      [[ $line =~ ^version\ =\ \"([0123456789.]+)\"$ ]] && image_ver="${BASH_REMATCH[1]}"
      [[ $line =~ ^session_venv\ =\ \"([^\"]*)\"$ ]] && session_venv="${BASH_REMATCH[1]}"
      if [[ $line =~ ^candidates\ =\ \[(.*)\]$ ]]; then
        rest="${BASH_REMATCH[1]}"
        while [[ $rest =~ ^[[:space:]]*\"([^\"]+)\"[[:space:]]*,?(.*)$ ]]; do
          candidates+=("${BASH_REMATCH[1]}")
          rest="${BASH_REMATCH[2]}"
        done
      fi
    done < "$here/image.toml"
    image_recorded="$image_py"
    if [ -z "$image_ver" ]; then
      echo "run: image.toml pins no Python version (refuse:image-toml)" >&2
      builtin exit 5
    fi
    # owner_uid: empty (no line, or "") or one uid, a comment after it allowed; accepted_sha256: a closed list of
    # 64-hex strings.
    owner_line="${owner_line%%#*}" owner_line="${owner_line%"${owner_line##*[![:space:]]}"}"
    case "$owner_line" in
      ''|'""') ;;
      *) [[ $owner_line =~ ^[0123456789]+$ ]] && owner_pin="$((10#$owner_line))" || owner_pin=bad ;;
    esac
    if [ "$owner_pin" = bad ] || [ "$in_acc" = 1 ] || [[ " ${accepted[*]} " == *" malformed "* ]]; then
      echo "run: image.toml owner_uid is not empty or a uid, or accepted_sha256 is not a list of sha256 (refuse:image-toml)" >&2
      builtin exit 5
    fi
    home_real="$(realpath -m -- "$HOME")"
    # Why PATH cannot be the image interpreter, or nothing: it must exist outside $HOME and the
    # temp dirs, be an ELF binary and report the pinned series under -I -S (run by its realpath).
    # REAL is CAND resolved once by the caller; every check and every later exec uses it, so a
    # symlinked CAND retargeted afterwards changes nothing.
    image_problem() {
      local cand="$1" real="$2" d v
      for d in "$home_real" /tmp /var/tmp /dev/shm; do
        if [[ $real == "$d"/* || $cand == "$d"/* ]]; then echo "under $d, not the image"; return; fi
      done
      if [ "$(head -c 4 -- "$real" | od -An -tx1 | tr -d ' \n')" != 7f454c46 ]; then echo "not an ELF binary"; return; fi
      v="$("$real" -I -S -B -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null)" || v=""
      [[ $v == "$image_ver".* ]] || echo "reports Python '$v', image.toml pins $image_ver"
    }
    # The uid an owner outside our user namespace shows as, or nothing on the host (identity uid
    # map). Heuristic: in a user namespace (srt's sandbox; possibly a pod) an unmapped owner can't be
    # told apart from root; accepted only above the trust root ($HOME's strict ancestors, such as /
    # and /home), never group- or other-writable there. At and below $HOME, and on every path not
    # under it, owners are checked exactly as on the host.
    userns_overflow_uid() {
      local map="${1:-/proc/self/uid_map}" ovf_file="${2:-/proc/sys/kernel/overflowuid}" a b c ovf_uid
      [ -r "$map" ] || return 0
      read -r a b c < "$map" || return 0
      [ "$a $b $c" = "0 0 4294967295" ] && return 0
      ovf_uid="$(cat "$ovf_file" 2>/dev/null)" || return 0
      [[ $ovf_uid =~ ^[0-9]+$ ]] || return 0
      # Unmapped only if no line covers it: a mapped overflowuid is a real user in the namespace (fail closed).
      while read -r a b c; do
        [[ $a =~ ^[0-9]+$ && $c =~ ^[0-9]+$ ]] || return 0
        (( ovf_uid >= a && ovf_uid < a + c )) && return 0
      done < "$map"
      echo "$ovf_uid"
    }
    ovf="$(userns_overflow_uid /proc/self/uid_map /proc/sys/kernel/overflowuid)"
    # Whether P is a dir above the trust root: a strict ancestor of $HOME.
    above_trust_root() {
      [ "$1" != "$home_real" ] && { [ "$1" = / ] || [[ $home_real == "$1"/* ]]; }
    }
    # An unmapped (overflowuid) owner P may have, with mode M: only inside a namespace, above the
    # trust root, and with no group or other write bit.
    ovf_ok() {
      [ -n "$ovf" ] && [ "$2" = "$ovf" ] && above_trust_root "$1" && ! (( 8#$3 & 8#022 ))
    }
    # Whether dir P, with owner U and mode M, is a strict ancestor of FLOOR that the safe-dir rule admits although
    # it is writable: owned by uid 0 (never the overflowuid) with the sticky bit, so only root and an entry's owner
    # can rename or remove what is in it (/tmp, 1777). FLOOR and everything below it get no such pass.
    sticky_ok() {
      [ "$2" = 0 ] && (( 8#$3 & 8#1000 )) && [[ $4 == "$1"/* || ( $1 = / && $4 == /?* ) ]]
    }
    # The kernel's tables the self-ro and single-uid rules read (the tests inject their own).
    mountinfo_file=/proc/self/mountinfo uid_map_file=/proc/self/uid_map
    # Whether realpath P is on a read-only mount: the longest mount point in mountinfo_file that covers it (the last
    # such line when mounts are stacked on one point) has `ro` among its per-mount options. Unreadable: no.
    ro_mount() {
      local p="$1" mp opts best=-1 ro=""
      if [ -r "$mountinfo_file" ]; then
        while read -r _ _ _ _ mp opts _; do
          mp="$(printf '%b' "${mp//\\/\\0}")"
          [ "$mp" = / ] || [ "$p" = "$mp" ] || [[ $p == "$mp"/* ]] || continue
          [ "${#mp}" -ge "$best" ] || continue
          best="${#mp}" ro=""
          [[ ,$opts, != *,ro,* ]] || ro=1
        done < "$mountinfo_file"
      fi
      [ -n "$ro" ]
    }
    # A node P of this user's, mode M, that the self-ro rule admits (a testbed run: a single-uid user namespace
    # shows every file as the run user's): on a read-only mount, not writable by this user, no group or other write
    # bit. Heuristic: immutable from inside this mount namespace only; the host's platform staff can change it.
    self_ro_ok() {
      ro_mount "$1" && [ ! -w "$1" ] && ! (( 8#$2 & 8#022 ))
    }
    # Whether this process is in a single-uid user namespace: uid_map_file is exactly one line `U U 1`, U this user.
    single_uid_ns() {
      local lines=() a="" b="" c="" extra="" me
      me="$(id -u)"
      [ ! -r "$uid_map_file" ] || mapfile -t lines < "$uid_map_file"
      [ "${#lines[@]}" != 1 ] || read -r a b c extra <<< "${lines[0]}"
      [ "${#lines[@]}" = 1 ] && [ "$a" = "$me" ] && [ "$b" = "$me" ] && [ "$c" = 1 ] && [ -z "$extra" ]
    }
    # Why a resolved candidate's realpath or a dir above it is not the image's: no symlink (lstat), every one
    # root-owned, without a group or other write bit, and not writable by this user, except a strict ancestor of
    # FLOOR (default: PATH's dir) that sticky_ok admits. Only on the resolved path: a recorded path keeps the checks
    # above (THREAT_MODEL).
    owner_problem() {
      local p="$1" floor="${2:-${1%/*}}" u m
      [ -n "$floor" ] || floor=/
      while :; do
        [ -L "$p" ] && { echo "$p is a symlink"; return; }
        read -r u m < <(stat -c '%u %a' -- "$p") || { echo "$p: cannot stat"; return; }
        if ! { [ -d "$p" ] && sticky_ok "$p" "$u" "$m" "$floor"; }; then
          [ "$u" = 0 ] || ovf_ok "$p" "$u" "$m" || { echo "$p is not root-owned"; return; }
          (( 8#$m & 8#022 )) && { echo "$p is group- or other-writable"; return; }
          [ -w "$p" ] && { echo "$p is writable by this user"; return; }
        fi
        [ "$p" = / ] && return
        p="${p%/*}"
        [ -n "$p" ] || p=/
      done
    }
    # The non-root owner rule for a resolved path (a testbed run: /usr/bin/python3.11 and /usr/bin/python3.10 owned
    # by a uid that is neither root nor the run user). Sets io_why (empty: passed) and io_uid (the non-root owner it
    # admitted; empty when owner_problem passed P as it is). Anything owner_problem refuses for another reason than a
    # non-root owner stays refused in its words, and a root-owned chain gets owner_problem's verdict exactly. Then each
    # node of the chain is held as owner_problem holds it, except that a node of one non-root uid passes when that uid
    # is not this user's and not the overflowuid, the node has no group or other write bit (so whether this user is in
    # its group never matters) and this user cannot write it, and the uid is image.toml's owner_uid when pinned, else
    # WANT when given (the image interpreter's, for the image venv's paths). Every refusal names the node, its owner
    # and mode. Heuristic, not proven: that owner can change the binary at any time (THREAT_MODEL.md).
    image_owner_problem() {
      local p="$1" floor="${2:-${1%/*}}" want="${3:-}" u m me ovf_raw who
      io_why="$(owner_problem "$p" "$floor")" io_uid=""
      [[ $io_why == *" is not root-owned" ]] || return 0
      io_why=""
      me="$(id -u)"
      ovf_raw="$(cat /proc/sys/kernel/overflowuid 2>/dev/null)" || ovf_raw=""
      [ -n "$floor" ] || floor=/
      while :; do
        [ -L "$p" ] && { io_why="$p is a symlink"; break; }
        read -r u m < <(stat -c '%u %a' -- "$p") || { io_why="$p: cannot stat"; break; }
        if [ -d "$p" ] && sticky_ok "$p" "$u" "$m" "$floor"; then
          :
        elif [ "$u" = 0 ] || ovf_ok "$p" "$u" "$m"; then
          (( 8#$m & 8#022 )) && { io_why="$p is group- or other-writable"; break; }
          [ -w "$p" ] && { io_why="$p is writable by this user"; break; }
        else
          who="$p is not root-owned (uid $u, mode $m)"
          if [ "$u" = "$me" ] && ! self_ro_ok "$p" "$m"; then io_why="$who: owned by this user"
          elif [ "$u" = "$me" ]; then
            # self-ro: the rest of the rule as for another owner (one uid on the chain, the pins).
            if [ -n "$io_uid" ] && [ "$u" != "$io_uid" ]; then io_why="$who: a second non-root owner (uid $io_uid)"
            elif [ -n "$owner_pin" ] && [ "$u" != "$owner_pin" ]; then
              io_why="$who: image.toml owner_uid is $owner_pin$(pin_hint "$u" "$1")"
            elif [ -n "$want" ] && [ "$u" != "$want" ]; then io_why="$who: the image interpreter's owner is uid $want"
            fi
          elif [ "$u" = "$ovf_raw" ]; then io_why="$who: the overflowuid, which an unmapped owner shows as"
          elif (( 8#$m & 8#022 )); then io_why="$who: group- or other-writable"
          elif [ -w "$p" ]; then io_why="$who: writable by this user"
          elif [ -n "$io_uid" ] && [ "$u" != "$io_uid" ]; then io_why="$who: a second non-root owner (uid $io_uid)"
          elif [ -n "$owner_pin" ] && [ "$u" != "$owner_pin" ]; then
            io_why="$who: image.toml owner_uid is $owner_pin$(pin_hint "$u" "$1")"
          elif [ -n "$want" ] && [ "$u" != "$want" ]; then io_why="$who: the image interpreter's owner is uid $want"
          fi
          [ -z "$io_why" ] || break
          io_uid="$u"
        fi
        [ "$p" = / ] && return 0
        p="${p%/*}"
        [ -n "$p" ] || p=/
      done
      io_uid=""
      return 0
    }
    # The sha256 of regular file F, or nothing (sha256sum reads it; nothing runs it).
    file_sha256() {
      local h
      [ -f "$1" ] && [ ! -L "$1" ] || return 0
      h="$(sha256sum -- "$1" 2>/dev/null)" || return 0
      h="${h%% *}"
      [[ $h =~ ^[0123456789abcdef]{64}$ ]] && echo "$h"
      return 0
    }
    # What image.toml would need to accept non-root owner U of binary F: the exact pin lines, as one clause.
    pin_hint() {
      local h
      h="$(file_sha256 "$2")"
      echo ", pins that accept it: owner_uid = $1${h:+, accepted_sha256 entry '$h'}"
    }
    # A non-root owner U the rule admitted for binary REAL, against image.toml's pins: its sha256 (io_sha) must be in
    # accepted_sha256 when that is not empty, as verify_image.py holds it. Sets io_sha, io_label (tofu: neither pin;
    # owner-pinned, sha256-pinned or pinned) and pin_why (empty: passed).
    owner_pins() {
      local real="$1" u="$2" h m ok=""
      pin_why=""
      io_sha="$(file_sha256 "$real")"
      [ -n "$io_sha" ] || { pin_why="$real: no sha256 (not a readable regular file)"; return 0; }
      if [ ${#accepted[@]} -gt 0 ]; then
        for h in "${accepted[@]}"; do [ "$h" != "$io_sha" ] || ok=1; done
        # The mode as image_owner_problem reads it, so this line names the node as the other owner refusals do.
        read -r _ m < <(stat -c '%u %a' -- "$real") || m="?"
        [ -n "$ok" ] || pin_why="$real: sha256 $io_sha not in accepted_sha256 (owner uid $u, mode $m)$(pin_hint "$u" "$real")"
      fi
      if [ -n "$owner_pin" ] && [ ${#accepted[@]} -gt 0 ]; then io_label=pinned
      elif [ -n "$owner_pin" ]; then io_label=owner-pinned
      elif [ ${#accepted[@]} -gt 0 ]; then io_label=sha256-pinned
      else io_label=tofu
      fi
      # The rule admits this user's uid only as self-ro (self_ro_ok): self-ro, or self-ro-<pins>.
      if [ "$u" = "$(id -u)" ]; then
        if [ "$io_label" = tofu ]; then io_label=self-ro; else io_label="self-ro-$io_label"; fi
      fi
      return 0
    }
    # Why the image venv's path P (or a dir above it) is not admitted in a single-uid user namespace (single_uid_ns):
    # no symlink; a node of this user's passes unless anyone may write it (other-writable, or a sticky dir); any other
    # node is held as owner_problem holds it, FLOOR as there. Heuristic: any process of this user can change the venv.
    userns_venv_problem() {
      local p="$1" floor="${2:-${1%/*}}" u m me
      me="$(id -u)"
      [ -n "$floor" ] || floor=/
      while :; do
        [ -L "$p" ] && { echo "$p is a symlink"; return; }
        read -r u m < <(stat -c '%u %a' -- "$p") || { echo "$p: cannot stat"; return; }
        if [ "$u" = "$me" ]; then
          if (( 8#$m & 8#002 )) && ! { [ -d "$p" ] && (( 8#$m & 8#1000 )); }; then echo "$p is other-writable"; return; fi
        elif ! { [ -d "$p" ] && sticky_ok "$p" "$u" "$m" "$floor"; }; then
          [ "$u" = 0 ] || ovf_ok "$p" "$u" "$m" || { echo "$p is not root-owned"; return; }
          (( 8#$m & 8#022 )) && { echo "$p is group- or other-writable"; return; }
          [ -w "$p" ] && { echo "$p is writable by this user"; return; }
        fi
        [ "$p" = / ] && return
        p="${p%/*}"
        [ -n "$p" ] || p=/
      done
    }
    # Why one node of a recorded path's resolution is not ours or root's: owned by root or this
    # user; unless a symlink (its own mode means nothing), never other-writable and group-writable
    # only by this user's own group with no other members (no group answer fails closed). With FLOOR, a
    # directory that is a strict ancestor of it may instead pass sticky_ok (root's and sticky, as /tmp).
    node_problem() {
      local p="$1" floor="${2:-}" u g m t me mygid members
      me="$(id -u)" mygid="$(id -g)"
      members="$(getent group "$mygid" 2>/dev/null)" && members="${members##*:}" || members="unknown"
      IFS='|' read -r u g m t < <(stat -c '%u|%g|%a|%F' -- "$p") || { echo "$p: cannot stat"; return; }
      if [ -n "$floor" ] && [ "$t" = directory ] && sticky_ok "$p" "$u" "$m" "$floor"; then return 0; fi
      [ "$u" = 0 ] || [ "$u" = "$me" ] || ovf_ok "$p" "$u" "$m" || { echo "$p is owned by uid $u"; return; }
      [ "$t" != "symbolic link" ] || return 0
      (( 8#$m & 8#002 )) && { echo "$p is other-writable"; return; }
      if (( 8#$m & 8#020 )) && { [ "$g" != "$mygid" ] || [ -n "$members" ]; }; then
        echo "$p is writable by group $g"
      fi
    }
    # node_problem for PATH and every dir above it, lexically.
    chain_problem() {
      local p="$1" why
      while :; do
        why="$(node_problem "$p")"
        [ -z "$why" ] || { echo "$why"; return; }
        [ "$p" = / ] && return
        p="${p%/*}"
        [ -n "$p" ] || p=/
      done
    }
    # A recorded path runs as written, so it is resolved here the way the kernel does, one
    # component at a time, and every node visited is checked: each dir entered, each symlink
    # followed (spliced into the rest, `..` taken from the physical dir), the file reached. At most
    # 40 symlinks; a loop or a dangling link refuses. Checked once before exec; same-uid code is out
    # of scope (THREAT_MODEL). FLOOR (default: PATH's dir, lexically) as for owner_problem: only the physical dirs
    # entered that are strict ancestors of it may pass sticky_ok.
    recorded_problem() {
      local rest="$1" floor="${2:-${1%/*}}" cur=/ comp next t hops=0 why
      [ -n "$floor" ] || floor=/
      why="$(node_problem / "$floor")"
      [ -z "$why" ] || { echo "$why"; return; }
      while :; do
        while [[ $rest == /* ]]; do rest="${rest#/}"; done
        [ -n "$rest" ] || return 0
        comp="${rest%%/*}"
        if [[ $rest == */* ]]; then rest="${rest#*/}"; else rest=""; fi
        case "$comp" in
          .) continue ;;
          ..) if [ "$cur" != / ]; then cur="${cur%/*}"; [ -n "$cur" ] || cur=/; fi; continue ;;
        esac
        next="${cur%/}/$comp"
        if [ -L "$next" ]; then
          why="$(node_problem "$next")"
          [ -z "$why" ] || { echo "$why"; return; }
          hops=$((hops + 1))
          [ "$hops" -le 40 ] || { echo "$1: more than 40 symlinks"; return; }
          t="$(readlink -- "$next")" || { echo "$next: unreadable link"; return; }
          [[ $t != /* ]] || cur=/
          rest="$t${rest:+/$rest}"
          continue
        fi
        [ -e "$next" ] || { echo "$next: missing"; return; }
        why="$(node_problem "$next" "$floor")"
        [ -z "$why" ] || { echo "$why"; return; }
        cur="$next"
      done
    }
    # pyvenv.cfg's first home, executable and version in vc_home, vc_exe, vc_ver (empty when absent), each value
    # stripped, as a100_check.pyvenv_cfg reads them.
    venv_cfg() {
      local line v
      vc_home="" vc_exe="" vc_ver="" vc_has_exe="" vc_has_ver=""
      [ -f "$1/pyvenv.cfg" ] && [ -r "$1/pyvenv.cfg" ] || return 0
      while IFS= read -r line || [ -n "$line" ]; do
        [[ $line =~ ^[[:space:]]*([^=]*[^=[:space:]])[[:space:]]*=[[:space:]]*(.*)$ ]] || continue
        v="${BASH_REMATCH[2]}" v="${v%"${v##*[![:space:]]}"}"
        case "${BASH_REMATCH[1]}" in
          home) [ -n "$vc_home" ] || vc_home="$v" ;;
          executable) [ -n "$vc_has_exe" ] || vc_exe="$v" vc_has_exe=1 ;;
          version) [ -n "$vc_has_ver" ] || vc_ver="$v" vc_has_ver=1 ;;
        esac
      done < "$1/pyvenv.cfg"
    }
    # The first image.toml candidates entry whose realpath is REAL, or none.
    candidate_matched() {
      local c
      for c in "${candidates[@]}"; do
        [[ $c == /* ]] && [ "$(realpath -e -- "$c" 2>/dev/null)" = "$1" ] && { echo "$c"; return; }
      done
      echo none
    }
    # The image venv's base interpreter by verify_image.venv_base's rule and kinds (tests/python_layouts.py holds the
    # three callers to one table): pyvenv.cfg executable, else home/python<X.Y> from its version, else home/python3; in
    # home by realpath; exactly an image.toml candidate (vb_cand) or home's python<series>, python3 or python (the
    # recorded image python is not a source). Sets vb_home vb_exe vb_ver (vb_has_exe vb_has_ver) vb_path vb_real vb_via;
    # vb_kind is empty when the base
    # passed, else no-home, cfg, base, home or candidate, with vb_why in verify_image.VENV_WHY's words. Runs nothing.
    venv_base() {
      local sv="$1" line k v nh=0 ne=0 nv=0 x="" y="" d a ok=""
      vb_home="" vb_exe="" vb_ver="" vb_has_exe="" vb_has_ver="" vb_path="" vb_real="" vb_via="" vb_cand=""
      vb_py3="" vb_kind="" vb_why=""
      if [ -f "$sv/pyvenv.cfg" ] && [ -r "$sv/pyvenv.cfg" ]; then
        while IFS= read -r line || [ -n "$line" ]; do
          [[ $line == *=* ]] || continue
          k="${line%%=*}" v="${line#*=}"
          k="${k#"${k%%[![:space:]]*}"}" k="${k%"${k##*[![:space:]]}"}"
          v="${v#"${v%%[![:space:]]*}"}" v="${v%"${v##*[![:space:]]}"}"
          case "$k" in
            home) nh=$((nh + 1)); [ "$nh" -gt 1 ] || vb_home="$v" ;;
            executable) ne=$((ne + 1)); [ "$ne" -gt 1 ] || vb_exe="$v" vb_has_exe=1 ;;
            version) nv=$((nv + 1)); [ "$nv" -gt 1 ] || vb_ver="$v" vb_has_ver=1 ;;
          esac
        done < "$sv/pyvenv.cfg"
      fi
      if [ "$nh" != 1 ] || [[ $vb_home != /* ]]; then
        vb_kind=no-home vb_why="the image venv's pyvenv.cfg names no home"
        return 0
      fi
      vb_py3="$(realpath -m -- "$vb_home/python3")"
      if [ -n "$vb_has_ver" ] && [[ $vb_ver =~ ^([0-9]+)\.([0-9]+)(\.[0-9]+)?([a-z+][0-9A-Za-z.+]*)?$ ]]; then
        x="${BASH_REMATCH[1]}" y="${BASH_REMATCH[2]}"
      fi
      if [ "$ne" -gt 1 ] || [ "$nv" -gt 1 ] || { [ -n "$vb_has_exe" ] && [[ $vb_exe != /* ]]; } ||
          { [ -n "$vb_has_ver" ] && [ -z "$x" ]; }; then
        vb_kind=cfg vb_why="the image venv's pyvenv.cfg executable or version is malformed"
        return 0
      fi
      if [ -n "$vb_has_exe" ]; then vb_via=executable vb_path="$vb_exe"
      elif [ -n "$x" ]; then vb_via=version vb_path="$vb_home/python$x.$y"
      else vb_via=python3 vb_path="$vb_home/python3"
      fi
      vb_real="$(realpath -m -- "$vb_path")"
      for a in "${candidates[@]}"; do
        if [[ $a == /* ]] && [ -e "$a" ] && [ "$(realpath -m -- "$a")" = "$vb_real" ]; then vb_cand="$a"; break; fi
      done
      if [ ! -f "$vb_real" ]; then vb_kind=base vb_why="the base pyvenv.cfg names is missing"; return 0; fi
      d="${vb_real%/*}"
      [ -n "$d" ] || d=/
      if [ "$d" != "$(realpath -m -- "$vb_home")" ]; then
        vb_kind=home vb_why="the base is not in pyvenv.cfg home"
        return 0
      fi
      if [ -z "$vb_cand" ]; then
        local -a admitted=()
        [ -z "${image_ver:-}" ] || admitted+=("$vb_home/python$image_ver")
        admitted+=("$vb_home/python3" "$vb_home/python")
        for a in "${admitted[@]}"; do
          if [ -e "$a" ] && [ "$(realpath -m -- "$a")" = "$vb_real" ]; then ok=1; break; fi
        done
        if [ -z "$ok" ]; then
          vb_kind=candidate vb_why="the base is not an image.toml candidate or home's python<series>, python3 or python"
        fi
      fi
      return 0
    }
    # verify_image.base_version_problem: with a pyvenv.cfg version, REAL's own --version must give that X.Y. Run as
    # `REAL -I -S -B --version` from /, with PATH=/usr/bin:/bin and LC_ALL=C its whole environment, under
    # version_probe_s (verify_image.VERSION_PROBE_S); timeout kills its group past it. Prints the why, or nothing.
    version_probe_s=5
    base_version_problem() {
      local real="$1" ver="$2" out rc=0 want
      [[ $ver =~ ^([0-9]+)\.([0-9]+) ]] || { echo "the image venv's pyvenv.cfg executable or version is malformed"; return; }
      want="${BASH_REMATCH[1]}.${BASH_REMATCH[2]}"
      out="$(cd / && /usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C timeout -k 1 "$version_probe_s" "$real" -I -S -B \
        --version 2>/dev/null </dev/null)" || rc=$?
      if [ "$rc" = 124 ] || [ "$rc" = 137 ]; then echo "the base's --version did not answer in $version_probe_s s"; return; fi
      [ "$rc" = 0 ] || { echo "the base's --version exited $rc"; return; }
      if [[ ! $out =~ ^Python\ ([0-9]+)\.([0-9]+)\.([0-9]+)[^[:space:]]*[[:space:]]*$ ]]; then
        echo "the base's --version printed no Python version"
        return
      fi
      [ "${BASH_REMATCH[1]}.${BASH_REMATCH[2]}" = "$want" ] ||
        echo "the base's --version says ${BASH_REMATCH[1]}.${BASH_REMATCH[2]}.${BASH_REMATCH[3]}, not pyvenv.cfg version"
    }
    # The job interpreter JOB_REAL (session_venv SV's bin/python, resolved) against the image venv's base and the
    # image interpreter REAL_IMAGE: the base passes venv_base; bin/python is REAL_IMAGE or a byte-identical copy of it
    # inside the venv (unchanged); the base is REAL_IMAGE; with a version, base_version_problem (REAL_IMAGE has run
    # already). Sets jv_tag (empty: passed) and jv_why (empty for the bin/python rule: link_line's own words).
    venv_job_problem() {
      local sv="$1" jr="$2" ri="$3"
      jv_tag="" jv_why=""
      venv_base "$sv"
      if [ "$vb_kind" = no-home ]; then jv_why="$vb_why" jv_tag=job-python-missing
      elif [ -n "$vb_kind" ]; then jv_why="$vb_why" jv_tag=job-python-link
      elif [ "$jr" != "$ri" ] && { [[ $jr != "$sv"/* ]] || ! cmp -s -- "$jr" "$ri"; }; then jv_tag=job-python-link
      elif [ "$vb_real" != "$ri" ]; then jv_why="the base is not the image interpreter" jv_tag=job-python-link
      elif [ -n "$vb_has_ver" ]; then
        jv_why="$(base_version_problem "$vb_real" "$vb_ver")"
        [ -z "$jv_why" ] || jv_tag=job-python-link
      fi
      return 0
    }
    # P cut to "..." and its last N characters when it is longer (N 0: whole).
    cap_path() {
      if [ "$2" -gt 0 ] && [ "${#1}" -gt "$2" ]; then echo "...${1: -$(($2 - 3))}"; else echo "$1"; fi
    }
    # The job-python-link refusal, naming the image venv's layout: bin/python's realpath (JOB_REAL), the image
    # interpreter (REAL_IMAGE), the disagreement (LEAD; default: the bin/python rule's), pyvenv.cfg home,
    # home/python3's realpath, executable and version when present, the image interpreter's Python and the
    # candidates entry REAL_IMAGE matched. Paths are cut from the left (32, 20, then 14 characters) until the line
    # fits the cell's log line (heartbeat.LOG_MAX less its prefix). Past that the lead is cut from the right, keeping
    # a "..." marker, and only if the line is still over are paths cut further from the left, so the file name stays
    # at the tail for as long as the line allows. The words and the tag are never cut. Same inputs, same line.
    # a100_check.link_layout fits its own 240.
    link_line() {
      local jr="$1" ri="$2" sv="$3" lead="${4:-}" py3 cand n out phase excess room
      venv_cfg "$sv"
      py3="$(realpath -e -- "$vc_home/python3" 2>/dev/null)" || py3="missing"
      cand="$(candidate_matched "$ri")"
      # caps, then the lead, then a tighter path cap. n 4 is the floor: cap_path's suffix of 0 is the whole string.
      phase=caps
      n=0
      while :; do
        out="run: image venv bin/python $(cap_path "$jr" "$n"): "
        if [ -n "$lead" ]; then
          out+="$lead, image interpreter $(cap_path "$ri" "$n")"
        else
          out+="not the image interpreter $(cap_path "$ri" "$n") nor a copy in the venv"
        fi
        out+=", home $(cap_path "$vc_home" "$n")"
        out+=", home/python3 $(cap_path "$py3" "$n")"
        [ -z "$vc_has_exe" ] || out+=", executable $(cap_path "$vc_exe" "$n")"
        [ -z "$vc_has_ver" ] || out+=", version $(cap_path "$vc_ver" 24)"
        out+=", python ${image_full:-unknown}, candidate $(cap_path "$cand" "$n") (refuse:job-python-link)"
        [ "${#out}" -le 287 ] && break
        case "$phase" in
          caps)
            case "$n" in
              0) n=32 ;;
              32) n=20 ;;
              20) n=14 ;;
              *)
                # 14 is still over. The lead has not been touched; cut it before any path loses more of its name.
                # A lead shorter than the marker cannot shrink.
                if [ -n "$lead" ] && [ "${#lead}" -gt 3 ]; then
                  excess=$(( ${#out} - 287 ))
                  room=$(( ${#lead} - excess ))
                  [ "$room" -ge 3 ] || room=3
                  lead="${lead:0:$((room - 3))}..."
                else
                  n=13
                fi
                phase=paths
                ;;
            esac
            ;;
          paths)
            [ "$n" -gt 4 ] || break
            n=$((n - 1))
            ;;
        esac
      done
      echo "$out"
    }
    # The image venv's interpreter, checked; exit 5 with its tag when refused (a real run, and `run.sh image`).
    job_python_gate() {
      # The job interpreter: the image venv's own python, which holds torch and the rest of the image's packages; the
      # image interpreter above is its pyvenv.cfg base, a bare CPython on the node. Held to
      # image_py's rules before anything runs it: session_venv is its own realpath, outside $HOME and the bundle;
      # pyvenv.cfg's base passes venv_base, is the verified image interpreter and reports pyvenv.cfg's version;
      # bin/python resolves to the verified image interpreter or is a byte-identical copy inside the venv; and the
      # path's owners pass the same check image_py's did (recorded_problem, or owner_problem when resolved, or
      # image_owner_problem held to the image interpreter's non-root owner).
      # The venv dir and every dir above it are looked at with lstat: a symlink anywhere refuses, the venv's own included.
      job_py="$session_venv/bin/python" why="" job_tag="" sv_link="" link_lead="" venv_label=""
      if [[ $session_venv == /* ]]; then
        sv_p="$session_venv"
        while [ "$sv_p" != / ] && [ -n "$sv_p" ]; do
          [ -L "$sv_p" ] && sv_link="$sv_p"
          sv_p="${sv_p%/*}"
        done
      fi
      if [ -n "$sv_link" ]; then
        why="image.toml's session_venv '$session_venv': $sv_link is a symlink" job_tag=job-python-place
      elif [[ $session_venv != /* ]] || [ "$(realpath -m -- "$session_venv")" != "$session_venv" ]; then
        why="image.toml's session_venv '$session_venv' is not an absolute path that is its own realpath"
        job_tag=job-python-place
      elif [[ $session_venv == "$home_real" || $session_venv == "$home_real"/* || $session_venv == "$here" ||
              $session_venv == "$here"/* ]]; then
        why="session_venv is under HOME or the bundle, not the image" job_tag=job-python-place
      elif ! job_real="$(realpath -e -- "$job_py" 2>/dev/null)" || [ ! -x "$job_real" ]; then
        why="missing" job_tag=job-python-missing
      elif venv_job_problem "$session_venv" "$job_real" "$real_image"; [ -n "$jv_tag" ]; then
        why="${jv_why:-not the image interpreter nor a copy of it in the venv}" job_tag="$jv_tag" link_lead="$jv_why"
      elif [ "$image_source" = recorded ] && ! single_uid_ns; then
        why="$(recorded_problem "$job_py" "$session_venv")" job_tag=job-python-place
      elif single_uid_ns; then
        # a testbed run: only this user's uid is mapped, and the venv is on this user's rw tmpfs. Its paths may be this
        # user's and writable by it; bin/python was held to the verified image interpreter above (venv_job_problem).
        # A recorded image takes this branch too (a testbed launch): recorded_problem wants a root-owned sticky /tmp, which
        # no path of this namespace can be, so a pinned interpreter refused the venv the resolved one admits.
        if [[ $job_real == "$session_venv"/* ]]; then
          why="$(userns_venv_problem "$job_real" "$session_venv")"
        else
          why="$(userns_venv_problem "$job_real")"
        fi
        [ -n "$why" ] || why="$(userns_venv_problem "$session_venv/bin" "$session_venv")"
        job_tag=job-python-place
        [ -n "$why" ] || venv_label="userns-single-uid (heuristic: any process of this user can change it)"
      elif [ -n "$img_uid" ]; then
        # The image interpreter has a non-root owner (image_owner_problem): the venv's paths may have that owner and no
        # other, under the same floor as below.
        if [[ $job_real == "$session_venv"/* ]]; then
          image_owner_problem "$job_real" "$session_venv" "$img_uid"
        else
          image_owner_problem "$job_real" "" "$img_uid"
        fi
        why="$io_why"
        [ -n "$why" ] || { image_owner_problem "$session_venv/bin" "$session_venv" "$img_uid"; why="$io_why"; }
        job_tag=job-python-place
      else
        # session_venv is the floor: it and everything below it are root's and not writable by this user; only a
        # strict ancestor (/tmp on the node) may be the sticky root-owned dir sticky_ok admits.
        if [[ $job_real == "$session_venv"/* ]]; then
          why="$(owner_problem "$job_real" "$session_venv")"
        else
          why="$(owner_problem "$job_real")"
        fi
        [ -n "$why" ] || why="$(owner_problem "$session_venv/bin" "$session_venv")"
        job_tag=job-python-place
      fi
      if [ -n "$why" ]; then
        case "$job_tag" in
          job-python-missing) echo "run: image venv interpreter $job_py: $why (refuse:job-python-missing)" >&2; builtin exit 5 ;;
          job-python-link) link_line "$job_real" "$real_image" "$session_venv" "$link_lead" >&2; builtin exit 5 ;;
          *) echo "run: image venv interpreter $job_py: $why (refuse:job-python-place)" >&2; builtin exit 5 ;;
        esac
      fi
      echo "run: image venv interpreter $job_py ($job_real)${venv_label:+, $venv_label}"
    }
    # The refusal tag for a why the checks above printed. An owner refusal names the unmapped overflowuid when the
    # node's owner is that uid (inside a user namespace, at or below $HOME, or writable: ovf_ok refused it). A
    # non-root owner refused only by image.toml's pins is image-owner-pin or image-sha256 (image_owner_problem,
    # owner_pins).
    image_tag() {
      local why="$1" p u ovf_raw
      case "$why" in
        *" is not root-owned (uid "*"): image.toml owner_uid is "*) echo image-owner-pin; return ;;
        *" not in accepted_sha256 (owner uid "*) echo image-sha256; return ;;
        "not an absolute path") echo image-relative; return ;;
        missing|*": missing"|*": cannot stat") echo image-missing; return ;;
        "under "*) echo image-under-home; return ;;
        "not an ELF binary") echo image-not-elf; return ;;
        "reports Python "*) echo image-version; return ;;
        *"more than 40 symlinks"|*": unreadable link"|*" is a symlink") echo image-symlinks; return ;;
        *" is writable by"*|*" is group- or other-writable"|*" is other-writable") echo image-writable; return ;;
        *" is not root-owned"|*" is not root-owned (uid "*|*" is owned by uid "*)
          p="${why%% is not root-owned*}" p="${p% is owned by uid *}"
          u="$(stat -c %u -- "$p" 2>/dev/null)" || u=""
          ovf_raw="$(cat /proc/sys/kernel/overflowuid 2>/dev/null)" || ovf_raw=""
          if [ -n "$u" ] && [ "$u" = "$ovf_raw" ]; then echo image-overflowuid; else echo image-owner; fi
          return ;;
      esac
      echo image-other
    }
    if [ -n "$image_py" ]; then
      # A recorded path is the only one tried.
      image_source=recorded
      why=""
      [[ $image_py == /* ]] || why="not an absolute path"
      [ -n "$why" ] || real_image="$(realpath -e -- "$image_py" 2>/dev/null)" || why="missing"
      [ -n "$why" ] || why="$(recorded_problem "$image_py")"
      [ -n "$why" ] || why="$(image_problem "$image_py" "$real_image")"
      if [ -n "$why" ]; then
        echo "run: image interpreter $image_py: $why (refuse:$(image_tag "$why"))" >&2
        builtin exit 5
      fi
    else
      # No path recorded yet: the session venv's base first, then image.toml's candidates in order;
      # the first that passes is used and logged to the encrypted run record (trust on first use).
      image_source=resolved
      tried=() tag="" first_why=""
      venv_try=""
      if [ -n "$session_venv" ] && [ -f "$session_venv/pyvenv.cfg" ]; then
        venv_base "$session_venv"
        if [ -z "$vb_kind" ]; then
          tried+=("$vb_path") venv_try="$vb_path"
        else
          echo "run: image interpreter candidate (session_venv's base): $vb_why" >&2
        fi
      fi
      tried+=("${candidates[@]}")
      for cand in "${tried[@]}"; do
        # Resolved once; ownership before anything is executed (image_problem runs it for its version).
        why="" cand_real="" io_uid="" io_sha="" io_label=""
        [[ $cand == /* ]] || why="not an absolute path"
        [ -n "$why" ] || cand_real="$(realpath -e -- "$cand" 2>/dev/null)" || why="missing"
        if [ -z "$why" ]; then image_owner_problem "$cand_real"; why="$io_why"; fi
        # A non-root owner the rule admitted: the binary's sha256 against image.toml's pins, still before it runs.
        if [ -z "$why" ] && [ -n "$io_uid" ]; then owner_pins "$cand_real" "$io_uid"; why="$pin_why"; fi
        # The venv's base, owner-checked, reports pyvenv.cfg's version before image_problem runs it for the series.
        if [ -z "$why" ] && [ "$cand" = "$venv_try" ] && [ -n "$vb_has_ver" ]; then
          why="$(base_version_problem "$cand_real" "$vb_ver")"
        fi
        [ -n "$why" ] || why="$(image_problem "$cand" "$cand_real")"
        if [ -z "$why" ]; then
          image_py="$cand" real_image="$cand_real" img_uid="$io_uid" img_sha="$io_sha" img_label="$io_label"
          break
        fi
        echo "run: image interpreter candidate $cand: $why" >&2
        # The reason given is the first candidate that exists: a missing one says nothing about the image.
        [ -n "$tag" ] || [ "$why" = missing ] || { tag="$(image_tag "$why")"; first_why="$cand: $why"; }
      done
      if [ -z "$image_py" ]; then
        echo "run: no image interpreter candidate matches Python $image_ver (image.toml candidates)" \
          "${first_why:+first refused $first_why }(refuse:${tag:-image-none})" >&2
        builtin exit 5
      fi
    fi
    # A resolved candidate runs as its checked realpath: a symlink named as the candidate could be
    # retargeted after the checks. A recorded path is reviewed and committed and runs as written (a
    # venv's python is a symlink whose realpath would lose the venv). The name stays in the record,
    # so a resume via another name exits 9.
    image_name="$image_py"
    [ "$image_source" = resolved ] && image_py="$real_image"
    image_full="$("$image_py" -I -S -B -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')"
    echo "run: image interpreter $image_name ($real_image), Python $image_full, $image_source"
    # A non-root owner admitted (resolved only; a recorded path keeps recorded_problem's rule): its label, owner and
    # hash go to the run record next to the interpreter line, and a resume on another owner or hash exits 9.
    if [ -n "$img_uid" ]; then
      pin_note="" img_note="heuristic: a non-root owner can change it"
      case "$img_label" in pinned|self-ro-pinned) ;; *) pin_note="$(pin_hint "$img_uid" "$real_image")" ;; esac
      case "$img_label" in
        self-ro*) img_note="heuristic: immutable from inside this mount namespace; the host's platform staff can change it" ;;
      esac
      echo "run: image-owner: $img_label uid=$img_uid sha256=$img_sha ($img_note)" \
        "${pin_note/#, pins that accept it/to pin it, commit}"
    fi
    readonly image_py image_name image_ver real_image image_full image_source img_uid img_sha img_label
    # The binary's sha256 for the stages' run record (lora.check_image): a resume from the hub on a new node, where
    # crypto.py image-check has no local log to read, is held to it. Read, never executed.
    image_sha256="${img_sha:-$(file_sha256 "$real_image")}"
    if [ -z "$image_sha256" ]; then
      echo "run: image interpreter $real_image: sha256 could not be read (refuse:image-other)" >&2
      builtin exit 5
    fi
    readonly image_sha256
    if [ "$stage" = image ]; then
      # The preflight's view: the same interpreter and image venv checks, refusing with the same line and exit, and
      # nothing else. No bundle check (launch.py's came first), no key, no record, no stage.
      job_python_gate
      echo "run: image checks passed; nothing else ran"
      builtin exit 0
    fi
    # Exit 3 for a bundle that differs from BUNDLE.json or holds key material, 8 for a placeholder
    # or malformed keys/recipient.txt: a real run never starts without the operator recipient.
    gate_rc=0
    "$image_py" -I -S -B "$here/gate.py" verify-bundle || gate_rc=$?
    case "$gate_rc" in
      0) ;;
      8) echo "run: keys/recipient.txt refused (refuse:bundle-recipient)" >&2; builtin exit 8 ;;
      *) echo "run: bundle refused by gate.py verify-bundle (refuse:bundle-mismatch)" >&2; builtin exit 3 ;;
    esac
  elif [[ -e $here/BUNDLE.json || -L $here/BUNDLE.json ]]; then
    gate_rc=0
    "${PYTHON:-python3}" -I -S -B "$here/gate.py" verify-bundle || gate_rc=$?
    case "$gate_rc" in
      0) ;;
      8) echo "run: keys/recipient.txt refused (refuse:bundle-recipient)" >&2; builtin exit 8 ;;
      *) echo "run: bundle refused by gate.py verify-bundle (refuse:bundle-mismatch)" >&2; builtin exit 3 ;;
    esac
  else
    echo "run: dry run of an uncut checkout (no BUNDLE.json); bundle not verified" >&2
  fi

  if [ "$dry" = 1 ] && [ -z "${CLARA_OUT:-}" ]; then
    # Fresh state every time, so the drill always exercises a full run and a resume.
    root="$(mktemp -d "${TMPDIR:-/tmp}/clara-dry.XXXXXX")"
    mkdir -p "$root/home"
    export CLARA_OUT="$root/out" CLARA_TMP="$root/tmp" HF_HOME="$root/hf" CLARA_VENV="$root/venv" \
      PIP_CACHE_DIR="$root/pip" TRITON_CACHE_DIR="$root/triton" CLARA_SYNC_ROOT="${CLARA_SYNC_ROOT:-$root/home}"
    export BELLA_JOB="${BELLA_JOB:-dry-${root##*.}}"
  fi
  # A real run uses the venv session_setup.sh built under BELLA_VENV_ROOT/clara-<uid>, never an inherited path.
  [ "$dry" = 1 ] || unset CLARA_VENV PYLIB
  env_rc=0
  # shellcheck source=/dev/null
  source "$here/env.sh" || env_rc=$?
  # 5: env.sh refused the session venv's dir (its own line says why).
  [ "$env_rc" != 5 ] || { echo "run: the session venv's dir is not this user's own (refuse:venv-place)" >&2; builtin exit 5; }
  [ "$env_rc" = 0 ] || { echo "run: env.sh refused a cache path (refuse:env-paths)" >&2; builtin exit 1; }
  # Only run.sh's and env.sh's own functions: one defined anywhere else could stand in for a builtin.
  own=" usage main userns_overflow_uid above_trust_root ovf_ok sticky_ok ro_mount self_ro_ok single_uid_ns userns_venv_problem image_problem image_tag owner_problem image_owner_problem file_sha256 pin_hint owner_pins job_python_gate node_problem chain_problem recorded_problem venv_base base_version_problem venv_job_problem venv_cfg candidate_matched cap_path link_line _bella_env_clean _bella_gpu_env _clara_synced_reason _clara_check_paths _clara_venv_place "
  while read -r _ _ fn; do
    case "$own" in
      *" $fn "*) ;;
      *) echo "run: refusing: function $fn defined outside run.sh and env.sh (refuse:env-function)" >&2
        builtin exit 3 ;;
    esac
  done < <(declare -F)

  if [ "$dry" = 1 ]; then
    export BELLA_DRY_RUN=1
    py="${PYTHON:-python3}"
  else
    unset BELLA_DRY_RUN
    # Inherited interpreter settings would load code into every process below, and they hold the job key.
    unset PYTHONPATH PYTHONSTARTUP PYTHONUSERBASE PYTHONHOME PYTHONINSPECT PYTHONEXECUTABLE PYTHONBREAKPOINT \
      PYTHONPLATLIBDIR
    export PYTHONNOUSERSITE=1
    if [ -n "${BELLA_RECIPIENT_FILE:-}" ]; then
      echo "run: BELLA_RECIPIENT_FILE is for dry runs and tests; a real run encrypts to keys/recipient.txt" \
        "(refuse:recipient-file)" >&2
      builtin exit 8
    fi
    py="$CLARA_VENV/bin/python"
    [ -x "$py" ] || { echo "run: no session venv at $CLARA_VENV; run session_setup.sh (refuse:venv-missing)" >&2
      builtin exit 5; }
    # A script in its place would answer for the gate and node_check: insist on a real 3.11 binary.
    real_py="$(realpath -e -- "$py")" ||
      { echo "run: $py does not resolve (refuse:venv-missing)" >&2; builtin exit 5; }
    magic="$(head -c 4 -- "$real_py" | od -An -tx1 | tr -d ' \n')"
    if [ "$magic" != 7f454c46 ]; then
      echo "run: $py resolves to $real_py, not an ELF interpreter (refuse:venv-not-elf)" >&2
      builtin exit 5
    fi
    ver="$("$py" -I -S -B -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null)" || ver=""
    case "$ver" in
      3.11.*) ;;
      *) echo "run: $py reports Python '$ver', need 3.11.x (refuse:venv-version)" >&2; builtin exit 5 ;;
    esac
  fi

  if [ "$dry" = 1 ] && [ -z "${BELLA_RECIPIENT_FILE:-}" ]; then
    # Here, not at dry-keys below: the filters' watchdog seals with the environment they start with.
    export BELLA_RECIPIENT_FILE="$CLARA_OUT/../dry-recipient.txt" dry_keys=1
  fi
  # The filters ignore SIGTERM/SIGINT/SIGHUP and end at EOF, so a signal to the process group never
  # leaves a stage writing into a closed pipe while it checkpoints. With --supervise, a filter whose reader is gone
  # (a SIGKILLed kernel: no supervisor left) sends the group SIGTERM, so the run checkpoints, seals and wipes as on a
  # stop; its watchdog, outside the group, SIGKILLs the group 90 s on and seals and wipes in the trap's place
  # (redact.py).
  exec > >("$py" -I -S -B -u "$here/redact.py" --supervise) 2> >("$py" -I -S -B -u "$here/redact.py" --supervise >&2)

  if [ "$dry" = 0 ]; then
    # Before this interpreter loads anything from its site-packages, and by the image's own
    # interpreter: a replaced venv interpreter would vouch for itself.
    "$image_py" -I -S -B "$here/gate.py" verify-site "$PYLIB" ||
      { echo "run: gate.py verify-site refused the session venv (refuse:venv-integrity)" >&2; builtin exit 5; }
  fi
  # One run of a job at a time, before anything is decrypted, written or staged, and before the EXIT trap (whose seal
  # and wipe must never touch a live run's dirs). A kernel SIGKILL leaves this script running as an orphan; a relaunch
  # then refuses here with the live group's number (runlock.py). The fd stays open in this shell and every process it
  # starts, so the lock goes only with the last of them; a lock file whose holder died blocks nothing.
  lock_rc=0
  run_lock="$("$py" "$here/crypto.py" run-lock --prepare)" || lock_rc=$?
  # 8: crypto.py printed the reason, (refuse:run-lock) or (refuse:job-live) naming the live process group.
  [ "$lock_rc" = 0 ] || builtin exit 8
  exec {run_lock_fd}<>"$run_lock"
  "$py" "$here/crypto.py" run-lock --fd "$run_lock_fd" --pid "$$" || lock_rc=$?
  # 8: (refuse:job-live) or (refuse:run-lock), printed by crypto.py run-lock; nothing has run.
  [ "$lock_rc" = 0 ] || builtin exit 8
  if [ -n "${dry_keys:-}" ]; then
    "$py" "$here/crypto.py" dry-keys --recipient-out "$BELLA_RECIPIENT_FILE"
  fi

  child="" receipt_open="" reader_gone="" stopped=""
  receipt_job=()
  forward() {
    if [ -n "$child" ]; then kill -"$1" "$child" 2>/dev/null || true; fi
  }
  cleanup() {
    local rc=$?
    trap - EXIT
    # Never seal or wipe under a stage that is still running.
    if [ -n "$child" ] && kill -0 "$child" 2>/dev/null; then
      kill -TERM "$child" 2>/dev/null || true
      wait "$child" 2>/dev/null || true
    fi
    note_reader_gone
    # The reason first, so the receipt's exit and pack.py's index come after it in the record.
    if [ -n "$reader_gone" ] && [ -d "$CLARA_OUT" ] && "$py" "$here/crypto.py" check >/dev/null 2>&1; then
      log "reader gone: kernel died; run stopped with exit $rc, checkpointed, sealed and wiped by run.sh" || true
    fi
    # The receipt first, so pack.py's index covers it. A failed seal never replaces a failing job's code: it is
    # logged, and only a job that succeeded (0) turns into 11 when its receipt is refused.
    if [ -n "${receipt_open:-}" ]; then
      seal_rc=0
      seal_why=()
      [ -n "$reader_gone" ] && seal_why=(--reason reader-gone)
      "$py" "$here/launch_receipt.py" seal --exit "$rc" "${seal_why[@]}" --out "$CLARA_OUT" "${receipt_job[@]}" ||
        seal_rc=$?
      if [ "$seal_rc" != 0 ]; then
        echo "run: launch receipt not sealed (exit $seal_rc); job exit $rc kept" >&2
        if [ "$rc" = 0 ] && [ "$seal_rc" = 11 ]; then
          rc=11
          echo "run: exit 11: the launch receipt would hold a secret (refuse:receipt-seal)" >&2
        fi
      fi
    fi
    if [ -d "$CLARA_OUT" ] && "$py" "$here/crypto.py" check >/dev/null 2>&1; then
      "$py" "$here/pack.py" seal --out "$CLARA_OUT" || echo "run: sealing $CLARA_OUT failed" >&2
    fi
    "$py" "$here/crypto.py" wipe-job || echo "run: wipe of the job's tmpfs dir failed; remove it by hand" >&2
    if ! "$py" "$here/preflight.py" --live >/dev/null; then
      echo "run: preflight fails after the run; do not push" >&2
      # Over a clean exit and over 75: "rerun to continue" must never hide a push hazard.
      case "$rc" in 0|75) rc=6; echo "run: exit 6: preflight fails after the run (refuse:preflight-after)" >&2 ;; esac
    fi
    # The unpacked bundle stays, also after a finished epoch: it is public code on local disk, outside the synced home,
    # every launch re-verifies it against BUNDLE.json, and the Stop steps run crypto.py and preflight.py from it (F12).
    # the testbed guide's last Stop step removes it once the job is finished.
    builtin exit "$rc"
  }
  READER_GONE_LINE="reader gone: kernel died; the stage checkpoints at its next step boundary, then the run seals, wipes the job key and exits (at most 90 s, then SIGKILL)"
  # Whether a stop came from a filter whose reader died (redact.py's watchdog answers for this pid): the line goes to
  # whatever still reads stderr, the reason to the record (cleanup).
  note_reader_gone() {
    if [ -z "$reader_gone" ] && "$py" -I -S -B "$here/redact.py" --reader-gone "$$"; then
      reader_gone=1
      echo "run: $READER_GONE_LINE (refuse:reader-gone)" >&2
    fi
  }
  trap cleanup EXIT
  # stopped: run_child's wait was cut short by a stop, not ended by the stage (run_child).
  trap 'stopped=1; forward TERM; note_reader_gone' TERM HUP
  trap 'stopped=1; forward INT' INT

  log() {
    # One tab per line, after the timestamp: pack.py unpack refuses any other shape.
    printf '%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${*//$'\t'/ }" | "$py" "$here/crypto.py" append "$CLARA_OUT/commands.log.age"
  }

  # Runs a stage in the background and waits until it has exited, so a signal to this script
  # reaches the stage and it gets to write its checkpoint before we seal and wipe.
  run_child() {
    local rc=0
    if [ -n "$reader_gone" ]; then
      echo "run: ${1##*/} not started: $READER_GONE_LINE (refuse:reader-gone)" >&2
      builtin exit 143
    fi
    "$@" &
    child=$!
    # A stop cuts `wait` short with 128+signal and runs its trap. A stage that exits while the trap runs (its
    # reader-gone probe is a python start) is reaped there, so `kill -0` cannot tell an interrupted wait from the
    # stage's end: HUP was logged and sealed as 129, and TERM as 143 whatever the stage returned. Wait again after
    # every stop; bash keeps a reaped child's status for the next `wait` on its pid.
    while :; do
      stopped="" rc=0
      wait "$child" || rc=$?
      [ -n "$stopped" ] || break
    done
    child=""
    # Nothing runs after a reader-gone stop, also not the dry drill's rerun: the EXIT trap seals and wipes.
    [ -z "$reader_gone" ] || builtin exit "$rc"
    return "$rc"
  }

  "$py" "$here/crypto.py" check || { echo "run: crypto.py check refused the keys (refuse:keys)" >&2; builtin exit 8; }
  if [ "$dry" = 0 ]; then
    # A resume runs on the interpreter its job started on, or not at all (exit 9).
    # 9: another interpreter than the record names; 10: earlier state here but no record (fail closed).
    image_rc=0
    "$py" "$here/crypto.py" image-check "$CLARA_OUT/commands.log.age" "$image_name" "$real_image" "$image_full" ||
      image_rc=$?
    case "$image_rc" in
      0) ;;
      10) echo "run: earlier state but no run record names the image interpreter (refuse:resume-no-record)" >&2
        builtin exit 10 ;;
      *) echo "run: a resume on another image interpreter than the record names (refuse:resume-image)" >&2
        builtin exit 9 ;;
    esac
    # A non-root image owner: the record's owner and hash for this job, if it names any, must be this run's (exit 9).
    # Before this run's own lines go to the record.
    if [ -n "$img_uid" ]; then
      owner_rc=0
      "$py" "$here/tools/verify_image.py" owner-resume "$CLARA_OUT/commands.log.age" "$img_uid" "$img_sha" ||
        owner_rc=$?
      [ "$owner_rc" = 0 ] || { echo "run: a resume on another image owner or interpreter sha256 than the record" \
        "names (refuse:resume-image-owner)" >&2; builtin exit 9; }
    fi
    log "image interpreter $image_name realpath $real_image python $image_full $image_source"
    [ -z "$img_uid" ] || log "image-owner: $img_label uid=$img_uid sha256=$img_sha"
    # The launch receipt (launch_receipt.py), sealed in cleanup: a run that cannot record its provenance does not run.
    receipt_rc=0
    # --config and --hub as lora gets them: the record and hub location are lora's (launch_receipt.job_run).
    receipt_job=("${lora_config[@]}")
    [ -n "$hub" ] && receipt_job+=(--hub "$hub")
    "$py" "$here/launch_receipt.py" open --image "$image_name" --realpath "$real_image" --version "$image_full" \
      --source "$image_source" --out "$CLARA_OUT" "${receipt_job[@]}" || receipt_rc=$?
    # 11 is only the secret refusal. 8 is a key or crypto fault (receipt-keys). Any other non-zero is still 11,
    # with that code in the line, so it is not reported as a secret.
    case "$receipt_rc" in
      0) ;;
      8) echo "run: launch receipt not opened: the job keys did not load (exit $receipt_rc) (refuse:receipt-keys)" >&2
        builtin exit 8 ;;
      11) echo "run: launch receipt not opened: it would hold a secret (exit $receipt_rc) (refuse:receipt)" >&2
        builtin exit 11 ;;
      *) echo "run: launch receipt not opened (exit $receipt_rc) (refuse:receipt)" >&2
        builtin exit 11 ;;
    esac
    receipt_open=1
    # The tmpfs job dir: node_check writes import-pins.json there (names, versions, labels; no hashes) and the
    # seal copies the unpinned and trust-on-first-use entries into the receipt. Wiped with the dir.
    export BELLA_IMPORT_PINS="${BELLA_SHM_ROOT:-/dev/shm}/clara-$BELLA_JOB"
    # The receipt's seal arguments, for the output filters' watchdog: after a reader-gone deadline SIGKILL it closes
    # the receipt in cleanup's place, before pack.py's index (redact.final_seal). A file in the job dir, never an argv.
    if [ -d "$BELLA_IMPORT_PINS" ] && [ ! -L "$BELLA_IMPORT_PINS" ] && [ -O "$BELLA_IMPORT_PINS" ]; then
      (umask 077 && printf '%s\0' --out "$CLARA_OUT" "${receipt_job[@]}" >"$BELLA_IMPORT_PINS/receipt.args") ||
        echo "run: receipt arguments not recorded for the watchdog; a reader-gone kill leaves the receipt open" >&2
    else
      echo "run: no job dir for the receipt arguments; a reader-gone kill leaves the receipt open" >&2
    fi
    # Here, after the image interpreter's record and the receipt's open and before the gate: a refused job
    # interpreter still leaves the run record a resume is held to (exit 9/10) and a sealed receipt.
    job_python_gate
    [ -z "$venv_label" ] || log "image venv: $venv_label"
    readonly job_py
  fi
  if [ -n "${BELLA_HF_TOKEN_FD:-}" ] && { [[ ! $BELLA_HF_TOKEN_FD =~ ^[123456789][0123456789]*$ ]] ||
      [ "$BELLA_HF_TOKEN_FD" -lt 3 ] || [ ! -p "/dev/fd/$BELLA_HF_TOKEN_FD" ]; }; then
    echo "run: BELLA_HF_TOKEN_FD does not name an open pipe; start runs through launch.py (refuse:token-fd)" >&2
    builtin exit 8
  fi

  assistant_args=(--log "$CLARA_OUT/commands.log.age")
  [ "$confirmed" = 1 ] && assistant_args+=(--assistant-disabled-confirmed)
  [ "$dry" = 1 ] && assistant_args+=(--dry-run)
  "$py" "$here/assistant.py" "${assistant_args[@]}" ||
    { echo "run: assistant check refused (refuse:assistant)" >&2; builtin exit 4; }

  if [ "$dry" = 0 ]; then
    code_sha="$("$py" -I -S -B "$here/gate.py" hash)"
    # pack.py unpack accepts a pass line only directly after its own start line, and no failure.
    log "contract suite started, code sha256 $code_sha"
    gate_rc=0
    "$py" -I -B "$here/gate.py" run || gate_rc=$?
    if [ "$gate_rc" != 0 ]; then
      log "contract suite failed (exit $gate_rc), code sha256 $code_sha"
      echo "run: contract suite failed; refusing to run (refuse:contract-suite)" >&2
      builtin exit 3
    fi
    log "contract suite passed, code sha256 $code_sha"
  fi

  node_args=()
  [ "$dry" = 1 ] && node_args=(--dry-run)
  if [ "$dry" = 0 ]; then
    # The verdict comes from the image venv's interpreter (job_py, checked above: it holds torch, its base does not);
    # the session venv's run below only records. The tag is node_check's.
    "$job_py" -I -B "$here/node_check.py" --target "$PYLIB" --no-record || builtin exit 5
  fi
  "$py" "$here/node_check.py" "${node_args[@]}" || builtin exit 5
  "$py" "$here/preflight.py" --live ||
    { echo "run: preflight --live refused the synced home (refuse:preflight)" >&2; builtin exit 6; }

  dry_flag=() lora_pace=()
  [ "$dry" = 1 ] && dry_flag=(--dry-run) && lora_pace=(--throttle 0.25)
  lora_extra=()

  stage_argv() {
    case "$1" in
      bench) argv=("$py" "$here/bench.py" "${dry_flag[@]}") ;;
      lora)
        argv=("$py" "$here/lora_smoke.py" "${dry_flag[@]}" "${lora_pace[@]}" --max-minutes "$max_minutes"
          --resume-from "$resume_from")
        [ -n "$hub" ] && argv+=(--hub "$hub")
        argv+=("${lora_extra[@]}")
        argv+=("${lora_config[@]}" "${dry_steps[@]}") ;;
      report) argv=("$py" "$here/report.py" "${dry_flag[@]}") ;;
    esac
  }

  run_stage() {
    local name="$1" marker="$CLARA_OUT/state/$1.done.age" cmd rc=0
    if [ -f "$marker" ] && [ "$force" = 0 ]; then
      echo "run: $name already done, skipping"
      return 0
    fi
    local argv=()
    stage_argv "$name"
    # The tag is launch.py check-job's.
    "$py" "$here/launch.py" check-job "${argv[1]}" || builtin exit 7
    cmd="${argv[*]}"
    # Only lora talks to the checkpoint store: it alone runs under crypto.py job, which reads the
    # HF token pipe once and closes it. The token is never in an argv or an exec'd environment.
    if [ "$name" = lora ] && [ -n "${BELLA_HF_TOKEN_FD:-}" ]; then
      argv=("${argv[0]}" "$here/crypto.py" job "${argv[@]:1}")
    fi
    echo "run: $name"
    # A dry run names no image interpreter: nothing inherited stands in for run.sh's.
    unset BELLA_IMAGE_NAME BELLA_IMAGE_REALPATH BELLA_IMAGE_VERSION BELLA_IMAGE_SHA256
    if [ "$dry" = 0 ]; then
      BELLA_STAGE_TOKEN="$("$py" -I -B "$here/gate.py" issue-token)"
      export BELLA_STAGE_TOKEN
      # The stage's run record pins the image interpreter (lora.check_image). The stages only: never in _bella_keep.
      export BELLA_IMAGE_NAME="$image_name" BELLA_IMAGE_REALPATH="$real_image" BELLA_IMAGE_VERSION="$image_full" \
        BELLA_IMAGE_SHA256="$image_sha256"
    fi
    run_child "${argv[@]}" || rc=$?
    unset BELLA_STAGE_TOKEN BELLA_IMAGE_NAME BELLA_IMAGE_REALPATH BELLA_IMAGE_VERSION BELLA_IMAGE_SHA256
    log "$name $cmd exit=$rc"
    if [ "$rc" = 0 ]; then
      mkdir -p "$CLARA_OUT/state"
      printf '%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$cmd" | "$py" "$here/crypto.py" put "$marker"
    elif [ "$rc" = 75 ]; then
      echo "run: $name finished a ${max_minutes}-min chunk; rerun the same command to continue"
    else
      echo "run: $name exited $rc; rerun to resume" >&2
    fi
    return "$rc"
  }

  run_all() {
    local s
    for s in bench lora report; do
      run_stage "$s" || return $?
    done
  }

  echo "run: stage $stage, job ${BELLA_JOB}, dry run $dry"
  if [ "$stage" != all ]; then
    run_stage "$stage"
  elif [ "$dry" = 1 ]; then
    lora_extra=(--kill-at-step 6)
    rc=0
    run_all || rc=$?
    [ "$rc" = 143 ] ||
      { echo "run: dry run expected lora to stop at step 6, got exit $rc (refuse:dry-drill)" >&2; builtin exit 1; }
    echo "run: lora stopped mid-run (simulated session kill); rerunning all"
    lora_extra=()
    run_all
  else
    run_all
  fi
  echo "run: $stage finished"
}

# Variables a real run keeps; everything else it inherited is dropped by the re-exec below. The
# key-entry variables, the number of the HF token pipe and the name of the variable the job reads
# the token from (never the token: the re-exec's argv is readable in /proc), the job, where tmpfs
# is (crypto.py refuses a root that is not tmpfs), version strings node_check records, the Jupyter
# paths assistant.py reads, BELLA_RECIPIENT_FILE so that main refuses it by name (exit 8), and
# the GPU variables _bella_gpu_env checks: the device lists, so the job never sees other sessions'
# GPUs, and LD_LIBRARY_PATH, carried as BELLA_LD_LIBRARY_PATH so no process loads from it unchecked.
# launch.py reads this list.
_bella_keep=(LANG TERM BELLA_JOB BELLA_AGE_KEY BELLA_AGE_KEYFILE BELLA_HF_TOKEN_FD CLARA_HF_TOKEN_ENV BELLA_SHM_ROOT BELLA_VENV_ROOT
  CUDA_VERSION SLURM_JOB_ID JUPYTER_CONFIG_DIR JUPYTER_CONFIG_PATH JUPYTER_DATA_DIR JUPYTER_PATH
  BELLA_RECIPIENT_FILE CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES BELLA_LD_LIBRARY_PATH)
# What launch.py adds on a dry run: the interpreter and where a drill writes. Plain values, never a
# function or a loader setting; a hand-started dry run keeps everything it inherited.
# shellcheck disable=SC2034
_bella_dry_keep=(PYTHON CLARA_OUT CLARA_TMP CLARA_SYNC_ROOT HF_HOME TMPDIR CLARA_SEED)
# The only dirs LD_LIBRARY_PATH may name, compared after realpath: the driver and CUDA libraries.
_bella_gpu_libs=(/usr/local/nvidia/lib /usr/local/nvidia/lib64 /usr/local/cuda/lib64 /usr/local/cuda/compat
  /usr/lib/x86_64-linux-gnu)
_bella_path=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

# After the re-exec: true only if every exported name is one the re-exec passes and PATH is the fixed
# one. Called only once the expansion-only test below has shown no function was imported, so the
# builtins here are the real ones.
_bella_env_clean() {
  for _bella_v in $(compgen -e); do
    case " HOME PATH PWD OLDPWD SHLVL _ LC_ALL BELLA_ENV_CLEAN ${_bella_keep[*]} " in
      *" $_bella_v "*) ;;
      *) echo "run: refusing: $_bella_v inherited past the clean re-exec (refuse:env-inherited)" >&2; return 1 ;;
    esac
  done
  [ "$PATH" = "$_bella_path" ] && [ "$LC_ALL" = C ]
}

# Clean shell only. Device lists must be GPU indices or UUIDs, matched as whole values (read stops
# at a newline, so it is never used on them); every LD_LIBRARY_PATH entry must resolve to a listed
# dir or /usr/local/cuda-12*/{lib64,compat}; LD_LIBRARY_PATH is then restored, resolved.
_bella_gpu_env() {
  local var dir real ok allowed=() entries=() resolved=()
  local hex='[0123456789abcdefABCDEF]' dec='[0123456789]'
  local uuid="$hex{8}-$hex{4}-$hex{4}-$hex{4}-$hex{12}"
  local item="($dec+|all|none|void|GPU-$uuid|MIG-$uuid|MIG-GPU-$uuid/$dec+/$dec+)"
  local devices="^$item(,$item)*\$"
  for var in CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES; do
    [[ -v $var ]] || continue
    if [ -z "${!var}" ]; then
      unset "$var"
      continue
    fi
    if [[ ${!var} == *[[:cntrl:]]* || ! ${!var} =~ $devices ]]; then
      echo "run: refusing: $var is not a list of GPU indices, UUIDs, all, none or void (refuse:gpu-env)" >&2
      return 1
    fi
    export "$var=${!var}"
  done
  [[ -v BELLA_LD_LIBRARY_PATH ]] || return 0
  if [ -z "$BELLA_LD_LIBRARY_PATH" ]; then
    unset BELLA_LD_LIBRARY_PATH
    return 0
  fi
  if [[ $BELLA_LD_LIBRARY_PATH == *[[:cntrl:]]* ]]; then
    echo "run: refusing: LD_LIBRARY_PATH holds a control character (refuse:gpu-env)" >&2
    return 1
  fi
  for dir in "${_bella_gpu_libs[@]}" /usr/local/cuda-12*/lib64 /usr/local/cuda-12*/compat; do
    [[ $dir == /usr/local/cuda-12* && ! $dir =~ ^/usr/local/cuda-12[.0123456789]*/(lib64|compat)$ ]] && continue
    allowed+=("$(realpath -m -- "$dir")")
  done
  IFS=: read -r -a entries <<< "$BELLA_LD_LIBRARY_PATH:"
  for dir in "${entries[@]}"; do
    ok=0 real=""
    if [ -n "$dir" ] && [[ $dir == /* ]]; then
      real="$(realpath -m -- "$dir")"
      for var in "${allowed[@]}"; do
        [ "$real" = "$var" ] && ok=1
      done
    fi
    if [ "$ok" != 1 ]; then
      echo "run: refusing: LD_LIBRARY_PATH entry '$dir' is not a system GPU library dir (refuse:gpu-env)" >&2
      return 1
    fi
    resolved+=("$real")
  done
  # The resolved dirs, not the entries: a link checked here cannot be pointed elsewhere later.
  LD_LIBRARY_PATH="$(IFS=:; echo "${resolved[*]}")"
  export LD_LIBRARY_PATH
  unset BELLA_LD_LIBRARY_PATH
}

# A real run never trusts the environment it was started with: exported functions turn every
# `|| exit N` into a no-op, LD_* and PYTHON* load code into the processes below. So it re-executes
# itself once under env -i with the list above. Until then nothing but keywords, expansions and
# /usr/bin/env runs (a function name with a slash is never imported). BASH_ENV is sourced before the
# first line of any bash script; it is planted code, not an inherited setting (THREAT_MODEL.md).
# An imported function can stand in for any builtin, so this decides on expansions only.
{ _bella_env="$(< "/proc/$$/environ")"; } 2>/dev/null
if [[ " $* " == *" --dry-run "* ]]; then
  _bella_clean=0
  main "$@"
elif [[ -v LD_PRELOAD ]]; then
  /usr/bin/env -i /bin/sh -c 'echo "run: refusing: LD_PRELOAD is set; a real run never preloads a library (refuse:env-inherited)" >&2; exit 3'
elif [[ ${BELLA_ENV_CLEAN-} != 1 ]]; then
  [[ -v LD_LIBRARY_PATH ]] && BELLA_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"
  _bella_pass=("HOME=${HOME-}" "PATH=$_bella_path" LC_ALL=C BELLA_ENV_CLEAN=1)
  for _bella_v in "${_bella_keep[@]}"; do
    [[ -v $_bella_v ]] && _bella_pass+=("$_bella_v=${!_bella_v}")
  done
  # exec, so the pid the launcher signals is the run.sh that holds the forwarding trap (as a child,
  # this bash died on SIGTERM and the job ran on unsignalled). An imported exec or builtin function never gets here
  # from launch.py, which builds this environment from scratch (test_launch_env_is_exactly_the_keep_list); the inner run refuses BASH_FUNC_*.
  builtin exec /usr/bin/env -i "${_bella_pass[@]}" bash -- "${BASH_SOURCE[0]}" "$@"
  # Reached only when an imported function stood in for builtin or exec: refuse, by a path no function can name.
  /usr/bin/env -i /bin/sh -c 'echo "run: refusing: the clean re-exec did not happen (refuse:env-inherited)" >&2; exit 3'
elif [[ $_bella_env != *BASH_FUNC_* && -z ${!LD_*} && -z ${BASH_ENV+x} && -z ${ENV+x} ]] && _bella_env_clean; then
  _bella_clean=1
  # _bella_gpu_env prints its own tag on each refusal (refuse:gpu-env).
  _bella_gpu_env || builtin exit 3
  main "$@"
else
  /usr/bin/env -i /bin/sh -c 'echo "run: refusing: inherited variables survived the clean re-exec (refuse:env-inherited)" >&2; exit 3'
fi
