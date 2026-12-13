#!/usr/bin/env bash
# READY for launch 1, run on the operator host after the gate merges and the job recipient commit:
#
#   bash bella/tools/ready.sh JOB [COMMIT]     (COMMIT defaults to origin/main, fetched first)
#
# Two rehearsals of COMMIT (rehearse.sh: two cuts each, scans, drill), the deterministic bundle sha256 equal across
# cut 1 and the independent cut of the second run, the launcher cell under a real kernel without stdin
# (tests/test_launcher_kernel.py, every case passed, none skipped), and the job recipient as embedded in the cut,
# checked against its BUNDLE.json and against the record committed at COMMIT. The job key id and the operator recipient
# key id (sha256 of keys/recipient.txt's recipient line at COMMIT, first 16 hex) are printed side by side for the
# operator to check. rehearse.sh, bundle_recipient.py and the kernel test run from a detached worktree of COMMIT,
# never from this checkout, which may lag main; the worktree is removed on exit. Prints every value the READY post
# carries, a MISS line per failure and READY: PASS or READY: FAIL last (exit 1 on any miss). Nothing is encrypted,
# decrypted or sent anywhere: the bundle is public code in the clear (hard rule 1), identified by its deterministic
# bundle sha256.
set -euo pipefail
[ $# -ge 1 ] && [ $# -le 2 ] || { echo "usage: $0 JOB [COMMIT]" >&2; exit 2; }
job="$1"
case "$job" in ''|*[!A-Za-z0-9._-]*) echo "usage: JOB is [A-Za-z0-9._-]+" >&2; exit 2 ;; esac
repo="$(git -C "$(dirname -- "$(realpath -e -- "$0")")" rev-parse --show-toplevel)"
root="$HOME/.cache/clara-rehearse"
tool="$root/tool"
rec="bella/keys/jobs/$job.recipient"
toml="bella/jobs/$job.toml"
fail=0 finished=0 have_tool=0
miss() { echo "MISS: $*"; fail=1; }
finish() {
  local rc=$?
  [ "$have_tool" = 1 ] && { git -C "$repo" worktree remove --force "$tool" >/dev/null 2>&1 || true; }
  # Anything that stopped the script before the verdict is a failure, and the verdict is still the last line.
  if [ "$finished" = 0 ]; then echo "MISS: aborted (exit $rc)"; echo "READY: FAIL"; exit 1; fi
}
trap finish EXIT
verdict() {
  finished=1
  if [ "$fail" = 0 ]; then echo "READY: PASS"; exit 0; fi
  echo "READY: FAIL"
  exit 1
}

if [ $# -eq 1 ]; then
  git -C "$repo" fetch -q origin || { miss "fetch origin"; verdict; }
  want=origin/main
else
  want="$2"
fi
commit="$(git -C "$repo" rev-parse -q --verify "$want^{commit}")" || { miss "no commit $want"; verdict; }
echo "== commit $commit"
git -C "$repo" cat-file -e "$commit:$rec" 2>/dev/null || miss "$rec not committed at $commit"
cfg="$(git -C "$repo" show "$commit:$toml" 2>/dev/null)" || miss "$toml not committed at $commit"
grep -qE '^bound_recipient *= *true *(#.*)?$' <<<"${cfg:-}" || miss "bound_recipient not true in $toml"
model="$(sed -nE '/^\[model\]/,/^\[/{s/^id *= *"([^"]*)".*/\1/p}' <<<"${cfg:-}")"
model="${model%%$'\n'*}"
echo "== model ${model:-none}"
[ "$model" = google/gemma-2-2b ] || miss "model is not google/gemma-2-2b"

mkdir -p -- "$root"
git -C "$repo" worktree remove --force "$tool" >/dev/null 2>&1 || true
rm -rf -- "$tool"
git -C "$repo" worktree add -f --detach "$tool" "$commit" >/dev/null 2>&1 || { miss "worktree of $commit"; verdict; }
have_tool=1
echo "== tools from $(git -C "$tool" rev-parse HEAD)"
for f in rehearse.sh bundle_recipient.py; do
  [ -f "$tool/bella/tools/$f" ] || { miss "bella/tools/$f not committed at $commit"; verdict; }
done

# Run 1 cuts twice and compares; run 2 cuts again from its own fresh worktree and compares that cut
# with run 1's tarball. A run's exit status is read from its verdict line, not trusted to set -e.
rm -f -- "$root.cut1.log" "$root.cut2.log"
bash "$tool/bella/tools/rehearse.sh" "$commit" "$root/cut1" > "$root.cut1.log" 2>&1 || true
tail -4 "$root.cut1.log"
grep -q '^REHEARSAL: PASS' "$root.cut1.log" || miss "rehearsal 1"
if [ -f "$root/cut1/a.tar.gz" ]; then
  bash "$tool/bella/tools/rehearse.sh" "$commit" "$root/cut2" --second "$root/cut1/a.tar.gz" > "$root.cut2.log" 2>&1 || true
  tail -4 "$root.cut2.log"
  grep -q '^REHEARSAL: PASS' "$root.cut2.log" || miss "rehearsal 2"
else
  miss "rehearsal 1 left no tarball"
fi

if [ -f "$root/cut1/a.tar.gz" ] && [ -f "$root/cut2/a.tar.gz" ]; then
  a="$(sha256sum "$root/cut1/a.tar.gz" | cut -d' ' -f1)"
  b="$(sha256sum "$root/cut2/a.tar.gz" | cut -d' ' -f1)"
  echo "== bundle sha256 cut1 $a"
  echo "== bundle sha256 cut2 $b"
  [ "$a" = "$b" ] && echo "== deterministic bundle sha256 $a (cut1 = cut2)" || miss "cuts differ"
  echo "== size $(stat -c %s "$root/cut1/a.tar.gz") bytes"
else
  miss "no tarball pair to compare"
fi
grep -q 'resumed from step 150' "$root.cut1.log" && echo "== drill: resumed from step 150" || miss "drill"

# The launcher cell, verbatim, under a real ipykernel with allow_stdin false and no ipywidgets, its panel played by a
# second kernel client, as COMMIT has it (bella's locked dev group). A failure, an error, a skip or no summary line
# is a miss: READY never passes without it.
if [ -f "$tool/bella/tests/test_launcher_kernel.py" ]; then
  rm -f -- "$root.kernel.log"
  kt_rc=0
  (cd "$tool" && uv run --locked --project bella --python 3.11 pytest bella/tests/test_launcher_kernel.py -q) \
    > "$root.kernel.log" 2>&1 || kt_rc=$?
  kt="$(grep -E '^[0-9]+ (passed|failed|error)' "$root.kernel.log")" || true
  kt="${kt##*$'\n'}"
  echo "== kernel test: ${kt:-no summary} (exit $kt_rc)"
  if [ "$kt_rc" != 0 ] || ! [[ $kt =~ ^[0-9]+\ passed(,\ [0-9]+\ warnings?)?\ in\  ]]; then
    tail -20 "$root.kernel.log"
    miss "kernel test"
  fi
else
  miss "bella/tests/test_launcher_kernel.py not committed at $commit"
fi

# The recipient as embedded in cut 1 (tarball and its BUNDLE.json) against the record committed at COMMIT;
# the maintainer compares it with the recipient recorded for the job (a procedural control). Public key only.
if [ -f "$root/cut1/a.tar.gz" ]; then
  out="$(python3 -I "$tool/bella/tools/bundle_recipient.py" "$root/cut1/a.tar.gz" "$job" 2>&1)" || true
  sed 's/^MISS: /MISS: bundle recipient: /; t; s/^/== /' <<<"$out"
  grep -q '^MISS: ' <<<"$out" && fail=1
  emb="$(sed -n 's/^recipient //p' <<<"$out")"
  want_rec="$(git -C "$repo" show "$commit:$rec" 2>/dev/null | tr -d '[:space:]')" || true
  [ -n "$emb" ] && [ "$emb" = "$want_rec" ] || miss "embedded recipient differs from $rec at $commit"
  echo "== job key id $(sed -n 's/^key id //p' <<<"$out")"
fi
# The operator recipient as committed at COMMIT: exactly one non-comment line, an age recipient; key id as keys/blob.key_id.
# Public key only.
operator_lines="$(git -C "$repo" show "$commit:bella/keys/recipient.txt" 2>/dev/null | grep -vE '^[[:space:]]*(#|$)')" || true
operator="$(tr -d '[:space:]' <<<"$operator_lines")"
if [ -n "$operator_lines" ] && [ "$(wc -l <<<"$operator_lines")" -eq 1 ] && [[ "$operator" =~ ^age1[02-9ac-hj-np-z]{58}$ ]]; then
  echo "== operator recipient key id $(printf '%s' "$operator" | sha256sum | cut -c1-16)"
else
  miss "no operator recipient in bella/keys/recipient.txt at $commit"
fi
verdict
