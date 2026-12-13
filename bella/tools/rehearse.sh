#!/usr/bin/env bash
# The READY-TO-LAUNCH rehearsal for a bella bundle, run on the operator host from this repo:
#
#   bash bella/tools/rehearse.sh COMMIT OUTDIR [--second TARBALL] [--fail-fast]
#
# Two cuts of COMMIT from a clean worktree and their sha256 compare, BUNDLE.json's commit, the listing, a key-shaped
# secret grep, no key/env/age files, no weights or data, no Qwen in the job or launcher, manifest.py check on the
# unpacked tree, the launch cell, and the CPU drill from the unpacked tarball alone (venv outside it, as on the node)
# with its resume from step 150. Exits 1 on any miss, naming it; the first line is the commit rehearsed, from a
# fresh worktree of it, so local changes can't leak in. --second uses TARBALL as cut 2 (tests); --fail-fast exits 1
# at the first miss instead of reporting them all (still a failure, never a pass).
set -euo pipefail
[ $# -ge 2 ] || { echo "usage: $0 COMMIT OUTDIR [--second TARBALL] [--fail-fast]" >&2; exit 2; }
commit="$1" out="$2" second="" fast=0
shift 2
while [ $# -gt 0 ]; do
  case "$1" in
    --second) second="$(realpath -e -- "$2")"; shift 2 ;;
    --fail-fast) fast=1; shift ;;
    *) echo "usage: COMMIT OUTDIR [--second TARBALL] [--fail-fast]" >&2; exit 2 ;;
  esac
done
repo="$(git -C "$(dirname -- "$(realpath -e -- "$0")")" rev-parse --show-toplevel)"
fail=0
miss() {
  echo "MISS: $*"
  fail=1
  if [ "$fast" = 1 ]; then echo "REHEARSAL: FAIL"; exit 1; fi
}
count() { grep -cE "$@" || true; }
rm -rf -- "$out"
mkdir -p -- "$out"
out="$(realpath -e -- "$out")"
wt="$out/worktree"
git -C "$repo" worktree add -f --detach "$wt" "$commit" >/dev/null 2>&1 || { echo "MISS: worktree of $commit"; exit 1; }
trap 'git -C "$repo" worktree remove --force "$wt" >/dev/null 2>&1 || true' EXIT
cd "$wt"
head_sha="$(git rev-parse HEAD)"
echo "commit: $head_sha"
if [ "$fast" = 1 ]; then echo "mode: fail-fast (tests only; READY runs in full mode)"; else echo "mode: full"; fi
dirty="$(git status --porcelain -- bella | wc -l)"
echo "dirty paths under bella/: $dirty"
[ "$dirty" = 0 ] || miss "dirty tree"
echo "command: uv run --project bella python bella/manifest.py bundle bella.tar.gz"
# No pipe into a reader that can go first: under pipefail a reader that dies or closes (a harness under load gave
# exit 141 here once) would fail the cut itself. Capture, then print the last line.
cut_last() { local o rc=0; o="$(uv run -q --project bella python bella/manifest.py bundle "$1")" || rc=$?
  printf '%s\n' "${o##*$'\n'}"; return "$rc"; }
cut_last "$out/a.tar.gz"
if [ -n "$second" ]; then cp -- "$second" "$out/b.tar.gz"; else cut_last "$out/b.tar.gz"; fi
a="$(sha256sum "$out/a.tar.gz" | cut -d' ' -f1)" b="$(sha256sum "$out/b.tar.gz" | cut -d' ' -f1)"
echo "sha256 cut 1: $a"
echo "sha256 cut 2: $b"
echo "size: $(stat -c %s "$out/a.tar.gz") bytes"
mkdir -p "$out/unpacked" "$out/unpacked-b"
tar -xzf "$out/a.tar.gz" -C "$out/unpacked"
tar -xzf "$out/b.tar.gz" -C "$out/unpacked-b" 2>/dev/null || miss "cut 2 does not unpack"
tar -tvzf "$out/a.tar.gz" > "$out/listing.txt"
echo "entries: $(count '^-' "$out/listing.txt")"
bj="$out/unpacked/bella/BUNDLE.json"
echo "BUNDLE.json sha256: $(sha256sum "$bj" | cut -d' ' -f1)"
python3 -I -c 'import json,sys;d=json.load(open(sys.argv[1]));print("BUNDLE.json commit:",d["commit"],"bundle_sha256:",d["bundle_sha256"])' "$bj"
[ "$(python3 -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["commit"])' "$bj")" = "$head_sha" ] || miss "BUNDLE.json commit"
keyish='AGE-SECRET-KEY-1[0-9A-Za-z]{58}|hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|glpat-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----'
# Both cuts: a key in either is a miss, whatever the sha256 compare says.
hits="$( (grep -rIoE "$keyish" "$out/unpacked" "$out/unpacked-b" || true) | wc -l)"
echo "secret grep: $hits key-shaped matches"
[ "$hits" = 0 ] || miss "key-shaped match"
keyfiles="$(count '\.age$|/\.env|job-.*\.key' "$out/listing.txt")"
echo "key/env/age files in tarball: $keyfiles"
[ "$keyfiles" = 0 ] || miss "key file in tarball"
w="$(count '\.(safetensors|bin|pt|ckpt|parquet|jsonl|arrow|npz|npy)$' "$out/listing.txt")"
echo "weights/data files: $w"
[ "$w" = 0 ] || miss "weights or data"
# After the content scans, so a cut that differs because it carries a key is named for the key.
[ "$a" = "$b" ] || miss "cuts differ: $a vs $b"
q="$( (grep -rli qwen "$out/unpacked/bella/jobs" "$out/unpacked/bella/bella-launcher.ipynb" 2>/dev/null || true) | wc -l)"
echo "qwen mentions in jobs/ and launcher: $q"
[ "$q" = 0 ] || miss "qwen"
export UV_PROJECT_ENVIRONMENT="$out/venv"
chk="$(uv run -q --project "$out/unpacked/bella" python "$out/unpacked/bella/manifest.py" check --root "$out/unpacked/bella" || true)"
chk="${chk##*$'\n'}"
echo "$chk"
grep -q ' 0 problems' <<<"$chk" || miss "manifest check"
echo "launch cell:"
python3 -I -c 'import json,sys;print("".join(json.load(open(sys.argv[1]))["cells"][0]["source"]))' \
  "$out/unpacked/bella/bella-launcher.ipynb" | sed 's/^/    /'
d=0
(cd "$out/unpacked" && uv run --project bella --python 3.11 bash bella/run.sh lora \
  --config bella/jobs/lora-gemma-2-2b-dolly.toml --dry-run > "$out/drill.log" 2>&1) || d=$?
echo "drill exit: $d"
[ "$d" = 0 ] || miss "drill exit $d"
drill_lines="$(grep -E 'gate: bundle|resumed from step|exit 143|lora: done' "$out/drill.log" || true)"
n=0; while IFS= read -r ln && [ "$n" -lt 6 ]; do printf '%s\n' "$ln"; n=$((n + 1)); done <<<"$drill_lines"
grep -q 'resumed from step 150' "$out/drill.log" || miss "no resume from step 150"
[ "$fail" = 0 ] && echo "REHEARSAL: PASS" || echo "REHEARSAL: FAIL"
exit "$fail"
