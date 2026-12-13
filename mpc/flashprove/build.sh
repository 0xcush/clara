#!/bin/bash
# Builds the sm_80 FlashProve port in ubuntu:22.04 with podman: the prover tools (cp_commit, cp_prove, cp_verify,
# test options) and the unit2 binaries, into OUT.
# usage: build.sh SRC OUT [CUDA_DIR]
#   SRC       upstream checkout: cloned at the UPSTREAM pin if missing; else it must be at the pin, either clean or
#             carrying exactly sm80.patch
#   OUT       new or empty directory: prover-tools/, unit2/, tree/ (upstream files bundle.sh needs), logs/,
#             TOOLCHAIN.txt
#   CUDA_DIR  host CUDA toolkit, mounted read-only at /cuda (default $HOME/.local/cuda-13.2)
# Environment: FP_IMAGE (default docker.io/library/ubuntu:22.04); FP_WRAP, a command prefix for podman (default
# `heavy` where it is on PATH); FP_SKIP_BUILD=1 reuses the binaries already in SRC.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/lib.sh"
die() { echo "build.sh: $*" >&2; exit "${rc:-1}"; }
if [ $# -lt 2 ] || [ $# -gt 3 ]; then
  echo "usage: build.sh SRC OUT [CUDA_DIR]" >&2
  exit 2
fi
src=$1 out=$2 cuda=${3:-$HOME/.local/cuda-13.2}
image=${FP_IMAGE:-docker.io/library/ubuntu:22.04}
if [ -n "${FP_WRAP+set}" ]; then read -r -a wrap <<<"$FP_WRAP"; elif command -v heavy >/dev/null; then wrap=(heavy); else wrap=(); fi
rc=2
[ -x "$cuda/bin/nvcc" ] || die "no nvcc in $cuda/bin"
command -v podman >/dev/null || die "podman is not on PATH"
if [ -e "$out" ] && [ -n "$(ls -A -- "$out")" ]; then die "$out exists and is not empty"; fi
rc=1

if [ ! -e "$src" ]; then
  git clone -q --no-checkout "$FP_URL" "$src"
  git -C "$src" checkout -q --detach "$FP_PIN"
fi
src=$(cd -- "$src" && pwd) cuda=$(cd -- "$cuda" && pwd)
[ "$(git -C "$src" rev-parse HEAD)" = "$FP_PIN" ] || die "$src is not at $FP_PIN"
git_diff() { git -C "$src" -c color.ui=never -c diff.noprefix=false -c diff.mnemonicPrefix=false diff --no-ext-diff; }
if git -C "$src" diff --quiet; then
  git -C "$src" apply --check "$here/sm80.patch" || die "sm80.patch does not apply to $src"
  git -C "$src" apply "$here/sm80.patch"
fi
# index lines carry abbreviated blob ids whose length depends on the clone; everything else must match.
cmp -s <(git_diff | grep -v '^index ') <(grep -v '^index ' "$here/sm80.patch") ||
  die "$src has changes other than sm80.patch; use a clean checkout"

mkdir -p "$out/logs"
out=$(cd -- "$out" && pwd)
container() { # <script>: runs container/<script> with the checkout at /src and the toolkit at /cuda
  local status=0
  timeout 7200 ${wrap[@]+"${wrap[@]}"} podman run --rm -v "$src:/src" -v "$cuda:/cuda:ro" \
    -v "$here/container/$1:/$1:ro" "$image" bash "/$1" >"$out/logs/${1%.sh}.stdout" 2>&1 || status=$?
  # The script's own logs below decide; a non-zero podman status is reported, e.g. a failed chown back.
  [ "$status" = 0 ] || echo "build.sh: podman exited $status for $1 (stdout in $out/logs)" >&2
}
if [ -z "${FP_SKIP_BUILD:-}" ]; then
  rm -rf -- "$src/prover/build"
  container jammy-build.sh
  container jammy-unit2.sh
fi
if ! tail -n 1 "$src/jammy-build.log" 2>/dev/null | grep -q "exit 0"; then
  echo "BUILD FAILED" >&2
  grep -E "error" "$src/jammy-build.log" 2>/dev/null | head -20 >&2
  exit 1
fi
cat "$src/unit2-summary.txt"
[ "$(grep -c '^built' "$src/unit2-summary.txt")" = 4 ] || die "UNIT2 BUILD FAILED"

mkdir -p "$out/prover-tools" "$out/unit2" "$out/tree"
for t in "${FP_TOOLS[@]}"; do cp -- "$src/prover/build/hc/test_build/$t" "$out/prover-tools/"; done
for t in forest_lookup_bench forest_lookup_test tree_hash_test; do cp -- "$src/unit2/bin/$t" "$out/unit2/"; done
for t in forest_lookup_check.f2 psc_layer_check.f2; do cp -- "$src/unit2/npsc_checks/$t" "$out/unit2/"; done
git -C "$src" ls-files -z -- "${FP_TREE_FILES[@]}" | tar -C "$src" --null -T - -cf - | tar -C "$out/tree" -xf -
git_diff >"$out/sm80.patch"
cp -- "$src/jammy-build.log" "$src/jammy-verifier.log" "$src/unit2-summary.txt" "$src"/unit2/*.build.log "$out/logs/"
{
  echo "upstream $FP_URL $FP_PIN"
  echo "patch sha256 $(sha256sum <"$here/sm80.patch" | cut -d' ' -f1)"
  echo "image $image $(podman image inspect --format '{{.Digest}}' "$image" 2>/dev/null || echo digest-unknown)"
  echo "cuda $cuda"
  grep -m1 '^Compiled by' "$src/jammy-build.log" || echo "nvcc: no 'Compiled by' line in jammy-build.log"
  grep -m1 -E '^gcc' "$out/logs/jammy-build.stdout" || echo "gcc: not recorded"
  grep -m1 -E '^ldd' "$out/logs/jammy-build.stdout" || echo "glibc: not recorded"
} >"$out/TOOLCHAIN.txt"
cat "$out/TOOLCHAIN.txt"
echo "build.sh: built into $out"
