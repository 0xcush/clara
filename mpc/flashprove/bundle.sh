#!/bin/bash
# Makes the testbed bundles from a build.sh output, and the cells that check them.
# usage: bundle.sh OUT DEST
#   OUT   build.sh's output directory
#   DEST  new or empty directory; receives fpsmoke.tar.gz, fpunit2.tar.gz, smoke_cell.py and unit2_cell.py (TAR_SHA
#         filled) and SHA256SUMS
#        bundle.sh --fill CELL TARBALL DEST_CELL
#   scans TARBALL and writes CELL with its TAR_SHA set to TARBALL's sha256 (for unit_cell.py, whose bundle this
#   script does not make)
# Each tarball holds BUILD.txt (toolchain, sha256 of every binary), upstream's LICENSE and NOTICE and sm80.patch.
# Exit 1, with nothing written to DEST, if the secret scan finds anything in a bundle.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/lib.sh"
die() { echo "bundle.sh: $*" >&2; exit "${rc:-1}"; }
sha_of() { sha256sum <"$1" | cut -d' ' -f1; }
fill() { # <cell> <sha> <dest>: the committed cell's first line sets TAR_SHA = ""
  head -n 1 "$1" | grep -q '^TAR_SHA = ""' || die "$1: the first line does not set TAR_SHA = \"\""
  { echo "TAR_SHA = \"$2\""; tail -n +2 "$1"; } >"$3"
}

if [ "${1:-}" = --fill ]; then
  [ $# = 4 ] || rc=2 die "usage: bundle.sh --fill CELL TARBALL DEST_CELL"
  [ -f "$2" ] && [ -f "$3" ] || rc=2 die "no such cell or tarball"
  fp_tar_scan "$3" || die "secret scan found something in $3: refused"
  fill "$2" "$(sha_of "$3")" "$4"
  echo "bundle.sh: $4 checks $(basename -- "$3") $(sha_of "$3")"
  exit 0
fi
[ $# = 2 ] || rc=2 die "usage: bundle.sh OUT DEST | bundle.sh --fill CELL TARBALL DEST_CELL"
out=$1 dest=$2
for d in prover-tools unit2 tree; do [ -d "$out/$d" ] || rc=2 die "$out is not a build.sh output: no $d/"; done
[ -f "$out/TOOLCHAIN.txt" ] && [ -f "$out/sm80.patch" ] || rc=2 die "$out has no TOOLCHAIN.txt or sm80.patch"
cmp -s <(grep -v '^index ' "$out/sm80.patch") <(grep -v '^index ' "$here/sm80.patch") ||
  die "$out was built from another patch than $here/sm80.patch"
if [ -e "$dest" ] && [ -n "$(ls -A -- "$dest")" ]; then rc=2 die "$dest exists and is not empty"; fi

stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
is_elf() { [ -f "$1" ] && [ "$(head -c 4 -- "$1" | od -An -c | tr -d ' ')" = '177ELF' ]; }
put() { # <from> <to, relative to the stage>
  mkdir -p -- "$stage/$(dirname -- "$2")"
  cp -a -- "$1" "$stage/$2"
}
common() { # <root>: what every bundle carries besides its binaries
  put "$out/tree/LICENSE" "$1/LICENSE"
  put "$out/tree/NOTICE" "$1/NOTICE"
  put "$here/sm80.patch" "$1/sm80.patch"
}
build_txt() { # <root> <what> <binary paths relative to root ..>
  local root=$1 what=$2
  shift 2
  {
    echo "FlashProve $FP_PIN (Apache-2.0) + sm80.patch (sm_80 arch; shared memory sized for the A100's 163 KB; exact" \
      "int8 GEMM fallback where cuBLAS/cuBLASLt return NOT_SUPPORTED); built in ubuntu:22.04; $what" \
      "(test options: made-up weights only)"
    cat "$out/TOOLCHAIN.txt"
    (cd "$stage/$root" && sha256sum -- "$@" sm80.patch)
  } >"$stage/$root/BUILD.txt"
}
tarball() { # <root> <file>: reproducible for the same inputs
  tar -C "$stage" --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -cf - "$1" | gzip -n >"$stage/$2"
}

# fpsmoke: commit, prove and verify on the test model (smoke_cell.py runs run_target_example.sh).
bins=()
for t in "${FP_TOOLS[@]}"; do
  is_elf "$out/prover-tools/$t" || die "$out/prover-tools/$t is missing or not an ELF file"
  put "$out/prover-tools/$t" "fp/bin/$t"
  bins+=("bin/$t")
done
for f in prover/examples/run_target_example.sh prover/examples/TARGET-KITS.md prover/examples/target_small_f2_roomy \
  prover/tools; do
  [ -e "$out/tree/$f" ] || die "$out/tree/$f is missing"
  put "$out/tree/$f" "fp/$f"
done
common fp
build_txt fp "prover tools" "${bins[@]}"

# fpunit2: the lookup tests, the checker and the bench (unit2_cell.py runs them from fu/prover).
bins=()
for t in "${FP_UNIT2[@]}"; do
  is_elf "$out/unit2/$t" || die "$out/unit2/$t is missing or not an ELF file"
  put "$out/unit2/$t" "fu/unitbin/$t"
  bins+=("unitbin/$t")
done
put "$out/tree/verifier/tests/hash_vectors.txt" fu/verifier/tests/hash_vectors.txt
mkdir -p "$stage/fu/prover"
common fu
build_txt fu "unit2 tests" "${bins[@]}"

fp_secret_scan "$stage" || die "secret scan found something in the staged bundles: refused"
tarball fp fpsmoke.tar.gz
tarball fu fpunit2.tar.gz
for t in fpsmoke fpunit2; do
  fp_tar_scan "$stage/$t.tar.gz" || die "secret scan found something in $t.tar.gz: refused"
  echo "bundle.sh: $t.tar.gz files=$(tar -tzf "$stage/$t.tar.gz" | grep -vc '/$') secret-hits=0 sha256 $(sha_of "$stage/$t.tar.gz")"
done
fill "$here/cells/smoke_cell.py" "$(sha_of "$stage/fpsmoke.tar.gz")" "$stage/smoke_cell.py"
fill "$here/cells/unit2_cell.py" "$(sha_of "$stage/fpunit2.tar.gz")" "$stage/unit2_cell.py"
(cd "$stage" && sha256sum fpsmoke.tar.gz fpunit2.tar.gz smoke_cell.py unit2_cell.py >SHA256SUMS)
mkdir -p -- "$dest"
cp -- "$stage"/{fpsmoke.tar.gz,fpunit2.tar.gz,smoke_cell.py,unit2_cell.py,SHA256SUMS} "$dest/"
echo "bundle.sh: wrote $dest"
