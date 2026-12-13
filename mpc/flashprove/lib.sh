# Sourced by build.sh and bundle.sh: the upstream pin and the secret scan.
FP_HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
FP_URL=$(awk '$1 == "url" { print $2 }' "$FP_HERE/UPSTREAM")
FP_PIN=$(awk '$1 == "commit" { print $2 }' "$FP_HERE/UPSTREAM")
[[ $FP_PIN =~ ^[0-9a-f]{40}$ && -n $FP_URL ]] || { echo "lib.sh: UPSTREAM has no url or 40-hex commit" >&2; exit 2; }

# The scan the incoming bundle scripts ran: age identities, PEM private keys, HF, GitHub and API tokens.
FP_SECRET_RE='AGE-SECRET-KEY|PRIVATE KEY|\bhf_[A-Za-z0-9]{34}\b|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}'

# fp_secret_scan DIR: prints the files that match (names only, never the match) and fails if any does.
fp_secret_scan() {
  local hits
  hits=$(grep -rlaE "$FP_SECRET_RE" -- "$1" || true)
  [ -z "$hits" ] && return 0
  printf '%s\n' "$hits" | sed 's/^/secret scan hit: /' >&2
  return 1
}

# fp_tar_scan TARBALL: extracts into a fresh directory and scans what would land on the testbed.
fp_tar_scan() {
  local d rc=0
  d=$(mktemp -d) || return 1
  tar -C "$d" -xzf "$1" && fp_secret_scan "$d" || rc=1
  rm -rf -- "$d"
  return $rc
}

# Upstream files (paths in the patched checkout) the cells need at run time besides the binaries; build.sh copies
# them into OUT/tree, bundle.sh takes them from there. The smoke run's kit, run_target_example.sh and its tools/
# (the script resolves ../tools even when the kit carries its own request); tree_hash_test's vectors, which it reads
# as ../verifier/tests/hash_vectors.txt from the prover directory.
FP_TREE_FILES=(
  LICENSE NOTICE
  prover/examples/run_target_example.sh prover/examples/TARGET-KITS.md prover/examples/target_small_f2_roomy
  prover/tools
  verifier/tests/hash_vectors.txt
)
FP_TOOLS=(cp_commit cp_prove cp_verify)
FP_UNIT2=(forest_lookup_bench forest_lookup_test tree_hash_test forest_lookup_check.f2 psc_layer_check.f2)
