#!/bin/bash
# Offline checks of the FlashProve job: syntax, the patch pin, no scratch paths, and bundle.sh / build.sh /
# on a fake build output (no podman, no network, no GPU). Prints ok.
set -euo pipefail
export LC_ALL=C
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
fail() { echo "FAIL: $*" >&2; exit 1; }
t=$(mktemp -d)
trap 'rm -rf -- "$t"' EXIT

while IFS= read -r -d '' f; do bash -n "$f" || fail "bash -n $f"; done < <(find "$here" -name '*.sh' -print0)
for f in "$here"/cells/*.py; do PYTHONPYCACHEPREFIX=$t/pyc python3 -m py_compile "$f" || fail "py_compile $f"; done

# sm80.patch is pinned by its sha256.
pinned=15e72f3f12098c5b7ef9ab1ff63e530397961a86a406b5bb27cd638b5cdf9780
[ "$(sha256sum <"$here/sm80.patch" | cut -d' ' -f1)" = "$pinned" ] || fail "sm80.patch does not match its pinned sha256"

# Split so that this file does not match itself.
scratch='/tmp/clau''de-' pad='scratch''pad'
hits=$(grep -rlF -e "$scratch" -e "$pad" -- "$here" || true)
[ -z "$hits" ] || fail "scratch paths in: $hits"
[ ! -e "$here/incoming" ] || fail "mpc/flashprove/incoming exists"
grep -qx 'commit 9e2bdd8ff5bf9c62f18263d7dac189b0400b260c' "$here/UPSTREAM" || fail "UPSTREAM pin"

# A fake build.sh output: ELF-tagged stand-ins for the binaries, the upstream files the bundles take.
o=$t/out
source "$here/lib.sh"
mkdir -p "$o/prover-tools" "$o/unit2" "$o/tree/prover/examples/target_small_f2_roomy" "$o/tree/prover/tools" \
  "$o/tree/verifier/tests"
for b in "${FP_TOOLS[@]}"; do printf '\177ELF %s\n' "$b" >"$o/prover-tools/$b"; done
for b in "${FP_UNIT2[@]}"; do printf '\177ELF %s\n' "$b" >"$o/unit2/$b"; done
for f in LICENSE NOTICE prover/examples/run_target_example.sh prover/examples/TARGET-KITS.md \
  prover/examples/target_small_f2_roomy/policy.txt prover/tools/make_request.py verifier/tests/hash_vectors.txt; do
  echo "$f" >"$o/tree/$f"
done
cp "$here/sm80.patch" "$o/sm80.patch"
echo "upstream fake" >"$o/TOOLCHAIN.txt"

bash "$here/bundle.sh" "$o" "$t/b" >"$t/bundle.log" 2>&1 || { cat "$t/bundle.log"; fail "bundle.sh on a clean output"; }
(cd "$t/b" && sha256sum -c --quiet SHA256SUMS) || fail "SHA256SUMS"
for p in smoke:fpsmoke unit2:fpunit2; do
  c=${p%%:*} b=${p#*:}
  sha=$(sha256sum <"$t/b/$b.tar.gz" | cut -d' ' -f1)
  [ "$(head -n 1 "$t/b/${c}_cell.py")" = "TAR_SHA = \"$sha\"" ] || fail "${c}_cell.py TAR_SHA"
  cmp -s <(tail -n +2 "$t/b/${c}_cell.py") <(tail -n +2 "$here/cells/${c}_cell.py") || fail "${c}_cell.py body changed"
done
tar -tzf "$t/b/fpsmoke.tar.gz" | grep -vx '.*/' | sort >"$t/smoke.list"
cat >"$t/smoke.want" <<'EOF'
fp/BUILD.txt
fp/LICENSE
fp/NOTICE
fp/bin/cp_commit
fp/bin/cp_prove
fp/bin/cp_verify
fp/prover/examples/TARGET-KITS.md
fp/prover/examples/run_target_example.sh
fp/prover/examples/target_small_f2_roomy/policy.txt
fp/prover/tools/make_request.py
fp/sm80.patch
EOF
diff "$t/smoke.want" "$t/smoke.list" >&2 || fail "fpsmoke.tar.gz contents"
tar -tzf "$t/b/fpunit2.tar.gz" | sort >"$t/unit2.list"
for f in fu/BUILD.txt fu/LICENSE fu/NOTICE fu/sm80.patch fu/prover/ fu/verifier/tests/hash_vectors.txt \
  fu/unitbin/forest_lookup_check.f2 fu/unitbin/psc_layer_check.f2 fu/unitbin/tree_hash_test; do
  grep -qx "$f" "$t/unit2.list" || fail "fpunit2.tar.gz lacks $f"
done
tar -xzOf "$t/b/fpsmoke.tar.gz" fp/BUILD.txt | grep -q "$(sha256sum <"$o/prover-tools/cp_prove" | cut -d' ' -f1)  bin/cp_prove" ||
  fail "BUILD.txt lacks cp_prove's sha256"
bash "$here/bundle.sh" "$o" "$t/b2" >/dev/null 2>&1
cmp -s "$t/b/fpsmoke.tar.gz" "$t/b2/fpsmoke.tar.gz" || fail "fpsmoke.tar.gz is not reproducible"

# Refusals: a secret in the build output; an unfilled cell; a bundle that is not the cell's.
cp -a "$o" "$t/dirty"
printf -- '-----BEGIN %s-----\n' "PRIVATE"" KEY" >"$t/dirty/tree/prover/tools/make_request.py"
st=0; bash "$here/bundle.sh" "$t/dirty" "$t/b3" >/dev/null 2>&1 || st=$?
[ "$st" = 1 ] && [ ! -e "$t/b3" ] || fail "bundle.sh did not refuse a secret (exit $st)"
st=0; bash "$here/bundle.sh" --fill "$here/cells/unit_cell.py" "$t/b/fpunit2.tar.gz" "$t/unit_cell.py" >/dev/null || st=$?
[ "$st" = 0 ] && head -n 1 "$t/unit_cell.py" | grep -qE '^TAR_SHA = "[0-9a-f]{64}"$' || fail "bundle.sh --fill"
st=0; bash "$here/build.sh" >/dev/null 2>&1 || st=$?
[ "$st" = 2 ] || fail "build.sh without arguments (exit $st)"
mkdir -p "$t/nocuda"
st=0; bash "$here/build.sh" "$t/src" "$t/bout" "$t/nocuda" >/dev/null 2>&1 || st=$?
[ "$st" = 2 ] && [ ! -e "$t/src" ] || fail "build.sh without nvcc (exit $st)"
echo ok
