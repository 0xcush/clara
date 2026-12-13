#!/usr/bin/env bash
# Build the upstream VIPR checker (viprchk only) at a pinned commit into OUTDIR.
#
#   core/tools/build_viprchk.sh OUTDIR
#
# Layout written: OUTDIR/viprchk, OUTDIR/COMMIT, OUTDIR/BUILD_INFO, OUTDIR/examples/**/*.vipr
# (the upstream examples, for tests/test_vipr_upstream.py). Needs curl, sha256sum, cmake >= 3.11, a C++14
# compiler and GMP with gmpxx (system libgmp-dev, or GMP_DIR=<prefix>). Nothing here is committed.
set -euo pipefail

COMMIT=99eec197a49b2bd9ad33c1f4c7afabe93caa6511
TARBALL_SHA256=239e0310b28c897ad2c188980f17bbcd68fb36fca960d70e0868d217a870696f
URL="https://github.com/scipopt/vipr/archive/${COMMIT}.tar.gz"

if [ $# -ne 1 ]; then
  echo "usage: $0 OUTDIR" >&2
  exit 2
fi
mkdir -p "$1"
OUT=$(cd "$1" && pwd)
TARBALL="$OUT/vipr-${COMMIT}.tar.gz"

if [ ! -f "$TARBALL" ] || ! echo "${TARBALL_SHA256}  ${TARBALL}" | sha256sum -c --status; then
  curl -fsSL --retry 3 -o "$TARBALL.part" "$URL"
  mv "$TARBALL.part" "$TARBALL"
fi
echo "${TARBALL_SHA256}  ${TARBALL}" | sha256sum -c --quiet

SRC="$OUT/src"
rm -rf "$SRC" "$OUT/build" "$OUT/cmake" "$OUT/examples"
mkdir -p "$SRC"
tar -xzf "$TARBALL" -C "$SRC" --strip-components=1

# Upstream's CMakeLists also builds viprchk_parallel (downloads TBB) and viprcomp (Boost, SoPlex). This one
# builds viprchk alone from the unmodified upstream source and FindGMP module.
mkdir -p "$OUT/cmake"
cat > "$OUT/cmake/CMakeLists.txt" <<CMAKE
cmake_minimum_required(VERSION 3.11.0)
project(VIPR VERSION 1.1 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_MODULE_PATH "$SRC/code/cmake/Modules")
find_package(GMP REQUIRED)
include_directories(\${GMP_INCLUDE_DIRS} \${PROJECT_BINARY_DIR})
configure_file("$SRC/code/CMakeConfig.hpp.in" "\${PROJECT_BINARY_DIR}/CMakeConfig.hpp")
add_executable(viprchk "$SRC/code/viprchk.cpp")
target_link_libraries(viprchk \${GMP_LIBRARIES})
CMAKE

cmake -S "$OUT/cmake" -B "$OUT/build" -DCMAKE_BUILD_TYPE=Release >"$OUT/cmake.log"
cmake --build "$OUT/build" --target viprchk -j 2 >>"$OUT/cmake.log"

rm -f "$OUT/viprchk"
cp "$OUT/build/viprchk" "$OUT/viprchk"
chmod 0755 "$OUT/viprchk"
echo "$COMMIT" >"$OUT/COMMIT"

(cd "$SRC/examples" && find . -name '*.vipr' -type f) | while read -r f; do
  mkdir -p "$OUT/examples/$(dirname "$f")"
  cp "$SRC/examples/$f" "$OUT/examples/$f"
done

BIN_SHA256=$(sha256sum "$OUT/viprchk" | cut -d' ' -f1)
{
  echo "commit=$COMMIT"
  echo "tarball_sha256=$TARBALL_SHA256"
  echo "cxx=$("${CXX:-c++}" --version | head -1)"
  echo "cmake=$(cmake --version | head -1)"
  echo "viprchk_sha256=$BIN_SHA256"
} >"$OUT/BUILD_INFO"
echo "viprchk sha256 $BIN_SHA256  $OUT/viprchk"
