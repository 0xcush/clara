#!/bin/bash
set -u
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null && apt-get install -y -qq software-properties-common python3 >/dev/null && add-apt-repository -y ppa:ubuntu-toolchain-r/test >/dev/null && apt-get update -qq >/dev/null && apt-get install -y -qq gcc-13 g++-13 >/dev/null
update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-13 100 >/dev/null; update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-13 100 >/dev/null
ln -sf /usr/bin/g++-13 /usr/local/bin/g++; ln -sf /usr/bin/gcc-13 /usr/local/bin/gcc
useradd -m b && chown -R b /src; trap "chown -R 0:0 /src" EXIT
su b -c 'umask 022; cd /src/prover && export PATH=/cuda/bin:$PATH CUDA_VISIBLE_DEVICES= ; rm -rf /src/unit2 && mkdir -p /src/unit2/bin;
for t in forest_lookup_test forest_lookup_bench tree_hash_test; do OUT=/src/unit2/bin ./build.sh --field 2 $t > /src/unit2/$t.build.log 2>&1 && echo built $t || echo FAILED $t; done;
tests/psc_rows.sh checks /src/unit2/npsc_checks > /src/unit2/checks.build.log 2>&1 && echo built checks || echo FAILED checks' > /src/unit2-summary.txt 2>&1
