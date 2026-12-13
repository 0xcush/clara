set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq software-properties-common gpg-agent >/dev/null
add-apt-repository -y ppa:ubuntu-toolchain-r/test >/dev/null && apt-get update -qq
apt-get install -y -qq gcc-13 g++-13 binutils make file >/dev/null
update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-13 100 --slave /usr/bin/g++ g++ /usr/bin/g++-13
gcc --version | head -1; ldd --version | head -1
useradd -m b && chown -R b /src; trap "chown -R 0:0 /src" EXIT
su b -c 'cd /src/verifier && ./build.sh >/src/jammy-verifier.log 2>&1; cd /src/prover && PATH=/cuda/bin:$PATH CUDA_VISIBLE_DEVICES= ./build.sh tests >/src/jammy-build.log 2>&1; echo exit $? >> /src/jammy-build.log'
