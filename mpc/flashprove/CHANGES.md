# Change notice

This directory builds on FlashProve (https://github.com/anthropics/FlashProve, Apache-2.0) at commit
9e2bdd8ff5bf9c62f18263d7dac189b0400b260c. Upstream's `LICENSE` and `NOTICE` are in this directory, unmodified.

Per section 4(b) of the Apache License, these are the changes made to upstream files. `sm80.patch` is the
complete diff:

- `prover/build.sh`: target `sm_80` instead of `sm_90a`; rpath `$ORIGIN/lib`.
- int8 GEMM fallbacks, shared-memory reductions and launch shapes in the forest, lookup and prover kernels, so
  they fit an A100 (163 KB of shared memory per block).
- Diagnostics that report the attribute, the bytes requested and file:line when the driver refuses a launch.

The protocol, its parameters and its soundness accounting are unchanged. The scripts, cells and README in this
directory are new files of this repository, not upstream files.
