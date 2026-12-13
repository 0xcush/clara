# FlashProve on the A100 (sm_80)

FlashProve (ZK proof of inference, Apache-2.0) at the commit in `UPSTREAM` targets the H100 (sm_90).
`sm80.patch` ports it to the A100-SXM4-40GB (sm_80, driver 535) of the RedCLARA/CEDIA BELLA II testbed. This
directory rebuilds the exact binaries and reruns the A100 checks.

FlashProve is Copyright its authors and licensed under Apache-2.0; `LICENSE` and `NOTICE` here are upstream's, from
the pinned commit. See `CHANGES.md` for what this directory modifies.

## Files

| File | What it does |
|---|---|
| `UPSTREAM` | upstream URL, pinned commit, licence |
| `LICENSE`, `NOTICE` | upstream's Apache-2.0 text and notice, from the pinned commit |
| `CHANGES.md` | change notice for the modified files (Apache-2.0 section 4) |
| `sm80.patch` | the port, pinned by sha256 (`test_scripts.sh` checks it) |
| `lib.sh` | sourced by the scripts: the pin, the secret scan, the upstream files and binaries the bundles take |
| `container/jammy-build.sh` | in `ubuntu:22.04`: gcc-13 from the toolchain PPA, `verifier/build.sh`, `prover/build.sh tests` |
| `container/jammy-unit2.sh` | in `ubuntu:22.04`: `forest_lookup_test`, `forest_lookup_bench`, `tree_hash_test` (`--field 2`) and the checkers (`tests/psc_rows.sh checks`) |
| `build.sh SRC OUT [CUDA_DIR]` | clones upstream at the pin into SRC (or takes a checkout at the pin), `git apply --check`, applies the patch, runs both container scripts with podman, copies binaries, logs, the needed upstream files and `TOOLCHAIN.txt` into OUT |
| `bundle.sh OUT DEST` | `fpsmoke.tar.gz` and `fpunit2.tar.gz`, each with `BUILD.txt` (toolchain, sha256 of every binary), LICENSE, NOTICE, `sm80.patch`; writes the smoke and unit2 cells with `TAR_SHA` filled, and `SHA256SUMS`; exit 1 if the secret scan finds anything |
| `bundle.sh --fill CELL TARBALL DEST_CELL` | scans a tarball made elsewhere and fills a cell for it (`unit_cell.py`) |
| `cells/smoke_cell.py` | commit, prove and verify on `target_small_f2_roomy` with `run_target_example.sh` |
| `cells/unit_cell.py` | every binary in `fu/unitbin` of an `fpunit.tar.gz` (GPU unit tests) |
| `cells/unit2_cell.py` | `tree_hash_test`, `forest_lookup_test` + `forest_lookup_check`, the lookup bench in four shapes |
| `test_scripts.sh` | offline checks: syntax, the patch pin, no scratch paths, bundle and build on a fake build output |

The cells verify the bundle's sha256 before extracting, work in `/tmp/<name>-<uid>` (mode 0700), install
`nvidia-cublas==13.4.1.3` and `nvidia-cuda-runtime==13.2.86` with `pip --target` there, download
`cuda-compat-13-2_595.112.07` from NVIDIA's ubuntu2204 repository and check its sha256, and load CUDA 13 on driver
535 through the binaries' `$ORIGIN/lib` rpath. A heartbeat line every 60 s keeps the session from being culled as idle. The
`finally` removes the work directory and every uploaded file from the notebook root and home. A committed cell has
`TAR_SHA = ""` and refuses to run; only the copies `bundle.sh` writes carry a sha256.

## Commands

```sh
# needs podman and a CUDA 13.2 toolkit (nvcc 13.2.86 was used) at ~/.local/cuda-13.2
bash mpc/flashprove/build.sh ~/fp-src ~/fp-out              # SRC is cloned if missing; ~2 h cap per container step
bash mpc/flashprove/bundle.sh ~/fp-out ~/fp-bundle          # writes the filled cells and tarballs; run them on the A100 host
bash mpc/flashprove/test_scripts.sh                          # offline, prints ok
```

`FP_SKIP_BUILD=1 build.sh` reuses the binaries already built in SRC. `FP_WRAP` sets the command prefix for podman
(default `heavy` where it exists). The container scripts `chown` the checkout to a build user and back on exit; a
container killed hard leaves SRC owned by a subuid (`podman unshare chown -R 0:0 SRC`).
## What the port changes

- `prover/build.sh`: `-arch=sm_80` instead of `sm_90a`; rpath `$ORIGIN/lib` with `--disable-new-dtags`, so the
  bundled CUDA 13 compat and cuBLAS libraries load on driver 535.
- int8 GEMM: where cuBLAS returns `CUBLAS_STATUS_NOT_SUPPORTED` (`blas::gemm_tn`, the lookup-in-pieces batched
  product, `prover_gemm`) or cuBLASLt has no algorithm (`gram_products`), an exact one-entry-per-thread kernel
  computes the same int32 sums under the callers' no-overflow bounds.
- `forest_fused` `k_stored`: one digits buffer instead of two (219,136 to 163,840 bytes of shared memory); making
  tile t + 1's digits no longer overlaps multiplying tile t; same sums in the same order per tile.
- `forest_keys` `Form<PackedSrc>`: the 2^16-entry table is read from GPU memory through the caches instead of staged
  in shared memory (202,112 bytes, over the A100's 163 KB a block).
- `experts_in_one_launch`: tile BM 128 to 64, with 256 / BM threads sharing a row's decode; the shared-memory
  `static_assert` is 163 KB (compute capability 8.0).
- `prover/base.cuh` `ws_of`: `k_ws<4, 16>` on 32 x 16 threads instead of `k_ws<4, 32>` on 32 x 32.
- `CK_ATTRIBUTE` / `ENGINE_CK_ATTRIBUTE` print the attribute, the bytes asked and file:line when the driver refuses;
  `static_assert`s at 163 KB in `forest_fused_second` and `tails`.

## Results (A100-SXM4-40GB, 2026-11-14)

| Check | Result |
|---|---|
| test model commit / prove / verify | pass; prove ~1.5 s; proof 4.16 MB; verifier YES; 126.21 bits with proof-of-work (96.50 without), program's accounting |
| GPU unit tests (unitbin) | 26 pass; 4 need arguments (run in unit2) |
| tree_hash_test | pass |
| forest_lookup_test + forest_lookup_check | 10 of 10 groups |
| lookup bench, fused / unfused ms | layers 104.6 / 156.9; head 119.1 / 176.8; attention 49.9 / 64.5; tail 26.2 / 41.7 |

## Security labels

- **Hiding: void on the testbed.** Operators of the shared testbed can read a live session, including the prover's secrets (`isk/`), the
  weights and every intermediate. Zero-knowledge on the testbed says nothing about what the operator learns.
- **Test-only build.** `prover/build.sh tests` builds the programs with the test options; they commit to made-up
  weights (`-weights made-up-blocks`). No model of ours, and no private data, is proved here.
- **Soundness figures are the program's own accounting.** The 126.21 / 96.50 bits are what `cp_verify` prints from
  its compiled bound, and it says itself that no such figure is a security level. Its bounds are cited or argued on
  paper upstream, not machine-checked proofs. The patch touches kernels, launch shapes and build flags, not the
  protocol's parameters; the A100 runs show that it completes and verifies, not that it is sound.
