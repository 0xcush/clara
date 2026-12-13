# Merkle test vectors

Copied unchanged from transparency-dev/merkle at commit `c39fbf350a405f68571bf4c42a6a518eb0a46a4b`
(2026-10-12), Apache License 2.0 (https://github.com/transparency-dev/merkle/blob/c39fbf350a405f68571bf4c42a6a518eb0a46a4b/LICENSE):

| Here | Upstream | Git object id |
|---|---|---|
| `inclusion/` (98 files) | https://github.com/transparency-dev/merkle/tree/c39fbf350a405f68571bf4c42a6a518eb0a46a4b/testdata/inclusion | tree `5d22d12c8f783024de934d36aa8fc31627f0d0ab` |
| `testonly/constants.go` | https://github.com/transparency-dev/merkle/blob/c39fbf350a405f68571bf4c42a6a518eb0a46a4b/testonly/constants.go | blob `364768643dc584cc4613d681e5082933d840fb4c` |

`inclusion/` is the RFC 6962 inclusion-proof probe set upstream's `proof/verify_test.go` runs against
its `VerifyInclusion` (`leafIdx` zero-based, hashes standard base64, `wantErr` the expected outcome),
written by `cmd/proofgen` from the tree over `LeafInputs()`. `constants.go` holds those leaf inputs, the
node hashes of the 8-leaf tree and the root for every size 0..8. `constants.go` is Copyright 2019 Google LLC, `cmd/proofgen` Copyright 2025
Google LLC.

Check the copy byte for byte: in a clone of upstream, `git rev-parse c39fbf35:testdata/inclusion` and
`git rev-parse c39fbf35:testonly/constants.go` print the ids above, and so do
`git rev-parse HEAD:receipts/tests/vectors/merkle/inclusion` and
`git hash-object receipts/tests/vectors/merkle/testonly/constants.go` here.
