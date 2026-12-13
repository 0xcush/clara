# Threat model: clara_receipts v1

Labels: `proven` holds under the assumptions stated
next to it; `measured` is a number from a run; anything else is listed under "Not proven".

## Assets and parties

- **Signing key**: one Ed25519 key per signer. It exists only on the signing host. It never goes to the RedCLARA/CEDIA BELLA II
  testbed (a shared JupyterHub whose home directory is synced to a remote store readable by operators), into
  `bella/`, into anything staged for upload, into this repository, or into a push to that remote store. It
  follows that testbed jobs cannot sign receipts; receipts for testbed runs are signed on the signing host.
- **Signer**: the process on the signing host that holds the key. Trusted to say which model, commit and chunks it used; not
  trusted for anything a verifier can recompute.
- **Verifier**: anyone holding a receipt and the signer's public key, obtained out of band. It needs no
  secret and runs `clara_receipts_verify`, which shares no code with the producer.
- **Adversary**: sees and rewrites receipts, manifests and artefacts in transit or at rest (including on the
  testbed and in its remote store), and can obtain receipts for inputs of its choice. Without the key it cannot sign.

## Proven

Assuming Ed25519 is EUF-CMA secure, SHA-256 is collision resistant, and the verifier holds the signer's
real public key. The argument is written out on paper, not machine-checked (paper claim C7).

1. **Integrity and origin of bound fields.** A receipt that verifies was signed by the key holder over
   exactly its payload bytes. DSSE signs `PAE(payloadType, payload)`, so there is no re-serialisation
   between signature and content. Every field in the statement and predicate is in those bytes; changing
   any of them without the key is a forgery against EUF-CMA. With artefacts, each bound digest pins its
   file (question, answer, weights, adapter, every core input, output and certificate) up to SHA-256
   collisions.
2. **Inclusion of each cited chunk in the snapshot.** For every citation, `leaf_hash` is recomputed from
   chunk id and chunk digest, and the inclusion proof is checked against the signed `root` and signed
   `tree_size` with the algorithm of RFC 9162 section 2.1.3.2, applied strictly: `tree_size == 0`, a negative
   index, `index >= tree_size`, a path with elements left when `sn` reaches 0 and a path that ends before
   `sn` reaches 0 all fail. A proof that passes for a chunk that is not that leaf of the signed tree
   yields a SHA-256 collision, so the chunk is the leaf at `leaf_index` of the tree the signer committed
   to (C9). The proof alone does not pin the tree size
   for every index (leaves 0..3 of a 5-leaf tree have the same path shape in trees of 6..8 leaves);
   the size is pinned because it is signed together with the root, and with the manifest the verifier
   also checks root, size, leaf order and snapshot id against the manifest's leaves.

The tamper suite and the external vectors are evidence that the code implements these checks, not
further claims: every single-field mutation the schemas generate (C8), the re-signed proof mutations, and
transparency-dev/merkle's inclusion probes are rejected by the verifier.

## Measured

Nothing in v1.

## Not proven

- **Answer correctness.** That the answer is true, follows from the cited chunks, or cites the relevant
  chunks. A citation shows only that the chunk was in the snapshot.
- **That the weights were run.** `weights_sha256`, `adapter_sha256` and `code_commit` are the signer's
  statement of what it used; nothing checks that this model and commit produced the answer. zkVM proofs
  are out of scope for v1.
- **Time and freshness.** There is no timestamp, freshness, ordering or revocation. A receipt can be
  replayed, and an older receipt for the same question is indistinguishable from a newer one.
- **Anything after key compromise.** Whoever holds the key can sign any receipt, including backdated ones;
  without a transparency log or timestamp, receipts made before a compromise cannot be told apart from
  those made after it.
- **Core optimality.** `certificate_sha256` binds the certificate bytes; checking the certificate is
  `clara_core`'s verifier's job.
- **Source authenticity.** The snapshot proves what was hashed, not where the documents came from.
- **Signer-asserted fields.** A lying key holder can change, undetected, what nothing outside the receipt
  pins: `model.name`, `code_commit`, which chunks are cited and in what order, and spans within chunk
  bounds. `test_tamper_resigned_statement_rejected_unless_signer_asserted` asserts this split.

## Key handling

- The signer accepts a passphrase-encrypted PKCS#8 PEM Ed25519 key (the passphrase comes from an
  environment variable named on the command line, or a file descriptor; never from argv, which other
  local users can read through `/proc`), or an Ed25519 key held by ssh-agent, named by its public key.
  An unencrypted PKCS#8 key is refused unless `--allow-unencrypted-key` is given.
- Key files must be regular files (no symlinks), owned by the caller and mode 0600 or stricter; the check
  is made on the open descriptor.
- The passphrase protects the key file at rest against someone who copies it (a backup, a misplaced
  file); it does not protect against code running as the signer while the key is loaded. With ssh-agent
  the private key never enters the signer process, but any process that can reach the agent socket can
  have it sign anything.
- Encryption is PKCS#8 PBES2 (`openssl genpkey -aes-256-cbc` writes PBKDF2-HMAC-SHA256 with AES-256-CBC).
  Its strength against offline guessing is the passphrase's; choose a long random one.
- Tests use throwaway keys from fixed seeds or `secrets`, written to temp directories, with passphrases
  generated per run. No key file or passphrase is committed.
