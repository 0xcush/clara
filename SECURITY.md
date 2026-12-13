# Security policy

## Reporting a vulnerability

Report vulnerabilities through GitHub private vulnerability reporting on this repository
(Security tab, "Report a vulnerability"). Do not open a public issue for a security problem.

Include the affected component (core, receipts, evals, training, fhe, mpc, bella), the version or commit,
and steps to reproduce. Reports on the receipt signing and verification code, the encrypted and two-party
inference code, and the bella threat model are in scope.

## Scope

The components and their threat models are described in `receipts/THREAT_MODEL.md`, `mpc/THREAT_MODEL.md`,
and `bella/THREAT_MODEL.md`. A report that breaks a stated guarantee in one of them is a vulnerability.
A report on something a threat model lists as out of scope is a normal issue.
