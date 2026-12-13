RFC 8785 (JCS) known-answer vectors, copied verbatim from the `test/assets/{input,outhex}` directories of the
`rfc8785` 0.1.4 sdist (https://pypi.org/project/rfc8785/0.1.4/), which takes them unchanged from the reference
implementation https://github.com/cyberphone/json-canonicalization. Apache License 2.0, see `LICENSE`.

Only vectors whose values core emits are used: strings, objects, arrays, booleans and null. `values` mixes in
JSON numbers; `test_jcs.py` drops its `numbers` member from both the input and the expected bytes.
