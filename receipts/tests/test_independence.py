"""The verifier shares no code with the producer: only hashlib (stdlib) and cryptography's Ed25519 primitive
(with the exception class its verify raises)."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from helpers import RECEIPTS, base_case, key_from_seed, sign_case

from clara_receipts import dsse

VERIFIER = RECEIPTS / "verify" / "clara_receipts_verify"
PRODUCER = RECEIPTS / "clara_receipts"
# Third-party modules the verifier may import. jsonschema/referencing check the schemas; the
# producer never imports them, so nothing is shared through them.
VERIFIER_THIRD_PARTY = {
    "cryptography.exceptions",
    "cryptography.hazmat.primitives.asymmetric.ed25519",
    "jsonschema",
    "referencing",
    "referencing.jsonschema",
}


def _imports(path: Path) -> set[str]:
    mods = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"relative import in {path}"
            mods.add(node.module)
        elif isinstance(node, ast.Call) and getattr(node.func, "id", None) == "__import__":
            raise AssertionError(f"dynamic import in {path}")
    return mods


def _package_imports(pkg: Path) -> dict[Path, set[str]]:
    return {p: _imports(p) for p in sorted(pkg.rglob("*.py"))}


def test_independence_verifier_imports():
    for path, mods in _package_imports(VERIFIER).items():
        for m in mods:
            root = m.split(".")[0]
            if root in sys.stdlib_module_names:
                assert root != "importlib", f"{path}: importlib"
                continue
            if root == "clara_receipts_verify":
                continue
            assert m in VERIFIER_THIRD_PARTY, f"{path} imports {m}"


def test_independence_producer_does_not_import_verifier():
    for path, mods in _package_imports(PRODUCER).items():
        roots = {m.split(".")[0] for m in mods}
        assert "clara_receipts_verify" not in roots, path
        assert not roots & {"jsonschema", "referencing"}, path


def test_independence_shared_surface_is_hashlib_and_ed25519():
    def third_party_and_hash(pkg):
        out = set()
        for mods in _package_imports(pkg).values():
            out |= {m for m in mods if m.split(".")[0] not in sys.stdlib_module_names or m == "hashlib"}
        return out - {m for m in out if m.startswith(("clara_receipts", "clara_receipts_verify"))}

    shared = third_party_and_hash(VERIFIER) & third_party_and_hash(PRODUCER)
    # cryptography.exceptions is the InvalidSignature class the Ed25519 verify primitive raises;
    # the producer uses it only to check ssh-agent signatures.
    assert shared == {"hashlib", "cryptography.hazmat.primitives.asymmetric.ed25519", "cryptography.exceptions"}


def test_independence_verifier_runs_without_producer(tmp_path):
    case = base_case()
    key = key_from_seed(b"\x05" * 32)
    _, env_bytes = sign_case(case, key)
    (tmp_path / "r.json").write_bytes(env_bytes)
    (tmp_path / "pub.pem").write_bytes(dsse.public_pem(key.public_key()))
    (tmp_path / "m.json").write_bytes(case["manifest_bytes"])
    code = (
        "import sys; sys.modules['clara_receipts'] = None\n"
        "from clara_receipts_verify.cli import main\n"
        f"sys.exit(main([{str(tmp_path / 'r.json')!r}, '--pubkey', {str(tmp_path / 'pub.pem')!r},"
        f" '--snapshot', {str(tmp_path / 'm.json')!r}]))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert b'"ok":true' in proc.stdout
