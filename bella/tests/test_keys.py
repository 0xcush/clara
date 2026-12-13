"""The operator recipient is in the bundle and the bundle holds no private key material: manifest.py check
(and so manifest.py bundle) and gate.py verify-bundle refuse an age identity, a private key block,
HF_TOKEN set to a value, a file named like an age identity, and a placeholder or malformed
keys/recipient.txt. Every fake is built here at test time, in a tmp dir."""

import json
import shutil
import subprocess
import sys

import pytest
from pyrage import x25519

import bella_testlib as lib
import gate
import manifest
from keys import blob

OPERATOR_RECIPIENT = "age1nuhvx7armrs73aqgllleanmmkel34mwg4rf4czzdyzfrznndzv3qxqkr97"
PREFIX = "AGE-SECRET-KEY-"
TOKEN_VAR = "HF_TOKEN"


def bundle_copy(tmp_path, evalpack=False):
    """A stamped copy of the bundle. With `evalpack`, it carries an evalpack/ and its record, as every real cut does
    (lib.plant_evalpack; in a cut on the node the copy holds the shipped one either way)."""
    bundle = lib.copy_bundle(tmp_path / "bella")
    lib.stamp_bundle(bundle, evalpack=lib.plant_evalpack(bundle) if evalpack else None)
    return bundle


def verify_bundle(bundle) -> subprocess.CompletedProcess:
    """gate.py verify-bundle as run.sh runs it: the copy's own gate, isolated."""
    return subprocess.run([sys.executable, "-I", "-S", "-B", str(bundle / "gate.py"), "verify-bundle"],
                          capture_output=True, text=True, timeout=lib.T(60))


@pytest.mark.contract
def test_recipient_is_the_operator_recipient():
    lines = [ln for ln in (lib.BELLA / "keys" / "recipient.txt").read_text().splitlines()
             if ln.strip() and not ln.startswith("#")]
    assert lines == [OPERATOR_RECIPIENT]
    assert blob.is_recipient(OPERATOR_RECIPIENT) and not blob.is_identity(OPERATOR_RECIPIENT)
    assert str(x25519.Recipient.from_str(OPERATOR_RECIPIENT)) == OPERATOR_RECIPIENT
    assert gate.recipient_problem(lib.BELLA) is None


@pytest.mark.contract
def test_recipient_bech32_matches_pyrage():
    """The stdlib Bech32 check the gate and the launcher use agrees with pyrage."""
    for _ in range(20):
        ident = x25519.Identity.generate()
        assert blob.is_identity(str(ident)) and blob.is_identity(str(ident).lower())
        assert blob.is_recipient(str(ident.to_public()))
        assert not blob.is_recipient(str(ident)) and not blob.is_identity(str(ident.to_public()))
    r = OPERATOR_RECIPIENT
    for bad in (r[:-1], r[:-1] + ("q" if r[-1] != "q" else "p"), r.upper()[:10] + r[10:], "age1", "PLACEHOLDER", ""):
        assert not blob.is_recipient(bad), bad


@pytest.mark.contract
@pytest.mark.parametrize("variant", ["placeholder", "garbage", "identity", "two-recipients", "empty", "missing"])
def test_recipient_placeholder_or_malformed_fails_bundle_gate(tmp_path, variant):
    """manifest.py check, manifest.py bundle and gate.py verify-bundle (exit 8) all refuse a bundle
    whose keys/recipient.txt is not exactly one age recipient."""
    recipient_gate(tmp_path, variant)


@pytest.mark.contract
@pytest.mark.parametrize("variant", ["placeholder", "missing"])
def test_recipient_placeholder_fails_bundle_gate_with_an_evalpack(tmp_path, variant):
    """The same refusal on a copy that carries evalpack/ and its record (testbed, Nov 2026: a restamp that dropped the
    record made the clean copy fail verify-bundle with exit 3 before the recipient was ever looked at)."""
    recipient_gate(tmp_path, variant, evalpack=True)


def recipient_gate(tmp_path, variant, evalpack=False):
    bundle = bundle_copy(tmp_path, evalpack)
    clean = verify_bundle(bundle)
    assert manifest.check(bundle) == [] and clean.returncode == 0, clean.stderr
    rf = bundle / "keys" / "recipient.txt"
    other = x25519.Identity.generate()
    body = {"placeholder": "# not set\nPLACEHOLDER\n", "garbage": "age1notarecipient\n",
            "identity": f"{other.to_public()}x\n", "two-recipients": f"{OPERATOR_RECIPIENT}\n{other.to_public()}\n",
            "empty": "# nothing\n", "missing": None}[variant]
    if body is None:
        rf.unlink()
    else:
        rf.write_text(body)
    lib.stamp_bundle(bundle)
    why = gate.recipient_problem(bundle)
    assert why is not None and why.startswith("keys/recipient.txt: ")
    assert why in manifest.check(bundle)
    with pytest.raises(SystemExit, match="refusing to bundle, check failed"):
        lib.cut(bundle, tmp_path / "b.tar.gz")
    r = verify_bundle(bundle)
    assert r.returncode == 8 and "keys/recipient.txt" in r.stderr, r.stdout + r.stderr


def test_recipient_placeholder_refuses_real_run(keys, tmp_path):
    """A real run of a bundle cut with the placeholder stops at the bundle gate, exit 8, before any
    stage or log; the same bundle with the recipient goes past it."""
    script, env, bundle = lib.real_run(keys, tmp_path)
    (bundle / "keys" / "recipient.txt").write_text("# the operator host age recipient\nPLACEHOLDER\n")
    lib.stamp_bundle(bundle)
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 8 and "keys/recipient.txt: still the placeholder" in r.stderr, r.stdout + r.stderr
    assert "contract suite" not in r.stdout + r.stderr
    assert not list(keys.root.rglob("commands.log.age"))


def material() -> dict[str, tuple[str, str, str]]:
    """kind -> (bundle path, content, the problem named). Built at runtime; never committed."""
    ident = str(x25519.Identity.generate())
    tok = "hf_" + "Ab3" * 12
    pem = "-----BEGIN {}PRIVATE KEY{}-----\n{}\n-----END {}PRIVATE KEY{}-----\n"
    return {
        "age-identity": ("notes.md", f"key: {ident}\n", "age identity"),
        "age-identity-lower": ("tools/cfg.py", f"K = '{ident.lower()}'\n", "age identity"),
        "age-prefix-junk": ("docs.md", f"{PREFIX}NOTBECH32-but-a-key\n", "age identity"),
        "age-prefix-lower": ("x.txt", f"{PREFIX.lower()}1zz\n", "age identity"),
        "openssh": ("a.md", pem.format("OPENSSH ", "", "b3BlbnNzaC1rZXktdjE", "OPENSSH ", ""), "private key header"),
        "pem-rsa": ("b.md", pem.format("RSA ", "", "MIIEow", "RSA ", ""), "private key header"),
        "pem-pkcs8": ("c.md", pem.format("", "", "MIIEvQ", "", ""), "private key header"),
        "pem-encrypted": ("d.md", pem.format("ENCRYPTED ", "", "MIIFHz", "ENCRYPTED ", ""), "private key header"),
        "pgp": ("e.md", pem.format("PGP ", " BLOCK", "lQOYBG", "PGP ", " BLOCK"), "private key header"),
        "hf-token-env": ("tools/extra.sh", f"export HF_TOKEN={tok}\n", "HF_TOKEN with a value"),
        "hf-token-quoted": ("cfg.py", f'{TOKEN_VAR} = "x"\n', "HF_TOKEN with a value"),
        "hf-token-short": ("run2.sh", f"{TOKEN_VAR}=abcdefgh ./job\n", "HF_TOKEN with a value"),
        "identity-name": ("my-identity.txt", "nothing\n", "named like an age identity file"),
        "age-key-name": ("job.age-key", "nothing\n", "named like an age identity file"),
        "keys-txt": ("conf/keys.txt", "nothing\n", "named like an age identity file"),
        "txt-under-keys": ("keys/job1.txt", "nothing\n", "named like an age identity file"),
        "txt-under-nested-keys": ("tools/keys/operator.txt", "nothing\n", "named like an age identity file"),
    }


@pytest.mark.contract
@pytest.mark.parametrize("kind", sorted(material()))
def test_secret_key_material_fails_manifest_and_bundle_gate(tmp_path, kind):
    """One planted item of each kind: manifest.py check names it, manifest.py bundle refuses, and
    gate.py verify-bundle exits 3 on a bundle that lists it (an uploaded bundle cut around the
    check)."""
    secret_gate(tmp_path, kind)


@pytest.mark.contract
@pytest.mark.parametrize("kind", ["age-identity", "txt-under-keys"])
def test_secret_key_material_fails_bundle_gate_with_an_evalpack(tmp_path, kind):
    """The same refusals, with the key-material message, on a copy that carries evalpack/ and its record: the gate
    names the planted secret, not an evalpack mismatch."""
    secret_gate(tmp_path, kind, evalpack=True)


def secret_gate(tmp_path, kind, evalpack=False):
    rel, content, what = material()[kind]
    bundle = bundle_copy(tmp_path, evalpack)
    p = bundle / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    problems = manifest.check(bundle)
    assert any(pr.startswith(rel) and pr.endswith(what) or pr.startswith(f"{rel}:") and what in pr
               for pr in problems), problems
    lib.stamp_bundle(bundle)
    with pytest.raises(SystemExit, match="refusing to bundle, check failed"):
        lib.cut(bundle, tmp_path / "b.tar.gz")
    r = verify_bundle(bundle)
    assert r.returncode == 3 and f"bundle {rel}" in r.stderr and what in r.stderr, r.stdout + r.stderr
    assert "key material in the bundle" in r.stderr and f"bundle {gate.EVALPACK}" not in r.stderr, r.stderr


@pytest.mark.contract
def test_an_evalpack_copy_keeps_its_record_through_every_restamp(tmp_path):
    """evalpack/ and its BUNDLE.json record travel together through lib.stamp_bundle: the copy passes verify-bundle,
    a restamp after a change keeps the record, and the gate still refuses the copy with the record dropped or with
    evalpack/ gone, so the pack is checked rather than ignored."""
    bundle = bundle_copy(tmp_path, evalpack=True)
    pack = json.loads((bundle / "BUNDLE.json").read_text())["evalpack"]
    assert gate.bundle_problems(bundle) == [] and verify_bundle(bundle).returncode == 0
    (bundle / "notes.md").write_text("a change\n")
    lib.stamp_bundle(bundle)
    assert json.loads((bundle / "BUNDLE.json").read_text())["evalpack"] == pack
    assert gate.bundle_problems(bundle) == []
    info = json.loads((bundle / "BUNDLE.json").read_text())
    del info["evalpack"]
    (bundle / "BUNDLE.json").write_text(json.dumps(info))
    r = verify_bundle(bundle)
    assert r.returncode == 3 and "records no evalpack" in r.stderr, r.stderr
    lib.stamp_bundle(bundle, evalpack=pack)
    assert gate.bundle_problems(bundle) == []
    shutil.rmtree(bundle / gate.EVALPACK)
    assert any(p.endswith("recorded source missing") for p in gate.bundle_problems(bundle))
    lib.stamp_bundle(bundle)
    assert "evalpack" not in json.loads((bundle / "BUNDLE.json").read_text())
    assert gate.bundle_problems(bundle) == []


@pytest.mark.contract
def test_secret_key_material_in_bundle_json_fails_gate(tmp_path):
    """BUNDLE.json is not in its own listing, so the gate scans it as well."""
    bundle = bundle_copy(tmp_path)
    info = json.loads((bundle / "BUNDLE.json").read_text())
    info["note"] = str(x25519.Identity.generate())
    (bundle / "BUNDLE.json").write_text(json.dumps(info))
    r = verify_bundle(bundle)
    assert r.returncode == 3 and "BUNDLE.json:1: age identity" in r.stderr, r.stderr


@pytest.mark.contract
def test_secret_not_key_material_passes(tmp_path):
    """References and prose pass: the bare prefix, the prefix and '1' before a non-alphanumeric,
    HF_TOKEN read from a variable or left empty, the recipient, a wrapped job key."""
    bundle = bundle_copy(tmp_path)
    (bundle / "notes.md").write_text(
        f"An identity line starts {PREFIX}\nredact pattern {PREFIX}1[0-9A-Z]{{20,}}\nHF_TOKEN=$HF_TOKEN\n"
        'HF_TOKEN=""\nexport HF_TOKEN="${CKPT}"\nmake_env(HF_TOKEN=token, BELLA_JOB=job)\n'
        f"recipient {OPERATOR_RECIPIENT}\n")
    assert manifest.check(bundle) == []
    assert gate.key_material_problems(bundle) == []


# Characters a joined scan that drops only whitespace, Cf, Mn, Me and a filler list let through: the
# braille blank (So) and backspace (Cc) from the re-attack, other controls, and a sample of
# non-ASCII letters, symbols, marks, selectors and fillers. The printable-ASCII projection drops all.
SPLITTERS = ["\u2800", "\x08", "\x00", "\x07", "\x1b", "\x7f", "\x85", "\u00a0", "\u00e9", "\u2028", "\u3000",
             "\u2022", "\u034f", "\ufe0e", "\U000e0100", "\u3164", "\u17b4", "\u115f", "\u0301", "\u20dd",
             "\U0001f600", "\u200b"]
TOKENS = {"age identity": lambda: str(x25519.Identity.generate()),
          "Hugging Face hf_ token": lambda: "hf_" + "Ab3" * 12,
          "GitHub token ghp_": lambda: "ghp_" + "Xy7" * 12,
          "GitHub token github_pat_": lambda: "github_pat_" + "Qr5_" * 10}
SPLIT_MSG = "(split by whitespace or characters outside printable ASCII)"


def scan_root(tmp_path):
    root = tmp_path / "t"
    (root / "keys").mkdir(parents=True)
    (root / "keys" / "recipient.txt").write_text(OPERATOR_RECIPIENT + "\n")
    return root


@pytest.mark.contract
@pytest.mark.parametrize("sep", SPLITTERS, ids=[f"U+{ord(c):04X}" for c in SPLITTERS])
@pytest.mark.parametrize("what", sorted(TOKENS))
def test_secret_split_by_non_ascii_or_control_refused(tmp_path, what, sep):
    """A token with any character outside printable ASCII inserted, at offsets inside the prefix and
    inside the body, is refused by the joined scan (the printable-ASCII projection), with its
    message; manifest.py check exits 1 and the key-material gate names the age identity."""
    token = TOKENS[what]()
    pattern = what.rsplit(" ", 1)[0] if what.startswith("GitHub") else what
    root = scan_root(tmp_path)
    p = root / "notes.md"
    for at in (2, 6, 9, 20, len(token) - 3):
        p.write_text(f"see below\n{token[:at]}{sep}{token[at:]}\nend\n")
        problems = manifest.check(root)
        # A NUL makes the file binary, which manifest.py refuses before any pattern runs.
        assert f"notes.md: {pattern} {SPLIT_MSG}" in problems or any(
            pr.startswith("notes.md:") and pr.endswith(f": {pattern}") for pr in problems) or (
            sep == "\x00" and "notes.md: binary content (NUL bytes)" in problems), (at, problems)
        assert manifest.main(["check", "--root", str(root)]) == 1
        if what == "age identity":
            assert gate.key_material_problems(root), at


@pytest.mark.contract
@pytest.mark.parametrize("sep", ["\u2800", "\x08"], ids=["U+2800", "U+0008"])
def test_secret_split_inside_prefix_reported_at_its_line(tmp_path, sep):
    """Split inside the age prefix, before the '1', no fragment matches on its raw line: the
    ascii-only projection of that line refuses it, at its line number. Split across lines, only the
    joined scan sees it, without a line."""
    token = TOKENS["age identity"]()
    root = scan_root(tmp_path)
    p = root / "notes.md"
    p.write_text(f"see below\n{token[:8]}{sep}{token[8:]}\nend\n")
    assert manifest.check(root) == ["notes.md:2: age identity"]
    p.write_text(f"see below\n{token[:8]}\n{token[8:]}\nend\n")
    assert f"notes.md: age identity {SPLIT_MSG}" in manifest.check(root)
    p.write_text(f"see below\n{token}\nend\n")
    problems = manifest.check(root)
    assert "notes.md:2: age identity" in problems and f"notes.md: age identity {SPLIT_MSG}" not in problems


def hf_forms() -> dict[str, str]:
    """Assignments of a value to the HF token variable the pattern must refuse. Built at test time."""
    v, tok = TOKEN_VAR, "hf_" + "Zq9" * 4
    return {"ansi-c": f"{v}=$'{tok}'\n", "locale": f'{v}=$"{tok}"\n', "append": f"{v}+={tok}\n",
            "append-quoted": f'{v}+="{tok}"\n', "continuation": f"export {v}=\\\n{tok}\n",
            "continuation-crlf": f"{v}=\\\r\n{tok}\n", "spaced": f'{v} = "{tok}"\n', "plain": f"{v}={tok}\n",
            "single-quoted": f"{v}='{tok}'\n", "split-by-braille": f"{v}=hf_\u2800{'Zq9' * 4}\n"}


@pytest.mark.contract
@pytest.mark.parametrize("form", sorted(hf_forms()))
def test_secret_hf_token_assignment_forms_refused(tmp_path, form):
    """The token variable assigned an ANSI-C or locale string, appended to with +=, or given its
    value after a backslash-newline: each is refused by the bundle scan and the key-material gate."""
    root = scan_root(tmp_path)
    (root / "run2.sh").write_text(hf_forms()[form])
    problems = manifest.check(root)
    assert any("HF_TOKEN with a value" in pr for pr in problems), problems
    assert any("HF_TOKEN with a value" in pr for pr in gate.key_material_problems(root))


@pytest.mark.contract
@pytest.mark.parametrize("sep", ["\x08", "\u2800", "\u034f", "\ufe0e", "\u3164", "\x00"],
                         ids=["U+0008", "U+2800", "U+034F", "U+FE0E", "U+3164", "U+0000"])
@pytest.mark.parametrize("value", ["p@ssw0rd", "p@ssw0rd-extra-secret-value", "s3cr3t/+=x!", "$'v'", '"v"'])
def test_secret_hf_token_split_keyword_refused_like_raw(tmp_path, sep, value):
    """A character outside printable ASCII inside the keyword hides no assignment the raw rule
    refuses: the raw rules run again on the text with only that junk dropped, so an unquoted value
    of any eight non-space characters is refused, while prose and short keyword arguments stay clean."""
    clean = f"{TOKEN_VAR}={value}\n"
    assert gate.secret_findings(clean) == [(1, "HF_TOKEN with a value")]
    split = f"{TOKEN_VAR[:6]}{sep}{TOKEN_VAR[6:]}={value}\n"
    assert gate.secret_findings(split) == [(1, "HF_TOKEN with a value")]
    assert gate.secret_findings(f"{TOKEN_VAR[:6]}{sep}{TOKEN_VAR[6:]}=x, a value\nmake(B=1)\n") == []
    root = scan_root(tmp_path)
    (root / "run2.sh").write_text(split)
    if sep == "\x00":
        assert "run2.sh: binary content (NUL bytes)" in manifest.check(root)
    else:
        assert "run2.sh:1: HF_TOKEN with a value" in manifest.check(root)
    assert "run2.sh:1: HF_TOKEN with a value" in gate.key_material_problems(root)


@pytest.mark.contract
@pytest.mark.parametrize("sep", ["\u200b", "\ufeff"], ids=["U+200B", "U+FEFF"])
def test_secret_hf_token_zero_width_or_bom_in_keyword_refused(sep):
    for name in (f"{TOKEN_VAR[:6]}{sep}{TOKEN_VAR[6:]}", f"{TOKEN_VAR[:3]}{sep}{TOKEN_VAR[3:]}"):
        assert gate.secret_findings(f"{name}=p@ssw0rd\n") == [(1, "HF_TOKEN with a value")], name


@pytest.mark.contract
def test_secret_both_passes_number_lines_by_lf_only():
    """U+2028, U+0085 and FF break lines for str.splitlines, not for an editor or grep: a raw hit and
    a projected hit on the fourth LF-delimited line are both reported at line 4."""
    head = "a\u2028b\nc\x85d\r\ne\x0cf\n"
    assert gate.secret_findings(head + f"{TOKEN_VAR}=p@ssw0rd\n") == [(4, "HF_TOKEN with a value")]
    assert gate.secret_findings(head + f"{TOKEN_VAR[:6]}\u200b{TOKEN_VAR[6:]}=p@ssw0rd\n") == [
        (4, "HF_TOKEN with a value")]


@pytest.mark.contract
@pytest.mark.parametrize("lead", ["", "x=1\ny=2\n"], ids=["line1", "line3"])
def test_secret_hf_token_shell_continuation_in_keyword_refused(lead):
    """A backslash-newline inside the keyword is one shell logical line: refused at its first line,
    in a two- and a three-line chain; an escaped backslash at the end of a line does not join."""
    at = lead.count("\n") + 1
    for text in (f"{TOKEN_VAR[:6]}\\\n{TOKEN_VAR[6:]}=p@ssw0rd\n",
                 f"{TOKEN_VAR[:3]}\\\n{TOKEN_VAR[3:6]}\\\r\n{TOKEN_VAR[6:]}=p@ssw0rd\n"):
        assert gate.secret_findings(lead + text) == [(at, "HF_TOKEN with a value")], text
    assert gate.secret_findings(lead + f"a=\\\\\n{TOKEN_VAR}=\n") == []


@pytest.mark.contract
@pytest.mark.parametrize("rel", ["keys/Recipient.txt", "keys/RECIPIENT.TXT", "KEYS/recipient.txt", "Keys/job.TXT",
                                 "tools/keys/recipient.txt", "keys/recipient.txt.bak.txt"])
def test_secret_only_exact_recipient_path_exempt(tmp_path, rel):
    """Only the exact path keys/recipient.txt is exempt from the identity-file name rule; any other
    .txt under a keys/ dir, in any case, is refused."""
    root = scan_root(tmp_path)
    assert gate.key_name_problem("keys/recipient.txt") is None and manifest.check(root) == []
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(OPERATOR_RECIPIENT + "\n")
    assert gate.key_name_problem(rel) == "named like an age identity file"
    assert f"{rel}: named like an age identity file" in manifest.check(root)
    assert f"{rel}: named like an age identity file" in gate.key_material_problems(root)


@pytest.mark.contract
def test_secret_scan_real_tree_clean(tmp_path):
    """The real bella/ tree, a cut bundle and the session layout pass both scans: the extended
    joined scan and the key-material gate find nothing legitimate."""
    assert manifest.check(lib.BELLA) == []
    assert gate.key_material_problems(lib.BELLA) == []
    bundle = lib.session_home(tmp_path / "home")
    assert manifest.check(bundle) == [] and gate.key_material_problems(bundle) == []
    assert verify_bundle(bundle).returncode == 0


def test_key_entry_documented_as_operator_delivered():
    """THREAT_MODEL.md: the key entry row says operator-delivered, puts the JupyterHub proxy and
    platform staff inside the trust boundary during a live session, labels it not protected there,
    and says where the private keys live."""
    text = (lib.BELLA / "THREAT_MODEL.md").read_text()
    rows = [ln for ln in text.splitlines() if ln.startswith("| Key entry")]
    assert len(rows) == 1, rows
    row = rows[0]
    for item in ("`operator-delivered`", "JupyterHub proxy", "platform staff", "trust boundary", "getpass",
                 "/dev/shm/clara-<job>/job.key", "wrapped to the operator recipient", "key_entry"):
        assert item in row, item
    assert row.rstrip().endswith("| `not protected` during the session |"), row
    keys_section = text.split("## Where the private keys live", 1)[1].split("\n## ", 1)[0]
    for item in ("~/.config/clara", "never", "tmpfs", "wrapped to the operator recipient"):
        assert item in keys_section, item


def test_key_entry_wrapped_job_key_may_ride_in_bundle(keys, tmp_path):
    """A job key wrapped to the operator recipient is ciphertext: the bundle checks pass it."""
    import pyrage

    bundle = bundle_copy(tmp_path)
    ident = x25519.Identity.generate()
    (bundle / "keys" / "job-j1.key.age").write_bytes(pyrage.encrypt(f"{ident}\n".encode(), [keys.operator.to_public()]))
    assert manifest.check(bundle) == []
    lib.stamp_bundle(bundle)
    assert verify_bundle(bundle).returncode == 0
    shutil.rmtree(bundle)


def test_hf_token_caught_in_spellings_that_escape_the_assignment_rule():
    """The HF_TOKEN-with-a-value rule misses these spellings; the `hf_` pattern is the guard that catches a real token in them."""
    tok = "hf_" + "Ab3" * 12
    for text in ("x=${HF_TOKEN:=" + tok + "}\n", "import os\nos.environ[\"HF_TOKEN\"] = \"" + tok + "\"\n"):
        assert "Hugging Face hf_ token" in [w for _, w in gate.secret_findings(text)], text
