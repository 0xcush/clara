"""run.sh's own ownership checks, extracted from run.sh and run with one command replaced by a shell
function: `stat` (tested via injected stat) and `getent` (tested via injected getent). No seam in
run.sh, and none a real run could reach (it re-executes under env -i). The real ownership and group
database on a node are not exercised here: heuristic until a root-capable CI job exists. Not skipped
anywhere: a renamed or moved function fails the extraction."""

import os
import re
import subprocess
from pathlib import Path

import bella_testlib as lib


def extract(name: str) -> str:
    m = re.search(rf"(?ms)^    {name}\(\) \{{\n.*?^    \}}\n", (lib.BELLA / "run.sh").read_text())
    assert m, f"run.sh no longer defines {name}() where this test expects it"
    return m.group(0)


TRUST = ("above_trust_root", "ovf_ok")


def run_fn(name: str, override: str, path, *deps: str, ovf: str = "", home: str = "/home/user") -> str:
    """ovf: the overflow uid run.sh accepts inside a user namespace (empty: the host); home: the
    run's $HOME, the trust root."""
    fns = "".join(extract(n) for n in (*TRUST, *deps, name))
    script = f"ovf={ovf}\nhome_real={home}\n{override}\n{fns}\n{name} \"$1\"\n"
    return subprocess.run(["bash", "-c", script, name, str(path)], capture_output=True, text=True,
                          timeout=lib.T(30)).stdout.strip()


def owner_problem(path, fake_stat, ovf=""):
    return run_fn("owner_problem", f"stat() {{\n{fake_stat}\n}}", path, ovf=ovf)


def chain_problem(path, fake_getent, ovf="", home="/home/user"):
    return run_fn("chain_problem", f"getent() {{\n{fake_getent}\n}}", path, "node_problem", ovf=ovf, home=home)


def overflow_uid(tmp_path, uid_map: str) -> str:
    m, o = tmp_path / "uid_map", tmp_path / "overflowuid"
    m.write_text(uid_map)
    o.write_text("65534\n")
    script = f"{extract('userns_overflow_uid')}\nuserns_overflow_uid {m} {o}\n"
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=lib.T(30)).stdout.strip()


def test_extraction_fails_loudly_on_a_missing_function():
    import pytest

    with pytest.raises(AssertionError, match="no longer defines no_such_fn"):
        extract("no_such_fn")
    for name in ("userns_overflow_uid", "above_trust_root", "ovf_ok", "owner_problem", "node_problem", "chain_problem", "recorded_problem",
                 "image_problem"):
        assert extract(name)


def test_owner_check_refuses_a_root_owned_binary_under_a_user_writable_dir_tested_via_injected_stat(tmp_path):
    """Tested via injected stat, not shown on a real node: every path reports root ownership and
    mode 755, so only the run user's real write access to an ancestor can refuse, and it does."""
    d = tmp_path / "img" / "bin"
    d.mkdir(parents=True)
    binary = d / "python3"
    binary.write_bytes(b"ELF")
    binary.chmod(0o555)
    d.chmod(0o555)
    try:
        assert owner_problem(binary, 'echo "0 755"') == f"{tmp_path / 'img'} is writable by this user"
        assert owner_problem("/usr/bin", 'echo "0 755"') == ""
        assert owner_problem(binary, 'echo "0 775"') == f"{binary} is group- or other-writable"
        assert owner_problem(binary, 'echo "1000 555"') == f"{binary} is not root-owned"
    finally:
        d.chmod(0o755)


def real_ovf() -> str:
    """What run.sh computes here: the overflowuid inside a user namespace, empty on the host."""
    script = f"{extract('userns_overflow_uid')}\nuserns_overflow_uid /proc/self/uid_map /proc/sys/kernel/overflowuid\n"
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=lib.T(30)).stdout.strip()


def test_private_group_exception_cannot_widen_tested_via_injected_getent():
    """Tested via injected getent: a group-writable dir of this user's own group passes only while
    that group has no members; the same path is refused once the group gains one, and when the
    group database gives no answer."""
    base = Path.home() / f".bella-test-group-{os.getpid()}"
    d = base / "bin"
    d.mkdir(parents=True)
    d.chmod(0o755)  # explicit modes: the result must not depend on the umask (0002 under srt)
    base.chmod(0o775)
    gid = os.getgid()
    env = {"ovf": real_ovf(), "home": os.path.realpath(Path.home())}
    try:
        assert os.stat(base).st_gid == gid and os.stat(base).st_uid == os.getuid()
        assert chain_problem(d, f'echo "self:x:{gid}:"', **env) == ""
        assert chain_problem(d, f'echo "self:x:{gid}:alice"', **env) == f"{base} is writable by group {gid}"
        assert chain_problem(d, "return 2", **env) == f"{base} is writable by group {gid}"
    finally:
        base.chmod(0o755)
        d.rmdir()
        base.rmdir()


def node_problem(path, fake_stat, ovf="", home="/home/user"):
    return run_fn("node_problem", f"stat() {{\n{fake_stat}\n}}\ngetent() {{\necho 'self:x:1000:'\n}}", path,
                  ovf=ovf, home=home)


def test_overflow_uid_is_accepted_only_inside_a_user_namespace_above_the_trust_root(tmp_path):
    """Heuristic, tested via injected uid_map and stat: in a user namespace an unmapped owner can't
    be told apart from root, so the overflowuid is accepted only on $HOME's strict ancestors (/ and
    /home), never group- or other-writable there; on the host it is a real user and refused."""
    assert overflow_uid(tmp_path, "         0          0 4294967295\n") == ""
    assert overflow_uid(tmp_path, "         0       1000          1\n") == "65534"
    root_like = 'echo "65534|65534|755|directory"'
    for p in ("/", "/home", "/usr", "/home/user", "/home/user/venv"):  # identity map: refused anywhere
        assert node_problem(p, root_like) == f"{p} is owned by uid 65534", p
    for p in ("/", "/home"):  # namespace, above the trust root: accepted
        assert node_problem(p, root_like, ovf="65534") == "", p
    for p in ("/usr", "/home/user", "/home/user/venv"):  # at or under $HOME, or off its path: refused
        assert node_problem(p, root_like, ovf="65534") == f"{p} is owned by uid 65534", p
    for mode in ("757", "775"):  # other- or group-writable unmapped ancestor: refused in both
        bad = f'echo "65534|65534|{mode}|directory"'
        assert node_problem("/home", bad, ovf="65534") == "/home is owned by uid 65534"
        assert node_problem("/home", bad) == "/home is owned by uid 65534"
    assert owner_problem("/usr/bin", 'echo "65534 755"', ovf="65534") == "/usr/bin is not root-owned"
    assert owner_problem("/", 'echo "65534 755"', ovf="65534") == ""


def test_overflow_uid_only_when_no_uid_map_line_covers_it(tmp_path):
    """Tested via injected uid_map: the overflowuid counts as unmapped only when no line maps it. A wide pod map
    (0 100000 65536) maps 65534, a real user in the namespace: nothing is returned and the host rules apply, so a
    65534-owned / is refused. The srt and bwrap map (1000 1000 1) leaves 65534 unmapped: / and /home still pass."""
    assert overflow_uid(tmp_path, "         0     100000      65536\n") == ""
    assert overflow_uid(tmp_path, "         0     100000       1000\n      1000       1000          1\n") == "65534"
    assert overflow_uid(tmp_path, "      1000       1000          1\n     65534     200000          1\n") == ""
    assert overflow_uid(tmp_path, "      1000       1000          1\n") == "65534"
    # The range end, pinned: [65534, 65535) covers 65534; [65533, 65534) stops just short of it.
    assert overflow_uid(tmp_path, "     65534       1000          1\n") == ""
    assert overflow_uid(tmp_path, "     65533       1000          1\n") == "65534"
    root_like = 'echo "65534|65534|755|directory"'
    for p in ("/", "/home"):
        assert node_problem(p, root_like, ovf=overflow_uid(tmp_path, "      1000       1000          1\n")) == "", p
        assert node_problem(p, root_like, ovf=overflow_uid(tmp_path, "         0     100000      65536\n")) == \
            f"{p} is owned by uid 65534", p
