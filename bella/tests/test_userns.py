"""Real runs inside a user namespace, the way srt's sandbox (and possibly the pod) presents the
filesystem: root-owned paths show as the kernel overflowuid. the ownership check refused / there
and every sandboxed real run exited 5 while the suite was green on the host. Runs the real-run
cleanup tests under bwrap; inside a namespace already (the harness under srt) the whole suite is
that case, so this one has nothing to add and says so.

Two ways the bwrap run can fail that are not findings about bella, each a skip with its reason and
nothing else: bwrap itself refusing the namespace (exit 1, no output from the child, a known
`bwrap: ` refusal on stderr), and an interpreter whose resolution run.sh would refuse inside any
namespace (a node owned by another uid below the trust root, shown there as the overflowuid)."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import bella_testlib as lib

# bwrap's own die() messages when the kernel or a policy (sysctl, AppArmor, seccomp, a container)
# denies the unprivileged namespace or the mounts it needs; bwrap exits 1 on each. Checked against
# the strings of bubblewrap 0.9.0; older releases say "creating" and newer ones "create a".
BWRAP_REFUSALS = re.compile(
    r"^bwrap: (setting up uid map|setting up gid map|No permissions to creat(e|e a|ing) new namespace"
    r"|Creating new namespace failed|Can't mount proc on "
    r"|Failed to make / slave|Failed to mount tmpfs|cannot open /proc/sys/user/max_user_namespaces)",
    re.M)


def in_user_namespace() -> bool:
    try:
        return open("/proc/self/uid_map").read().split() != ["0", "0", "4294967295"]
    except OSError:
        return False


def bwrap_refusal(returncode: int, stdout: str, stderr: str) -> str | None:
    """The refusal line when bwrap never started the child because the namespace was denied, else
    None: any other failure is the test's to report."""
    if returncode != 1 or stdout.strip():
        return None
    first = stderr.strip().splitlines()[:1]
    return first[0] if first and BWRAP_REFUSALS.match(first[0]) else None


def interpreter_problem(exe: str, trust: Path) -> str | None:
    """Why run.sh's recorded-path check would refuse `exe` inside a user namespace, else None. It
    walks the path as run.sh does (recorded_problem: every node and each symlink hop); inside a
    namespace a node owned by another uid shows as the overflowuid, accepted only on `trust` and
    the directories above it (the tests' $HOME sits below `trust`)."""
    me, trust = os.getuid(), os.path.realpath(trust)

    def bad(node: str) -> str | None:
        st = os.lstat(node)
        if st.st_uid == me or trust == node or trust.startswith(node.rstrip("/") + "/"):
            return None
        return f"{node} (uid {st.st_uid})"

    cur, rest, hops = "/", exe.lstrip("/").split("/"), 0
    if why := bad("/"):
        return why
    while rest:
        comp = rest.pop(0)
        if comp in ("", "."):
            continue
        if comp == "..":
            cur = os.path.dirname(cur)
            continue
        node = os.path.join(cur, comp)
        if why := bad(node):
            return why
        if os.path.islink(node):
            hops += 1
            if hops > 40:
                return f"{exe}: more than 40 symlinks"
            target = os.readlink(node)
            if target.startswith("/"):
                cur = "/"
            rest = target.lstrip("/").split("/") + rest
            continue
        cur = node
    return None


def test_real_runs_pass_inside_a_user_namespace():
    if in_user_namespace():
        pytest.skip("already inside a user namespace: every real-run test in this suite runs there")
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed: no unprivileged user namespace to test in")
    tmp = os.path.expanduser("~/.cache/clara-userns-tmp")  # under $HOME, as srt's sbtmp
    os.makedirs(tmp, exist_ok=True)
    if why := interpreter_problem(sys.executable, Path(tmp)):
        pytest.skip(f"interpreter {sys.executable} resolves through {why}: inside a namespace that node shows as "
                    f"the overflowuid below the trust root and run.sh refuses it; run from an interpreter under $HOME "
                    f"(uv's python) to exercise this")
    cmd = ["bwrap", "--unshare-user", "--uid", str(os.getuid()), "--gid", str(os.getgid()), "--bind", "/", "/",
           "--dev", "/dev", "--tmpfs", "/dev/shm", "--proc", "/proc", "--setenv", "TMPDIR", tmp, "--",
           sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
           str(lib.BELLA / "tests" / "test_runsh_cleanup.py"), str(lib.BELLA / "tests" / "test_image_chain.py")]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=lib.T(600), cwd=lib.BELLA.parent)
    if refusal := bwrap_refusal(r.returncode, r.stdout, r.stderr):
        pytest.skip(f"no user namespace available here (bwrap exit 1): {refusal[:200]}")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-1000:]
    assert "65534" not in r.stdout


@pytest.mark.parametrize("rc, out, err, refused", [
    (1, "", "bwrap: setting up uid map: Permission denied\n", True),
    (1, "", "bwrap: No permissions to creating new namespace, likely because the kernel does not allow "
            "non-privileged user namespaces.\n", True),
    (1, "", "bwrap: No permissions to create new namespace, likely because the kernel does not allow "
            "non-privileged user namespaces. See <https://deb.li/bubblewrap> or "
            "<file:///usr/share/doc/bubblewrap/README.Debian.gz>.\n", True),
    (1, "", "bwrap: No permissions to create a new namespace, likely because the kernel does not allow "
            "non-privileged user namespaces. See <https://deb.li/bubblewrap>\n", True),
    (1, "", "bwrap: Creating new namespace failed: No space left on device\n", True),
    (1, "", "bwrap: Can't mount proc on /newroot/proc: Operation not permitted\n", True),
    # Not a refusal: the child ran (pytest output, or another exit status), or bwrap failed otherwise.
    (1, "1 failed, 9 passed\n", "bwrap: setting up uid map: Permission denied\n", False),
    (2, "", "bwrap: setting up uid map: Permission denied\n", False),
    (1, "", "bwrap: execvp /nonexistent/python: No such file or directory\n", False),
    (1, "", "E   PermissionError: Operation not permitted\n", False),
    (0, "10 passed\n", "", False),
])
def test_bwrap_refusal_needs_exit_1_no_child_output_and_a_known_message(rc, out, err, refused):
    assert (bwrap_refusal(rc, out, err) is not None) is refused


def test_interpreter_problem_names_a_foreign_node_below_the_trust_root(tmp_path):
    trust = tmp_path / "trust"
    trust.mkdir()
    mine = tmp_path / "bin" / "python"
    mine.parent.mkdir()
    mine.write_text("")
    link = tmp_path / "venv-python"
    link.symlink_to(mine)
    assert interpreter_problem(str(link), trust) is None
    foreign = next((p for p in ("/usr/bin/env", "/bin/sh") if os.lstat(p).st_uid != os.getuid()), None)
    if foreign is None:
        pytest.skip("no file owned by another uid to point at")
    hop = tmp_path / "system-python"
    hop.symlink_to(foreign)
    why = interpreter_problem(str(hop), trust)
    assert why is not None and "(uid " in why and not why.startswith(str(tmp_path))
