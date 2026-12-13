"""R1: a progress line at least every MAX_GAP seconds, including through a silent pip install, and
no long job without a heartbeat."""

import re
import subprocess
import sys
import threading
import time

import pytest

import bella_testlib as lib
import heartbeat
import launch

LINE = re.compile(r"^hb [\w-]+ job=\S+ t=\d+s phase=[a-z]+( step=\d+)?( loss=-?\d+\.\d{4})?( tok_s=\d+)?$")
# STUB_PIP_SLEEP_CALLS: how many pip calls are silent for STUB_PIP_SLEEP s (default all); later ones return at once.
STUB_PIP = """
import json, os, sys, time
log = os.environ["STUB_PIP_LOG"]
calls = sum(1 for _ in open(log)) if os.path.exists(log) else 0
with open(log, "a") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")
if calls < int(os.environ.get("STUB_PIP_SLEEP_CALLS", "1000000")):
    time.sleep(float(os.environ["STUB_PIP_SLEEP"]))
"""


class Stamped:
    def __init__(self):
        self.lines, self._lock = [], threading.Lock()

    def write(self, s):
        with self._lock:
            for ln in s.splitlines():
                if ln:
                    self.lines.append((time.monotonic(), ln))

    def flush(self):
        pass


def gaps(stamps):
    return [b - a for a, b in zip(stamps, stamps[1:])]


@pytest.mark.contract
def test_heartbeat_interval():
    assert heartbeat.INTERVAL == 60 and heartbeat.MAX_GAP == 120
    with pytest.raises(ValueError):
        heartbeat.Heartbeat("x", interval=121)
    out = Stamped()
    t0 = time.monotonic()
    with heartbeat.Heartbeat("unit", interval=0.2, stream=out) as hb:
        hb.update(phase="train", step=3, loss=1.5, tok_s=1234.5)
        time.sleep(1.5)  # the main thread is busy; the thread keeps talking
        with pytest.raises(ValueError):
            hb.update(phase="secret-data")
    stamps = [t0] + [t for t, _ in out.lines]
    assert len(out.lines) >= 7
    # Scaled: interval 0.2 s stands for 60 s, so the 120 s bound is 0.4 s.
    assert max(gaps(stamps)) <= 0.4, gaps(stamps)
    for _, ln in out.lines:
        assert LINE.match(ln), ln
    assert "step=3 loss=1.5000 tok_s=1234" in out.lines[-1][1]


def stub_pip(tmp_path, seconds):
    d = tmp_path / "stub"
    (d / "pip").mkdir(parents=True)
    (d / "pip" / "__init__.py").write_text("")
    (d / "pip" / "__main__.py").write_text(STUB_PIP)
    log = tmp_path / "pip-argv.jsonl"
    return d, log, {"PYTHONPATH": str(d), "STUB_PIP_LOG": str(log), "STUB_PIP_SLEEP": str(seconds),
                    "TMPDIR": str(tmp_path)}


def install_under_stub(keys, tmp_path, sleep_s, *args, silent_calls: int | None = None):
    d, log, extra = stub_pip(tmp_path, sleep_s)
    if silent_calls is not None:
        extra["STUB_PIP_SLEEP_CALLS"] = str(silent_calls)
    env = lib.make_env(keys, **extra)
    cmd = [sys.executable, str(lib.BELLA / "install.py"), "--target", str(tmp_path / "lib"), *args]
    live = lib.Live(cmd, env)
    t0 = time.monotonic()
    rc = live.finish(timeout=sleep_s * 4 + 120)
    return rc, [t0] + [t for t, _ in live.lines], live, log


def assert_pip_flags(log):
    import json

    calls = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert calls and calls[0][0] == "--disable-pip-version-check"
    for argv in calls:
        assert {"--require-hashes", "--only-binary=:all:", "--no-deps", "--no-cache-dir"} <= set(argv), argv


@pytest.mark.contract
def test_heartbeat_covers_slow_install_scaled(keys, tmp_path):
    # Scaled to 1 s / 2 s; test_heartbeat_covers_slow_install runs the same at 60 s / 120 s.
    rc, stamps, live, log = install_under_stub(keys, tmp_path, 3.5, "--heartbeat-interval", "1", "--budget", "60")
    assert rc != 0  # the stub installs nothing; the point is the silence in between
    hb = [ln for _, ln in live.lines if ln.startswith("hb install")]
    assert len(hb) >= 4 and all(LINE.match(ln) for ln in hb)
    assert max(gaps(stamps)) <= 2.0, gaps(stamps)
    assert_pip_flags(log)


@pytest.mark.slow
def test_heartbeat_covers_slow_install(keys, tmp_path):
    # One real-scale silence (125 s, past MAX_GAP at the default 60 s interval): the download. The install call that
    # follows returns at once, so the check spends the window once, not twice.
    rc, stamps, live, log = install_under_stub(keys, tmp_path, 125, "--budget", "600", silent_calls=1)
    assert rc != 0
    assert len([ln for _, ln in live.lines if ln.startswith("hb install")]) >= 3
    assert max(gaps(stamps)) <= heartbeat.MAX_GAP, gaps(stamps)
    assert_pip_flags(log)


def test_install_stops_at_budget(keys, tmp_path):
    rc, _, live, _ = install_under_stub(keys, tmp_path, 30, "--budget", "2", "--heartbeat-interval", "1")
    assert rc == 4
    assert "budget of 2 s spent during download" in live.text() and "--wheelhouse" in live.text()


@pytest.mark.contract
def test_long_job_without_heartbeat_refused(tmp_path):
    for script in launch.STAGES.values():
        assert launch.check_job(lib.BELLA / script) is None, script
    for name in ("lora_smoke.py", "bench.py", "install.py"):
        assert launch.declarations(lib.BELLA / name) == {"LONG_JOB": True, "HEARTBEAT": True}
    cases = {"no_decl.py": "x = 1\n", "no_hb.py": "LONG_JOB = True\n",
             "unused.py": "LONG_JOB = True\nHEARTBEAT = True\n"}
    for name, src in cases.items():
        (tmp_path / name).write_text(src)
        assert launch.check_job(tmp_path / name)
        r = subprocess.run([sys.executable, str(lib.BELLA / "launch.py"), "check-job", str(tmp_path / name)],
                           capture_output=True, text=True, timeout=lib.T(60))
        assert r.returncode == 7 and "refusing" in r.stderr
    (tmp_path / "short.py").write_text("LONG_JOB = False\n")
    assert launch.check_job(tmp_path / "short.py") is None
    assert "check-job" in (lib.BELLA / "run.sh").read_text()


RELAY = """
import sys
sys.path.insert(0, sys.argv[1])
import launch
child = [sys.executable, "-u", "-c", "import time; print('child: one line', flush=True); time.sleep(3)"]
launch.set_subreaper(1)  # production runs subreaper_check() before any relay
sys.exit(launch.relay(child, interval=0.5))
"""


@pytest.mark.contract
def test_relay_watchdog_speaks_for_a_silent_child(tmp_path):
    live = lib.Live([sys.executable, "-u", "-c", RELAY, str(lib.BELLA)], {"PATH": "/usr/bin:/bin"})
    t0 = time.monotonic()
    assert live.finish(timeout=60) == 0
    texts = [ln for _, ln in live.lines]
    assert texts[0] == "child: one line"
    alive = [t for t, ln in live.lines if re.fullmatch(r"launch: alive t=\d+s", ln)]
    assert len(alive) >= 4, texts  # 3 s of silence at a 0.5 s interval
    stamps = [t0] + [t for t, _ in live.lines]
    assert max(gaps(stamps)) <= 1.0 + 0.5, gaps(stamps)  # interval plus the watchdog's poll


SHA = "0123456789abcdef" * 4


@pytest.mark.parametrize("line", [
    "launch: seal the blob to age1qypqxpq9qcrsszg2pvxq6rs0zqg3yyc5z5tpwxqergd3c8g7rusqmwn7f2 (key id 0123456789abcdef); "
    "paste it into BELLA_SEALED and run this cell again",
    "launch: sealed blob refused: not sealed to this kernel's key; nothing ran",
    "launch: sealed path unavailable (the image's cryptography 50.x does not load); nothing ran; stop the server",
    "launch: kernel log at DEBUG; nothing ran; stop the server (TESTBED.md step 0)",
    "launch: no kernel id; nothing ran; stop the server (TESTBED.md step 0)",
    f"launch: bundle sha256 {SHA} verified",
    f"launch: exit 75; session time left ~1h02m of 4h (operator); bundle sha256 {SHA}; rerun",
    "launch: exit 143; session time left ~0h00m of 8.5h (heuristic); bundle sha256 none; stop",
    "launch: exit -9; session time left unknown of 4h (unknown); bundle sha256 none; stop",
])
def test_launcher_lines_are_progress_lines(line):
    """launch.py's own lines that a saved notebook may hold: the panel lines, the bundle line, the session line."""
    assert heartbeat.PROGRESS_RE.fullmatch(line)


@pytest.mark.parametrize("line", [
    "launch: panel shown; nothing ran",
    "launch: panel shown; nothing ran; if it does not show connected stop the server (TESTBED.md step 0) hf_x",
    "launch: secrets box shown; nothing ran; if no box appears stop the server (TESTBED.md step 0)",
    "launch: panel never connected; nothing ran; stop the server",
    "launch: panel hf_x; nothing ran; stop the server (TESTBED.md step 0)",
    f"launch: bundle sha256 {SHA.upper()} verified",
    f"launch: bundle sha256 {SHA[:-1]} verified",
    f"launch: bundle sha256 {SHA} verified; secret",
    "launch: exit 75; session time left ~1h02m of 4h (operator); rerun",  # the line before the bundle field
    f"launch: exit 75; session time left ~1h02m of 4h (operator); bundle sha256 {SHA}; maybe",
    f"launch: exit 75; session time left ~1h02m of 4h (portal); bundle sha256 {SHA}; rerun",
    f"launch: exit 75; session time left ~1h02m of 1e-05h (operator); bundle sha256 {SHA}; rerun",
    "launch: exit 7\u0665; session time left unknown of 4h (unknown); bundle sha256 none; stop",
    "launch: bundle not verified (no BUNDLE.json); Stop the server and upload a fresh bella.tar.gz in a new session",
])
def test_launcher_line_variants_are_not_progress_lines(line):
    assert not heartbeat.PROGRESS_RE.fullmatch(line)


def test_panel_text_is_fixed_and_no_widget_text_is_left():
    assert heartbeat.PANEL_TEXT == "bella: launch panel" and not heartbeat.PROGRESS_RE.fullmatch(heartbeat.PANEL_TEXT)
    assert not [n for n in dir(heartbeat) if n.startswith("WIDGET")]


def test_launch_lines_are_the_vocabulary():
    for line in (launch.SEALED_UNAVAILABLE_LINE, launch.PANEL_DEBUG_LINE, launch.PANEL_NO_ID_LINE,
                 *(launch.SEALED_REFUSED.format(why=w) for w in heartbeat.SEALED_REASONS)):
        assert heartbeat.PROGRESS_RE.fullmatch(line), line
    # A refusal never carries free text, and the seal line only a well-formed age recipient.
    assert not heartbeat.PROGRESS_RE.fullmatch(launch.SEALED_REFUSED.format(why="ZWNobyB0aGUgcGFzdGU="))
    assert not heartbeat.PROGRESS_RE.fullmatch(launch.SEAL_LINE.format(recipient="age1" + "b" * 58, key_id="0" * 16))
    assert not hasattr(launch, "PENDING_LINE") and not hasattr(launch, "PANEL_NEVER_LINE")
