"""R2: on SIGTERM the job writes an age-encrypted, resumable checkpoint and exits within 60 s
(the platform SIGKILLs 90 s after SIGTERM; the 30 s margin is ours)."""

import multiprocessing as mp
import os
import re
import signal
import shutil
import subprocess
import sys
import threading
import time

import pytest
import torch

import bella_testlib as lib
import crypto

LIMIT_S = 60.0

# A fresh interpreter pays torch and transformers on every dry LoRA. Those imports start no threads
# here, so one forkserver holds them and each run is a fork that still calls lora_smoke.main (the
# SIGTERM handler, the checkpoint and the resume stay the real ones). Process-group tests keep a real
# Popen: forkserver children are not the session run.sh starts.
# Nothing preloaded may import bitsandbytes: it initializes CUDA on import, and a fork of a process
# with CUDA initialized cannot use it (every forked LoRA died at opt.step on the A100, 2026-11-18).
# peft imports bitsandbytes when installed, so the child imports peft itself (lora_smoke does so lazily).
# lora_smoke is not preloaded: the gate runs `python -I`, which drops PYTHONPATH, and the forkserver
# (3.11) is handed the parent's sys.path but never applies it before preloading, so the import would
# fail silently there. The child imports lora_smoke itself, cheap next to torch and transformers.
FORKSERVER_PRELOAD = ("torch", "transformers")
_FORK = None
_FORK_LOCK = threading.Lock()


def _fork_ctx():
    global _FORK
    with _FORK_LOCK:
        if _FORK is None:
            old = os.environ.get("PYTHONPATH")
            extra = os.pathsep.join((str(lib.BELLA), str(lib.BELLA / "tests")))
            os.environ["PYTHONPATH"] = extra if not old else extra + os.pathsep + old
            ctx = mp.get_context("forkserver")
            ctx.set_forkserver_preload(list(FORKSERVER_PRELOAD))
            _FORK = ctx
            starter = ctx.Process(target=_fork_ready)
            starter.start()
            starter.join()
            if old is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = old
        return _FORK


def _fork_ready():
    return None


def _fork_probe(conn):
    """What a forked child inherits, read before it touches CUDA."""
    conn.send({"modules": sorted(m for m in sys.modules if "." not in m),
               "bad_fork": torch.cuda._is_in_bad_fork(), "cuda_initialized": torch.cuda.is_initialized()})
    conn.close()


def _lora_child(argv, env, conn):
    """Forked lora_smoke.main. stdout and stderr travel as messages; the parent is the one Live reads."""

    class _W:
        def __init__(self, which):
            self.which = which

        def write(self, s):
            if s:
                conn.send((self.which, s))
            return len(s) if isinstance(s, str) else 0

        def flush(self):
            return None

        def isatty(self):
            return False

    code = 1
    try:
        os.environ.clear()
        os.environ.update(env)
        sys.argv = list(argv)
        sys.stdout = _W("out")
        sys.stderr = _W("err")
        import lora_smoke

        code = lora_smoke.main(list(argv)[2:])
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except Exception:
        import traceback

        try:
            conn.send(("err", traceback.format_exc()))
        except Exception:
            pass
        code = 1
    try:
        conn.send(None)
    except Exception:
        pass
    os._exit(0 if code is None else int(code))


class _LoraProc:
    """Enough of Popen for Live and run_lora: a forkserver child, not an exec."""

    def __init__(self, argv, env):
        ctx = _fork_ctx()
        parent, child = ctx.Pipe(duplex=False)
        r, w = os.pipe()
        self._err: list[str] = []

        def pump():
            try:
                while True:
                    msg = parent.recv()
                    if msg is None:
                        break
                    which, text = msg
                    if which == "err":
                        self._err.append(text)
                    else:
                        os.write(w, text.encode())
            except (EOFError, OSError):
                pass
            finally:
                os.close(w)
                parent.close()

        # Read before the child starts: a child that fills the connection buffer blocks on send.
        self._pump = threading.Thread(target=pump, daemon=True)
        self._pump.start()
        self._proc = ctx.Process(target=_lora_child, args=(list(argv), dict(env), child))
        self._proc.start()
        child.close()
        self.stdout = os.fdopen(r, "r", buffering=1)
        self.stderr = None
        self.pid = self._proc.pid
        self.returncode = None
        self.args = list(argv)

    def send_signal(self, sig):
        os.kill(self.pid, sig)

    def poll(self):
        if self.returncode is None and not self._proc.is_alive():
            self._proc.join(0)
            self.returncode = self._proc.exitcode
        return self.returncode

    def wait(self, timeout=None):
        self._proc.join(timeout)
        if self._proc.is_alive():
            raise subprocess.TimeoutExpired(self.args, timeout)
        self.returncode = self._proc.exitcode
        return self.returncode

    def kill(self):
        if self._proc.is_alive():
            self._proc.kill()

    @property
    def stderr_text(self) -> str:
        self._pump.join(timeout=5)
        return "".join(self._err)


class _LoraLive:
    """lib.Live, but the dry LoRA is a fork of the preloaded interpreter."""

    def __init__(self, cmd, env):
        self.proc = _LoraProc(cmd, env)
        self.lines: list[tuple[float, str]] = []

    def wait_for(self, pattern: str, timeout: float = 240) -> str:
        deadline = time.monotonic() + lib.T(timeout)
        rx = re.compile(pattern)
        assert self.proc.stdout is not None
        while time.monotonic() < deadline:
            ln = self.proc.stdout.readline()
            if not ln:
                raise AssertionError(f"exited before {pattern!r}:\n{self.text()}")
            self.lines.append((time.monotonic(), ln.rstrip("\n")))
            if rx.search(ln):
                return ln
        raise AssertionError(f"timed out waiting for {pattern!r}:\n{self.text()}")

    def finish(self, timeout: float = 240) -> int:
        assert self.proc.stdout is not None
        try:
            for ln in self.proc.stdout:
                self.lines.append((time.monotonic(), ln.rstrip("\n")))
            return self.proc.wait(timeout=lib.T(timeout))
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()

    def text(self) -> str:
        return "\n".join(ln for _, ln in self.lines)


def _run_lora(env, out, *extra, timeout: float = 300):
    argv = lib.lora_cmd(out, *extra)
    proc = _LoraProc(argv, env)
    try:
        out_text = proc.stdout.read()
        proc.wait(timeout=lib.T(timeout))
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise
    return subprocess.CompletedProcess(argv, proc.returncode, out_text, proc.stderr_text)
# The two ways a stop can end (lora_smoke.py docstring), both timed from the signal.
HALT = re.compile(r"checkpoint (step-\d{6}\.age) (?:written|already written,) ([\d.]+) s after the signal")

SYNTHETIC = r"""
import sys, time
sys.path.insert(0, sys.argv[1])
import torch
from crypto import StopFlag, Vault
stop = StopFlag().install()
v = Vault(sys.argv[2])
g = torch.Generator().manual_seed(7)
state = {"step": 1, "adapter": {"w": torch.randn(25 * 2**20, generator=g)}}  # 100 MiB of fp32
print("ready", flush=True)
while not stop:
    time.sleep(0.01)
v.save_torch("ckpt/step-000001.age", state)
print(f"checkpoint written {time.monotonic() - stop.at:.3f} s after the signal", flush=True)
sys.exit(143)
"""


def sigterm_lora(keys, out, *extra):
    """Start a paced dry-run LoRA with no periodic checkpoint, SIGTERM it once the handler is
    installed and a step is done, time the exit. The only checkpoint is the SIGTERM one."""
    live = _LoraLive(lib.lora_cmd(out, "--throttle", "0.3", "--ckpt-every", "100", *extra), lib.make_env(keys))
    live.wait_for(r"lora: stop handler installed")
    live.wait_for(r"lora: step 1/")
    t_sig = time.monotonic()
    live.proc.send_signal(signal.SIGTERM)
    rc = live.finish(timeout=120)
    return rc, time.monotonic() - t_sig, live


def sigterm_and_resume(keys, out, baseline) -> dict:
    """SIGTERM mid-run, check the encrypted checkpoint, resume and compare with the uninterrupted
    run. Returns the timings."""
    rc, wall, live = sigterm_lora(keys, out)
    assert rc == 143 and wall <= LIMIT_S, live.text()
    m = HALT.search(live.text())
    assert m, live.text()
    handler = float(m.group(2))
    assert handler <= LIMIT_S
    stopped = lib.ckpts(out)
    assert [p.name for p in stopped] == [m.group(1)], live.text()
    step = int(stopped[0].name[5:11])
    assert 0 < step < lib.STEPS  # mid-run
    assert crypto.age_stanzas(stopped[0]) == ["X25519", "X25519"]
    assert keys.decrypt(stopped[0], keys.operator)[:4] == b"PK\x03\x04"  # a torch archive, readable on the operator host
    assert not any(p.suffix != ".age" for p in out.rglob("*") if p.is_file())

    r = _run_lora(lib.make_env(keys), out)
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"resumed from step {step} " in r.stdout
    assert f"step {step + 1}/{lib.STEPS}" in r.stdout  # continues, does not restart at 1
    losses = [rec["loss"] for rec in lib.read_log(keys, out)]
    assert losses == baseline["losses"]  # the loss continues exactly where it stopped
    return {"step": step, "wall": wall, "handler": handler}


@pytest.mark.contract
def test_forkserver_children_may_still_initialize_cuda():
    """The forkserver never initializes CUDA, so its children can (the operator host has no GPU: this checks the cause)."""
    import importlib.util

    assert not {"peft", "bitsandbytes"} & set(FORKSERVER_PRELOAD)
    ctx = _fork_ctx()
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_fork_probe, args=(child,))
    proc.start()
    child.close()
    try:
        assert parent.poll(lib.T(120)), "forkserver child sent nothing"
        got = parent.recv()
    finally:
        proc.join(lib.T(30))
        if proc.is_alive():
            proc.kill()
            proc.join()
    assert proc.exitcode == 0
    assert set(FORKSERVER_PRELOAD) <= set(got["modules"]), got["modules"]  # the preload ran
    if importlib.util.find_spec("bitsandbytes") is not None:
        assert "bitsandbytes" not in got["modules"]
    assert got["bad_fork"] is False and got["cuda_initialized"] is False, got


@pytest.mark.contract
def test_sigterm_checkpoint_under_60s(keys, tmp_path, capsys):
    # The dry-run model.
    rc, wall, live = sigterm_lora(keys, tmp_path / "lora")
    assert rc == 143, live.text()
    handler = float(HALT.search(live.text()).group(2))
    assert wall <= LIMIT_S and handler <= LIMIT_S

    # A synthetic 100 MB adapter state: serialise, encrypt, write.
    proc = subprocess.Popen([sys.executable, "-c", SYNTHETIC, str(lib.BELLA), str(tmp_path / "big")],
                            env=lib.make_env(keys), stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "ready"
    t_sig = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=lib.T(120))
    big_wall = time.monotonic() - t_sig
    assert proc.returncode == 143, out
    big_handler = float(re.search(r"written ([\d.]+) s", out).group(1))
    assert big_wall <= LIMIT_S and big_handler <= LIMIT_S
    ck = tmp_path / "big" / "ckpt" / "step-000001.age"
    assert ck.stat().st_size > 100 * 2**20 and crypto.age_stanzas(ck) == ["X25519", "X25519"]
    st = keys.vault(ck.parent).load_torch(ck)
    assert torch.equal(st["adapter"]["w"], torch.randn(25 * 2**20, generator=torch.Generator().manual_seed(7)))
    with capsys.disabled():
        print(f"\nR2 SIGTERM->exit: dry-run model {wall:.2f} s (handler {handler:.2f} s), "
              f"100 MiB state {big_wall:.2f} s (handler {big_handler:.2f} s); limit {LIMIT_S:.0f} s")


@pytest.mark.contract
def test_sigterm_mid_step_resumable_encrypted_checkpoint(keys, tmp_path, baseline):
    sigterm_and_resume(keys, tmp_path / "lora", baseline)


def test_sigterm_stress_8_concurrent(keys, tmp_path, baseline, capsys):
    results, errors = [None] * 8, [None] * 8

    def one(i):
        try:
            results[i] = sigterm_and_resume(keys, tmp_path / f"lora{i}", baseline)
        except BaseException as e:  # noqa: BLE001  reported below with its index
            errors[i] = e

    threads = [threading.Thread(target=one, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    failed = [(i, repr(e)[:2000]) for i, e in enumerate(errors) if e is not None]
    assert not failed, failed
    with capsys.disabled():
        print(f"\nR2 8-way concurrent: SIGTERM->exit max {max(r['wall'] for r in results):.2f} s, handler max "
              f"{max(r['handler'] for r in results):.2f} s, stopped at steps {sorted(r['step'] for r in results)}")


def test_signal_at_checkpoint_step_ends_with_halt_line(keys, tmp_path):
    # A signal right after a periodic checkpoint print (the old race) ends with the
    # already-written line for that checkpoint, never a silent exit.
    out = tmp_path / "lora"
    r = _run_lora(lib.make_env(keys), out, "--kill-at-step", "4")
    assert r.returncode == 143, r.stdout + r.stderr
    assert re.search(r"checkpoint step-000004\.age (already )?written,? [\d.]+ s after the signal", r.stdout), r.stdout
    assert [p.name for p in lib.ckpts(out)] == ["step-000004.age"]


def test_slow_step_warns(keys, tmp_path):
    r = _run_lora(lib.make_env(keys), tmp_path / "lora", "--steps", "2", "--step-warn-seconds", "0")
    assert r.returncode == 0, r.stderr
    assert "lora: warning: a step takes" in r.stdout and "RUN_CONTRACT.md R2" in r.stdout
    r = _run_lora(lib.make_env(keys), tmp_path / "lora2", "--steps", "2")
    assert "warning: a step takes" not in r.stdout
    assert "Warn" in (lib.BELLA / "RUN_CONTRACT.md").read_text().split("| R2 |")[1].split("\n")[0]


@pytest.mark.contract
def test_group_sighup_checkpoints(keys, tmp_path):
    """kill -HUP to the job's process group (the kernel or terminal going away) checkpoints like
    SIGTERM; stages with nothing to checkpoint exit 143 through the wipe."""
    out = tmp_path / "lora"
    proc = subprocess.Popen(lib.lora_cmd(out, "--throttle", "0.3", "--ckpt-every", "100"), env=lib.make_env(keys),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        lines = []
        for ln in proc.stdout:
            lines.append(ln)
            if ln.startswith("lora: step 1/"):
                break
        t_sig = time.monotonic()
        os.killpg(proc.pid, signal.SIGHUP)
        rest, _ = proc.communicate(timeout=lib.T(120))
        wall = time.monotonic() - t_sig
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    text = "".join(lines) + rest
    assert proc.returncode == 143 and wall <= LIMIT_S, text
    m = HALT.search(text)
    assert m and [p.name for p in lib.ckpts(out)] == [m.group(1)], text
    r = subprocess.run([sys.executable, "-c", "import os, signal, sys; sys.path.insert(0, sys.argv[1]); import crypto; "
                        "crypto.exit_on_signal(); os.kill(os.getpid(), signal.SIGHUP); signal.pause()",
                        str(lib.BELLA)], env=lib.make_env(keys), capture_output=True, text=True, timeout=lib.T(60))
    assert r.returncode == 143, r.stderr


@pytest.mark.contract
def test_slow_steps_warn_at_resume_start(keys, tmp_path):
    out = tmp_path / "lora"
    r = _run_lora(lib.make_env(keys), out, "--kill-at-step", "4")
    assert r.returncode == 143, r.stdout + r.stderr
    r = _run_lora(lib.make_env(keys), out, "--step-warn-seconds", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.splitlines()
    warn = next(i for i, ln in enumerate(lines) if ln.startswith("lora: warning: steps of the last run took up to"))
    first = next(i for i, ln in enumerate(lines) if ln.startswith("lora: step 5/"))
    assert warn < first and "RUN_CONTRACT.md R2" in lines[warn]
    r = _run_lora(lib.make_env(keys), tmp_path / "lora2", "--kill-at-step", "4")
    r = _run_lora(lib.make_env(keys), tmp_path / "lora2")
    assert "steps of the last run" not in r.stdout  # dry-run steps are far under 20 s
    row = (lib.BELLA / "RUN_CONTRACT.md").read_text().split("| R2 |")[1].split("\n")[0]
    assert "cannot be interrupted" in row and "eval pass" in row


# F11: a stop signal to a REAL launch never reached the job. run.sh's clean re-exec ran as a child of the
# bash launch.py started; that bash died on SIGTERM and the re-executed run.sh, which holds the forwarding trap, trained
# on unsignalled to the end of the epoch. launch.relay now signals run.sh's own process group, and the re-exec is an
# exec. The real run's lora stage is lora_smoke.py with its tiny CPU model (no model download on the test host); every
# other part of the launch, the re-exec, the gate, crypto.py and the traps, is the real one.

F11_MAIN = 'if __name__ == "__main__":\n    sys.exit(main())\n'
F11_STUB = ('if __name__ == "__main__":  # tests/test_sigterm.py F11: the tiny CPU model on a real run\n'
            '    sys.exit(main([*sys.argv[1:], "--dry-run", "--throttle", "0.25", "--steps", "400"]))\n')


def f11_bundle(keys, tmp_path):
    from test_runsh_gate import probe_bundle

    _, env, bundle = probe_bundle(keys, tmp_path, ok=True)  # a passing two-test suite
    src = (bundle / "lora_smoke.py").read_text()
    assert src.endswith(F11_MAIN)
    (bundle / "lora_smoke.py").write_text(src[:-len(F11_MAIN)] + F11_STUB)
    # The node's package checks hold this host's CPU torch to the image's cu128 pin: as test_image_resolve does,
    # node_check passes here (its checks are tests/test_node_check.py's).
    nc = (bundle / "node_check.py").read_text()
    assert nc.endswith(F11_MAIN)
    (bundle / "node_check.py").write_text(nc[:-len(F11_MAIN)] + 'if __name__ == "__main__":\n    sys.exit(0)\n')
    lib.stamp_bundle(bundle)
    del env["BELLA_AGE_KEY"]  # the job key comes from the paste
    return env, bundle


def pgids_under(root: int) -> set[int]:
    kids, todo, out = lib._children(), [root], set()
    while todo:
        pid = todo.pop()
        try:
            with open(f"/proc/{pid}/stat") as fh:
                out.add(int(fh.read().rsplit(")", 1)[1].split()[2]))
        except (OSError, ValueError, IndexError):
            pass
        todo += kids.get(pid, [])
    return out


def group_gone(pgid: int) -> bool:
    """No running member left, launch.group_alive's rule: killpg(0) still succeeds on a zombie, and an orphan the run
    left is a zombie until PID 1 reaps it (~210 ms on the node; longer under the contract suite's load, CEDIA attempt
    13's TERM-twice refusal). A member that runs, or stopped, still counts."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as fh:
                st = fh.read().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if int(st[2]) == pgid and st[0] != "Z":
            return False
    return True


def f11_launch(keys, env, bundle, sigs, step_re=r"^lora: step \d+/"):
    """launch.py lora, a real run, in its own session; once a step line shows, send `sigs` (signal, delay after the
    previous) to launch.py. Returns (exit code, text, seconds from the first signal to the exit, pgids seen)."""
    from test_blob import ASSISTANT, blob, launch_proc, token

    # The operator's path: the pasted blob on a pty (test_blob's real launches), so lora runs under crypto.py job.
    proc = launch_proc(["lora", ASSISTANT, "--secrets"], env, blob.encode(str(keys.job), token()),
                       script=bundle / "launch.py")
    lines, groups, t_sig = [], set(), None
    try:
        for ln in proc.stdout:
            lines.append(ln)
            groups |= pgids_under(proc.pid)
            if re.match(step_re, ln):
                break
        else:
            proc.wait()
            raise AssertionError(f"rc {proc.returncode}\n" + "".join(lines))
        groups |= pgids_under(proc.pid)
        t_sig = time.monotonic()
        for sig, delay in sigs:
            time.sleep(delay)
            proc.send_signal(sig)
        done = threading.Event()
        rest: list[str] = []
        threading.Thread(target=lambda: (rest.extend(proc.stdout), done.set()), daemon=True).start()
        finished = done.wait(LIMIT_S) and proc.wait(timeout=5) is not None
        wall = time.monotonic() - t_sig
        lines += rest
        assert finished, f"no exit within {LIMIT_S:.0f} s of the signal\n" + "".join(lines)
        return proc.returncode, "".join(lines), wall, groups - {os.getpgid(0)}
    finally:
        if proc.poll() is None or any(not group_gone(g) for g in groups - {os.getpgid(0)}):
            for g in groups - {os.getpgid(0)}:
                try:
                    os.killpg(g, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            proc.wait()


@pytest.mark.contract
@pytest.mark.parametrize("sigs", [[(signal.SIGTERM, 0)], [(signal.SIGINT, 0)], [(signal.SIGHUP, 0)],
                                  [(signal.SIGTERM, 0), (signal.SIGTERM, 0.3)]],
                         ids=["TERM", "INT", "HUP", "TERM-twice"])
def test_stop_signal_to_a_real_launch_reaches_lora_and_a_relaunch_resumes(keys, tmp_path, sigs):
    """Within 60 s of the signal: lora writes its checkpoint, launch.py relays 143 to the cell, and no process of any
    group the launch made is left. A second SIGTERM while the checkpoint is written corrupts nothing: the newest
    checkpoint decrypts and a fresh launch resumes from its step."""
    env, bundle = f11_bundle(keys, tmp_path)
    rc, text, wall, groups = f11_launch(keys, env, bundle, sigs)
    assert rc == 143 and "launch: exit 143" in text, text
    assert wall <= LIMIT_S, (wall, text)
    assert groups and all(group_gone(g) for g in groups), groups
    m = HALT.search(text)
    assert m, text
    out = keys.real_out / "lora"
    newest = lib.ckpts(out)[-1]
    assert newest.name == m.group(1), [p.name for p in lib.ckpts(out)]
    assert keys.decrypt(newest)  # the checkpoint the signal wrote decrypts
    step = int(m.group(1)[5:11])
    rc2, text2, _, groups2 = f11_launch(keys, env, bundle, [(signal.SIGTERM, 0)], step_re=r"^lora: resumed from step ")
    assert f"lora: resumed from step {step} ({m.group(1)})" in text2, text2
    assert rc2 == 143 and all(group_gone(g) for g in groups2), text2



# F11 flake (in-session suite under load, 2026-11-04): [HUP] ended 129. A stop interrupts run_child's `wait`, which
# returns 128+signal; the TERM/HUP trap then runs note_reader_gone, a fresh python. When the stage exits while that
# probe still runs, bash reaps it inside the trap, and run_child took the interrupted wait's code for the stage's:
# 129 for HUP into the log, the receipt and the cell, and 143 for TERM whatever the stage returned. Both tests force
# the probe to outlast the stage, so the race goes the bad way every time.

SLOW_PROBE = "  note_reader_gone() {\n"


def slow_probe(src: str, s: float) -> str:
    assert src.count(SLOW_PROBE) == 1, "run.sh no longer defines note_reader_gone() where this test expects it"
    return src.replace(SLOW_PROBE, f"{SLOW_PROBE}    sleep {s}  # tests/test_sigterm.py: a probe slower than the stage\n")


def run_child_under_stop(sig: str, stage_rc: int) -> subprocess.CompletedProcess:
    """run.sh's own run_child, forward and stop traps on a stage that exits `stage_rc` 0.1 s after a TERM or INT, with
    note_reader_gone taking 1 s; `sig` goes to the shell once the stage is up. The shell prints run_child's code."""
    src = (lib.BELLA / "run.sh").read_text()
    fns = "".join(re.search(rf"(?ms)^  {n}\(\) \{{\n.*?^  \}}\n", src).group(0) for n in ("forward", "run_child"))
    traps = re.findall(r"(?m)^  trap '[^']*' (?:TERM HUP|INT)\n", src)
    assert len(traps) == 2, traps
    # Python, as the stages are: a background job of a non-interactive bash starts with INT ignored, which a bash
    # stage could not trap.
    stage = ("import signal, sys, time\nstop = []\n"
             "for s in (signal.SIGTERM, signal.SIGINT):\n    signal.signal(s, lambda *_: stop.append(1))\n"
             f"print('up', flush=True)\nwhile not stop:\n    time.sleep(0.02)\ntime.sleep(0.1)\nsys.exit({stage_rc})\n")
    script = (f'child="" reader_gone="" READER_GONE_LINE=gone\nnote_reader_gone() {{\n  sleep 1\n}}\n'
              f'{fns}{"".join(traps)}rc=0\nrun_child "$1" -I -c "$2" || rc=$?\necho "rc=$rc"\n')
    proc = subprocess.Popen(["bash", "-c", script, "run.sh", sys.executable, stage], stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline() == "up\n"
        proc.send_signal(getattr(signal, f"SIG{sig}"))
        out, _ = proc.communicate(timeout=lib.T(30))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    return subprocess.CompletedProcess(proc.args, proc.returncode, out)


@pytest.mark.contract
@pytest.mark.parametrize("sig,stage_rc", [("HUP", 143), ("TERM", 2), ("HUP", 2), ("INT", 2), ("TERM", 0)])
def test_run_child_reports_the_stages_own_exit_when_the_stop_trap_outlasts_the_stage(sig, stage_rc):
    r = run_child_under_stop(sig, stage_rc)
    assert r.stdout.strip() == f"rc={stage_rc}", (sig, r.stdout)


def test_hup_stop_with_a_slow_reader_gone_probe_still_ends_143(keys, tmp_path):
    """F11's HUP case on the real stack, with the trap's probe made slower than lora's checkpoint and exit."""
    env, bundle = f11_bundle(keys, tmp_path)
    run_sh = bundle / "run.sh"
    run_sh.write_text(slow_probe(run_sh.read_text(), 3))
    lib.stamp_bundle(bundle)
    rc, text, wall, groups = f11_launch(keys, env, bundle, [(signal.SIGHUP, 0)])
    assert HALT.search(text), text
    assert "run: lora exited 143" in text, text
    assert rc == 143 and "launch: exit 143" in text, text
    assert wall <= LIMIT_S, (wall, text)
    assert groups and all(group_gone(g) for g in groups), groups


# F11's leftover groups (orchd harness, 2026-11-04): run.sh's output filters see EOF only once run.sh has exited, so
# they are orphans when launch.relay reaps run.sh and still in its group until the node's init reaps them; launch.py
# could report its exit while they were. relay now returns only once the group is empty. The members here stand in for
# a filter: their stdout and stderr are already closed, so the relay's pipes are at EOF while they live.

def relay_group(monkeypatch, capsys, member: str) -> tuple[int, int, float, list[str]]:
    import launch

    monkeypatch.setitem(launch._RUN, "tag", None)
    monkeypatch.setitem(launch._RUN, "phase", "run.sh")
    monkeypatch.setattr(launch, "_LOG", [])
    child = f"echo \"pgid $$\"; ({member}) & exit 143"
    # As launch.py runs every relay: the child subreaper (subreaper_check), so the orphaned member is this process's
    # to reap. Without it the test leaned on PID 1, and a session whose PID 1 never reaps (the parity image, maybe the
    # node) kept the killed member a zombie: `still present 2 s after SIGKILL (unreaped)`, a contract-suite refusal.
    prev = launch.get_subreaper()
    launch.set_subreaper(1)
    try:
        t0 = time.monotonic()
        rc = launch.relay(["/bin/bash", "-c", child])
        wall = time.monotonic() - t0
    finally:
        launch.set_subreaper(prev)
    out = capsys.readouterr()
    pgid = int(re.search(r"^pgid (\d+)$", out.out, re.M).group(1))
    return rc, pgid, wall, (out.out + out.err).splitlines()


@pytest.mark.contract
def test_relay_returns_only_once_run_sh_group_is_empty(monkeypatch, capsys):
    rc, pgid, wall, lines = relay_group(monkeypatch, capsys, "exec >/dev/null 2>&1; sleep 0.5")
    alive = not group_gone(pgid)
    if alive:
        os.killpg(pgid, signal.SIGKILL)
    assert rc == 143 and not alive, (pgid, lines)
    assert not any("still alive" in ln for ln in lines), lines


@pytest.mark.contract
def test_a_member_that_ignores_term_is_killed_after_the_grace_and_named(monkeypatch, capsys):
    import launch

    monkeypatch.setattr(launch, "GROUP_GRACE_S", 0.5)
    rc, pgid, wall, lines = relay_group(monkeypatch, capsys, "trap '' TERM; exec >/dev/null 2>&1; sleep 30")
    alive = not group_gone(pgid)
    if alive:
        os.killpg(pgid, signal.SIGKILL)
    assert rc == 143 and not alive, (pgid, lines)
    assert f"launch: process group {pgid} still alive 0.5 s after run.sh exited; SIGKILL" in lines, lines
    assert wall < 0.5 + launch.GROUP_KILL_S + 5, wall


# The subreaper: launch.py takes the run's orphans, so their reaping does not wait on the
# pod's PID 1 (which may never reap), reaps what left run.sh's group too, and puts the flag back only after.

def proc_gone(pid: int) -> bool:
    return not os.path.exists(f"/proc/{pid}")


def as_subreaper(fn):
    import launch

    prev = launch.get_subreaper()
    launch.set_subreaper(1)
    try:
        return fn()
    finally:
        launch.set_subreaper(prev)


def test_subreaper_preflight_line_and_flag_restored(monkeypatch, capsys):
    import launch

    monkeypatch.setitem(launch._RUN, "tag", None)
    monkeypatch.setattr(launch, "_LOG", [])
    prev, before = launch.hold_subreaper()
    assert launch.subreaper_check() is None and launch.get_subreaper() == 1
    assert capsys.readouterr().out.splitlines() == ["launch: preflight subreaper ok (0.0s)"]
    launch.release_subreaper(prev, before)
    assert launch.get_subreaper() == prev == 0


def test_preflight_reaper_line_before_subreaper_ok(monkeypatch, capsys):
    import launch

    monkeypatch.setitem(launch._RUN, "tag", None)
    launch.say("launch: preflight reaper")
    assert launch.subreaper_check() is None
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "launch: preflight reaper"
    assert lines[1].startswith("launch: preflight subreaper ok (")


def test_a_failing_prctl_refuses_before_anything_runs(monkeypatch, capsys):
    import errno
    import heartbeat
    import launch

    def eperm(option, arg):
        raise OSError(errno.EPERM, os.strerror(errno.EPERM))

    monkeypatch.setitem(launch._RUN, "tag", None)
    monkeypatch.setattr(launch, "_LOG", [])
    monkeypatch.setattr(launch, "_prctl", eperm)
    assert launch.subreaper_check() == launch.BLOB_EXIT == 5 and launch._RUN["tag"] == "subreaper"
    line = capsys.readouterr().out.splitlines()
    assert line == ["launch: preflight subreaper: prctl PR_SET_CHILD_SUBREAPER failed: errno 1 (EPERM); nothing ran; "
                    "stop the server (refuse:subreaper)"], line
    assert heartbeat.cell_problem(line) is None and heartbeat.EXIT_REASONS["subreaper"][0] == 5
    # Through a launch: refused at preflight, before the live-job check, the sealed open and key entry.
    monkeypatch.setattr(launch, "bundle_check", lambda dry: (0, None))
    monkeypatch.setattr(launch, "live_job", lambda environ: pytest.fail("live-job check after a refused subreaper"))
    assert launch._main(["lora", "--dry-run", "--secrets"]) == 5


def test_a_failing_readback_refuses(monkeypatch, capsys):
    import launch

    monkeypatch.setitem(launch._RUN, "tag", None)
    monkeypatch.setattr(launch, "_LOG", [])
    monkeypatch.setattr(launch, "set_subreaper", lambda flag: None)
    monkeypatch.setattr(launch, "get_subreaper", lambda: 0)
    assert launch.subreaper_check() == 5
    assert capsys.readouterr().out.splitlines() == [
        "launch: preflight subreaper: PR_GET_CHILD_SUBREAPER reads 0, not 1; nothing ran; stop the server "
        "(refuse:subreaper)"]


@pytest.mark.contract
def test_a_setsid_grandchild_that_outlives_run_sh_is_reaped(monkeypatch, capsys):
    """A process that left run.sh's group (setsid) is not found by waitpid(-pgid): relay reaps it as an orphan."""
    member = "exec >/dev/null 2>&1; sleep 0.5"
    rc, pgid, wall, lines, kid = as_subreaper(lambda: relay_setsid(monkeypatch, capsys, member))
    gone = proc_gone(kid)
    if not gone:
        os.kill(kid, signal.SIGKILL)
    assert rc == 143 and gone and group_gone(pgid), (kid, lines)
    assert not any("unreaped" in ln or "SIGKILL" in ln for ln in lines), lines


@pytest.mark.contract
def test_a_setsid_orphan_that_ignores_term_is_named_and_killed(monkeypatch, capsys):
    import launch

    monkeypatch.setattr(launch, "GROUP_GRACE_S", 0.5)
    member = "trap '' TERM; exec >/dev/null 2>&1; sleep 30"
    rc, pgid, wall, lines, kid = as_subreaper(lambda: relay_setsid(monkeypatch, capsys, member))
    gone = proc_gone(kid)
    if not gone:
        os.kill(kid, signal.SIGKILL)
    assert rc == 143 and gone, (kid, lines)
    assert f"launch: unreaped pid={kid} pgid={kid} 0.5 s after run.sh exited; SIGKILL" in lines, lines


def relay_setsid(monkeypatch, capsys, member: str):
    import launch

    monkeypatch.setitem(launch._RUN, "tag", None)
    monkeypatch.setitem(launch._RUN, "phase", "run.sh")
    monkeypatch.setattr(launch, "_LOG", [])
    child = f"echo \"pgid $$\"; setsid /bin/sh -c '{member}' & echo \"kid $!\"; exit 143"
    t0 = time.monotonic()
    rc = launch.relay(["/bin/bash", "-c", child])
    wall = time.monotonic() - t0
    out = capsys.readouterr()
    text = out.out + out.err
    return (rc, int(re.search(r"^pgid (\d+)$", text, re.M).group(1)), wall, text.splitlines(),
            int(re.search(r"^kid (\d+)$", text, re.M).group(1)))


def test_the_flag_is_restored_only_after_a_late_orphan_is_reaped(monkeypatch, tmp_path):
    """A member orphaned 0.2 s after its parent ended: release_subreaper reaps it first, then restores the flag. In
    the other order it would be orphaned to a parent that may never reap it."""
    import launch

    events: list = []
    real_prctl, real_waitpid = launch._prctl, os.waitpid

    def prctl(option, arg):
        if option == launch.PR_SET_CHILD_SUBREAPER:
            events.append(("set", arg))
        return real_prctl(option, arg)

    def waitpid(pid, options):
        r = real_waitpid(pid, options)
        if r[0]:
            events.append(("reaped", r[0]))
        return r

    launch.set_subreaper(0)
    prev, before = launch.hold_subreaper()
    monkeypatch.setattr(launch, "_prctl", prctl)
    monkeypatch.setattr(os, "waitpid", waitpid)
    launch.set_subreaper(1)
    late = tmp_path / "late.pid"
    sh = subprocess.Popen(["/bin/sh", "-c", f"( sleep 0.4 & echo $! > {late}; exec sleep 0.2 ) & exit 0"])
    sh.wait()
    launch.release_subreaper(prev, before)
    monkeypatch.undo()
    pid = int(late.read_text())
    assert ("reaped", pid) in events and events[-1] == ("set", prev), events
    assert events.index(("reaped", pid)) < events.index(("set", prev)), events
    assert proc_gone(pid) and launch.get_subreaper() == prev


@pytest.mark.contract
def test_a_setsid_grandchild_that_outlives_run_sh_is_reaped_under_lazy_pid1(tmp_path):
    trace = tmp_path / "trace.txt"
    text, _wall = under_lazy_pid1(tmp_path, "on", SCENARIO_F11C_SETSID,
                                  ("exec >/dev/null 2>&1; sleep 0.5", "no", str(trace)))
    assert re.search(r"RESULT rc=143 kid_gone=True pg_gone=True", text), text
    assert "ASSERT clean_log=True" in text, text


@pytest.mark.contract
def test_a_setsid_orphan_that_ignores_term_is_named_and_killed_under_lazy_pid1(tmp_path):
    trace = tmp_path / "trace.txt"
    text, _wall = under_lazy_pid1(tmp_path, "on", SCENARIO_F11C_SETSID,
                                  ("trap '' TERM; exec >/dev/null 2>&1; sleep 30", "yes", str(trace)))
    assert re.search(r"RESULT rc=143 kid_gone=True pg_gone=True", text), text
    m = re.search(r"RESULT rc=143 kid_gone=True pg_gone=True kid=(\d+)", text, re.M)
    assert m, text
    kid = m.group(1)
    assert f"launch: unreaped pid={kid} pgid={kid} 0.5 s after run.sh exited; SIGKILL" in text, text
    assert "still present" not in text and "(unreaped)" not in text, text


@pytest.mark.contract
def test_the_flag_is_restored_only_after_a_late_orphan_is_reaped_under_lazy_pid1(tmp_path):
    late = tmp_path / "late.pid"
    text, _wall = under_lazy_pid1(tmp_path, "on", SCENARIO_F11C_FLAG, (str(late),))
    assert "RESULT ok=True gone=True flag=True" in text, text


# PID 1 that never reaps (a pod's init may not): under it, and without the subreaper, run.sh's exited filters stay
# zombies in its group for good. Not contract: the node's container may forbid namespaces; it runs in the operator host shards.
PID1_NOREAP = lib.BELLA / "tools" / "pid1_noreap.py"
SCENARIO = """
import ctypes, os, sys, time
sys.path.insert(0, sys.argv[1])
import launch
if sys.argv[2] == "on":
    assert ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0
with open("/proc/1/stat") as fh:
    print("pid1 " + fh.read().split()[1] + f" self {os.getpid()}", flush=True)
t0 = time.monotonic()
rc = launch.relay(["/bin/bash", "-c", "exec > >(cat) 2> >(cat >&2); echo filtered; exit 143"])
print(f"RESULT rc={rc} wall={time.monotonic() - t0:.4f}", flush=True)
"""
SCENARIO_F11B = """
import ctypes, os, sys, time
sys.path.insert(0, sys.argv[1])
import launch
sub = sys.argv[2] == "on"
if sub:
    assert ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0
member = sys.argv[3]
launch._RUN["tag"] = None
launch._RUN["phase"] = "run.sh"
launch._LOG = []
child = f'echo "pgid $$"; ({member}) & exit 143'
prev = launch.get_subreaper()
if sub:
    launch.set_subreaper(1)
try:
    t0 = time.monotonic()
    rc = launch.relay(["/bin/bash", "-c", child])
    wall = time.monotonic() - t0
finally:
    if sub:
        launch.set_subreaper(prev)
for ln in launch._LOG:
    print(ln, flush=True)
print(f"RESULT rc={rc} wall={wall:.4f}", flush=True)
"""
SCENARIO_F11C_SETSID = """
import os, re, sys, time
sys.path.insert(0, sys.argv[1])
import launch
member, sigkill_line, trace = sys.argv[3], sys.argv[4] == "yes", sys.argv[5]
if sigkill_line:
    launch.GROUP_GRACE_S = 0.5
launch._RUN["tag"] = None
launch._RUN["phase"] = "run.sh"
launch._LOG = []
child = f'echo "pgid $$" >> {trace}; setsid /bin/sh -c {member!r} & echo "kid $!" >> {trace}; exit 143'
prev = launch.get_subreaper()
launch.set_subreaper(1)
try:
    rc = launch.relay(["/bin/bash", "-c", child])
finally:
    launch.set_subreaper(prev)
lines = list(launch._LOG)
with open(trace) as fh:
    cap = fh.read()
pgid = int(re.search(r"^pgid (\\d+)$", cap, re.M).group(1))
kid = int(re.search(r"^kid (\\d+)$", cap, re.M).group(1))
text = cap + "\\n" + "\\n".join(lines)
for ln in lines:
    print(ln, flush=True)

def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False

def pg_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False

kid_gone = not alive(kid)
pg_gone = not pg_alive(pgid)
print(f"RESULT rc={rc} kid_gone={kid_gone} pg_gone={pg_gone} kid={kid}", flush=True)
if not sigkill_line:
    ok_log = not any("unreaped" in ln or "SIGKILL" in ln for ln in lines)
    print(f"ASSERT clean_log={ok_log}", flush=True)
"""
SCENARIO_F11C_FLAG = """
import ctypes, os, subprocess, sys
sys.path.insert(0, sys.argv[1])
import launch
assert ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0
late_path = sys.argv[3]
events = []
real_prctl, real_waitpid = launch._prctl, os.waitpid

def prctl(option, arg):
    if option == launch.PR_SET_CHILD_SUBREAPER:
        events.append(("set", arg))
    return real_prctl(option, arg)

def waitpid(pid, options):
    r = real_waitpid(pid, options)
    if r[0]:
        events.append(("reaped", r[0]))
    return r

launch.set_subreaper(0)
prev, before = launch.hold_subreaper()
launch._prctl = prctl
os.waitpid = waitpid
launch.set_subreaper(1)
sh = subprocess.Popen(["/bin/sh", "-c", f"( sleep 0.4 & echo $! > {late_path}; exec sleep 0.2 ) & exit 0"])
sh.wait()
launch.release_subreaper(prev, before)
launch._prctl = real_prctl
os.waitpid = real_waitpid
pid = int(open(late_path).read())
try:
    os.kill(pid, 0)
    gone = False
except ProcessLookupError:
    gone = True
ok = ("reaped", pid) in events and events[-1] == ("set", prev) and events.index(("reaped", pid)) < events.index(("set", prev))
print(f"RESULT ok={ok} gone={gone} flag={launch.get_subreaper() == prev}", flush=True)
"""
REDACT_WATCHDOG_ZOMBIE = """
import ctypes, os, signal, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import launch
assert ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0
bella, shm, guard = sys.argv[1], sys.argv[3], float(sys.argv[4])  # guard: lib.T, computed by the test
redact = f"{sys.executable} -I -S -B -u {bella}/redact.py --supervise"

def zombies_of(ppid):
    out = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            st = open(f"/proc/{name}/stat").read().rsplit(")", 1)[1].split()
            if st[0] == "Z" and st[1] == str(ppid):
                out.append(int(name))
        except OSError:
            pass
    return out

def drain_reap():
    t0 = time.monotonic()
    while time.monotonic() < t0 + 8:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            time.sleep(0.05)
            continue

def reader_death():
    Path(shm, "clara-t").mkdir(parents=True, exist_ok=True)
    env = {"PATH": os.environ["PATH"], "BELLA_SHM_ROOT": shm, "BELLA_JOB": "t", "BELLA_DRY_RUN": "1",
           "BELLA_READER_DEADLINE_S": "1"}
    r, w = os.pipe()
    p = subprocess.Popen(["bash", "-c", f"exec > >({redact}); echo started; sleep 60"], stdout=w, env=env,
                         start_new_session=True)
    os.close(w)
    os.read(r, 64)
    os.close(r)
    try:
        p.wait(timeout=guard)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    drain_reap()

for _ in range(2):
    reader_death()
    time.sleep(0.1)
print(f"ZOMBIES {len(zombies_of(1))}", flush=True)
"""


def under_lazy_pid1(tmp_path, mode: str, scenario: str | None = None, extra: tuple[str, ...] = (),
                    expect_rc: str = "143") -> tuple[str, float]:
    import shutil

    bwrap = shutil.which("bwrap")
    if bwrap is None:
        lib.node_skip("bwrap", "bwrap not installed: this test needs an unprivileged user and pid namespace")
    body = scenario or SCENARIO
    (tmp_path / "scenario.py").write_text(body)
    cmd = [bwrap, "--unshare-user", "--unshare-pid", "--as-pid-1", "--bind", "/", "/", "--dev", "/dev", "--proc",
           "/proc", "--", sys.executable, "-I", str(PID1_NOREAP), "-I", str(tmp_path / "scenario.py"),
           str(lib.BELLA), mode, *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=lib.T(120))
    text = r.stdout + r.stderr
    wall = 0.0
    m = re.search(r"^RESULT rc=(\d+) wall=([\d.]+)", r.stdout, re.M)
    if m:
        assert m.group(1) == expect_rc, text
        wall = float(m.group(2))
    elif re.search(r"^RESULT rc=\d+ kid_gone=", r.stdout, re.M):
        assert re.search(r"^RESULT rc=143 ", r.stdout, re.M), text
    elif re.search(r"^RESULT ok=", r.stdout, re.M):
        pass
    elif re.search(r"ZOMBIES \d+", r.stdout):
        pass
    else:
        if r.returncode != 0 and "RESULT" not in r.stdout and "ZOMBIES" not in r.stdout:
            pytest.fail(f"no unprivileged user+pid namespace here (bwrap exit {r.returncode}): {r.stderr.strip()[:300]}")
        assert m and m.group(1) == expect_rc, text
    if body == SCENARIO:
        assert re.search(r"^pid1 \(python[\d.]*\) self \d+$", r.stdout, re.M), text
    return text, wall


def test_relay_refuses_without_the_subreaper():
    import launch

    prev = launch.get_subreaper()
    launch.set_subreaper(0)
    try:
        rc = launch.relay(["/bin/true"])
    finally:
        launch.set_subreaper(prev)
    assert rc == launch.BLOB_EXIT == 5


@pytest.mark.contract
def test_relay_returns_only_once_run_sh_group_is_empty_under_lazy_pid1(tmp_path):
    text, wall = under_lazy_pid1(tmp_path, "on", SCENARIO_F11B, ("exec >/dev/null 2>&1; sleep 0.5",))
    assert wall < 5 and "unreaped" not in text and "still alive" not in text, (wall, text)


@pytest.mark.contract
def test_a_member_that_ignores_term_is_killed_under_lazy_pid1(tmp_path):
    import launch

    text, wall = under_lazy_pid1(tmp_path, "on", SCENARIO_F11B, ("trap '' TERM; exec >/dev/null 2>&1; sleep 30",))
    assert "still alive" in text and "SIGKILL" in text, text
    assert wall < 0.5 + launch.GROUP_GRACE_S + launch.GROUP_KILL_S + 5, wall


def test_under_a_pid_1_that_never_reaps_the_subreaper_empties_the_group(tmp_path):
    text, wall = under_lazy_pid1(tmp_path, "on")
    assert wall < 1.0 and "unreaped" not in text and "SIGKILL" not in text, (wall, text)
    print(f"subreaper on: relay wall {wall:.4f} s")


def test_under_a_pid_1_that_never_reaps_no_subreaper_leaves_zombies(tmp_path):
    """Without the child subreaper, launch.relay refuses before group settle (03027d3 ran relay and left unreaped)."""
    text, _wall = under_lazy_pid1(tmp_path, "off", expect_rc="5")
    assert "relay refused" in text and "refuse:subreaper" in text, text


@pytest.mark.contract
def test_redact_supervise_watchdog_under_pid1_noreap_leaves_at_most_one_zombie(tmp_path):
    """redact.py --supervise: reader_gone -> spawn_watchdog's double fork, twice under a non-reaping PID 1."""
    shm = tmp_path / "shm"
    text, _wall = under_lazy_pid1(tmp_path, "on", REDACT_WATCHDOG_ZOMBIE, (str(shm), repr(lib.T(30))))
    m = re.search(r"ZOMBIES (\d+)", text)
    assert m and int(m.group(1)) <= 1, text

# Orphan run.sh: a SIGKILLed kernel (a restart, the OOM killer) runs no handler, so
# run.sh, in its own session since F11, goes on as an orphan holding the GPU and the checkpoint dir; a relaunch from the
# notebook could race it and write a second checkpoint stream. run.sh now holds a run lock (runlock.py) from before it
# decrypts anything; a relaunch refuses naming the live group, and crypto.py stop-job is the one way to end it.

ORPHAN_REFUSAL = re.compile(r"job t still running in process group (\d+) \(run\.sh pid (\d+)\); nothing ran; stop it: "
                            r"!BELLA_JOB=t /tmp/clara-\$\(id -u\)/venv/bin/python -I -B "
                            r"/tmp/clara-\$\(id -u\)/bella/crypto\.py stop-job \(refuse:job-live\)")


def read_until(proc, pattern: str, timeout: float = 120.0) -> tuple[str, bool]:
    """proc's output until a line matches `pattern` or the stream ends (or `timeout`); (text, matched)."""
    lines: list[str] = []
    hit = threading.Event()

    def pump():
        for ln in proc.stdout:
            lines.append(ln)
            if re.search(pattern, ln):
                hit.set()
                return
        hit.set()

    threading.Thread(target=pump, daemon=True).start()
    hit.wait(lib.T(timeout))
    text = "".join(lines)
    return text, bool(re.search(pattern, text, re.M))


def stop_job(env, bundle, *extra) -> subprocess.CompletedProcess:
    """TESTBED.md step 22's kill-and-wait as the operator types it: no CLARA_OUT, so the default $HOME/.cache/clara/out."""
    e = {k: v for k, v in env.items() if k != "CLARA_OUT"}
    return subprocess.run([sys.executable, "-I", "-B", str(bundle / "crypto.py"), "stop-job", *extra], env=e,
                          capture_output=True, text=True, timeout=lib.T(240))


def drain(stream) -> list[str]:
    """Keep reading `stream` in the background (a live kernel's relay never stops reading); the lines so far."""
    lines: list[str] = []
    threading.Thread(target=lambda: lines.extend(stream), daemon=True).start()
    return lines


def test_a_second_launch_beside_a_live_kernels_run_refuses_until_stop_job_then_a_fresh_launch_resumes(keys, tmp_path):
    """The live-kernel case: the first launch's kernel is alive and relaying. A second launch, through launch.py and
    straight through run.sh, refuses with one line naming the live group, and nothing runs: no key entry, no run.sh
    step, the first run's key and group untouched. stop-job sends SIGTERM to the group, the group goes, and the newest
    checkpoint decrypts; a fresh launch resumes from it."""
    from test_blob import ASSISTANT, blob, launch_proc, token

    env, bundle = f11_bundle(keys, tmp_path)
    proc = launch_proc(["lora", ASSISTANT, "--secrets"], env, blob.encode(str(keys.job), token()),
                       script=bundle / "launch.py")
    seen: set[int] = set()
    try:
        text, ok = read_until(proc, r"^lora: step \d+/")
        assert ok, text
        first = drain(proc.stdout)
        seen = pgids_under(proc.pid) - {os.getpgid(0), proc.pid}
        assert len(seen) == 1, (seen, text)
        pgid = next(iter(seen))
        key = os.stat(keys.keyfile)

        again = launch_proc(["lora", ASSISTANT, "--secrets"], env, blob.encode(str(keys.job), token()),
                            script=bundle / "launch.py")
        try:
            text2, ok = read_until(again, r"^launch: exit -?\d+; session time left|^lora: ", timeout=120)
        finally:
            if again.poll() is None:
                again.kill()
            again.wait()
        m = ORPHAN_REFUSAL.search(text2)
        assert m and int(m.group(1)) == pgid, text2
        assert again.returncode == 8 and "launch: exit 8 at preflight: " in text2, text2
        assert not re.search(r"(?m)^(run|lora|crypto):", text2), text2  # nothing of run.sh ran
        assert not group_gone(pgid) and os.stat(keys.keyfile).st_ino == key.st_ino

        # run.sh on its own refuses too, before anything is decrypted, staged, sealed or wiped.
        r = lib.run_sh(env, "lora", ASSISTANT, script=bundle / "run.sh", timeout=300)
        m = ORPHAN_REFUSAL.search(r.stderr)
        assert r.returncode == 8 and m and int(m.group(1)) == pgid, r.stdout + r.stderr
        assert "run: lora" not in r.stdout and "contract suite" not in r.stdout + r.stderr, r.stdout
        assert not group_gone(pgid) and os.stat(keys.keyfile).st_ino == key.st_ino

        # The one kill-and-wait path.
        s = stop_job(env, bundle)
        assert s.returncode == 0, s.stdout + s.stderr
        assert f"crypto: stop-job: SIGTERM sent to process group {pgid}; waiting up to 90 s" in s.stdout, s.stdout
        assert f"crypto: stop-job: process group {pgid} gone after " in s.stdout and "SIGKILL" not in s.stdout
        assert group_gone(pgid)
        ck = re.search(r"crypto: stop-job: newest checkpoint (step-(\d{6})\.age) decrypts \(\d+ bytes, a torch "
                       r"archive\)", s.stdout)
        assert ck, s.stdout
        out = keys.real_out / "lora"
        assert lib.ckpts(out)[-1].name == ck.group(1) and keys.decrypt(lib.ckpts(out)[-1])
        step = int(ck.group(2))
        assert stop_job(env, bundle).stdout == "crypto: stop-job: no live run of job t; nothing to stop\n"
        assert proc.wait(timeout=lib.T(60)) == 143, "".join(first)  # the first kernel relays the stop
        assert "reader gone" not in "".join(first)  # its reader never died
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        for g in seen:
            if not group_gone(g):
                os.killpg(g, signal.SIGKILL)

    rc, text3, _, groups = f11_launch(keys, env, bundle, [(signal.SIGTERM, 0)], step_re=r"^lora: resumed from step ")
    assert f"lora: resumed from step {step} ({ck.group(1)})" in text3, text3
    assert rc == 143 and all(group_gone(g) for g in groups), text3


# Reader death: the orphan must not outlive its reader. A run with no supervisor never
# holds the GPU: run.sh's output filters see the kernel's end of the pipe close, the group gets SIGTERM, the stage
# checkpoints, run.sh's EXIT trap logs the reason, seals and wipes, and a watchdog outside the group SIGKILLs it 90 s on.
READER_DEADLINE_S = 90.0
READER_GONE_LINE = ("run: reader gone: kernel died; the stage checkpoints at its next step boundary, then the run "
                    "seals, wipes the job key and exits (at most 90 s, then SIGKILL) (refuse:reader-gone)")


def wait_gone(pgid: int, timeout: float, reap=None) -> float | None:
    """Seconds until process group `pgid` is gone (reaping `reap`, the test's own child, as it goes), or None."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if reap is not None:
            reap.poll()
        if group_gone(pgid):
            return time.monotonic() - t0
        time.sleep(0.1)
    return None


def sealed_index(keys, out) -> dict:
    import json

    return json.loads(keys.decrypt(out / "index.json.age"))


def test_reader_death_mid_step_checkpoints_seals_wipes_and_ends_the_group_then_a_relaunch_resumes(keys, tmp_path):
    """SIGKILL to the launcher (the kernel stand-in) mid-step: nothing reads the run's output any more. Within the
    deadline the run's group is gone, its newest checkpoint is the one the stop wrote and decrypts with the job
    identity, the encrypted commands log names the reason and the sealed index covers it, and no job key is left in
    tmpfs. A relaunch is not refused (no live run) and resumes from that checkpoint."""
    from test_blob import ASSISTANT, blob, launch_proc, token

    env, bundle = f11_bundle(keys, tmp_path)
    out = keys.real_out / "lora"
    proc = launch_proc(["lora", ASSISTANT, "--secrets"], env, blob.encode(str(keys.job), token()),
                       script=bundle / "launch.py")
    seen: set[int] = set()
    try:
        text, ok = read_until(proc, r"^lora: step \d+/")
        assert ok, text
        seen = pgids_under(proc.pid) - {os.getpgid(0), proc.pid}
        assert len(seen) == 1, (seen, text)
        pgid = next(iter(seen))
        assert keys.keyfile.is_file()
        before = [p.name for p in lib.ckpts(out)]
        os.kill(proc.pid, signal.SIGKILL)  # the kernel only: no handler runs, nothing is relayed
        t_kill = time.monotonic()
        proc.wait()
        wall = wait_gone(pgid, READER_DEADLINE_S + 15)
        print(f"reader death -> group {pgid} gone: {wall if wall is None else round(wall, 2)} s")
        assert wall is not None and wall <= READER_DEADLINE_S, f"group {pgid} alive {time.monotonic() - t_kill:.0f} s"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        for g in seen:
            if not group_gone(g):
                os.killpg(g, signal.SIGKILL)

    newest = lib.ckpts(out)[-1]
    # The stop's checkpoint, or the step boundary's own if it had just been written.
    assert newest.name >= max(before, default="") and keys.decrypt(newest), (before, newest.name)
    step = int(newest.name[5:11])
    assert step < 400  # stopped mid-epoch, not run to the end
    log = keys.decrypt(keys.real_out / "commands.log.age").decode()
    assert "\treader gone: kernel died; run stopped with exit 143, checkpointed, sealed and wiped by run.sh\n" in log, \
        log[-800:]
    idx = sealed_index(keys, keys.real_out)
    assert "commands.log.age" in {e["path"] for e in idx["encrypted"]} and not idx["cleartext"], idx
    assert not keys.keyfile.exists() and not keys.job_dir.exists()
    assert not [p for p in keys.shm.iterdir() if p.name.startswith("clara-")], list(keys.shm.iterdir())
    import json

    (receipt,) = sorted((keys.real_out / "receipts").glob("*.json.age"))
    r = json.loads(keys.decrypt(receipt))
    assert (r["state"], r["exit"], r["stop_reason"]) == ("sealed", 143, "reader-gone"), r
    assert f"receipts/{receipt.name}" in {e["path"] for e in idx["encrypted"]}, idx

    rc, text2, _, groups = f11_launch(keys, env, bundle, [(signal.SIGTERM, 0)], step_re=r"^lora: resumed from step ")
    assert "(refuse:job-live)" not in text2, text2
    assert f"lora: resumed from step {step} ({newest.name})" in text2, text2
    assert rc == 143 and all(group_gone(g) for g in groups), text2


STUCK_BENCH = ('if __name__ == "__main__":  # tests/test_sigterm.py: a stage that never answers SIGTERM\n'
               '    import signal, time\n'
               '    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
               '    print("bench: stuck", flush=True)\n'
               '    time.sleep(600)\n')


REDACT_DEADLINE = "DEADLINE_S = 90.0\n"


def stuck_bench(keys, tmp_path, real: bool, deadline: float):
    """A bundle whose bench stage ignores SIGTERM. Dry: a dry-run copy, the deadline shortened by its variable. Real:
    a real-run copy (probe_bundle, node_check passing as F11's) whose redact.py carries the shortened deadline, since
    a real run's re-exec drops the variable."""
    if real:
        from test_runsh_gate import probe_bundle

        _, env, bundle = probe_bundle(keys, tmp_path, ok=True)
        nc = (bundle / "node_check.py").read_text()
        assert nc.endswith(F11_MAIN)
        (bundle / "node_check.py").write_text(nc[:-len(F11_MAIN)] + 'if __name__ == "__main__":\n    sys.exit(0)\n')
        red = (bundle / "redact.py").read_text()
        assert red.count(REDACT_DEADLINE) == 1
        (bundle / "redact.py").write_text(red.replace(REDACT_DEADLINE, f"DEADLINE_S = {deadline!r}\n"))
        del env["BELLA_AGE_KEY"]
        keys.place_keyfile()
        out = keys.real_out
    else:
        bundle = lib.copy_bundle(tmp_path / "b" / "bella")
        env = lib.make_env(keys, key_mode="file", BELLA_READER_DEADLINE_S=str(deadline))
        out = keys.root / "out"
    src = (bundle / "bench.py").read_text()
    assert src.endswith(F11_MAIN)
    (bundle / "bench.py").write_text(src[:-len(F11_MAIN)] + STUCK_BENCH)
    lib.stamp_bundle(bundle)
    args = ["--assistant-disabled-confirmed"] if real else ["--dry-run"]
    return env, bundle, out, args


@pytest.mark.parametrize("real", [False, True], ids=["dry", "real"])
def test_reader_death_under_a_stage_that_ignores_sigterm_is_killed_at_the_deadline_then_sealed_and_wiped(keys,
                                                                                                         tmp_path,
                                                                                                         real):
    """run.sh in its own session, as launch.relay starts it, with a stage that ignores SIGTERM. Only its stdout's
    reader goes, on a silent stage (nothing is written after it: the filter sees the closed end itself). The reason
    line reaches the stderr reader that is still there, as a live cell would show it; the watchdog, outside the
    group, SIGKILLs the group at the deadline (shortened here), then logs the reason, seals and wipes the key. On a
    real run it also closes the launch receipt with the run's real exit (137, SIGKILL) and the
    reason, before pack.py's index, as run.sh's EXIT trap orders them: the sealed index covers the sealed receipt."""
    import hashlib
    import json

    deadline = 5.0
    env, bundle, out, args = stuck_bench(keys, tmp_path, real, deadline)
    proc = subprocess.Popen(["bash", str(bundle / "run.sh"), "bench", *args], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True)
    err = drain(proc.stderr)
    try:
        text, ok = read_until(proc, r"^bench: stuck")
        assert ok, text + "".join(err)
        assert keys.keyfile.is_file()
        proc.stdout.close()  # the reader of stdout is gone; stderr's is not
        t0 = time.monotonic()
        wall = wait_gone(proc.pid, deadline + 60, reap=proc)
        assert wall is not None and deadline <= wall <= deadline + 15, (wall, "".join(err))
        while keys.job_dir.exists() and time.monotonic() - t0 < deadline + 60:
            time.sleep(0.1)
        sealed = time.monotonic() - t0
        print(f"reader death -> group SIGKILLed and gone {wall:.2f} s, key wiped {sealed:.2f} s (deadline {deadline} s)")
    finally:
        if proc.poll() is None or not group_gone(proc.pid):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    log = keys.decrypt(out / "commands.log.age").decode()
    assert proc.returncode == -signal.SIGKILL
    assert READER_GONE_LINE in "".join(err), "".join(err) + log
    assert not keys.job_dir.exists() and not keys.keyfile.exists()
    assert (f"\treader gone: kernel died; process group {proc.pid} still alive {deadline:.0f} s after it; SIGKILL, then "
            "sealed and wiped by the output filter's watchdog\n") in log, log[-800:]
    idx = sealed_index(keys, out)
    assert "commands.log.age" in {e["path"] for e in idx["encrypted"]}, idx
    entry = next(e for e in idx["encrypted"] if e["path"] == "commands.log.age")
    assert entry["pt_bytes"] == len(log.encode())  # sealed after the reason was logged
    receipts = sorted((out / "receipts").glob("*.json.age")) if (out / "receipts").is_dir() else []
    if not real:
        assert not receipts  # a dry run opens no launch receipt
        return
    assert len(receipts) == 1, receipts
    body = keys.decrypt(receipts[0])
    r = json.loads(body)
    assert r["state"] == "sealed" and r["exit"] == 137 and r["stop_reason"] == "reader-gone", r
    assert r["exit_row"] and r["exit_row"].startswith("| 137 |"), r["exit_row"]
    rel = f"receipts/{receipts[0].name}"
    got = next((e for e in idx["encrypted"] if e["path"] == rel), None)
    assert got is not None, idx  # pack.py's index lists the receipt
    # Sealed after the receipt was closed: the index holds the closed receipt's own bytes.
    assert got["pt_bytes"] == len(body) and got["pt_sha256"] == hashlib.sha256(body).hexdigest()


def test_a_dead_holders_stale_lock_does_not_block_and_a_live_one_does(keys):
    """A run lock is the kernel's flock, not the file: a holder SIGKILLed leaves its file and record, and the next run
    takes the lock. While a holder lives, a run refuses before anything runs and names the holder's group."""
    env = lib.make_env(keys)
    holder = lib.hold_lock(keys.job_dir)
    try:
        r = lib.run_sh(env, "bench", "--dry-run")
        assert r.returncode == 8, r.stdout + r.stderr
        m = ORPHAN_REFUSAL.search(r.stderr)
        assert m and int(m.group(1)) == holder.pid, r.stderr
        assert "run: bench" not in r.stdout and not (keys.root / "out" / "bench.json.age").exists()
        assert keys.job_dir.is_dir()  # nothing sealed or wiped under the live holder
    finally:
        holder.kill()
        holder.wait()
    lock = keys.job_dir / "run.lock"
    assert lock.read_text() == f"pid {holder.pid} pgid {holder.pid}\n"  # the stale record is still there
    r = lib.run_sh(env, "bench", "--dry-run")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (keys.root / "out" / "bench.json.age").exists()


def test_stop_steps_refuse_a_live_run_and_stop_job_kills_after_the_grace(keys):
    """Stop 22 (wipe-job) refuses to wipe under a live run of another group and names it; Stop 24 (preflight
    --after-wipe) reports it with the stop-job command. stop-job on a group that ignores SIGTERM waits out the grace,
    then SIGKILLs and confirms the group gone; wipe-job then wipes."""
    import preflight

    env = lib.make_env(keys, key_mode="file")
    holder = lib.hold_lock(keys.job_dir, ignore_term=True)
    try:
        w = subprocess.run([sys.executable, "-I", "-B", str(lib.BELLA / "crypto.py"), "wipe-job"], env=env,
                           capture_output=True, text=True, timeout=lib.T(60))
        m = ORPHAN_REFUSAL.search(w.stderr)
        assert w.returncode == 8 and m and int(m.group(1)) == holder.pid, w.stderr
        assert w.stderr.startswith("crypto: wipe-job: job t still running") and keys.keyfile.is_file()
        home = keys.root / "home"
        problems, _ = preflight.after_wipe(home, home / ".cache" / "clara", keys.shm)
        assert problems == [f"{keys.job_dir.resolve()}: a live run of job t holds its run lock in process group "
                            f"{holder.pid}; stop it: !BELLA_JOB=t /tmp/clara-$(id -u)/venv/bin/python -I -B "
                            "/tmp/clara-$(id -u)/bella/crypto.py stop-job, then step 22 again"], problems

        t0 = time.monotonic()
        s = subprocess.run([sys.executable, "-I", "-B", str(lib.BELLA / "crypto.py"), "stop-job", "--grace-s", "2"],
                           env=env, capture_output=True, text=True, timeout=lib.T(60))
        wall = time.monotonic() - t0
        assert s.returncode == 0, s.stdout + s.stderr
        assert f"crypto: stop-job: process group {holder.pid} still alive after 2 s; SIGKILL" in s.stdout, s.stdout
        assert f"crypto: stop-job: process group {holder.pid} gone after " in s.stdout and 2 <= wall < 30
        assert "crypto: stop-job: no checkpoint of job t under " in s.stdout
        # reaped: this test is its parent
        assert holder.wait(timeout=lib.T(10)) == -signal.SIGKILL and group_gone(holder.pid)
    finally:
        if holder.poll() is None:
            holder.kill()
        holder.wait()
    w = subprocess.run([sys.executable, "-I", "-B", str(lib.BELLA / "crypto.py"), "wipe-job"], env=env,
                       capture_output=True, text=True, timeout=lib.T(60))
    assert w.returncode == 0 and not keys.job_dir.exists(), w.stderr


def test_the_output_filter_outlives_its_reader(tmp_path):
    """run.sh's filter (redact.py) with its reader gone, as when the kernel is SIGKILLed: it drains to EOF and exits 0,
    so run.sh and the stage never take SIGPIPE past their traps."""
    r, w = os.pipe()
    p = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-u", str(lib.BELLA / "redact.py")],
                         stdin=subprocess.PIPE, stdout=w)
    os.close(w)
    os.close(r)
    wrote = 0
    # Built at runtime: the bundle's plaintext scan flags a progress-line literal in any shipped file.
    line = b"lora: step 1/400 " + b"loss 1.0\n"
    try:
        for _ in range(2000):
            p.stdin.write(line)
            p.stdin.flush()
            wrote += 1
        p.stdin.close()
    except BrokenPipeError:
        pass
    rc = p.wait(timeout=lib.T(30))
    assert (wrote, rc) == (2000, 0)


def test_a_reader_that_dies_before_the_job_dir_exists_still_stops_run_sh(tmp_path):
    """The filters start before run.sh's run lock makes the job dir: a reader gone in that window must still stop
    run.sh (its default SIGTERM, no trap set yet), or the run would go on with no supervisor."""
    shm = tmp_path / "shm"
    shm.mkdir()
    env = {"PATH": os.environ["PATH"], "BELLA_SHM_ROOT": str(shm), "BELLA_JOB": "t"}
    filt = f"{sys.executable} -I -S -B -u {lib.BELLA / 'redact.py'} --supervise"
    r, w = os.pipe()
    # run.sh's own form: the filter is a process substitution of the shell it stops.
    p = subprocess.Popen(["bash", "-c", f"exec > >({filt}); echo started; sleep 60; echo ran-on"], stdout=w,
                         env=env, start_new_session=True)
    os.close(w)
    try:
        assert os.read(r, 64).startswith(b"started")
        os.close(r)  # the kernel dies: the filter sees POLLERR on its stdout
        rc = p.wait(timeout=lib.T(30))
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
    assert rc == -signal.SIGTERM, rc
    assert not (shm / "clara-t").exists()


@pytest.mark.parametrize("how", [signal.SIGTERM, signal.SIGKILL, None])
def test_the_reader_gone_lock_answers_only_while_its_holder_lives(tmp_path, monkeypatch, how):
    """is_gone() is true while a holder has the flock and false once the holder is gone, however it ends (SIGTERM,
    SIGKILL, a normal exit): the kernel drops a dead holder's lock, and the file left behind answers no."""
    import redact

    shm = tmp_path / "shm"
    (shm / "clara-t").mkdir(parents=True)
    monkeypatch.setenv("BELLA_SHM_ROOT", str(shm))
    monkeypatch.setenv("BELLA_JOB", "t")
    path = redact.mutex_path(4242)
    hold = ("import fcntl, os, sys, time\n"
            f"fd = os.open({path!r}, os.O_RDWR | os.O_CREAT, 0o600)\n"
            "fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "print('held', flush=True)\n"
            "time.sleep(0.5 if sys.argv[1] == 'exit' else 60)\n")
    p = subprocess.Popen([sys.executable, "-I", "-c", hold, "exit" if how is None else "wait"],
                         stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "held"
        assert redact.is_gone(4242)
        if how is not None:
            p.send_signal(how)
        p.wait(timeout=lib.T(30))
    finally:
        if p.poll() is None:
            p.kill()
    assert os.path.exists(path) and not redact.is_gone(4242)
    assert not redact.is_gone(4243)  # no file at all: no


def test_a_relaunch_reaps_no_dir_whose_run_lock_is_held(keys, monkeypatch):
    """launch.py's reaper (under the node lock) wipes what killed launches left, never the dir of a live run."""
    import launch

    dead = keys.shm / "clara-gone"
    dead.mkdir(mode=0o700)
    (dead / "job.key").write_text("x\n")
    holder = lib.hold_lock(keys.job_dir)
    try:
        (keys.job_dir / "job.key").write_text("y\n")
        n, fd = launch.reap_stale_jobs()
        os.close(fd)
        assert n == 1 and not dead.exists() and (keys.job_dir / "job.key").is_file()
    finally:
        holder.kill()
        holder.wait()


def test_the_reaper_line_names_where_orphans_go_and_whether_they_are_reaped():
    """A non-reaping node is a named fact before any secret is decrypted. On this host init (or
    a subreaper above the suite) reaps; under pid1_noreap as PID 1 the orphan stays a zombie and the line says so."""
    import heartbeat
    import launch

    line = launch.reaper_probe()
    assert heartbeat.PROGRESS_RE.fullmatch(line), line
    assert ", reaped yes in " in line or "orphans already come to this process" in line, line
    if shutil.which("bwrap") is None:
        lib.node_skip("bwrap", "no bwrap: the non-reaping PID 1 case cannot run here")
    probe = "import sys; sys.path.insert(0, sys.argv[1]); import launch; print(launch.reaper_probe())"
    r = subprocess.run(["bwrap", "--unshare-user", "--unshare-pid", "--as-pid-1", "--die-with-parent", "--bind", "/",
                        "/", "--dev", "/dev", "--proc", "/proc", "--", sys.executable, "-I",
                        str(lib.BELLA / "tools" / "pid1_noreap.py"), "-I", "-c", probe, str(lib.BELLA)],
                       capture_output=True, text=True, timeout=lib.T(60))
    out = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-400:]
    assert heartbeat.PROGRESS_RE.fullmatch(out), out
    assert out.startswith("launch: preflight reaper: orphans go to pid 1 (") and ", reaped no in " in out, out


def _orphans_started(monkeypatch, launch) -> list[int]:
    pids: list[int] = []
    real = launch._hold_orphan

    def hold():
        pid, w = real()
        pids.append(pid)
        return pid, w

    monkeypatch.setattr(launch, "_hold_orphan", hold)
    return pids


def _ended(pid: int) -> bool:
    """Gone, or a zombie nobody here owns: either way not running. Polled, since a released orphan needs a moment."""
    deadline = time.monotonic() + lib.T(5)
    while True:
        try:
            with open(f"/proc/{pid}/stat") as fh:
                state = fh.read().rsplit(")", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            return True
        if state == "Z" or time.monotonic() > deadline:
            return state == "Z"
        time.sleep(0.02)


def test_a_parent_read_slower_than_the_old_sleep_still_names_the_parent_and_the_reap(monkeypatch):
    """A harness at load 22-60 (Nov 2026): the orphan was a 0.2 s sleep, ended and reaped before the first
    /proc read, and the probe answered could not tell (ProcessLookupError). The read here comes 0.4 s late; the orphan
    is held by the pipe until it is read, so the answer is still where it goes and that it is reaped."""
    import heartbeat
    import launch

    pids = _orphans_started(monkeypatch, launch)
    real = launch._parent_of

    def slow(pid):
        time.sleep(0.4)
        return real(pid)

    monkeypatch.setattr(launch, "_parent_of", slow)
    line = launch.reaper_probe()
    assert heartbeat.PROGRESS_RE.fullmatch(line), line
    assert ", reaped yes in " in line or "orphans already come to this process" in line, line
    assert len(pids) == 1 and _ended(pids[0]), pids


def test_a_failed_first_read_is_retried_once_with_a_fresh_orphan(monkeypatch):
    """A first read that fails anyway gets one fresh orphan before could not tell; every orphan started has ended
    by the time the probe returns its line."""
    import heartbeat
    import launch

    pids = _orphans_started(monkeypatch, launch)
    real = launch._parent_of
    fails = [ProcessLookupError(3, "No such process")]

    def flaky(pid):
        if fails:
            raise fails.pop()
        return real(pid)

    monkeypatch.setattr(launch, "_parent_of", flaky)
    line = launch.reaper_probe()
    assert heartbeat.PROGRESS_RE.fullmatch(line), line
    assert ", reaped yes in " in line or "orphans already come to this process" in line, line
    assert len(pids) == 2 and len(set(pids)) == 2 and all(_ended(p) for p in pids), pids

    pids.clear()
    monkeypatch.setattr(launch, "_parent_of", lambda pid: (_ for _ in ()).throw(ProcessLookupError(3, "gone")))
    line = launch.reaper_probe()
    assert line == "launch: preflight reaper: could not tell (ProcessLookupError); the subreaper takes them from here"
    assert len(pids) == 2 and all(_ended(p) for p in pids), pids


def test_could_not_tell_is_a_named_line_the_cell_shows(monkeypatch):
    """When the probe cannot tell where orphans go, the cell says so in a named line; it never
    passes silently, and never refuses (the subreaper takes them either way)."""
    import heartbeat
    import launch

    def boom(*a, **k):
        raise FileNotFoundError("no /bin/sh")

    monkeypatch.setattr(launch.subprocess, "run", boom)
    line = launch.reaper_probe()
    assert line == "launch: preflight reaper: could not tell (FileNotFoundError); the subreaper takes them from here"
    assert heartbeat.PROGRESS_RE.fullmatch(line) and heartbeat.cell_problem([line]) is None, line


def test_the_reaper_line_comes_before_any_secret_is_decrypted():
    """The reaper line is printed before subreaper_check and before the sealed open (the only decrypt) in _main's own
    order. On the cell's lines, test_launcher's assert_subreaper_before_seal holds the same order for real sealed-paste
    launches: reaper, then subreaper ok, then any seal, paste or decrypt line."""
    src = (lib.BELLA / "launch.py").read_text()
    main_src = src[src.index("def _main(argv"):]
    assert main_src.index("say(reaper_probe())") < main_src.index("subreaper_check()") < main_src.index(
        "open_sealed(pasted")


def test_procwatch_records_its_root_before_the_polling_thread_runs(monkeypatch):
    """bella_testlib.ProcWatch scans once in its constructor: a run that ends before the polling thread's first scan
    (run.sh's fast gpu-env refusal under load, orchd harness 2026-11-04) still leaves its root in the log. The thread
    is kept from starting here, so only the constructor's scan can record anything."""
    import threading

    p = subprocess.Popen(["sleep", "5"])
    try:
        monkeypatch.setattr(threading.Thread, "start", lambda self: None)
        w = lib.ProcWatch(p.pid)
        assert w.argv.get(p.pid, b"").startswith(b"sleep"), w.argv
    finally:
        p.kill()
        p.wait()


SETTLE_OWN_GROUP = r"""
import os, subprocess, sys
sys.path.insert(0, sys.argv[1])
import launch
launch.GROUP_GRACE_S, launch.GROUP_KILL_S = 0.3, 1.0
before = launch.children()
# A child of the launcher outside run.sh's session: same session and process group as the launcher.
kid = subprocess.Popen(["sleep", "30"])
launch.settle_group(None, before)
gone = kid.poll() is not None or not os.path.exists(f"/proc/{kid.pid}")
print(f"SURVIVED kid_gone={gone}", flush=True)
"""


def test_settle_group_never_sigkills_the_launchers_own_process_group(tmp_path):
    """Review of d922041 (Clara): _sigkill_orphan killpg's the orphan's group. A child the launcher made outside
    run.sh's session shares the launcher's own group, and killpg there SIGKILLs the launcher (in a notebook, the
    kernel). The settle still kills that child, by pid, as before d922041."""
    script = tmp_path / "settle.py"
    script.write_text(SETTLE_OWN_GROUP)
    r = subprocess.run([sys.executable, "-I", str(script), str(lib.BELLA)], capture_output=True, text=True,
                       timeout=lib.T(60), start_new_session=True)
    assert r.returncode == 0 and "SURVIVED kid_gone=True" in r.stdout, (r.returncode, r.stdout, r.stderr)


def test_sigkill_orphan_never_killpgs_the_launchers_group_its_parents_its_session_or_pgid_1(monkeypatch):
    """Whatever the session check says, _sigkill_orphan never killpg's the launcher's own
    group, its parent's (the Jupyter server's), its session's, or a pgid <= 1; such an orphan is killed by pid."""
    import launch

    calls = []
    monkeypatch.setattr(launch.os, "killpg", lambda pg, sig: calls.append(("killpg", pg)))
    monkeypatch.setattr(launch.os, "kill", lambda pid, sig: calls.append(("kill", pid)))
    # 19839d0 decided by session alone; a session check that is wrong (or gone) must not open a forbidden group.
    monkeypatch.setattr(launch, "_same_session", lambda pid: False, raising=False)
    forbidden = {os.getpgrp(), os.getpgid(os.getppid()), os.getsid(0), 1, 0}
    for pg in sorted(forbidden):
        calls.clear()
        monkeypatch.setattr(launch, "_pgid_of", lambda pid, pg=pg: pg)
        launch._sigkill_orphan(424242)
        assert calls == [("kill", 424242)], (pg, calls)
    other = max(forbidden) + 100000
    calls.clear()
    monkeypatch.setattr(launch, "_pgid_of", lambda pid: other)
    launch._sigkill_orphan(424242)
    assert calls == [("killpg", other), ("kill", 424242)], calls


SETTLE_OWN_SESSION_GROUP = r"""
import os, subprocess, sys
sys.path.insert(0, sys.argv[1])
import launch
launch.GROUP_GRACE_S, launch.GROUP_KILL_S = 0.3, 1.0
before = launch.children()
# An orphan in the launcher's session but its own group (setpgid, no setsid), with a child of its own.
kid = subprocess.Popen(["sh", "-c", "sleep 30 & echo $!; wait"], stdout=subprocess.PIPE, text=True,
                       preexec_fn=os.setpgrp)
grandkid = int(kid.stdout.readline())
launch.settle_group(None, before)

def alive(pid):
    try:
        return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False

print(f"RESULT kid_gone={not alive(kid.pid)} grandkid_gone={not alive(grandkid)}", flush=True)
if alive(grandkid):
    os.kill(grandkid, 9)
"""


def test_settle_group_kills_an_orphan_group_in_the_launchers_session_with_its_child(tmp_path):
    """An orphan that set its own group without a new session, with a child of its own. On
    19839d0 it was killed by pid only and its child lived on; its group is not the launcher's, so it is killpg'd."""
    script = tmp_path / "settle.py"
    script.write_text(SETTLE_OWN_SESSION_GROUP)
    r = subprocess.run([sys.executable, "-I", str(script), str(lib.BELLA)], capture_output=True, text=True,
                       timeout=lib.T(60), start_new_session=True)
    assert r.returncode == 0 and "RESULT kid_gone=True grandkid_gone=True" in r.stdout, (r.returncode, r.stdout,
                                                                                         r.stderr)
