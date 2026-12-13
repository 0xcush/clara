TAR_SHA = ""  # bundle.sh writes the bundle's sha256 here; an unfilled cell refuses before it touches anything
import hashlib, os, re, shutil, subprocess, sys, time, threading

COMPAT = "cuda-compat-13-2_595.112.07-1ubuntu1_amd64.deb"
COMPAT_URL = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/" + COMPAT
COMPAT_SHA = "fe6fce700e15a30a2e5d54e0cbe48c4d7efbcd2e437c1613c8989ddeafbdc2a7"
HOME = os.path.expanduser("~")
UP = os.getcwd()  # drive.py upload lands in the notebook root, the kernel's cwd
W = f"/tmp/fpu2-{os.getuid()}"
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd, timeout=1800, env=None, cwd=None, shell=True):
    """Run with a heartbeat line every 60 s so the cell never looks idle. Returns (rc, output); rc 'timeout' on expiry."""
    stop = threading.Event()
    threading.Thread(target=lambda: [say("heartbeat") for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    try:
        r = subprocess.run(cmd, shell=shell, capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return "timeout", out
    finally:
        stop.set()


try:
    assert re.fullmatch(r"[0-9a-f]{64}", TAR_SHA), "TAR_SHA is not filled: make this cell with bundle.sh"
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W, mode=0o700)
    src, tar = os.path.join(UP, "fpunit2.tar.gz"), os.path.join(W, "fpunit2.tar.gz")
    shutil.copyfile(src, tar)
    os.remove(src)
    assert sha(tar) == TAR_SHA, "bundle sha256 mismatch"
    rc, out = run(f"tar -C {W} -xzf {tar} && rm {tar}")
    assert rc == 0, out
    rc, out = run("nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader")
    say(out.strip())
    rc, out = run(f"{sys.executable} -m pip install -q --no-deps --target {W}/pip nvidia-cublas==13.4.1.3 "
                  f"nvidia-cuda-runtime==13.2.86", timeout=900)
    say("pip", rc)
    deb = os.path.join(W, COMPAT)
    rc, out = run(f"curl -sSfL --max-time 600 -o {deb} {COMPAT_URL}", timeout=700)
    assert os.path.exists(deb) and sha(deb) == COMPAT_SHA, "compat package missing or sha256 mismatch"
    rc, out = run(f"mkdir -p {W}/x && dpkg-deb -x {deb} {W}/x")
    assert rc == 0, out
    lib = f"{W}/fu/unitbin/lib"
    os.makedirs(lib)
    rc, out = run(f"cp -a {W}/x/usr/local/cuda-13.2/compat/. {lib}/ && cp -a {W}/pip/nvidia/*/lib/libcublas*.so.13* "
                  f"{W}/pip/nvidia/*/lib/libcudart.so.13* {lib}/")
    assert rc == 0, out
    env = {"PATH": "/usr/bin:/bin", "HOME": W, "TMPDIR": W, "LANG": "C.UTF-8"}
    B, P, OUT = f"{W}/fu/unitbin", f"{W}/fu/prover", f"{W}/flt"
    os.makedirs(OUT, mode=0o700)
    cmds = [
        ("tree_hash_test", [f"{B}/tree_hash_test"]),
        ("forest_lookup_test", [f"{B}/forest_lookup_test", OUT]),
        ("forest_lookup_check", [f"{B}/forest_lookup_check.f2", OUT]),
        ("bench layers", [f"{B}/forest_lookup_bench", "layers", "runs=1"]),
        ("bench attention", [f"{B}/forest_lookup_bench", "attention", "runs=1"]),
        ("bench head", [f"{B}/forest_lookup_bench", "head", "runs=1"]),
        ("bench tail", [f"{B}/forest_lookup_bench", "tail", "runs=1"]),
    ]
    results = {}
    for t, argv in cmds:
        t0 = time.time()
        rc, out = run(argv, timeout=1200, env=env, cwd=P, shell=False)
        lines = out.strip().splitlines()
        last = lines[-1] if lines else ""
        verdict = "PASS" if rc == 0 else "FAIL"
        results[t] = verdict
        say(f"{verdict} {t} rc={rc} {time.time() - t0:.1f}s | {last[:200]}")
        print("\n".join("    " + l[:300] for l in lines[-40:]), flush=True)
    say("summary", results)
finally:
    shutil.rmtree(W, ignore_errors=True)
    for d in (UP, HOME):
        for f in ("fpunit2.tar.gz", COMPAT):
            p = os.path.join(d, f)
            if os.path.exists(p):
                os.remove(p)
                print("removed", p, flush=True)
    say("cleaned", W)
