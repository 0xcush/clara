TAR_SHA = ""  # bundle.sh writes the bundle's sha256 here; an unfilled cell refuses before it touches anything
import hashlib, os, re, shutil, subprocess, sys, time, threading

COMPAT = "cuda-compat-13-2_595.112.07-1ubuntu1_amd64.deb"
COMPAT_URL = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/" + COMPAT
COMPAT_SHA = "fe6fce700e15a30a2e5d54e0cbe48c4d7efbcd2e437c1613c8989ddeafbdc2a7"
HOME = os.path.expanduser("~")
UP = os.getcwd()  # drive.py upload lands in the notebook root, the kernel's cwd
say_where = (UP, HOME)
W = f"/tmp/fps-{os.getuid()}"
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sh(cmd, timeout=1800, env=None, cwd=None):
    """Run, streaming the tail; a heartbeat line every 60 s keeps the cell alive."""
    stop = threading.Event()
    threading.Thread(target=lambda: [say("heartbeat") for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd)
    finally:
        stop.set()
    return r.returncode, (r.stdout + r.stderr)


try:
    assert re.fullmatch(r"[0-9a-f]{64}", TAR_SHA), "TAR_SHA is not filled: make this cell with bundle.sh"
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W, mode=0o700)
    print("cwd", UP, "home", HOME, flush=True)
    src = os.path.join(UP, "fpsmoke.tar.gz")
    tar = os.path.join(W, "fpsmoke.tar.gz")
    shutil.copyfile(src, tar)
    os.remove(src)
    assert sha(tar) == TAR_SHA, "bundle sha256 mismatch"
    rc, out = sh(f"tar -C {W} -xzf {tar}")
    assert rc == 0, out
    say("bundle ok")
    rc, out = sh("nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader; lscpu | grep -i -m1 sha_ni >/dev/null && echo sha_ni yes || echo sha_ni NO")
    say(out.strip())
    rc, out = sh(f"{sys.executable} -m pip install -q --no-deps --target {W}/pip nvidia-cublas==13.4.1.3 nvidia-cuda-runtime==13.2.86", timeout=900)
    say("pip", rc, out.strip()[-400:])
    deb = os.path.join(W, COMPAT)
    rc, out = sh(f"curl -sSfL --max-time 600 -o {deb} {COMPAT_URL}", timeout=700)
    say("compat download rc", rc, out.strip()[-300:])
    if rc != 0 and os.path.exists(os.path.join(UP, COMPAT)):
        shutil.copyfile(os.path.join(UP, COMPAT), deb)
        say("compat: using the uploaded copy")
    assert os.path.exists(deb) and sha(deb) == COMPAT_SHA, "compat package missing or sha256 mismatch"
    rc, out = sh(f"mkdir -p {W}/x && (dpkg-deb -x {deb} {W}/x || (cd {W}/x && ar x {deb} && tar -xf data.tar.*))")
    assert rc == 0, out
    lib = f"{W}/fp/bin/lib"
    os.makedirs(lib)
    rc, out = sh(f"cp -a {W}/x/usr/local/cuda-13.2/compat/. {lib}/ && cp -a {W}/pip/nvidia/*/lib/libcublas*.so.13* {W}/pip/nvidia/*/lib/libcudart.so.13* {lib}/ && ls {lib}")
    say("lib", rc, out.split())
    rc, out = sh(f"ldd {W}/fp/bin/cp_prove {W}/fp/bin/cp_commit | grep -E 'cuda|cublas|not found'")
    say("ldd\n" + out)
    if os.path.exists(os.path.join(UP, "gemmprobe")):
        shutil.copyfile(os.path.join(UP, "gemmprobe"), f"{W}/fp/bin/gemmprobe")
        os.remove(os.path.join(UP, "gemmprobe"))
        os.chmod(f"{W}/fp/bin/gemmprobe", 0o755)
        rc, out = sh(f"{W}/fp/bin/gemmprobe")
        say("gemmprobe", rc)
        print(out, flush=True)
    env = {"PATH": "/usr/bin:/bin", "HOME": W, "TMPDIR": W, "BUILD": f"{W}/fp/bin", "LANG": "C.UTF-8"}
    t = time.time()
    rc, out = sh(f"bash {W}/fp/prover/examples/run_target_example.sh target_small_f2_roomy {W}/work", timeout=3600, env=env, cwd=W)
    say(f"example exit {rc} in {time.time() - t:.1f}s")
    print("\n".join(out.splitlines()[-40:]), flush=True)
    rc3, out3 = sh(f"echo == cp_prove.log; grep -nvE '^#' {W}/work/cp_prove.log | tail -120; echo == flags; grep -niE 'flag|fail|bit|choice|mismatch|differ|unfit|index|own_test' {W}/work/cp_prove.log | head -60; echo == cp_commit.log; tail -30 {W}/work/cp_commit.log")
    print(out3, flush=True)
    rc2, out2 = sh(f"ls -la {W}/work/out {W}/work/ivk 2>/dev/null | head -20; grep -hiE 'seconds|took|tok/s|elapsed' {W}/work/*.log 2>/dev/null | tail -20")
    print(out2, flush=True)
finally:
    shutil.rmtree(W, ignore_errors=True)
    for d in (UP, HOME):
        for f in ("fpsmoke.tar.gz", COMPAT, "gemmprobe"):
            p = os.path.join(d, f)
            if os.path.exists(p):
                os.remove(p)
                print("removed", p, flush=True)
    say("cleaned", W, "and the uploads in home")
