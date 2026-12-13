"""PID 1 that never reaps orphans: fork/exec the real workload, wait for it alone and pass its exit code.

Used under `bwrap --unshare-pid --as-pid-1` so group-settle and reader-probe tests do not rely on a
reaping init (some parity images behave like this). The workload is the remaining argv after this
script's path; `-I` flags are passed through to the interpreter like a normal python invocation.
"""

from __future__ import annotations

import os
import sys
import time

pid = os.fork()
if pid == 0:
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
# Wait for this child only (never waitpid(-1)): orphans that reparent here stay zombies, as under a PID 1 that never
# reaps. Its exit code is passed on.
_, st = os.waitpid(pid, 0)
code = os.waitstatus_to_exitcode(st)
os._exit(code if code >= 0 else 128 - code)
