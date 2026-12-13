"""Three-process TCP session: dealer, P0 (weights), P1 (input)."""

from __future__ import annotations

import json
import os
import pickle
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from . import beaver
from .fixed import decode, encode
from .net import HOST, Conn, accept, connect, listen
from .protocol import Peer, mlp_forward
from .share import make_rng, share
from .truncate import trunc_statement


SECURITY_LABEL = (
    "proven (semi-honest, trusted dealer; implementation not audited)"
)


def mlp_plan(n: int, gelu_degree: int) -> list[dict[str, Any]]:
    """Triple schedule matching mlp_forward / Peer.horner tags."""
    plan: list[dict[str, Any]] = [
        {"tag": "mlp.xW1", "kind": "matmul", "n": n, "k": 64, "m": 32},
    ]
    # Horner for degree d uses d elementwise muls on (n, 32)
    for i in range(gelu_degree):
        plan.append(
            {
                "tag": f"mlp.gelu.h{i}",
                "kind": "elem",
                "shape": [n, 32],
            }
        )
    plan.append({"tag": "mlp.hW2", "kind": "matmul", "n": n, "k": 32, "m": 10})
    return plan


def _send_triple(conn: Conn, tag: str, s: beaver.TripleShares) -> None:
    conn.send_json({"tag": tag})
    conn.send_array(s.u)
    conn.send_array(s.v)
    conn.send_array(s.z)


def run_dealer(port: int, plan: list[dict], *, seed: int | None = None) -> dict:
    rng = make_rng(seed=seed)
    srv = listen(port)
    try:
        c0 = accept(srv, "dealer")
        c1 = accept(srv, "dealer")
        # roles
        r0, r1 = c0.recv_json(), c1.recv_json()
        if r0["role"] == "p1":
            c0, c1 = c1, c0
        elif r1["role"] != "p1":
            raise RuntimeError(f"bad roles {r0} {r1}")
        for item in plan:
            if item["kind"] == "matmul":
                s0, s1 = beaver.deal_matmul(item["n"], item["k"], item["m"], rng)
            else:
                s0, s1 = beaver.deal_elementwise(tuple(item["shape"]), rng)
            _send_triple(c0, item["tag"], s0)
            _send_triple(c1, item["tag"], s1)
        # collect byte counts from parties? dealer reports its own sends
        out = {
            "bytes_sent": c0.stats.bytes_sent + c1.stats.bytes_sent,
            "rounds": 0,  # dealer pushes; rounds counted on P0↔P1
        }
        c0.send_json({"done": True})
        c1.send_json({"done": True})
        return out
    finally:
        srv.close()


def _share_params(params: dict, rng) -> tuple[dict, dict]:
    """Return (p0_shares, p1_shares) of weight arrays as uint64."""
    p0, p1 = {}, {}
    for k, v in params.items():
        s0, s1 = share(encode(np.asarray(v, dtype=np.float64)), rng=rng)
        p0[k], p1[k] = s0, s1
    return p0, p1


def run_p0(
    dealer_port: int,
    peer_port: int,
    params: dict,
    gelu: dict,
    n: int,
    *,
    seed: int | None = None,
) -> dict:
    """P0: holds weights, receives x-share, returns logit share + stats."""
    rng = make_rng(seed=None if seed is None else seed + 1)
    # listen for P1 first so P1 can connect, then connect to dealer
    srv = listen(peer_port)
    peer = accept(srv, "p0")
    srv.close()
    dealer = connect(dealer_port, "p0")
    dealer.send_json({"role": "p0"})

    p0_w, p1_w = _share_params(params, rng)
    # send P1 its weight shares + public gelu
    peer.send_json({"gelu": gelu, "n": n})
    for k in ("W1", "b1", "W2", "b2"):
        peer.send_array(p1_w[k])

    # receive x share
    x = peer.recv_array()

    party = Peer(party=0, peer=peer, dealer=dealer)
    logits = mlp_forward(
        party, x, p0_w["W1"], p0_w["b1"], p0_w["W2"], p0_w["b2"], gelu
    )
    # exchange logits to reconstruct on both sides (bench needs the value);
    # each party keeps its share for the return — open for output delivery.
    logits_open = party.open(logits)
    dealer.recv_json()  # done
    return {
        "logits": logits_open,
        "bytes_sent": peer.stats.bytes_sent + dealer.stats.bytes_sent,
        "rounds": peer.stats.rounds,
        "party": "p0",
    }


def run_p1(
    dealer_port: int,
    peer_port: int,
    x_float: np.ndarray,
    *,
    seed: int | None = None,
) -> dict:
    rng = make_rng(seed=None if seed is None else seed + 2)
    dealer = connect(dealer_port, "p1")
    dealer.send_json({"role": "p1"})
    peer = connect(peer_port, "p1")

    meta = peer.recv_json()
    gelu = meta["gelu"]
    w1 = peer.recv_array()
    b1 = peer.recv_array()
    w2 = peer.recv_array()
    b2 = peer.recv_array()

    x = np.asarray(x_float, dtype=np.float64).reshape(len(x_float), 64)
    x0, x1 = share(encode(x), rng=rng)
    peer.send_array(x0)

    party = Peer(party=1, peer=peer, dealer=dealer)
    logits = mlp_forward(party, x1, w1, b1, w2, b2, gelu)
    logits_open = party.open(logits)
    dealer.recv_json()
    return {
        "logits": logits_open,
        "bytes_sent": peer.stats.bytes_sent + dealer.stats.bytes_sent,
        "rounds": peer.stats.rounds,
        "party": "p1",
    }


def _worker_main() -> None:
    """Child entry: argv role, paths via env CLARA_TWOPC_JOB."""
    role = sys.argv[1]
    job = pickle.loads(Path(os.environ["CLARA_TWOPC_JOB"]).read_bytes())
    seed = job.get("seed")
    if role == "dealer":
        out = run_dealer(job["dealer_port"], job["plan"], seed=seed)
    elif role == "p0":
        out = run_p0(
            job["dealer_port"],
            job["peer_port"],
            job["params"],
            job["gelu"],
            job["n"],
            seed=seed,
        )
    elif role == "p1":
        out = run_p1(
            job["dealer_port"], job["peer_port"], job["x"], seed=seed
        )
    else:
        raise SystemExit(f"unknown role {role}")
    Path(job["out"][role]).write_bytes(pickle.dumps(out))


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind((HOST, 0))
    port = s.getsockname()[1]
    s.close()
    return port


def run_mlp_session(
    params: dict,
    acts: dict,
    x: np.ndarray,
    *,
    seed: int | None = None,
) -> dict:
    """Spawn dealer, P0, P1 on loopback; return logits and communication stats."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    gelu_a = acts["gelu"]
    gelu = {"lo": float(gelu_a.lo), "hi": float(gelu_a.hi), "coef": [float(c) for c in gelu_a.coef]}
    plan = mlp_plan(n, max(len(gelu["coef"]) - 1, 0))
    dealer_port, peer_port = free_port(), free_port()

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        outs = {r: str(td / f"{r}.pkl") for r in ("dealer", "p0", "p1")}
        job_path = td / "job.pkl"
        # params as float arrays
        p = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
        job = {
            "dealer_port": dealer_port,
            "peer_port": peer_port,
            "plan": plan,
            "params": p,
            "gelu": gelu,
            "x": x,
            "n": n,
            "seed": seed,
            "out": outs,
        }
        job_path.write_bytes(pickle.dumps(job))
        env = os.environ.copy()
        env["CLARA_TWOPC_JOB"] = str(job_path)
        cmd0 = [sys.executable, "-m", "clara_twopc.session", "dealer"]
        cmd1 = [sys.executable, "-m", "clara_twopc.session", "p0"]
        cmd2 = [sys.executable, "-m", "clara_twopc.session", "p1"]
        # start dealer first
        procs = []
        for cmd in (cmd0, cmd1, cmd2):
            procs.append(subprocess.Popen(cmd, env=env))
        codes = [p.wait() for p in procs]
        if any(c != 0 for c in codes):
            raise RuntimeError(f"session failed: exit codes {codes}")
        dealer_out = pickle.loads(Path(outs["dealer"]).read_bytes())
        p0_out = pickle.loads(Path(outs["p0"]).read_bytes())
        p1_out = pickle.loads(Path(outs["p1"]).read_bytes())

    logits0 = decode(p0_out["logits"])
    logits1 = decode(p1_out["logits"])
    if not np.allclose(logits0, logits1, atol=1e-9):
        # both opened the same reconstruction; allow tiny float noise
        raise RuntimeError("P0/P1 open disagree")
    return {
        "logits": logits0,
        "bytes_sent": {
            "dealer": dealer_out["bytes_sent"],
            "p0": p0_out["bytes_sent"],
            "p1": p1_out["bytes_sent"],
        },
        "rounds": p0_out["rounds"],  # P0↔P1 rounds (identical schedule)
        "network": "loopback",
        "security_label": SECURITY_LABEL,
        "truncation": trunc_statement(),
    }


if __name__ == "__main__":
    _worker_main()
