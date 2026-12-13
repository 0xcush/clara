"""In-process 2PC over loopback TCP — used by unit tests (same protocol as session)."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from . import beaver
from .fixed import decode, encode
from .net import Conn, accept, connect, listen
from .protocol import Peer
from .share import make_rng, share
from .truncate import truncate


def _send_triple(conn: Conn, tag: str, s: beaver.TripleShares) -> None:
    conn.send_json({"tag": tag})
    conn.send_array(s.u)
    conn.send_array(s.v)
    conn.send_array(s.z)


def run_mul_once(
    a: np.ndarray, b: np.ndarray, *, seed: int = 0
) -> tuple[np.ndarray, dict]:
    """Elementwise secure mul of float arrays; returns decoded product and stats."""
    from .session import free_port

    dealer_port, peer_port = free_port(), free_port()
    shape = np.broadcast(np.asarray(a), np.asarray(b)).shape
    a = np.broadcast_to(np.asarray(a, dtype=np.float64), shape).copy()
    b = np.broadcast_to(np.asarray(b, dtype=np.float64), shape).copy()
    out: dict[str, Any] = {}
    err: list[BaseException] = []

    def dealer():
        try:
            rng = make_rng(seed=seed)
            srv = listen(dealer_port)
            c0, c1 = accept(srv, "dealer"), accept(srv, "dealer")
            r0, r1 = c0.recv_json(), c1.recv_json()
            if r0["role"] == "p1":
                c0, c1 = c1, c0
            s0, s1 = beaver.deal_elementwise(shape, rng)
            _send_triple(c0, "mul", s0)
            _send_triple(c1, "mul", s1)
            c0.send_json({"done": True})
            c1.send_json({"done": True})
            srv.close()
            out["dealer_bytes"] = c0.stats.bytes_sent + c1.stats.bytes_sent
        except BaseException as e:
            err.append(e)

    def party(role: int):
        try:
            rng = make_rng(seed=seed + 10 + role)
            if role == 0:
                srv = listen(peer_port)
                peer = accept(srv, "p0")
                srv.close()
                dealer_c = connect(dealer_port, "p0")
                dealer_c.send_json({"role": "p0"})
                a0, a1 = share(encode(a), rng=rng)
                b0, b1 = share(encode(b), rng=rng)
                peer.send_array(a1)
                peer.send_array(b1)
                sa, sb = a0, b0
                pname = "p0"
            else:
                dealer_c = connect(dealer_port, "p1")
                dealer_c.send_json({"role": "p1"})
                peer = connect(peer_port, "p1")
                sa = peer.recv_array()
                sb = peer.recv_array()
                pname = "p1"
            p = Peer(party=role, peer=peer, dealer=dealer_c)
            sc = p.mul(sa, sb, tag="mul")
            opened = p.open(sc)
            dealer_c.recv_json()
            out[pname] = {
                "logits": opened,
                "bytes_sent": peer.stats.bytes_sent + dealer_c.stats.bytes_sent,
                "rounds": peer.stats.rounds,
            }
        except BaseException as e:
            err.append(e)

    threads = [
        threading.Thread(target=dealer),
        threading.Thread(target=party, args=(0,)),
        threading.Thread(target=party, args=(1,)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if err:
        raise err[0]
    return decode(out["p0"]["logits"]), {
        "bytes_sent": {"p0": out["p0"]["bytes_sent"], "p1": out["p1"]["bytes_sent"]},
        "rounds": out["p0"]["rounds"],
    }


def run_matmul_once(
    a: np.ndarray, b: np.ndarray, *, seed: int = 0
) -> np.ndarray:
    from .session import free_port

    dealer_port, peer_port = free_port(), free_port()
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n, k = a.shape
    m = b.shape[1]
    out: dict[str, Any] = {}
    err: list[BaseException] = []

    def dealer():
        try:
            rng = make_rng(seed=seed)
            srv = listen(dealer_port)
            c0, c1 = accept(srv, "dealer"), accept(srv, "dealer")
            r0, r1 = c0.recv_json(), c1.recv_json()
            if r0["role"] == "p1":
                c0, c1 = c1, c0
            s0, s1 = beaver.deal_matmul(n, k, m, rng)
            _send_triple(c0, "mm", s0)
            _send_triple(c1, "mm", s1)
            c0.send_json({"done": True})
            c1.send_json({"done": True})
            srv.close()
        except BaseException as e:
            err.append(e)

    def party(role: int):
        try:
            rng = make_rng(seed=seed + 20 + role)
            if role == 0:
                srv = listen(peer_port)
                peer = accept(srv, "p0")
                srv.close()
                dealer_c = connect(dealer_port, "p0")
                dealer_c.send_json({"role": "p0"})
                a0, a1 = share(encode(a), rng=rng)
                b0, b1 = share(encode(b), rng=rng)
                peer.send_array(a1)
                peer.send_array(b1)
                sa, sb = a0, b0
            else:
                dealer_c = connect(dealer_port, "p1")
                dealer_c.send_json({"role": "p1"})
                peer = connect(peer_port, "p1")
                sa, sb = peer.recv_array(), peer.recv_array()
            p = Peer(party=role, peer=peer, dealer=dealer_c)
            sc = p.matmul(sa, sb, tag="mm")
            opened = p.open(sc)
            dealer_c.recv_json()
            out[role] = opened
        except BaseException as e:
            err.append(e)

    threads = [
        threading.Thread(target=dealer),
        threading.Thread(target=party, args=(0,)),
        threading.Thread(target=party, args=(1,)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if err:
        raise err[0]
    return decode(out[0])


def trunc_pair(x: np.ndarray, bits: int = 16) -> np.ndarray:
    """Share, truncate locally, reconstruct — for truncation-error tests."""
    from .fixed import FRAC_BITS

    bits = bits or FRAC_BITS
    enc = encode(x)
    s0, s1 = share(enc, rng=make_rng(seed=99))
    t0 = truncate(s0, 0, bits)
    t1 = truncate(s1, 1, bits)
    return decode(t0 + t1)
