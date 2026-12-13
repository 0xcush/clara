"""TCP helpers on 127.0.0.1 with per-party byte and round counters."""

from __future__ import annotations

import json
import socket
import struct
from dataclasses import dataclass, field
from typing import Any

import numpy as np

HOST = "127.0.0.1"
HDR = struct.Struct("!Q")  # payload length


@dataclass
class Stats:
    bytes_sent: int = 0
    rounds: int = 0

    def add_send(self, n: int) -> None:
        self.bytes_sent += n

    def add_round(self) -> None:
        self.rounds += 1


@dataclass
class Conn:
    sock: socket.socket
    party: str
    stats: Stats = field(default_factory=Stats)

    def close(self) -> None:
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()

    def send_bytes(self, data: bytes) -> None:
        self.sock.sendall(HDR.pack(len(data)) + data)
        self.stats.add_send(HDR.size + len(data))

    def recv_bytes(self) -> bytes:
        hdr = _recvexact(self.sock, HDR.size)
        (n,) = HDR.unpack(hdr)
        return _recvexact(self.sock, n)

    def send_array(self, a: np.ndarray) -> None:
        a = np.ascontiguousarray(a, dtype=np.uint64)
        meta = json.dumps({"shape": list(a.shape), "dtype": "u8"}).encode()
        payload = HDR.pack(len(meta)) + meta + a.tobytes()
        self.send_bytes(payload)

    def recv_array(self) -> np.ndarray:
        payload = self.recv_bytes()
        (mlen,) = HDR.unpack(payload[: HDR.size])
        meta = json.loads(payload[HDR.size : HDR.size + mlen])
        raw = payload[HDR.size + mlen :]
        return np.frombuffer(raw, dtype=np.uint64).reshape(meta["shape"]).copy()

    def send_json(self, obj: Any) -> None:
        self.send_bytes(json.dumps(obj).encode())

    def recv_json(self) -> Any:
        return json.loads(self.recv_bytes().decode())

    def exchange_arrays(
        self, mine: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """One communication round: each side sends an array, both receive.

        Party with party=='p0' sends first to avoid deadlock; 'p1' receives first.
        Dealer links are unidirectional in practice; for P0↔P1 use this.
        """
        self.stats.add_round()
        if self.party in ("p0", "dealer"):
            self.send_array(mine)
            peer = self.recv_array()
        else:
            peer = self.recv_array()
            self.send_array(mine)
        return mine, peer


def _recvexact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("socket closed")
        buf.extend(chunk)
    return bytes(buf)


def listen(port: int, backlog: int = 2) -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((HOST, port))
    s.listen(backlog)
    return s


def accept(server: socket.socket, party: str) -> Conn:
    sock, _ = server.accept()
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return Conn(sock=sock, party=party)


def connect(port: int, party: str, retries: int = 200) -> Conn:
    import time

    last: Exception | None = None
    for _ in range(retries):
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.connect((HOST, port))
            return Conn(sock=sock, party=party)
        except OSError as e:
            last = e
            time.sleep(0.01)
    raise ConnectionError(f"connect {HOST}:{port} failed: {last}")
