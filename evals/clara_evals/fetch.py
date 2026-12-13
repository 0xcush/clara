"""Download a source snapshot and write its manifest, or check a pinned snapshot for upstream drift.

The only module that touches the network. `fetch` writes the snapshot and the manifest once; everything else
(build, check, score) reads that snapshot. `drift` re-downloads every manifest URL into a temporary directory,
prints a per-file hash comparison and exits 1 on any difference; it never writes the snapshot or the manifest.
`restore` rebuilds a missing pinned snapshot (it is gitignored) from the manifest URLs, writing a file only when its
bytes hash to the pinned sha256; it never writes the manifest, so it cannot move the snapshot.
"""

import argparse
import datetime as dt
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import manifest as mf
from .canonical import sha256_hex
from .series import SERIES
from .sources import LICENCE_FIELDS, SOURCES

API = "https://api.worldbank.org/v2"
USER_AGENT = "clara-evals/0.1 (Instituto Futuros research benchmark; polite snapshot fetcher)"
# The API leaves Portuguese country names empty; see templates.COUNTRY_PT.
COUNTRY_LANGS = ("en", "es")


class Fetcher:
    def __init__(self, min_interval: float = 1.0, retries: int = 5, timeout: float = 60.0, opener=None, sleep=time.sleep):
        self.min_interval = min_interval
        self.retries = retries
        self.timeout = timeout
        self.opener = opener or urllib.request.urlopen
        self.sleep = sleep
        self._last = None

    def get(self, url: str) -> bytes:
        for attempt in range(self.retries):
            if self._last is not None:
                wait = self.min_interval - (time.monotonic() - self._last)
                if wait > 0:
                    self.sleep(wait)
            self._last = time.monotonic()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
                with self.opener(req, timeout=self.timeout) as resp:
                    body = resp.read()
                _validate(url, body)
                return body
            except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as e:
                if attempt == self.retries - 1:
                    raise RuntimeError(f"giving up on {url}: {e}") from e
                self.sleep(min(60.0, 2.0 ** (attempt + 1)))
        raise AssertionError("unreachable")


def _validate(url: str, body: bytes) -> None:
    """The API answers errors with HTTP 200 and a message object; treat those and truncation as failures."""
    doc = json.loads(body)
    if not (isinstance(doc, list) and len(doc) == 2 and isinstance(doc[1], list)):
        raise ValueError(f"unexpected payload shape from {url}: {body[:200]!r}")
    meta = doc[0]
    if int(meta.get("pages", 0)) > 1:
        raise ValueError(f"paged response from {url}; raise per_page")
    if not doc[1]:
        raise ValueError(f"empty response from {url}")


def plan(scope: dict) -> list[tuple[str, str, str]]:
    """(relative path, url, kind) for every file of the snapshot, in a fixed order."""
    unknown = [s for s in scope["series"] if s not in SERIES]
    if unknown:
        raise SystemExit(f"series without answer conventions in series.py: {unknown}")
    countries = ";".join(scope["countries"])
    y0, y1 = scope["years"]
    out = []
    for lang in COUNTRY_LANGS:
        out.append((f"wb-wdi/country/{lang}.json", f"{API}/{lang}/country/{countries}?format=json&per_page=1000", "country"))
    for s in scope["series"]:
        for lang in scope["langs"]:
            out.append((f"wb-wdi/indicator/{lang}/{s}.json", f"{API}/{lang}/indicator/{s}?format=json", "indicator"))
        out.append((f"wb-wdi/data/{s}.json",
                    f"{API}/en/country/{countries}/indicator/{s}?format=json&date={y0}:{y1}&per_page=20000", "data"))
    return out


def fetch(scope: dict, out_dir: Path, manifest_path: Path, fetcher: Fetcher, now=None) -> dict:
    source = SOURCES[scope["source"]]
    files, documents = [], {}
    for rel, url, kind in plan(scope):
        body = fetcher.get(url)
        path = out_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(body)
        os.replace(tmp, path)
        stamp = (now or dt.datetime.now(dt.timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
        entry = {
            "path": rel,
            "source": scope["source"],
            "kind": kind,
            "url": url,
            "retrieved_at": stamp,
            "sha256": sha256_hex(body),
            "bytes": len(body),
            "media_type": "application/json",
        }
        entry.update({k: source[k] for k in LICENCE_FIELDS})
        files.append(entry)
        documents[rel] = body
        print(f"{entry['sha256'][:12]} {len(body):>8} {rel}", file=sys.stderr)
    manifest = mf.make(scope, files, snapshot_dir=os.path.relpath(out_dir, manifest_path.parent),
                       documents=documents)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def drift(manifest_path: Path, fetcher: Fetcher, out=None) -> int:
    """Number of files whose upstream bytes differ from the manifest (or could not be fetched)."""
    out = out or sys.stdout
    m = mf.load(manifest_path)
    differ = 0
    with tempfile.TemporaryDirectory(prefix="clara-evals-drift-") as tmp:
        for f in m["files"]:
            try:
                body = fetcher.get(f["url"])
            except RuntimeError as e:
                differ += 1
                print(f"error   {f['path']} {f['sha256']} -> ? ({e})", file=out)
                continue
            path = Path(tmp) / f["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            now = sha256_hex(body)
            same = now == f["sha256"]
            differ += not same
            print(f"{'same   ' if same else 'changed'} {f['path']} {f['sha256']} -> {now}", file=out)
    print(f"{differ} of {len(m['files'])} files differ from {manifest_path}", file=out)
    return differ


def restore(manifest_path: Path, fetcher: Fetcher, out=None) -> int:
    """Number of files not restored: fetch failures and upstream bytes that differ from the pin (left unwritten)."""
    out = out or sys.stdout
    m = mf.load(manifest_path)
    base = mf.snapshot_dir(m, manifest_path)
    bad = 0
    for f in m["files"]:
        path = base / f["path"]
        if path.is_file() and sha256_hex(path.read_bytes()) == f["sha256"]:
            print(f"present {f['path']}", file=out)
            continue
        try:
            body = fetcher.get(f["url"])
        except RuntimeError as e:
            bad += 1
            print(f"error   {f['path']} ({e})", file=out)
            continue
        if sha256_hex(body) != f["sha256"]:
            bad += 1
            print(f"changed {f['path']} {f['sha256']} -> {sha256_hex(body)}; not written", file=out)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(body)
        os.replace(tmp, path)
        print(f"wrote   {f['path']}", file=out)
    print(f"{bad} of {len(m['files'])} files not restored into {base}", file=out)
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download the snapshot and write the manifest")
    f.add_argument("--scope", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True, help="snapshot directory (gitignored)")
    f.add_argument("--manifest", type=Path, required=True)
    d = sub.add_parser("drift", help="re-fetch into a temp dir and diff hashes against the manifest; writes nothing")
    d.add_argument("--manifest", type=Path, required=True)
    r = sub.add_parser("restore", help="download the pinned snapshot; write only files matching the manifest hashes")
    r.add_argument("--manifest", type=Path, required=True)
    for p in (f, d, r):
        p.add_argument("--min-interval", type=float, default=1.0, help="seconds between requests")
        p.add_argument("--retries", type=int, default=5)
    args = ap.parse_args(argv)
    fetcher = Fetcher(args.min_interval, args.retries)
    if args.cmd == "drift":
        return 1 if drift(args.manifest, fetcher) else 0
    if args.cmd == "restore":
        return 1 if restore(args.manifest, fetcher) else 0
    scope = json.loads(args.scope.read_text(encoding="utf-8"))
    m = fetch(scope, args.out, args.manifest, fetcher)
    print(f"{len(m['files'])} files, merkle root {m['merkle']['root']} snapshot_id {m['merkle']['snapshot_id']}")
    return 0
