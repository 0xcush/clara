"""Fetch the governance snapshot: per-series licence check first, then the data, then the manifest.

The only module in this package that touches the network. For every series it reads `License_Type` from
`/v2/sources/<n>/series/<code>/metadata` and refuses the whole fetch (exit 2, series named, nothing written) unless
the value is exactly `CC BY-4.0`: the World Bank licenses per series, so a database-level licence is never assumed.
The metadata responses are part of the snapshot (kind `licence`), so the Merkle root binds the licence evidence.

Data, country and indicator files are fetched with `clara_evals.fetch.Fetcher` (it validates the `[page, records]`
shape); the manifest has the evals layout, so `clara_evals.manifest.verify` and `clara_evals.snapshot.Snapshot`
read it unchanged, plus `series_licences`.

`fetch-vdem` downloads the pinned V-Dem archive (vdem.py), refuses it unless its sha256 is the pinned one, derives
the scope's document and writes a separate manifest (`sources/vdem_manifest.json`): V-Dem is CC BY-SA 4.0 and the
evals manifest admits CC BY 4.0 only, so the two snapshots keep separate manifests and Merkle roots.

`templates` downloads the Gemma 4 instruct chat templates, tokenizer configs and tokenizers pinned by revision and
sha256 in `sources/gemma4_it.json` (gemma4.py) into out/gemma4-it/<key>/; a file whose bytes miss the pin is not
written.
"""

import argparse
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from clara_evals import merkle
from clara_evals.canonical import sha256_hex
from clara_evals.fetch import USER_AGENT, Fetcher
from clara_evals.manifest import VERSION
from clara_evals.sources import LICENCE_FIELDS, SOURCES as EVALS_SOURCES

from . import vdem
from .series import ACCEPTED_LICENCE, SERIES, SOURCE_API_ID, WDI, WGI

API = "https://api.worldbank.org/v2"
GENERATOR = "training/clara_train/fetch.py"
COUNTRY_LANGS = ("en", "es")

SOURCES = {
    WDI: EVALS_SOURCES["wb-wdi"],
    WGI: {
        "publisher": "World Bank",
        "dataset": "Worldwide Governance Indicators",
        "api": "https://api.worldbank.org/v2/",
        "licence_id": "CC-BY-4.0",
        "licence_name": "Creative Commons Attribution 4.0 International",
        # License_URL as the series metadata states it (read 2026-11-07).
        "licence_url": "https://datacatalog.worldbank.org/public-licenses#cc-by",
        "licence_stated_at": "https://api.worldbank.org/v2/sources/3/series/GOV_WGI_GE.EST/metadata",
        "licence_verified_on": "2026-11-07",
        "attribution": "World Bank, Worldwide Governance Indicators",
    },
}


class LicenceRefused(Exception):
    def __init__(self, refused: dict[str, str]):
        self.refused = refused
        super().__init__("series without a CC BY-4.0 licence record: "
                         + ", ".join(f"{s} ({v!r})" for s, v in sorted(refused.items())))


def metadata_url(series: str) -> str:
    return f"{API}/sources/{SOURCE_API_ID[SERIES[series].source]}/series/{series}/metadata?format=json"


def parse_licence(series: str, body: bytes) -> dict:
    """License_Type and License_URL of `series` from a metadata response; missing fields come back as None."""
    doc = json.loads(body)
    found = {"licence_type": None, "licence_url": None}
    for src in doc.get("source") or []:
        for concept in src.get("concept") or []:
            for var in concept.get("variable") or []:
                if var.get("id") != series:
                    continue
                for m in var.get("metatype") or []:
                    if m.get("id") == "License_Type":
                        found["licence_type"] = m.get("value")
                    elif m.get("id") == "License_URL":
                        found["licence_url"] = m.get("value")
    return found


def get_metadata(fetcher: Fetcher, url: str) -> bytes:
    """Metadata responses are an object, not `[page, records]`, so Fetcher's shape check does not apply."""
    for attempt in range(fetcher.retries):
        if fetcher._last is not None:
            wait = fetcher.min_interval - (time.monotonic() - fetcher._last)
            if wait > 0:
                fetcher.sleep(wait)
        fetcher._last = time.monotonic()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            with fetcher.opener(req, timeout=fetcher.timeout) as resp:
                body = resp.read()
            doc = json.loads(body)
            if not isinstance(doc, dict) or not doc.get("source"):
                raise ValueError(f"unexpected metadata payload from {url}: {body[:200]!r}")
            return body
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as e:
            if attempt == fetcher.retries - 1:
                raise RuntimeError(f"giving up on {url}: {e}") from e
            fetcher.sleep(min(60.0, 2.0 ** (attempt + 1)))
    raise AssertionError("unreachable")


def plan(scope: dict) -> list[tuple[str, str, str, str]]:
    """(relative path, url, kind, source) for every non-licence file, in a fixed order."""
    unknown = [s for s in scope["series"] if s not in SERIES]
    if unknown:
        raise SystemExit(f"series without conventions in clara_train/series.py: {unknown}")
    countries = ";".join(scope["countries"])
    y0, y1 = scope["years"]
    out = [(f"wb/country/{lang}.json", f"{API}/{lang}/country/{countries}?format=json&per_page=1000", "country", WDI)
           for lang in COUNTRY_LANGS]
    for s in scope["series"]:
        src = SERIES[s].source
        out.append((f"wb/indicator/en/{s}.json", f"{API}/en/indicator/{s}?format=json", "indicator", src))
        out.append((f"wb/data/{s}.json",
                    f"{API}/en/country/{countries}/indicator/{s}?source={SOURCE_API_ID[src]}&format=json"
                    f"&date={y0}:{y1}&per_page=20000", "data", src))
    return out


def _stamp(now) -> str:
    return (now or dt.datetime.now(dt.timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _entry(rel, url, kind, source, body, now) -> dict:
    e = {"path": rel, "source": source, "kind": kind, "url": url, "retrieved_at": _stamp(now),
         "sha256": sha256_hex(body), "bytes": len(body), "media_type": "application/json"}
    e.update({k: SOURCES[source][k] for k in LICENCE_FIELDS})
    return e


def check_licences(scope: dict, fetcher: Fetcher, now=None) -> tuple[dict, list, dict]:
    """(series_licences, file entries, documents) for the metadata files; raises LicenceRefused before any write."""
    licences, entries, documents, refused = {}, [], {}, {}
    for s in scope["series"]:
        if s not in SERIES:
            raise SystemExit(f"series without conventions in clara_train/series.py: {s}")
        url = metadata_url(s)
        body = get_metadata(fetcher, url)
        lic = parse_licence(s, body)
        rel = f"wb/metadata/{s}.json"
        entries.append(_entry(rel, url, "licence", SERIES[s].source, body, now))
        documents[rel] = body
        licences[s] = {"source": SERIES[s].source, "api_source_id": SOURCE_API_ID[SERIES[s].source],
                       "licence_type": lic["licence_type"], "licence_url": lic["licence_url"],
                       "metadata_url": url, "metadata_path": rel, "metadata_sha256": sha256_hex(body),
                       "read_at": entries[-1]["retrieved_at"]}
        if lic["licence_type"] != ACCEPTED_LICENCE:
            refused[s] = lic["licence_type"]
    if refused:
        raise LicenceRefused(refused)
    return licences, entries, documents


def make_manifest(scope: dict, files: list[dict], snapshot_dir: str, documents: dict[str, bytes],
                  series_licences: dict) -> dict:
    files = sorted(files, key=lambda f: f["path"])
    if set(documents) != {f["path"] for f in files}:
        raise ValueError("documents and file records name different paths")
    used = sorted({f["source"] for f in files})
    return {
        "manifest_version": VERSION,
        "generator": GENERATOR,
        "snapshot_dir": snapshot_dir,
        "scope": scope,
        "sources": {s: SOURCES[s] for s in used},
        "series_licences": series_licences,
        "merkle": merkle.commitment(documents),
        "files": files,
    }


def fetch(scope: dict, out_dir: Path, manifest_path: Path, fetcher: Fetcher, now=None) -> dict:
    series_licences, files, documents = check_licences(scope, fetcher, now)
    for rel, url, kind, source in plan(scope):
        body = fetcher.get(url)
        files.append(_entry(rel, url, kind, source, body, now))
        documents[rel] = body
        print(f"{files[-1]['sha256'][:12]} {len(body):>8} {rel}", file=sys.stderr)
    for rel, body in documents.items():
        path = out_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(body)
        os.replace(tmp, path)
    manifest = make_manifest(scope, files, os.path.relpath(out_dir, manifest_path.parent), documents,
                             series_licences)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def get_bytes(fetcher: Fetcher, url: str) -> bytes:
    for attempt in range(fetcher.retries):
        if fetcher._last is not None:
            wait = fetcher.min_interval - (time.monotonic() - fetcher._last)
            if wait > 0:
                fetcher.sleep(wait)
        fetcher._last = time.monotonic()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with fetcher.opener(req, timeout=max(fetcher.timeout, 300)) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == fetcher.retries - 1:
                raise RuntimeError(f"giving up on {url}: {e}") from e
            fetcher.sleep(min(60.0, 2.0 ** (attempt + 1)))
    raise AssertionError("unreachable")


def _write(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(body)
    os.replace(tmp, path)


def vdem_archive(fetcher: Fetcher, out_dir: Path) -> Path:
    """The pinned archive on disk, downloaded unless a copy with the pinned sha256 is already there."""
    path = out_dir / vdem.ARCHIVE_PATH
    if path.is_file() and sha256_hex(path.read_bytes()) == vdem.ARCHIVE_SHA256:
        return path
    body = get_bytes(fetcher, vdem.ARCHIVE_URL)
    got = sha256_hex(body)
    if got != vdem.ARCHIVE_SHA256:
        raise RuntimeError(f"{vdem.ARCHIVE_URL}: sha256 {got}, pinned {vdem.ARCHIVE_SHA256}; not written")
    _write(path, body)
    return path


def fetch_vdem(scope: dict, out_dir: Path, manifest_path: Path, fetcher: Fetcher, now=None) -> dict:
    archive = vdem_archive(fetcher, out_dir)
    years = tuple(scope["years"])
    data = vdem.extract(archive, scope["countries"], years)
    _write(out_dir / vdem.DATA_PATH, data)
    body = archive.read_bytes()
    entry = {"path": vdem.ARCHIVE_PATH, "source": vdem.SOURCE, "kind": "archive", "url": vdem.ARCHIVE_URL,
             "retrieved_at": _stamp(now), "sha256": sha256_hex(body), "bytes": len(body),
             "media_type": "application/x-rdata"}
    vscope = {"countries": scope["countries"], "series": list(vdem.SERIES_ORDER), "years": list(years)}
    m = vdem.make_manifest(vscope, entry, data, os.path.relpath(out_dir, manifest_path.parent), _stamp(now))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return m


def restore_vdem(manifest_path: Path, fetcher: Fetcher, out=None) -> int:
    out = out or sys.stdout
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = (manifest_path.parent / m["snapshot_dir"]).resolve()
    entry = next(f for f in m["files"] if f["kind"] == "data")
    path = base / entry["path"]
    if path.is_file() and sha256_hex(path.read_bytes()) == entry["sha256"]:
        print(f"0 of {len(m['files'])} files not restored into {base}", file=out)
        return 0
    try:
        archive = vdem_archive(fetcher, base)
    except RuntimeError as e:
        print(f"error   {vdem.ARCHIVE_PATH} ({e})", file=out)
        return 1
    data = vdem.extract(archive, m["scope"]["countries"], tuple(m["scope"]["years"]), tuple(m["scope"]["series"]))
    if sha256_hex(data) != entry["sha256"]:
        print(f"changed {entry['path']} {entry['sha256']} -> {sha256_hex(data)}; not written", file=out)
        return 1
    _write(path, data)
    print(f"wrote   {entry['path']}", file=out)
    return 0


def templates(manifest_path: Path, out_dir: Path, fetcher: Fetcher, out=None) -> int:
    """Download every pinned file not already present with its sha256. Returns files not written."""
    out = out or sys.stdout
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    bad = 0
    for model in m["models"]:
        for f in model["files"]:
            path = Path(out_dir) / model["key"] / f["path"]
            if path.is_file() and sha256_hex(path.read_bytes()) == f["sha256"]:
                continue
            try:
                body = get_bytes(fetcher, f["url"])
            except RuntimeError as e:
                bad += 1
                print(f"error   {model['key']}/{f['path']} ({e})", file=out)
                continue
            if sha256_hex(body) != f["sha256"]:
                bad += 1
                print(f"changed {model['key']}/{f['path']} {f['sha256']} -> {sha256_hex(body)}; not written",
                      file=out)
                continue
            _write(path, body)
            print(f"wrote   {model['key']}/{f['path']}", file=out)
    return bad


def restore(manifest_path: Path, fetcher: Fetcher, out=None) -> int:
    """Rebuild a missing pinned snapshot; writes a file only when its bytes hash to the pin. Returns files not restored."""
    from clara_evals import manifest as mf

    out = out or sys.stdout
    if (json.loads(Path(manifest_path).read_text(encoding="utf-8")).get("scope") or {}).get("source") == vdem.SOURCE:
        return restore_vdem(Path(manifest_path), fetcher, out)
    m = mf.load(manifest_path)
    base = mf.snapshot_dir(m, manifest_path)
    bad = 0
    for f in m["files"]:
        path = base / f["path"]
        if path.is_file() and sha256_hex(path.read_bytes()) == f["sha256"]:
            continue
        try:
            body = get_metadata(fetcher, f["url"]) if f["kind"] == "licence" else fetcher.get(f["url"])
        except RuntimeError as e:
            bad += 1
            print(f"error   {f['path']} ({e})", file=out)
            continue
        if sha256_hex(body) != f["sha256"]:
            bad += 1
            print(f"changed {f['path']} {f['sha256']} -> {sha256_hex(body)}; not written", file=out)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        print(f"wrote   {f['path']}", file=out)
    print(f"{bad} of {len(m['files'])} files not restored into {base}", file=out)
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="check licences, download the snapshot, write the manifest")
    f.add_argument("--scope", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True, help="snapshot directory (gitignored)")
    f.add_argument("--manifest", type=Path, required=True)
    v = sub.add_parser("fetch-vdem", help="download the pinned V-Dem archive, derive the scope's document, write its "
                                          "manifest")
    v.add_argument("--scope", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True, help="snapshot directory (gitignored)")
    v.add_argument("--manifest", type=Path, required=True)
    r = sub.add_parser("restore", help="download the pinned snapshot; write only files matching the manifest hashes")
    r.add_argument("--manifest", type=Path, required=True)
    t = sub.add_parser("templates", help="download the pinned Gemma 4 instruct templates, configs and tokenizers")
    t.add_argument("--manifest", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True, help="directory (gitignored); one subdirectory per model")
    for p in (f, v, r, t):
        p.add_argument("--min-interval", type=float, default=1.0, help="seconds between requests")
        p.add_argument("--retries", type=int, default=5)
    args = ap.parse_args(argv)
    fetcher = Fetcher(args.min_interval, args.retries)
    if args.cmd == "restore":
        return 1 if restore(args.manifest, fetcher) else 0
    if args.cmd == "templates":
        return 1 if templates(args.manifest, args.out, fetcher) else 0
    scope = json.loads(args.scope.read_text(encoding="utf-8"))
    if args.cmd == "fetch-vdem":
        m = fetch_vdem(scope, args.out, args.manifest, fetcher)
        print(f"V-Dem {len(m['scope']['series'])} indices, not covered: {', '.join(m['not_covered']) or 'none'}; "
              f"merkle root {m['merkle']['root']}")
        return 0
    try:
        m = fetch(scope, args.out, args.manifest, fetcher)
    except LicenceRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    for s, lic in m["series_licences"].items():
        print(f"licence {s} {lic['licence_type']} read {lic['read_at']} {lic['metadata_url']}")
    print(f"{len(m['files'])} files, merkle root {m['merkle']['root']} snapshot_id {m['merkle']['snapshot_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
