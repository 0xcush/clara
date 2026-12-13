"""Audit a benchmark against its snapshot manifest (claim C16). Exit 1 on any finding.

Manifest: every file has its full record (url, retrieval time, sha256, size, licence and the page stating it), an
open licence, matching bytes on disk, and the receipts snapshot commitment recomputes. Items: licence and source
URLs present and backed by the manifest; every gold citation is a cell with a value in the (masked) snapshot, in
the file whose hash the citation names, under the chunk id and span of its record, with an inclusion proof that
the receipts verifier accepts against the masked root; every unanswerable item points at a cell the view lists
without a value and carries stratum natural|masked.
"""

import argparse
import sys
from pathlib import Path

from clara_receipts_verify.merkle import verify_inclusion

from . import manifest as mf
from .canonical import read_jsonl
from .series import parse_cell_id
from .snapshot import Snapshot, load_bench_snapshot, resolve_manifest
from .sources import OPEN_LICENCES

ITEM_FIELDS = ("id", "lang", "type", "question", "gold", "gold_citations", "licence", "source_urls", "params")
STRATA = frozenset({"natural", "masked"})


def check_items(items: list[dict], snap: Snapshot) -> list[str]:
    errs = []
    urls = {f["url"]: f for f in snap.files.values()}
    root = bytes.fromhex(snap.root())
    mask_set = set(snap.mask)
    seen = set()
    for n, it in enumerate(items, 1):
        tag = f"item {it.get('id', f'#{n}')}"
        missing = [k for k in ITEM_FIELDS if k not in it]
        if missing:
            errs.append(f"{tag}: missing {', '.join(missing)}")
            continue
        if it["id"] in seen:
            errs.append(f"{tag}: duplicate id")
        seen.add(it["id"])
        if it["licence"] not in OPEN_LICENCES:
            errs.append(f"{tag}: licence {it['licence']!r} is not in the open allowlist")
        if not it["source_urls"]:
            errs.append(f"{tag}: no source_urls")
        for u in it["source_urls"]:
            if u not in urls:
                errs.append(f"{tag}: source url not in manifest: {u}")
            elif urls[u]["licence_id"] != it["licence"]:
                errs.append(f"{tag}: licence differs from {urls[u]['path']}")
        if it["gold"] == "abstain":
            if it["gold_citations"]:
                errs.append(f"{tag}: unanswerable item carries gold citations")
            stratum = it.get("stratum")
            if stratum not in STRATA:
                errs.append(f"{tag}: unanswerable item needs stratum natural|masked, got {stratum!r}")
            cells = it["params"].get("cells") or []
            if not cells:
                errs.append(f"{tag}: unanswerable item names no cell")
            for cid in cells:
                if cid not in snap.cells:
                    errs.append(f"{tag}: cell {cid} not listed in snapshot")
                elif snap.cells[cid] is not None:
                    errs.append(f"{tag}: cell {cid} has a value; item is answerable")
                elif snap.cell_file[cid]["url"] not in it["source_urls"]:
                    errs.append(f"{tag}: source of {cid} missing from source_urls")
                elif stratum == "masked" and cid not in mask_set:
                    errs.append(f"{tag}: stratum masked but {cid} is not in the mask")
                elif stratum == "natural" and cid in mask_set:
                    errs.append(f"{tag}: stratum natural but {cid} is masked")
                elif stratum == "masked" and cid in snap.cell_chunk:
                    errs.append(f"{tag}: masked cell {cid} still has a chunk in the masked tree")
            continue
        if "stratum" in it:
            errs.append(f"{tag}: answerable item must not carry stratum")
        if not it["gold_citations"]:
            errs.append(f"{tag}: answerable item without gold citations")
        for c in it["gold_citations"]:
            cid = c.get("cell", "")
            try:
                parse_cell_id(cid)
            except ValueError as e:
                errs.append(f"{tag}: {e}")
                continue
            if not snap.present(cid):
                errs.append(f"{tag}: cited cell {cid} has no value in snapshot")
                continue
            f = snap.cell_file[cid]
            if c.get("file_sha256") != f["sha256"]:
                errs.append(f"{tag}: {cid} file_sha256 does not match {f['path']}")
            if f["url"] not in it["source_urls"]:
                errs.append(f"{tag}: source of {cid} missing from source_urls")
            errs += check_chunk(tag, cid, c, snap, root)
    return errs


def check_chunk(tag: str, cid: str, c: dict, snap: Snapshot, root: bytes) -> list[str]:
    if cid not in snap.cell_chunk:
        return [f"{tag}: {cid} has no chunk in the (masked) tree"]
    chunk, span = snap.cell_chunk[cid]
    if c.get("chunk") != chunk:
        return [f"{tag}: {cid} chunk {c.get('chunk')!r} != {chunk!r}"]
    if c.get("span") != list(span):
        return [f"{tag}: {cid} span {c.get('span')!r} != {list(span)!r}"]
    try:
        index, leaf = snap.tree.leaf(chunk)
    except ValueError as e:
        return [f"{tag}: {e}"]
    _, path = snap.tree.proof(chunk)
    if not verify_inclusion(bytes.fromhex(leaf["leaf_hash"]), index, snap.tree.tree.size, path, root):
        return [f"{tag}: {cid} chunk {chunk} has no valid inclusion proof against the masked root"]
    return []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, help="items.jsonl; without it only the manifest is checked")
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--mask", type=Path, help="mask.json; default: beside the bench")
    args = ap.parse_args(argv)
    mpath = resolve_manifest(args.bench, args.manifest) if args.bench else (
        args.manifest or Path(__file__).resolve().parent.parent / "sources" / "manifest.json")
    manifest = mf.load(mpath)
    errs = mf.verify(manifest, mpath)
    n_items = 0
    if not errs and args.bench:
        items = read_jsonl(args.bench)
        n_items = len(items)
        snap = load_bench_snapshot(args.bench, mpath, args.mask, verify=False)
        errs = check_items(items, snap)
    for e in errs:
        print(e, file=sys.stderr)
    if errs:
        print(f"FAIL {len(errs)} problems ({mpath})", file=sys.stderr)
        return 1
    root = manifest["merkle"]["root"]
    print(f"ok manifest {mpath} files {len(manifest['files'])} merkle {root} items {n_items}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
