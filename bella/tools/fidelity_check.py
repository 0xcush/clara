"""Recompute a decrypted integer-replay fidelity run and print the phase table.

    python3 bella/tools/fidelity_check.py DIR [--items SPLIT_FILE...] [--json PATH]

DIR holds the run with the ``.age`` suffix dropped: ``record.json``, ``rows.jsonl``,
``summary.json``, and, when the job wrote them, ``transcript-<phase>.jsonl``. This
tool does not decrypt and does not read keys.

``bf16_prefill`` returns one argmax and one margin per token of its prefill
(``fidelity_job.bf16_prefill``, over the token ids). ``run_int`` returns one greedy
token per input position (``fidelity_job.run_int``, ``IntOut.tokens`` of the ``[B, T]``
prefill). A kept row's ``bf16_argmax``, ``margin`` and each ``int_argmax`` must share
that length, and that length must equal ``len(tokens)``.

For every phase in ``summary.json`` ``widths`` the four reports (overall, prompt,
reply, excluding the calibration ids) are recomputed from the non-skipped rows.
A position ``t`` is a reply position when ``t >= n_prompt - 1``. Margin buckets are
``[0, 0.1), [0.1, 0.5), [0.5, 1), [1, 2), [2, inf)``; the inf bound is null.
Integer fields must equal the recomputation. Each rate must equal its disagreements
over its positions (an empty bucket's rate is null, an empty report's rate is 0).

Also held: ``positions``, ``reply_tokens_generated``, ``items``, ``items_run`` and
``skipped`` against the rows; each phase's ``saturated``, ``activations`` and
``saturated_sites`` against ``transcript-<phase>.jsonl`` when that file is present;
each phase's commitment against ``record.json`` ``intmodel``; ``determinism_probe``
against ``record.json`` ``probe``. A probe with ``identical`` false is a finding.
``--items`` names held-out split files: every row id must occur in them under the
same split.

Prints one line per phase, then ``fidelity_check: ok`` (exit 0) or
``fidelity_check: <n> findings`` and one ``finding:`` line each (exit 1).
Exit 2 when a file is missing or unreadable. ``--json PATH`` writes
``{"ok", "findings", "phases"}`` with the same numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# fidelity_job.BUCKETS. FidelityReport.by_margin keeps [lo, hi); inf is stored as null.
BUCKETS = (0.0, 0.1, 0.5, 1.0, 2.0, float("inf"))
PARTS = ("overall", "prompt", "reply", "excluding_calibration_items")


class FileProblem(Exception):
    """A file the check needs is missing or cannot be read. Exit 2, not a finding."""


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory", type=Path, help="decrypted run directory")
    ap.add_argument("--items", nargs="+", type=Path, metavar="SPLIT_FILE",
                    help="held-out split files; every row id must appear under the same split")
    ap.add_argument("--json", type=Path, metavar="PATH", help="write the result JSON here")
    return ap.parse_args(argv)


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as e:
        raise FileProblem(f"{path}: {getattr(e, 'strerror', None) or e}") from None


def load_json(path: Path):
    if not path.is_file():
        raise FileProblem(f"{path} is missing or not a file")
    try:
        return json.loads(read_text(path))
    except json.JSONDecodeError as e:
        raise FileProblem(f"{path}: {e}") from None


def load_jsonl(path: Path) -> list:
    if not path.is_file():
        raise FileProblem(f"{path} is missing or not a file")
    rows = []
    for lineno, line in enumerate(read_text(path).splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise FileProblem(f"{path}:{lineno}: {e}") from None
        if type(rows[-1]) is not dict:
            raise FileProblem(f"{path}:{lineno}: not a JSON object")
    return rows


def as_float(v):
    if type(v) in (int, float):
        return float(v)
    return None


def report(positions: list[tuple]) -> dict:
    """The four fields fidelity_job.report stores, including the null inf bound."""
    n = len(positions)
    disagree = sum(1 for p in positions if not p[4])
    by_margin = []
    for lo, hi in zip(BUCKETS, BUCKETS[1:]):
        sel = [p for p in positions if lo <= p[5] < hi]
        bad = sum(1 for p in sel if not p[4])
        by_margin.append({
            "margin": [lo, None if hi == float("inf") else hi],
            "n": len(sel),
            "disagree": bad,
            "rate": None if not sel else bad / len(sel),
        })
    return {"positions": n, "disagree": disagree, "rate": (disagree / n if n else 0.0), "by_margin": by_margin}


def hex12(commitment) -> str:
    """First 12 hex digits of a ``sha256:`` commitment, or ``-`` when there is none."""
    if not isinstance(commitment, str) or not commitment:
        return "-"
    body = commitment.removeprefix("sha256:")
    digits = []
    for ch in body:
        if ch in "0123456789abcdefABCDEF":
            digits.append(ch.lower())
            if len(digits) == 12:
                break
        else:
            break
    return "".join(digits) if digits else "-"


def fmt_rate(rate: float) -> str:
    return format(rate, ".6f")


def row_id(row: dict, index: int) -> str:
    ident = row.get("id")
    return ident if type(ident) is str and ident else f"#{index}"


def note_int(findings: list[str], field: str, got, exp: int) -> None:
    if type(got) is not int or got != exp:
        findings.append(f"{field}: summary {got!r}, rows {exp}")


def note_rate(findings: list[str], field: str, got_rate, got_dis, got_n, empty) -> None:
    """``rate`` must equal disagreements over positions. ``empty`` is the rate of an empty group."""
    if type(got_n) is not int or type(got_dis) is not int:
        return
    expect = empty if got_n == 0 else got_dis / got_n
    if got_rate != expect:
        findings.append(f"{field}: {got_rate!r} != {got_dis}/{got_n}")


def bounds(margin) -> tuple | None:
    if type(margin) is not list or len(margin) != 2:
        return None
    out = []
    for x in margin:
        if x is None:
            out.append(None)
        elif type(x) in (int, float):
            out.append(float(x))
        else:
            return None
    return tuple(out)


def diff_report(findings: list[str], field: str, got, exp: dict) -> None:
    if type(got) is not dict:
        findings.append(f"{field}: missing")
        return
    note_int(findings, f"{field}.positions", got.get("positions"), exp["positions"])
    note_int(findings, f"{field}.disagree", got.get("disagree"), exp["disagree"])
    note_rate(findings, f"{field}.rate", got.get("rate"), got.get("disagree"), got.get("positions"), 0.0)
    got_b, exp_b = got.get("by_margin"), exp["by_margin"]
    if type(got_b) is not list or len(got_b) != len(exp_b):
        findings.append(f"{field}.by_margin: summary has {len(got_b) if type(got_b) is list else 'no'} buckets, "
                        f"rows {len(exp_b)}")
        return
    for i, (g, e) in enumerate(zip(got_b, exp_b)):
        slot = f"{field}.by_margin[{i}]"
        if type(g) is not dict:
            findings.append(f"{slot}: missing")
            continue
        if bounds(g.get("margin")) != bounds(e["margin"]):
            findings.append(f"{slot}.margin: summary {g.get('margin')!r}, rows {e['margin']!r}")
        note_int(findings, f"{slot}.n", g.get("n"), e["n"])
        note_int(findings, f"{slot}.disagree", g.get("disagree"), e["disagree"])
        note_rate(findings, f"{slot}.rate", g.get("rate"), g.get("disagree"), g.get("n"), None)


def length_findings(findings: list[str], rows: list[dict]) -> None:
    """Same length across bf16_argmax, margin and each int_argmax, and that length equals len(tokens).

    One argmax per token: bf16_prefill over the token ids, run_int over ``[B, T]``.
    """
    for i, row in enumerate(rows):
        if "skipped" in row:
            continue
        rid = row_id(row, i)
        am, mg, ia, tok = row.get("bf16_argmax"), row.get("margin"), row.get("int_argmax"), row.get("tokens")
        if type(am) is not list or type(mg) is not list or type(ia) is not dict or type(tok) is not list:
            findings.append(f"rows.{rid}: bf16_argmax, margin, int_argmax and tokens must be present")
            continue
        n = len(am)
        if len(mg) != n:
            findings.append(f"rows.{rid}.margin: length {len(mg)} != bf16_argmax {n}")
        if len(tok) != n:
            findings.append(f"rows.{rid}.tokens: length {len(tok)} != bf16_argmax {n}")
        for phase, seq in ia.items():
            if type(seq) is not list or len(seq) != n:
                got = len(seq) if type(seq) is list else "missing"
                findings.append(f"rows.{rid}.int_argmax.{phase}: length {got} != bf16_argmax {n}")


def positions_of(findings: list[str], kept: list[dict], phase: str, calib: set):
    allp, prompt, reply, nocal = [], [], [], []
    for si, row in enumerate(kept):
        rid = row_id(row, si)
        n_prompt, am, mg = row.get("n_prompt"), row.get("bf16_argmax"), row.get("margin")
        ia = row.get("int_argmax")
        if type(n_prompt) is not int or type(am) is not list or type(mg) is not list or type(ia) is not dict:
            continue
        seq = ia.get(phase)
        if type(seq) is not list:
            findings.append(f"rows.{rid}.int_argmax.{phase}: missing")
            continue
        bad_margin = False
        for t, (ft, it, m) in enumerate(zip(am, seq, mg)):
            mv = as_float(m)
            if mv is None:
                if not bad_margin:
                    findings.append(f"rows.{rid}.margin: not a number")
                    bad_margin = True
                continue
            pos = (si, t, it, ft, it == ft, mv)
            allp.append(pos)
            (reply if t >= n_prompt - 1 else prompt).append(pos)
            if row.get("id") not in calib:
                nocal.append(pos)
    return allp, prompt, reply, nocal


def transcript_totals(findings: list[str], phase: str, path: Path, kept: list[dict]):
    """Saturated count, activations and per-site counts, summed the way summarize does."""
    by_id: dict = {}
    for rec in load_jsonl(path):
        if "id" in rec:
            by_id[rec["id"]] = rec
    sat, acts = 0, 0
    sites: dict[str, int] = {}
    ok = True
    for row in kept:
        rec = by_id.get(row.get("id"))
        if type(rec) is not dict or "skipped" in rec or "saturated" not in rec:
            findings.append(f"widths.{phase}.transcript: row {row.get('id')!r} missing")
            ok = False
            continue
        saturated, activations = rec.get("saturated"), rec.get("activations")
        if type(saturated) is not dict or type(activations) is not int:
            findings.append(f"widths.{phase}.transcript: row {row.get('id')!r} has no saturation counts")
            ok = False
            continue
        for site, n in saturated.items():
            if type(n) is not int:
                findings.append(f"widths.{phase}.saturated_sites.{site}: not an integer")
                ok = False
                continue
            sites[site] = sites.get(site, 0) + n
            sat += n
        acts += activations
    return (sat, acts, dict(sorted(sites.items()))) if ok else None


def index_items(paths: list[Path]) -> dict:
    """id -> the splits it appears under. The item's ``split`` wins; the file stem is the fallback."""
    found: dict = {}
    for path in paths:
        if not path.is_file():
            raise FileProblem(f"{path} is missing or not a file")
        for obj in load_jsonl(path):
            ident = obj.get("id")
            if ident is None or type(ident) in (dict, list):
                raise FileProblem(f"{path}: an item has no id")
            split = obj.get("split")
            split = split if type(split) is str else path.stem
            found.setdefault(ident, set()).add(split)
    return found


def check(directory: Path, item_files: list[Path] | None) -> tuple[list[dict], list[str]]:
    if not directory.is_dir():
        raise FileProblem(f"{directory} is missing or not a directory")
    summary = load_json(directory / "summary.json")
    record = load_json(directory / "record.json")
    rows = load_jsonl(directory / "rows.jsonl")
    if type(summary) is not dict or type(record) is not dict:
        raise FileProblem(f"{directory}: summary.json and record.json must be JSON objects")

    findings: list[str] = []
    length_findings(findings, rows)
    kept = [r for r in rows if "skipped" not in r]

    note_int(findings, "items", summary.get("items"), len(rows))
    note_int(findings, "items_run", summary.get("items_run"), len(kept))
    skipped = [{"id": r.get("id"), "why": r.get("skipped")} for r in rows if "skipped" in r]
    if summary.get("skipped") != skipped:
        findings.append(f"skipped: summary {summary.get('skipped')!r}, rows {skipped!r}")

    pre_tok = gen_tok = 0
    for row in kept:
        tok, n_prompt = row.get("tokens"), row.get("n_prompt")
        if type(tok) is list and type(n_prompt) is int:
            pre_tok += len(tok)
            gen_tok += len(tok) - n_prompt
    note_int(findings, "positions", summary.get("positions"), pre_tok)
    note_int(findings, "reply_tokens_generated", summary.get("reply_tokens_generated"), gen_tok)

    cal = summary.get("calibration")
    ids = cal.get("ids") if type(cal) is dict else None
    if type(ids) is not list:
        findings.append("calibration.ids: missing")
        ids = []
    try:
        calib = set(ids)
    except TypeError:
        findings.append("calibration.ids: not a set of ids")
        calib = set()

    widths = summary.get("widths")
    if type(widths) is not dict:
        findings.append("widths: missing")
        widths = {}
    intmodel = record.get("intmodel") if type(record.get("intmodel")) is dict else {}

    phases = []
    for name, block in widths.items():
        if type(name) is not str or "/" in name or name in ("", ".", ".."):
            findings.append(f"widths: phase name {name!r} is not a file-safe string")
            continue
        if type(block) is not dict:
            findings.append(f"widths.{name}: not an object")
            block = {}
        groups = positions_of(findings, kept, name, calib)
        reports = {part: report(pos) for part, pos in zip(PARTS, groups)}
        for part in PARTS:
            diff_report(findings, f"widths.{name}.{part}", block.get(part), reports[part])

        sat_print = block.get("saturated") if type(block.get("saturated")) is int else 0
        transcript = directory / f"transcript-{name}.jsonl"
        if transcript.exists():
            if not transcript.is_file():
                raise FileProblem(f"{transcript} is missing or not a file")
            totals = transcript_totals(findings, name, transcript, kept)
            if totals is not None:
                sat, acts, sites = totals
                sat_print = sat
                note_int(findings, f"widths.{name}.saturated", block.get("saturated"), sat)
                note_int(findings, f"widths.{name}.activations", block.get("activations"), acts)
                if block.get("saturated_sites") != sites:
                    findings.append(f"widths.{name}.saturated_sites: summary {block.get('saturated_sites')!r}, "
                                    f"transcript {sites!r}")

        rec_c = intmodel.get(name, {}).get("commitment") if type(intmodel.get(name)) is dict else None
        if block.get("commitment") != rec_c:
            findings.append(f"widths.{name}.commitment: summary {block.get('commitment')!r}, record {rec_c!r}")
        phases.append({
            "phase": name,
            "positions": reports["overall"]["positions"],
            "disagree": reports["overall"]["disagree"],
            "rate": reports["overall"]["rate"],
            "reply_rate": reports["reply"]["rate"],
            "saturated": sat_print,
            "commitment": rec_c if isinstance(rec_c, str) else block.get("commitment"),
            "commitment_hex12": hex12(rec_c if isinstance(rec_c, str) else block.get("commitment")),
        })

    if summary.get("determinism_probe") != record.get("probe"):
        findings.append("determinism_probe: summary differs from record.probe")
    for side in (summary.get("determinism_probe"), record.get("probe")):
        if type(side) is dict and side.get("identical") is False:
            findings.append("determinism_probe.identical: false")
            break

    if item_files is not None:
        catalog = index_items(item_files)
        for row in rows:
            splits = catalog.get(row.get("id"))
            if not splits or row.get("split") not in splits:
                findings.append(f"id: {row.get('id')!r} not in --items under split {row.get('split')!r}")
    return phases, findings


def emit(phases: list[dict], findings: list[str], json_path: Path | None) -> int:
    payload = {"ok": not findings, "findings": findings, "phases": phases}
    if json_path is not None:
        try:
            json_path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        except OSError as e:
            print(f"fidelity_check: {json_path}: {e.strerror or e}", file=sys.stderr)
            return 2
    for p in phases:
        print(f"phase {p['phase']} positions {p['positions']} disagree {p['disagree']} "
              f"rate {fmt_rate(p['rate'])} reply_rate {fmt_rate(p['reply_rate'])} "
              f"saturated {p['saturated']} commitment {p['commitment_hex12']}")
    if findings:
        print(f"fidelity_check: {len(findings)} findings")
        for line in findings:
            print(f"finding: {line}")
        return 1
    print("fidelity_check: ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        phases, findings = check(args.directory, args.items)
    except FileProblem as e:
        print(f"fidelity_check: {e}", file=sys.stderr)
        return 2
    return emit(phases, findings, args.json)


if __name__ == "__main__":
    sys.exit(main())
