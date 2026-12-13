"""Consistency checks for the paper skeleton.

  python3 check.py structure   CLAIMS.md sections, claims table and main.tex markers agree
                               (main.tex read with every \\input expanded)
  python3 check.py refs        every refs.bib entry resolves (DOI content negotiation, arXiv, or a page's
                               <title>) and the title matches
  python3 check.py numbers [FILE...]
                               every decimal number in the given .tex files (default: sections/*.tex)
                               appears in one of SOURCES; a line carrying "% numcheck: <reason>" is skipped
  python3 check.py style [FILE...]
                               the prose of the given .tex files (default: sections/*.tex) holds no hit from
                               the STYLE.md lists; "% style-ignore: <reason>" exempts its line and the next
"""

import html
import json
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = {"proven", "measured", "obfuscation"}
STATUSES = {"planned", "in progress", "backed"}


def outline_sections(text):
    body = text.split("## Section tree", 1)[1].split("\n## ", 1)[0]
    return [re.sub(r"^\d+\s+", "", h).strip() for h in re.findall(r"^### (.+)$", body, re.M)]


def tex_sections(text):
    # Sections after \appendix match CLAIMS.md's "### Appendix: <title>" headings.
    out, prefix = [], ""
    for m in re.finditer(r"^% outline: (.+)$|^\\section\{(.+?)\}|^\\appendix\b", text, re.M):
        if m.group(0).startswith("\\appendix"):
            prefix = "Appendix: "
        elif m.group(1):
            out.append(m.group(1).strip())
        else:
            out.append(prefix + m.group(2).strip())
    return out


def claims_rows(text):
    body = text.split("## Claims table", 1)[1].split("\n## ", 1)[0]
    rows = [r for r in body.splitlines() if re.match(r"^\| C\d+ ", r)]
    return [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]


INPUT = re.compile(r"\\input\{([^}]+)\}")


def expand_inputs(path, errors, stack=()):
    """Return path's text with every uncommented \\input{...} replaced by its file, resolved against paper/."""
    if path in stack:
        errors.append(f"\\input cycle: {' -> '.join(p.name for p in (*stack, path))}")
        return ""
    if not path.is_file():
        errors.append(f"\\input of a missing file: {path.relative_to(HERE)}")
        return ""
    out = []
    for line in path.read_text().splitlines(keepends=True):
        code = re.split(r"(?<!\\)%", line, maxsplit=1)[0]
        if not INPUT.search(code):
            out.append(line)
            continue

        def sub(m):
            name = m.group(1).strip()
            target = HERE / (name if name.endswith(".tex") else name + ".tex")
            return expand_inputs(target, errors, (*stack, path))

        out.append(INPUT.sub(sub, code) + line[len(code):])
    return "".join(out)


def self_check():
    # A missing \input must fail, or a renamed section file would drop its markers silently.
    errors = []
    expand_inputs(HERE / "sections" / "__missing__.tex", errors)
    return [] if errors else ["self-check: a missing \\input was not reported"]


def structure():
    errors = self_check()
    outline = (HERE / "CLAIMS.md").read_text()
    tex = expand_inputs(HERE / "main.tex", errors)

    a, b = outline_sections(outline), tex_sections(tex)
    if a != b:
        errors.append(f"sections differ:\n  outline: {a}\n  main.tex: {b}")

    ids = set()
    for row in claims_rows(outline):
        if len(row) != 6:
            errors.append(f"{row[0]}: expected 6 columns, got {len(row)}")
            continue
        cid, claim, _, evidence, status, label = row
        ids.add(cid)
        if not claim or not evidence:
            errors.append(f"{cid}: empty claim or evidence")
        if status not in STATUSES:
            errors.append(f"{cid}: status {status!r}")
        if label not in LABELS:
            errors.append(f"{cid}: label {label!r}")

    marked = set()
    for line in tex.splitlines():
        if line.lstrip().startswith("%"):
            marked |= set(re.findall(r"\bC\d+\b", line))
    if ids - marked:
        errors.append(f"claims without a main.tex marker: {sorted(ids - marked)}")
    if marked - ids:
        errors.append(f"markers without a claims row: {sorted(marked - ids)}")

    keys = re.findall(r"^@\w+\{([^,]+),", (HERE / "refs.bib").read_text(), re.M)
    missing = [k for k in keys if f"`{k}`" not in outline]
    if missing:
        errors.append(f"refs.bib keys not placed in CLAIMS.md: {missing}")

    return errors


def bib_entries(text):
    """Yield (key, title, url comment) for each entry; the comment must directly precede the entry."""
    for m in re.finditer(r"^% (https://\S+)\n@\w+\{([^,]+),(.*?)^\}", text, re.M | re.S):
        url, key, body = m.groups()
        title = re.search(r"^\s*title\s*=\s*\{(.+?)\},\s*$", body, re.M | re.S)
        yield key, title.group(1) if title else "", url


def norm(s):
    s = re.sub(r"\\[a-zA-Z]+|[{}\\'`\"^~]", "", s)
    return re.sub(r"[^a-z0-9]", "", s.lower())


def fetch(url, accept=None, timeout=30):
    headers = {"User-Agent": "clara-paper-refcheck"}
    if accept:
        headers["Accept"] = accept
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
        return r.read()


def page_title(url):
    body = fetch(url, accept="text/html", timeout=20).decode("utf-8", "replace")
    m = re.search(r"<title[^>]*>(.*?)</title>", body, re.S | re.I)
    if not m:
        raise ValueError("no <title>")
    return html.unescape(m.group(1))


def remote_title(url):
    """Return (title, kind). DOIs go through doi.org content negotiation, which serves Crossref and DataCite alike."""
    if url.startswith("https://doi.org/"):
        csl = json.loads(fetch(url, accept="application/vnd.citationstyles.csl+json"))
        title = csl["title"]
        return (title[0] if isinstance(title, list) else title), "doi"
    if url.startswith("https://arxiv.org/abs/"):
        aid = url.removeprefix("https://arxiv.org/abs/")
        root = ET.fromstring(fetch(f"https://export.arxiv.org/api/query?id_list={aid}"))
        ns = {"a": "http://www.w3.org/2005/Atom"}
        return root.find("a:entry/a:title", ns).text, "arxiv"
    if url.startswith("https://"):
        return page_title(url), "page"
    raise ValueError(f"unsupported resolver: {url}")


def title_ok(bib, got, kind):
    # DOI and arXiv titles are canonical: the bib title starts with them (Crossref sometimes stores only the
    # leading part, e.g. "Sigstore"). A page <title> carries site decoration: it starts with the bib title.
    b, g = norm(bib), norm(got)
    if not b or not g:
        return False
    return g.startswith(b) if kind == "page" else b.startswith(g)


def refs():
    text = (HERE / "refs.bib").read_text()
    entries = list(bib_entries(text))
    errors = []
    n_entries = len(re.findall(r"^@\w+\{", text, re.M))
    if len(entries) != n_entries:
        errors.append(f"{n_entries - len(entries)} entries lack a URL comment on the preceding line")
    for key, title, url in entries:
        try:
            got, kind = remote_title(url)
        except Exception as e:  # report and continue; one dead resolver should not hide the rest
            errors.append(f"{key}: {url}: {e}")
            continue
        ok = title_ok(title, got, kind)
        print(f"{'ok ' if ok else 'BAD'} {key}: {url} -> {' '.join(got.split())}")
        if not ok:
            errors.append(f"{key}: title mismatch")
    return errors


ROOT = HERE.parent

# Recorded results a section may quote. A number in the paper must appear in one of these.
SOURCES = (
    "fhe/README.md",
    "fhe/MODEL_CARD.md",
    "mpc/THREAT_MODEL.md",
    "mpc/twopc/README.md",
    "mpc/flashprove/README.md",
    "receipts/THREAT_MODEL.md",
    "core/README.md",
    "evals/README.md",
    "training/DATASHEET.md",
    "training/INTMODEL.md",
    "bella/RUN_CONTRACT.md",
    "paper/CLAIMS.md",
)

_SUP = str.maketrans("⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹", "-+0123456789")
# 4.59\times10^{-7}, 4.59 × 10^-7, 4.59·10⁻⁷  ->  4.59e-7
_POW10 = re.compile(
    r"(\d[\d.,]*)\s*\$?\s*(?:\\times|\\cdot|×|·|\bx)\s*10\s*"
    r"(?:\^\s*\{?\s*([-+]?\d+)\s*\}?|([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))"
)
_BODY = r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)"
# A sign counts only where it cannot be a range dash or a subtraction (0.80--0.84, 1-0.5).
_SIGN = r"(?:(?<![\w.,\-+)}\]])([-+])|(?<![\w.,]))"
# 0.5em, 0.9\linewidth: layout lengths, not results.
_NOT_LENGTH = r"(?!(?:pt|em|ex|cm|mm|bp|pc|sp|in)\b|\s*\\(?:linewidth|textwidth|columnwidth|hsize|baselineskip))"
TEX_NUM = re.compile(_SIGN + _BODY + r"(?!\d|\.\d)" + _NOT_LENGTH)
# Sources tokenise like the paper, so Apache-2.0, Qwen3.5 and 2.1.325 hold no quotable number.
SRC_NUM = re.compile(_SIGN + _BODY + r"(?!\d|\.\d)")
# A bare integer, so 1,507 in the paper may cite 1507 in a log line; never the prefix of 1461.6 or a hash.
SRC_INT = re.compile(r"(?<![\w.,])\d+(?![\w,]|\.\d)")

_COMMENT = re.compile(r"(?<!\\)%")
_ESCAPE = re.compile(r"numcheck:\s*\S")
_ARG_CMDS = re.compile(
    r"\\(?:label|ref|eqref|pageref|autoref|[cC]ref|cite\w*|input|include|includegraphics|url|href)\*?"
    r"(?:\[[^\]]*\])*\{[^}]*\}"
)
_GRAPHIC_KEYS = re.compile(r"\b(?:scale|width|height|angle|trim)\s*=\s*[^,\]]*")
_WRAPPERS = re.compile(r"\\(?:num|SI|qty|ensuremath)\{([^}]*)\}")


def norm_number(sign, body):
    """Canonical form: no '+', no thousands commas, exponent as e<int>; mantissa digits kept verbatim."""
    body = body.replace(",", "")
    m = re.fullmatch(r"([\d.]+)[eE]([-+]?\d+)", body)
    if m:
        body = f"{m.group(1)}e{int(m.group(2))}"
    return ("-" if sign == "-" else "") + body


def _unicode(text):
    text = text.replace("\u2212", "-").replace("\u2013", "--").replace("\u00a0", " ")
    return _POW10.sub(lambda m: f"{m.group(1)}e{m.group(2) or m.group(3).translate(_SUP)}", text)


def normalize_tex(code):
    """Rewrite one comment-free line of LaTeX so numbers read as plain text."""
    code = _ARG_CMDS.sub(" ", code)
    code = _GRAPHIC_KEYS.sub(" ", code)
    code = _WRAPPERS.sub(r"\1", code)
    code = code.replace("{-}", "-").replace("$-$", "-").replace("\\textminus", "-").replace("{+}", "+")
    code = re.sub(r"(?<=\d)(?:\{,\}|\\,)(?=\d{3})", ",", code)
    return _unicode(code)


def tex_numbers(code):
    return [norm_number(m.group(1), m.group(2)) for m in TEX_NUM.finditer(normalize_tex(code))]


def source_numbers(text):
    text = _unicode(text)
    found = {norm_number(m.group(1), m.group(2)) for m in SRC_NUM.finditer(text)}
    return found | set(SRC_INT.findall(text))


def _show(path):
    try:
        return str(path.resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def numbers(files=None, sources=SOURCES, root=ROOT):
    """Return (failures, checked, skipped_lines)."""
    failures, known = [], set()
    for rel in sources:
        src = root / rel
        if not src.is_file():
            failures.append(f"{rel}: source file missing")
            continue
        known |= source_numbers(src.read_text())
    paths = [Path(f) for f in files] if files else sorted((HERE / "sections").glob("*.tex"))
    checked = skipped = 0
    for path in paths:
        if not path.is_file():
            failures.append(f"{_show(path)}: no such file")
            continue
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            parts = _COMMENT.split(line, maxsplit=1)
            if len(parts) == 2 and _ESCAPE.search(parts[1]):
                skipped += 1
                continue
            for n in tex_numbers(parts[0]):
                checked += 1
                if n not in known:
                    failures.append(f"{_show(path)}:{lineno}: {n} not in sources")
    return failures, checked, skipped


# ---- style: prose lint, lists in STYLE.md ----

STYLE_MD = HERE / "STYLE.md"
_LETTER = r"[^\W\d_]"
_WORD = re.compile(_LETTER + r"+(?:['’]" + _LETTER + r"+)*")
_EMDASH = re.compile("---|\u2014")
_IGNORE = re.compile(r"style-ignore:\s*\S")
_LANG = re.compile(r"\blang:\s*(es|en)\b")
_MATH_ENVS = (
    "equation", "align", "alignat", "gather", "multline", "flalign", "eqnarray", "displaymath", "math",
    "verbatim", "Verbatim", "lstlisting", "minted", "comment",
)
_MASK_ARG = (
    "path", "texttt", "url", "href", "cite", "citep", "citet", "citealp", "citeauthor", "citeyear", "nocite",
    "ref", "eqref", "pageref", "autoref", "cref", "Cref", "nameref", "label", "input", "include",
    "includegraphics", "begin", "end", "lstinline", "bibliography", "bibliographystyle", "usepackage",
)


def style_lists(path=STYLE_MD):
    """Return {rule: [entries]} from the fenced ```style:<rule> blocks of STYLE.md."""
    lists = {}
    for rule, body in re.findall(r"^```style:([\w-]+)\n(.*?)^```", path.read_text(), re.M | re.S):
        lists.setdefault(rule, []).extend(l.strip() for l in body.splitlines() if l.strip())
    return lists


def _en_forms(word):
    # Inflections, not derivations: transform matches transformed, never transformer.
    w = re.escape(word)
    if word.endswith("e"):
        return w[:-1] + "(?:e|es|ed|ing|ely)"
    if re.search(r"[^aeiou]y$", word):
        return w[:-1] + "(?:y|ies|ied|ying|ily)"
    c = re.escape(word[-1])
    tail = "ally" if word.endswith("ic") else "ly"
    return w + f"(?:s|es|ed|ing|{tail}|{c}ed|{c}ing)?"


def _token(tok, lang, inflect):
    if tok.endswith("*"):
        tok, inflect = tok[:-1], True
    if not inflect:
        return re.escape(tok).replace("'", "['’]")
    if lang == "es":
        return re.escape(tok) + _LETTER + "*"
    return _en_forms(tok)


def entry_regex(entry, lang="en"):
    """Compile one list entry; a single English word is inflected without a '*'."""
    sep = r"(?:\s|-)+"
    parts = []
    for gap, chunk in enumerate(entry.split("...")):
        toks = [t for t in re.split(r"[\s-]+", chunk.strip()) if t]
        single = lang == "en" and len(re.split(r"\s+", entry.strip())) == 1 and "-" not in entry
        parts.append(sep.join(_token(t, lang, single) for t in toks))
    body = r"\b[^.;:!?]{0,200}?\b".join(parts)
    return re.compile(rf"(?<!{_LETTER})(?:{body})(?!{_LETTER})", re.I)


def _blank(text, start, end):
    return text[:start] + re.sub(r"[^\n]", " ", text[start:end]) + text[end:]


def _close_brace(text, i):
    """Index just past the brace group opening at text[i] == '{' (or i if none)."""
    if i >= len(text) or text[i] != "{":
        return i
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "\\":
            continue
        if text[j] == "{" and text[j - 1] != "\\":
            depth += 1
        elif text[j] == "}" and text[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return j + 1
    return len(text)


def prose_mask(text):
    """Blank everything that is not prose, keeping offsets and newlines. Returns (masked, line comments)."""
    lines, comments = [], []
    for line in text.split("\n"):
        parts = _COMMENT.split(line, maxsplit=1)
        comments.append(parts[1] if len(parts) == 2 else "")
        lines.append(parts[0] + " " * (len(line) - len(parts[0])))
    t = "\n".join(lines)
    envs = "|".join(_MATH_ENVS)
    for m in reversed(list(re.finditer(rf"\\begin\{{({envs})\*?\}}.*?\\end\{{\1\*?\}}", t, re.S))):
        t = _blank(t, m.start(), m.end())
    for pat in (r"\$\$.*?\$\$", r"\\\[.*?\\\]", r"\\\(.*?\\\)", r"(?<!\\)\$(?:\\\$|[^$])*?(?<!\\)\$"):
        for m in reversed(list(re.finditer(pat, t, re.S))):
            t = _blank(t, m.start(), m.end())
    for m in reversed(list(re.finditer(r"\\verb\*?(\S).*?\1", t))):
        t = _blank(t, m.start(), m.end())
    cmds = "|".join(_MASK_ARG)
    for m in reversed(list(re.finditer(rf"\\({cmds})\*?(?![A-Za-z])((?:\s*\[[^\]]*\])*)\s*", t))):
        end = _close_brace(t, m.end())
        if m.group(1) == "begin" and re.match(r"\{(tabular\*?|tabularx|longtable|array|otherlanguage\*?)\}", t[m.end():]):
            nxt = end
            while nxt < len(t) and t[nxt] in "[{" and t[nxt - 1] != "\n":
                nxt = _close_brace(t, nxt) if t[nxt] == "{" else t.find("]", nxt) + 1 or len(t)
            end = nxt
        t = _blank(t, m.start(), end)
    # Table cells holding no letters (numbers, units, rules) are data, not prose.
    for m in reversed(list(re.finditer(r"\\begin\{(tabular\*?|tabularx|longtable)\}(.*?)\\end\{\1\}", text, re.S))):
        lo, hi = m.start(2), m.end(2)
        for c in reversed(list(re.finditer(r"(?:[^&\\]|\\[^\\])+", t[lo:hi]))):
            if not re.search(_LETTER, re.sub(r"\\[A-Za-z]+", "", c.group(0))):
                t = _blank(t, lo + c.start(), lo + c.end())
    t = re.sub(r"\\[A-Za-z@]+\*?", lambda m: " " * len(m.group(0)), t)
    return t.replace("~", " "), comments


def _spanish_lines(text, comments):
    """Set of 0-based line indices that are Spanish."""
    es, mode, depth = set(), "en", 0
    for i, line in enumerate(text.split("\n")):
        code = _COMMENT.split(line, maxsplit=1)[0]
        lang = _LANG.search(comments[i])
        if lang:
            mode = lang.group(1)
        depth += len(re.findall(r"\\begin\{otherlanguage\*?\}\{spanish\}", code))
        if mode == "es" or depth > 0:
            es.add(i)
        depth -= min(depth, len(re.findall(r"\\end\{otherlanguage\*?\}", code)))
    return es


def _excerpt(line, col, width=70):
    lo = max(0, col - 20)
    s = " ".join(line[lo:lo + width].split())
    return ("..." if lo else "") + s


def style(files=None, lists=None):
    """Return a list of (path, line, rule, excerpt) hits."""
    lists = lists if lists is not None else style_lists()
    rx = {
        "banned-word": [entry_regex(e, "en") for e in lists.get("banned-word", [])],
        "stock-phrase": [entry_regex(e, "en") for e in lists.get("stock-phrase", [])],
        "es-phrase": [entry_regex(e, "es") for e in lists.get("es-phrase", [])],
    }
    density = {r: tuple(int(x) for x in lists[r][0].split()) for r in ("em-dash-density", "raya-density") if r in lists}
    paths = [Path(f) for f in files] if files else sorted((HERE / "sections").glob("*.tex"))
    hits = []
    for path in paths:
        text = path.read_text()
        raw = text.split("\n")
        masked, comments = prose_mask(text)
        starts = [0]
        for ln in masked.split("\n"):
            starts.append(starts[-1] + len(ln) + 1)

        def lineno(off):
            lo, hi = 0, len(starts) - 1
            while lo < hi - 1:
                mid = (lo + hi) // 2
                lo, hi = (mid, hi) if starts[mid] <= off else (lo, mid)
            return lo

        ignored = set()
        for i, c in enumerate(comments):
            if _IGNORE.search(c):
                ignored |= {i, i + 1}
        es = _spanish_lines(text, comments)
        for rule, pats in rx.items():
            seen = set()
            for pat in pats:
                for m in pat.finditer(masked):
                    i = lineno(m.start())
                    if i in ignored or (i in es) != (rule == "es-phrase") or m.start() in seen:
                        continue
                    seen.add(m.start())
                    hits.append((path, i + 1, rule, _excerpt(raw[i], m.start() - starts[i])))
        # Density units: English per \section, Spanish per contiguous block.
        units = {}
        sec = block = 0
        heads = {i for i, l in enumerate(raw) if re.search(r"\\section\*?\{", _COMMENT.split(l, maxsplit=1)[0])}
        for i, ln in enumerate(masked.split("\n")):
            if i in heads:
                sec = i
            if i in es:
                block = block if i - 1 in es else i
                key = ("raya-density", block)
            else:
                key = ("em-dash-density", sec)
            words, dashes = units.get(key, (0, 0))
            units[key] = (words + len(_WORD.findall(ln)), dashes + (0 if i in ignored else len(_EMDASH.findall(ln))))
        for (rule, i), (words, dashes) in units.items():
            if rule not in density:
                continue
            per, span = density[rule]
            if dashes * span > per * words:
                name = "em dashes" if rule == "em-dash-density" else "rayas"
                hits.append((path, i + 1, rule, f"{dashes} {name} in {words} words (max {per} per {span})"))
    return sorted(hits, key=lambda h: (str(h[0]), h[1], h[2]))


def style_main(files):
    hits = style(files)
    counts = {}
    for path, line, rule, excerpt in hits:
        counts[rule] = counts.get(rule, 0) + 1
        print(f"{_show(path)}:{line}: {rule}: {excerpt}")
    rules = ("banned-word", "stock-phrase", "em-dash-density", "es-phrase", "raya-density")
    print("style: " + ", ".join(f"{r} {counts.get(r, 0)}" for r in rules) + f"; {len(hits)} hits")
    return 1 if hits else 0


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in {"structure", "refs", "numbers", "style"}:
        sys.exit(__doc__)
    if cmd == "style":
        sys.exit(style_main(sys.argv[2:]))
    if cmd == "numbers":
        failures, checked, skipped = numbers(sys.argv[2:])
        for f in failures:
            print(f, file=sys.stderr)
        print(f"numbers: {checked} checked, {len(failures)} failed, {skipped} lines skipped by numcheck escape")
        sys.exit(1 if failures else 0)
    errors = structure() if cmd == "structure" else refs()
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
