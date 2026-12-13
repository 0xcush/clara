"""No bella shell script under `set -o pipefail` pipes into a reader that can exit before its writer is done: `head`,
`tail`, `grep -q` / `-m` / `-l`, a `sed` script that quits, an `awk` program that exits. If that reader goes first the
writer takes SIGPIPE, and pipefail fails the step (orchd's sandbox gave tools/rehearse.sh exit 141 at
`manifest.py bundle | tail -1`); the node and a rented box have their own load and pipe timing. Capture the output,
then take the line with a parameter expansion or `grep -q PAT <<<"$x"`.

The scan reads each script roughly as the shell would: backslash-newline continuations joined, heredoc bodies and
comments skipped, quoted text one word (a `|` in it is no pipe), command and process substitutions scanned as scripts of
their own, `case` patterns (`a|b)`) not pipes, `|&` a pipe and `||` not. Each reader's options and script are checked
whole (review 2026-11-03: `grep -E -q`, `sed 1q`, `awk '{...; exit}'`, `|& head` and a continued pipe got past the
per-line regex)."""

import re

import bella_testlib as lib

OPS = ("|&", "||", "&&", ";;&", ";;", ";&", "|", "&", ";", "(", ")")
HEREDOC = re.compile(r"(?<!<)<<(-?)\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\2")
GREP = {"grep", "egrep", "fgrep"}
GREP_EARLY = set("qml")  # -l stops at the first match too
GREP_ARG = set("efABCdD")  # the rest of the cluster, or the next word, is the option's argument
GREP_LONG = ("--quiet", "--silent", "--max-count", "--files-with-matches")
SED_QUIT = re.compile(r"(?:^|[\s;{}0-9$/!,])[qQ](?:$|[\s;}0-9])")
AWK_EXIT = re.compile(r"\bexit\b")


def _unquoted(line: str) -> str:
    """The line with quoted text blanked, for the heredoc marker search."""
    out, q = [], None
    for c in line:
        if q:
            q = None if c == q else q
            out.append(" ")
        elif c in "'\"":
            q = c
            out.append(" ")
        else:
            out.append(c)
    return "".join(out)


def logical_lines(text: str) -> list[tuple[int, str]]:
    """(first line number, text) per logical line: backslash-newline continuations joined, heredoc bodies dropped."""
    out, buf, start, ends = [], "", None, []
    for n, line in enumerate(text.split("\n"), 1):
        if ends:
            word, tabs = ends[0]
            if (line.lstrip("\t") if tabs else line) == word:
                ends.pop(0)
            continue
        start = n if start is None else start
        if (len(line) - len(line.rstrip("\\"))) % 2:
            buf += line[:-1]
            continue
        buf += line
        out.append((start, buf))
        ends = [(m.group(3), m.group(1) == "-") for m in HEREDOC.finditer(_unquoted(buf))]
        buf, start = "", None
    if start is not None:
        out.append((start, buf))
    return out


def _close(s: str, i: int) -> int:
    """Index just past the `)` that closes the `(` at s[i - 1]."""
    depth, q = 1, None
    while i < len(s):
        c = s[i]
        if q == "'":
            q = None if c == "'" else q
        elif c == "\\":
            i += 1
        elif q == '"':
            if c == '"':
                q = None
            elif s.startswith("$(", i):
                i = _close(s, i + 2) - 1
        elif c in "'\"":
            q = c
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return i


def tokens(s: str, subs: list[str]) -> list[tuple[str, str]]:
    """('w', word) and ('op', operator) tokens of one logical line. The text of each command substitution, process
    substitution and backquote goes to subs, to be scanned the same way, and stands as `$()` in its word."""
    out, word, i, have = [], [], 0, False

    def end_word():
        nonlocal word, have
        if have:
            out.append(("w", "".join(word)))
        word, have = [], False

    def sub(j: int, k: int) -> None:
        nonlocal have
        subs.append(s[j:k])
        word.append("$()")
        have = True

    while i < len(s):
        c = s[i]
        if c in " \t":
            end_word()
        elif c == "#" and not have:
            break
        elif c == "\\":
            word.append(s[i + 1:i + 2])
            have, i = True, i + 1
        elif c == "'":
            j = s.find("'", i + 1)
            j = len(s) if j < 0 else j
            word.append(s[i + 1:j])
            have, i = True, j
        elif c == '"':
            have, i = True, i + 1
            while i < len(s) and s[i] != '"':
                if s[i] == "\\":
                    word.append(s[i + 1:i + 2])
                    i += 2
                elif s.startswith("$((", i):
                    j = _close(s, i + 2)
                    word.append(s[i:j])
                    i = j
                elif s.startswith("$(", i):
                    j = _close(s, i + 2)
                    sub(i + 2, j - 1)
                    i = j
                elif s[i] == "`":
                    j = s.find("`", i + 1)
                    j = len(s) if j < 0 else j
                    sub(i + 1, j)
                    i = j + 1
                else:
                    word.append(s[i])
                    i += 1
        elif s.startswith(("$((", "((",), i):
            j = _close(s, i + (3 if c == "$" else 2))
            word.append(s[i:j])
            have, i = True, j - 1
        elif s.startswith(("$(", "<(", ">("), i):
            j = _close(s, i + 2)
            sub(i + 2, j - 1)
            i = j - 1
        elif c == "`":
            j = s.find("`", i + 1)
            j = len(s) if j < 0 else j
            sub(i + 1, j)
            i = j
        elif c == "&" and (s.startswith("&>", i) or (word and word[-1] in "<>")):
            word.append(c)
            have = True
        elif c in "|&;()":
            end_word()
            op = next(o for o in OPS if s.startswith(o, i))
            out.append(("op", op))
            i += len(op) - 1
        else:
            word.append(c)
            have = True
        i += 1
    end_word()
    return out


def _grep_early(args: list[str]) -> bool:
    """Any option cluster (GNU grep takes options after the pattern too) with q, m or l, or a long form of one."""
    skip = False
    for a in args:
        if skip:
            skip = False
        elif a == "--":
            return False
        elif a.startswith("--"):
            if a.startswith(GREP_LONG):
                return True
        elif a.startswith("-") and len(a) > 1:
            for k, c in enumerate(a[1:], 1):
                if c in GREP_EARLY:
                    return True
                if c in GREP_ARG:
                    skip = k == len(a) - 1
                    break
    return False


def early_reader(words: list[str]) -> bool:
    """Whether a pipeline stage's command can exit before its input ends."""
    while words and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\+?=.*", words[0]):
        words = words[1:]
    while words and words[0] in ("command", "exec", "env"):
        words = words[1:]
    if not words:
        return False
    cmd, args = words[0].rsplit("/", 1)[-1], words[1:]
    if cmd in ("head", "tail"):
        return True
    if cmd in GREP:
        return _grep_early(args)
    if cmd == "sed":
        return any(SED_QUIT.search(a) for a in args if not a.startswith("-") or a.startswith("-e"))
    if cmd in ("awk", "gawk", "mawk", "nawk"):
        return any(AWK_EXIT.search(a) for a in args)
    return False


def early_pipes(lines: list[str]) -> list[tuple[int, str]]:
    """(index into lines, stage) for each pipeline stage a pipe feeds that can exit first. The lines are one script's
    logical lines: a `case` that spans them keeps its state, and `[[ ... ]]` (where `|` and `(` belong to a regex) is
    skipped. Substitutions are scanned as scripts of their own, at their line's index."""
    hits, todo = [], [(lines, None)]
    while todo:
        script, at = todo.pop()
        case, piped, stage, test = [], False, [], False
        for n, line in enumerate(script):
            subs: list[str] = []
            toks = tokens(line, subs) + [("op", "\n")]
            where = n if at is None else at
            todo += [([sub], where) for sub in subs]

            def close():
                if piped and early_reader(stage):
                    hits.append((where, " ".join(stage)))

            for kind, t in toks:
                state = case[-1] if case else None
                if test:
                    test = not (kind == "w" and t == "]]")
                    continue
                if kind == "w":
                    if state == "pattern":
                        if t == "esac":
                            case.pop()
                        continue
                    if state == "head":
                        if t == "in":
                            case[-1] = "pattern"
                        continue
                    if not stage and t == "case":
                        case.append("head")
                    test = t == "[["
                    stage.append(t)
                    continue
                if state == "pattern":
                    if t == ")":
                        case[-1] = "body"
                    continue
                if state == "head":
                    continue
                close()
                if state == "body" and t in (";;", ";&", ";;&"):
                    case[-1] = "pattern"
                piped, stage = t in ("|", "|&"), []
    return hits


def scan(text: str) -> list[str]:
    logical = logical_lines(text)
    return [f"{logical[i][0]}: {h}" for i, h in sorted(early_pipes([line for _, line in logical]))]


def pipefail_scripts():
    for path in sorted((*lib.BELLA.glob("*.sh"), *lib.BELLA.glob("tools/*.sh"), *lib.BELLA.glob("jobs/*.sh"))):
        text = path.read_text()
        if re.search(r"set\s+-[a-z]*o\s+pipefail|set\s+-o\s+pipefail", text):
            yield path, text


def test_every_pipefail_script_is_checked():
    names = {p.name for p, _ in pipefail_scripts()}
    assert {"run.sh", "session_setup.sh", "ready.sh", "rehearse.sh"} <= names, names


def test_no_pipe_into_a_reader_that_can_exit_first():
    hits = [f"{path.relative_to(lib.BELLA)}:{h}" for path, text in pipefail_scripts() for h in scan(text)]
    assert hits == [], "\n".join(hits)


BAD = ["x | head -1", "x |tail -1", "printf a | grep -q b", "x | grep -m1 y", "x | sed -n '1p;q'",
       # review 2026-11-03
       "x |& head -1", "x | grep -E -q y", "x | grep -F -m1 y", "x | sed 1q", "x | sed -n 2q",
       'x | awk "{print; exit}"', "x \\\n  | head -1", "x | \\\n  head -1",
       # more of the same
       "x | grep -c -l y", "x | grep --quiet y", "x | grep --max-count=1 y", "x | grep -qE y", "x | grep y -q",
       "x | sed '/a/q'", "x | sed -e 's/a/b/;q'", "x | awk 'NR == 1 {print; exit}'", 'v="$(x | head -1)"',
       "v=$(x | tail -1)", "while read -r l; do :; done < <(x | head -1)", "x | LC_ALL=C grep -q y",
       "x | /usr/bin/head -2", "a; x | head", "case $x in a) y | head -1 ;; esac", "x 2>&1 | head -1",
       "f() { x | head -1; }"]
GOOD = ['grep -E "a|tail" f', "case $x in head|tail) ;; esac", "a || head",
        "grep -q b <<<\"$x\"", "x | sort", "x | sed 's/a/b/'", "x | wc -l", "# x | head -1", "y=1  # x | head -1",
        "echo 'a | head'", 'echo "usage: {bench|lora|tail}"', "head -c 4 f | od -An", "x | awk 'NR == 2 {print $4}'",
        "x | grep -e -q y", "x | grep -vE '^(#|$)'", "x 2>&1 | wc -l", "x | sed 's/quit/xyz/g'", "a && head f",
        "case $r in 0|75) rc=6 ;; esac", "IFS='|' read -r a b < <(stat -c '%u|%g' f)", "x | grep -c y",
        "(( 8#$m & 8#020 )) && y", "cat <<EOF\nx | head -1\nEOF\ny", "x || { echo a | sort; }"]


def test_the_scan_finds_each_reader_and_skips_what_is_not_a_pipe():
    missed = [bad for bad in BAD if not scan(bad)]
    flagged = [(good, scan(good)) for good in GOOD if scan(good)]
    assert missed == [] and flagged == [], (missed, flagged)
