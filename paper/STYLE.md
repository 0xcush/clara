# Paper style lint

`python3 check.py style` (or `make style`) lints the prose of `sections/*.tex` and exits non-zero on any hit,
printing `file:line: rule: excerpt` per hit and a count per rule. The lists below are the only copy: `check.py`
reads the fenced `style:` blocks from this file, so editing a list here changes the check.

The lists cover plain-style rules for English and Spanish prose, plus additions for academic writing.

## What counts as prose

Before matching, the check blanks out comments, inline and display math (`$..$`, `\(..\)`, `\[..\]`, `$$..$$`,
`equation`, `align` and the other math environments), verbatim environments, the arguments of `\path`,
`\texttt`, `\url`, `\href` (the URL), `\verb`, `\cite*`, `\ref`, `\eqref`, `\label` and the other reference
commands, `\begin`/`\end` names with a tabular column spec, table cells holding no letters, and every command
name. Line numbers are kept, so a hit points at the source line. A phrase may span a line break.

English text is everything outside a Spanish block. A Spanish block is `\begin{otherlanguage}{spanish}` to its
`\end{otherlanguage}` (also `otherlanguage*`), or the lines after a `% lang: es` comment up to a `% lang: en`
comment or the end of the file. English rules skip Spanish blocks and Spanish rules apply only inside them.

## Exceptions

A deliberate use carries `% style-ignore: <reason>` on the same line or the line above; the reason is required.
The marker silences every rule on that line, and its dashes do not count towards a density.

## List syntax

One entry per line, matched case-insensitively as whole words; whitespace and hyphens inside an entry match any
run of spaces, line breaks or hyphens. A single English word matches its inflections (`delve`: delves, delved,
delving; `crucial`: crucially; `tapestry`: tapestries). In a phrase, only tokens marked `*` are inflected; in a
Spanish entry `*` matches any word ending (`navega*`: navegar, navegando). `...` is a gap of up to 200 characters
within one sentence.

## Rules

### banned-word

Each of these words stands in for a concrete noun or verb the writer did not find; reviewers read them as
machine text. The first block is the DISTINCTIVE.md house list, the second the tells common in AI-written
academic prose. `novel` is flagged on every use, since telling our own work from a cited one is not reliable.
`harness` is on the house list although "eval harness" is a real noun here: name it differently or mark it.

```style:banned-word
delve
tapestry
testament
pivotal
underscore
showcase
intricate
vibrant
crucial
meticulous
boast
garner
landscape
realm
robust
leverage
harness
seamless
elevate
unlock
empower
streamline
transform
going forward
```

```style:banned-word
notably
furthermore
moreover
additionally
comprehensive
novel
paradigm
synergy
holistic
cutting-edge
state-of-the-art
groundbreaking
game-changer
game-changing
nuanced
multifaceted
foster
bolster
embark
navigate
interplay
plethora
myriad
utilize
utilise
facilitate
commendable
```

### stock-phrase

Signposts, recaps, copula dodges and stakes inflation say nothing a reader needs and are the commonest tells in
generated text. The last four lines are chatbot residue from the DISTINCTIVE.md list.

```style:stock-phrase
it is worth noting
it's worth noting
it is important to note
play* a crucial role
in today's
in the realm of
a wide range of
in conclusion
in summary
ultimately
not only ... but also
serve* as a
stand* as
pave* the way
shed* light
a testament to
at the intersection of
the power of
let us
we delve
i hope this helps
would you like
based on available information
as an ai language model
```

### em-dash-density

More than one em dash (`---` or U+2014) per 200 words in a `\section` of English prose. Generated text leans on
the em dash where a writer would use a colon, a semicolon or parentheses. One dash in exactly 200 words passes;
one in 199 fails. Reported at the section heading.

```style:em-dash-density
1 200
```

### es-phrase

Calques from English and reflex structures that mark Spanish as translated or generated. The first block is the
task list, the second the DISTINCTIVE.md Spanish house list.

```style:es-phrase
no solo ... sino
no sólo ... sino
por un lado
cabe destacar
es importante destacar
en conclusión
un rico
una rica
navega*
en el ámbito de
juega un papel
juegan un papel
jugó un papel
jugaron un papel
jugar un papel
```

```style:es-phrase
adentra* en
un rico tapiz
crucial
marco robusto
en constante evolución
aprovecha*
potenciar*
desbloque*
llevar al siguiente nivel
es importante señalar
conviene destacar
en la era digital de hoy
en el panorama actual
en el mundo actual
aquí está la clave
y esto importa
en resumen
en última instancia
como modelo de lenguaje
```

### raya-density

More than 2 rayas (`---` or U+2014) per 500 words in a Spanish block. Spanish uses the raya for incisos, but
generated Spanish overuses it the same way generated English overuses the em dash.

```style:raya-density
2 500
```

### Not checked

Tricolons of adjectives ("three or more comma-separated adjectives before a noun") need a part-of-speech tagger to
detect reliably; the rule is left to the prose pass and to review.
