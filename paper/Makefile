# make pdf: the claims table from CLAIMS.md, the charts from figures/data, then tectonic (it runs bibtex itself).
TECTONIC ?= tectonic

.PHONY: pdf t1 figs check refs style clean

pdf: t1 figs
	$(TECTONIC) --keep-logs main.tex

t1:
	python3 scripts/claims_table.py

# Charts: checks every figures/data/*.csv value against its table, then writes figures/chart_*.tex.
figs:
	python3 scripts/figdata.py

# Offline: outline sections, claims table and main.tex markers agree, and every
# decimal number in sections/*.tex appears in a recorded source (check.py SOURCES).
check:
	python3 check.py structure
	python3 check.py numbers

# Online: every refs.bib entry resolves via Crossref or arXiv with a matching title.
refs:
	python3 check.py refs

# Offline: prose of sections/*.tex against the STYLE.md lists (banned words, stock phrases, dash density).
style:
	python3 check.py style

clean:
	rm -rf build main.aux main.bbl main.blg main.log main.out main.pdf main.fls main.fdb_latexmk
