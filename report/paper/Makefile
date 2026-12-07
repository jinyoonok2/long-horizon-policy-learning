main.pdf: main.tex references.bib $(wildcard sections/*.tex tables/*.tex figures/*.pdf)
	pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null
	bibtex main >/dev/null
	pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null
	pdflatex -interaction=nonstopmode -halt-on-error main

tables:
	python3 tables/make_tables.py

figures:
	sh figures/sync.sh

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.pdf

.PHONY: tables figures clean
