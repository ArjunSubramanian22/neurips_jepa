.PHONY: claims pdf evidence legacy-tables
PYTHON ?= python3

claims:
	$(PYTHON) check_claims.py

evidence:
	cd .. && $(PYTHON) scripts/build_research_revision.py

legacy-tables:
	$(PYTHON) sync_tables.py

pdf: claims
	@if command -v pdflatex >/dev/null 2>&1; then \
		pdflatex -interaction=nonstopmode -halt-on-error main.tex && \
		bibtex main && \
		pdflatex -interaction=nonstopmode -halt-on-error main.tex && \
		pdflatex -interaction=nonstopmode -halt-on-error main.tex; \
	elif command -v tectonic >/dev/null 2>&1; then \
		tectonic -X compile --keep-logs main.tex; \
	else \
		echo "Need pdflatex or tectonic on PATH" >&2; exit 1; \
	fi
