# Rebuild what the paper shows. Figures come from RUNS, tables from the newest freeze.
# To draw the figures from a freeze: make figures RUNS=results_frozen/<date>
RUNS ?= runs

.PHONY: figures tables

figures:
	uv run python -m analysis.rq1 --results $(RUNS)

tables:
	uv run python -m analysis.tables
