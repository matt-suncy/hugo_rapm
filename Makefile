PY := uv run python
# Blank = every season the tests need (config.yaml). Set it to work on one season, e.g.
# `make possessions SEASON=2025-26`.
SEASON ?=

.PHONY: all setup data possessions validate test0 test1 test2 test3 test4 test5 test7 stabilize test lint clean-processed

all: data possessions validate test0 stabilize test1 test2 test5 test4 test3 test7

setup:
	uv sync

data:
	$(PY) -m src.ingest --seasons $(SEASON)

possessions:
	$(PY) -m src.possessions --seasons $(SEASON)

validate:
	$(PY) -m src.validate --seasons $(SEASON)

test0:
	$(PY) -m src.analysis.test0_baseline

test1:
	$(PY) -m src.analysis.test1_uncertainty

test2:
	$(PY) -m src.analysis.test2_luck

test3:
	$(PY) -m src.analysis.test3_prior

test4:
	$(PY) -m src.analysis.test4_context

test5:
	$(PY) -m src.analysis.test5_factors

test7:
	$(PY) -m src.analysis.test7_scaling

stabilize:
	$(PY) -m src.stabilize

test:
	uv run pytest -q

lint:
	uv run ruff check src tests

# Derived data only; data/raw is the cache and is never deleted by make.
clean-processed:
	rm -rf data/processed/* reports/results reports/figures
