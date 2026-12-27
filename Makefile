PYTHON ?= python3.11
PY = .venv/bin/python

.PHONY: setup analysis dgpa test

setup:  ## create .venv and install the packages
	$(PYTHON) -m venv .venv
	$(PY) -m pip install -r requirements.txt

analysis:  ## recompute every table in results/
	$(PY) -m src.analysis.run_all

dgpa:  ## recompute the DG-PA results only
	$(PY) -m src.analysis.advising_energy
	$(PY) -m src.analysis.dgpa

test:
	$(PY) -m pytest -q tests
