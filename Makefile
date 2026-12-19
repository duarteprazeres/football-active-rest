# Project shortcuts. Usage: `make <target>`. `make help` lists them.
#
# NOTE: uses the .venv environment if it exists. The lint and typecheck targets need tools that are NOT runtime
# dependencies (ruff, mypy); if they are missing, they fail with a message saying what to install (nothing is installed automatically).

PY      := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
export PYTHONPATH := src:scripts
MATCHES ?= 1886347

.PHONY: help all install test test-all reproduce reproduce-quick lint typecheck

help:
	@echo "install          install the package with the dev extra (editable)"
	@echo "test             fast tests (no real data)"
	@echo "test-all         all tests, including the heavy ones that need real data"
	@echo "reproduce        run every step of the study (skips up-to-date steps)"
	@echo "reproduce-quick  one match (MATCHES=$(MATCHES)), short path"
	@echo "lint             ruff check (no --fix)"
	@echo "typecheck        mypy on the new modules"

all: reproduce

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -m "not data"

test-all:
	$(PY) -m pytest

reproduce:
	$(PY) -m football_active_rest reproduce

reproduce-quick:
	$(PY) -m football_active_rest reproduce --matches $(MATCHES) --quick

lint:
	@$(PY) -m ruff --version >/dev/null 2>&1 || { echo "ruff is not installed: install the dev extra (pip install -e '.[dev]') or pip install ruff"; exit 1; }
	$(PY) -m ruff check src tests scripts

typecheck:
	@$(PY) -m mypy --version >/dev/null 2>&1 || { echo "mypy is not installed: install the dev extra (pip install -e '.[dev]') or pip install mypy"; exit 1; }
	$(PY) -m mypy
