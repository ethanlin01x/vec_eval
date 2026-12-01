PYTHON ?= python3
VENV ?= .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python
CLI := $(VENV)/bin/vec-eval

.PHONY: setup setup-dev setup-ml test lint helm-lint prepare-public-10k prepare-public-1m clean

setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install --no-deps -e .

setup-dev:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements-dev.txt
	$(PIP) install --no-deps -e .

setup-ml:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements-ml.txt
	$(PIP) install --no-deps -e .

test:
	$(VENV)/bin/pytest -v

lint:
	$(VENV)/bin/ruff check src tests

helm-lint:
	for chart in infra/charts/*; do \
		helm lint "$$chart"; \
	done

prepare-public-10k:
	$(CLI) prepare-public --config configs/dataset_public.yaml --total-docs 10000

prepare-public-1m:
	$(CLI) prepare-public --config configs/dataset_public.yaml --total-docs 1000000

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
