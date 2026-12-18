PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip
PORT ?= 8001

.PHONY: venv install install-dev data pipeline migrate runserver test clean

venv:
	python3 -m venv .venv

install:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

install-dev:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements-dev.txt

data:
	$(PYTHON) scripts/generate_supply_chain_data.py

pipeline:
	MPLCONFIGDIR=/tmp/matplotlib-cache $(PYTHON) -m src.pipeline --phase all

migrate:
	$(PYTHON) manage.py migrate

runserver: migrate
	MPLCONFIGDIR=/tmp/matplotlib-cache $(PYTHON) manage.py runserver 127.0.0.1:$(PORT)

test:
	MPLCONFIGDIR=/tmp/matplotlib-cache $(PYTHON) -m pytest -v
	MPLCONFIGDIR=/tmp/matplotlib-cache $(PYTHON) manage.py test -v 2

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache artifacts/phases artifacts/models artifacts/metrics.json artifacts/dashboard.sqlite3 data/processed
