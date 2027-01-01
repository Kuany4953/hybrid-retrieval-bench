.PHONY: install data lint audit types test check bench serve up down

install:
	uv venv --python 3.13 && uv pip install -e . --group dev

data:
	mkdir -p data/raw
	curl -sSL -o data/raw/scifact.zip \
	  https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
	python -c "import zipfile;zipfile.ZipFile('data/raw/scifact.zip').extractall('data/raw/extracted')"

lint:
	.venv/bin/ruff check .

# CVE-2026-137940 is a SIGFPE in Pillow's ImageMath on crafted mode-I
# images. Pillow arrives transitively via fastembed's image-embedding
# support, which this project never calls, and no fixed release exists.
# Reachability, not presence, is the test -- revisit when a fix ships.
audit:
	.venv/bin/pip-audit --skip-editable --desc \
	  --ignore-vuln CVE-2026-137940

types:
	.venv/bin/mypy

test:
	.venv/bin/pytest --cov-fail-under=100

check: lint audit types test

bench:
	PYTHONPATH=src .venv/bin/python bench/run_benchmark.py --json data/results.json

bench-fast:
	PYTHONPATH=src .venv/bin/python bench/run_benchmark.py --reuse-index

serve:
	PYTHONPATH=src .venv/bin/uvicorn hybench.app:app --reload --port 8080

up:
	docker compose up --build

down:
	docker compose down -v
