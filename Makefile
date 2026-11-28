.PHONY: setup check test demo data calibrate power taxonomy quickstart adoption eval evidence

SUITE ?= extraction
LIVE ?= 0

setup:
	uv sync --dev --python 3.13

test:
	uv run --no-sync pytest

check:
	uv run --no-sync ruff format --check src tests scripts
	uv run --no-sync ruff check src tests scripts
	uv run --no-sync pyrefly check
	uv run --no-sync zizmor .github action.yml templates/adopter
	uv run --no-sync python scripts/hygiene_check.py
	uv run --no-sync pytest

data:
	uv run --no-sync python scripts/build_suites.py
	uv run --no-sync python scripts/fetch_indiafinbench.py

demo:
	uv run --no-sync python scripts/demo.py

calibrate:
	SUITE=$(SUITE) LIVE=$(LIVE) uv run --no-sync python scripts/tasks.py calibrate

power:
	uv run --no-sync holdout power --calibration-file calibration/records/judge-local-gemma4-correctness-v1.json

taxonomy:
	uv run --no-sync holdout taxonomy

quickstart:
	uv run --no-sync python scripts/quickstart.py

adoption:
	uv run --no-sync holdout adoption --fixtures

eval:
	SUITE=$(SUITE) uv run --no-sync python scripts/tasks.py eval

evidence:
	uv run --no-sync holdout evidence
