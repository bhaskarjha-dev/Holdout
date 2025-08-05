.PHONY: setup test check

setup:
	uv sync --dev --python 3.13

test:
	uv run --no-sync pytest
