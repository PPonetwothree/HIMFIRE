.PHONY: install test lint grid check-features
install:
	pip install -e ".[dev]"
test:
	pytest -q
lint:
	ruff check src tests
grid:
	himfire grid-info
check-features:
	himfire check-features
