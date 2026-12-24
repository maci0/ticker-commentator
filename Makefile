.PHONY: help run test lint fmt fmt-check check audit setup install clean

help:
	@echo "Available targets:"
	@echo "  run         Start the Streamlit app"
	@echo "  test        Run tests with coverage"
	@echo "  lint        Lint with ruff"
	@echo "  fmt         Format with ruff"
	@echo "  fmt-check   Check formatting without modifying files"
	@echo "  check       Lint, format check, and test"
	@echo "  audit       Scan dependencies for known CVEs"
	@echo "  install     Install dependencies"
	@echo "  setup       AMD ROCm GPU build"
	@echo "  clean       Remove build and cache artifacts"

run:
	uv run streamlit run app.py

test:
	uv run pytest --tb=short --cov=commentator --cov-report=term-missing

lint:
	uv run ruff check .

fmt:
	uv run ruff format .

fmt-check:
	uv run ruff format --check .

check: lint fmt-check test

# Neither has a fixed release (2026-12-24); each is reported again once one ships:
# - PYSEC-2026-2447: diskcache (via llama-cpp-python), unsafe pickle loading
# - CVE-2026-137940: pillow, crash in ImageMath, which this project does not use
audit:
	uv audit --locked --preview-features audit-command \
		--ignore-until-fixed PYSEC-2026-2447 \
		--ignore-until-fixed CVE-2026-137940

# AMD ROCm build — see setup.sh for details
setup:
	./setup.sh

install:
	uv sync

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov
	find . -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
