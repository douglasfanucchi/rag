MYPY_FLAGS=--warn-return-any\
			--warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs\
			--check-untyped-defs --exclude .venv

install:
	@uv sync

run: install
	@uv run python3 -m src

debug: install
	@uv run python3 -m pdb src/__main__.py

clean:
	@find . \( -name "*__pycache__*" -o -name "*.mypy_cache*" \) -exec rm -rf {} +;

lint:
	@flake8 --exclude .venv,llm_sdk,data,tests
	@mypy $(MYPY_FLAGS) . --exclude llm_sdk --exclude data --exclude tests

lint-strict:
	@flake8 --exclude .venv,llm_sdk,data,tests
	@mypy $(MYPY_FLAGS) --strict . --exclude llm_sdk --exclude data --exclude tests

tests:
	@uv run pytest

.PHONY: tests
