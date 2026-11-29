.PHONY: install check lint types test docs notebooks figures package clean
install:
	python -m pip install -e ".[all]"
check:
	python scripts/check.py all
lint:
	python scripts/check.py lint
types:
	python scripts/check.py types
test:
	python scripts/check.py tests
docs:
	python scripts/check.py docs
notebooks:
	python scripts/check.py notebooks
figures:
	python scripts/make_figures.py
package:
	python scripts/check.py package
clean:
	rm -rf dist build docs/_build docs/_generated docs/api/generated .pytest_cache .mypy_cache .ruff_cache
