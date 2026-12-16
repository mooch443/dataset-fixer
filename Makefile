TEST_PYTHON := /tmp/dataset-fixer-implementation-tests/bin/python
PYTHON ?= $(if $(wildcard $(TEST_PYTHON)),$(TEST_PYTHON),python3)
export ASTRO_TELEMETRY_DISABLED = 1

.PHONY: docs docs-dev docs-check docs-prepare

docs: docs-prepare
	$(PYTHON) docs/check_examples.py --publish build/fixer.potoo.dev
	$(PYTHON) docs/scripts/check_links.py
	$(PYTHON) docs/scripts/check_agent_docs.py

docs-dev: docs-prepare
	pnpm --dir docs exec astro dev

docs-prepare: docs/node_modules/.docs-installed
	$(PYTHON) docs/scripts/prepare.py
	$(PYTHON) docs/generate_api.py

docs/node_modules/.docs-installed: docs/package.json docs/pnpm-lock.yaml docs/pnpm-workspace.yaml
	pnpm --dir docs install --frozen-lockfile
	touch $@

docs-check: docs
	$(PYTHON) docs/generate_api.py --check
	$(PYTHON) docs/check_api.py
	node docs/scripts/check_browser.mjs
