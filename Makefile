.PHONY: env lint repro clean

env:
	uv sync

lint:
	@echo "Run the /lint skill in Claude Code for full checks."
	@grep -rIl --include='*.md' '\[\[' . | head -20 || true

repro:
	dvc repro

clean:
	rm -rf .venv __pycache__ .pytest_cache

.PHONY: gather-check
gather-check:   # viewer rules == python env; page loads headless with no errors
	node tests/viewer_check.mjs
	node tests/viewer_headless.mjs /tmp/gather.png

.PHONY: units-check
units-check:   # text-units prototype: menu validation, arena rules, menu counts (CPU)
	.venv/bin/python tests/units_check.py
