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

.PHONY: fort-check fort-serve
fort-check:   # Fort game: menu validation, drills, live game, worker soak (no worker stuck or holding a load) (CPU)
	FORT_STORE=/tmp/fort_check_store .venv/bin/python tests/fort_check.py
	FORT_STORE=/tmp/fort_check_store .venv/bin/python tests/fort_soak.py --games 2 --ticks 800 --workers 8
FORT_HOST ?= $(shell tailscale ip -4 2>/dev/null | head -1 || echo 127.0.0.1)
fort-serve:   # the playable page on the Tailscale address, port 8765: http://aiserver2026:8765/
	.venv/bin/python -u -m hexgather.fort serve --host $(FORT_HOST) --port 8765
