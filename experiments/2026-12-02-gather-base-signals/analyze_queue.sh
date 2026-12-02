#!/usr/bin/env bash
# Analyze the given runs (results/<run>) in order, each once its training has finished; mkdir lock per run.
cd "$(dirname "$0")"
for d in "$@"; do
  until [ -f results/$d/base_policy.pt ]; do sleep 20; done
  mkdir results/$d/.analyzing 2>/dev/null || continue
  [ -f results/$d/signals.json ] || ../../.venv/bin/python -u analyze.py results/$d > results/$d/analyze.log 2>&1
  echo "$(date -u +%H:%M:%S) analyzed $d"
done
echo "QUEUE DONE $*"
