#!/bin/bash
# The end-to-end run of experiments/2026-12-18-text-units: research 3 gatherers and 3 fighters from text
# (bases already trained: units base --type gatherer --minutes 3; units base --type fighter --minutes 8).
set -e
cd "$(dirname "$0")/../.."
P=".venv/bin/python -u -m hexgather.units"
L=experiments/2026-12-18-text-units/results
$P research "hauler: haul as many minerals back to base as fast as you can" --type gatherer --name hauler > $L/research_hauler.log 2>&1
$P research "careful farmer: harvest steadily but never strip a hex bare, so the land keeps regrowing" --type gatherer --name farmer > $L/research_farmer.log 2>&1
$P research "scout that roams as far from base as it can" --type gatherer --name scout > $L/research_scout.log 2>&1
$P research "berserker: charge straight at the enemy and hit as hard as possible" --type fighter --vs rusher --name berserker > $L/research_berserker.log 2>&1
$P research "archer: keep your distance and shoot, never let an enemy get next to you" --type fighter --vs rusher --name archer > $L/research_archer.log 2>&1
$P research "beat the berserker" --type fighter --vs berserker --name anti_berserker > $L/research_anti_berserker.log 2>&1
echo ALL DONE
