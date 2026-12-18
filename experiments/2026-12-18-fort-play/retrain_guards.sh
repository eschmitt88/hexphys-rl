#!/bin/bash
# v2 guard drills (far sentries + late raiders): retrain the guard instructor and both pretrained guards.
set -e
cd "$(dirname "$0")/../.."
P=".venv/bin/python -u -m hexgather.fort"
D=experiments/2026-12-18-fort-play
L=$D/results
$P instructor --objective guard --minutes 6 --world $D/world.json > $L/instructor_guard.log 2>&1
$P research "guard the base, chase off anything that comes close, protect the granary first" --objective guard --vs raider,dummy --name warden --world $D/world.json > $L/research_warden.log 2>&1
$P research "hold the base against the marauders" --objective guard --vs marauder --name gatekeeper --world $D/world.json > $L/research_gatekeeper.log 2>&1
echo ALL DONE
