#!/bin/bash
# R = 16 attack fix: 2-4 defenders in attack drills, capture pays more the sooner; retrain the attack
# instructor (10 min), marauder and stormer, then the assault comparison.
set -e
cd "$(dirname "$0")/../.."
P=".venv/bin/python -u -m hexgather.fort"
D=experiments/2026-12-18-fort-play
L=$D/results
$P instructor --objective attack --minutes 10 --world $D/world.json > $L/instructor_attack.log 2>&1
$P research "raid their base: burn the granary first, then everything else" --objective attack --vs dummy --side enemy --name marauder --world $D/world.json > $L/research_marauder.log 2>&1
$P research "take the enemy camp: push in together and burn the tents" --objective attack --vs dummy --name stormer --world $D/world.json > $L/research_stormer.log 2>&1
.venv/bin/python -u $D/ingame_compare.py assault dummy stormer marauder --games 12 --json $L/ingame_assault.json > $L/ingame_assault.txt 2>&1
echo ALL DONE
