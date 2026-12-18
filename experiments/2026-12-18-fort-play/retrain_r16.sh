#!/bin/bash
# Map radius 8 -> 16 and the new stacking rule (after Eric's play-test): retrain both drill instructors and
# the four pretrained units on the new game's starting map, then the in-game comparison.
set -e
cd "$(dirname "$0")/../.."
P=".venv/bin/python -u -m hexgather.fort"
D=experiments/2026-12-18-fort-play
L=$D/results
.venv/bin/python -c "import json; from hexgather.fort.game import Game; print(json.dumps(Game().export_layout()))" > $D/world.json
$P instructor --objective guard --minutes 8 --world $D/world.json > $L/instructor_guard.log 2>&1
$P instructor --objective attack --minutes 8 --world $D/world.json > $L/instructor_attack.log 2>&1
$P research "raid their base: burn the granary first, then everything else" --objective attack --vs dummy --side enemy --name marauder --world $D/world.json > $L/research_marauder.log 2>&1
$P research "guard the base, chase off anything that comes close, protect the granary first" --objective guard --vs raider,dummy --name warden --world $D/world.json > $L/research_warden.log 2>&1
$P research "take the enemy camp: push in together and burn the tents" --objective attack --vs dummy --name stormer --world $D/world.json > $L/research_stormer.log 2>&1
$P research "hold the base against the marauders" --objective guard --vs marauder --name gatekeeper --world $D/world.json > $L/research_gatekeeper.log 2>&1
for b in dummy warden gatekeeper; do
  .venv/bin/python -u $D/ingame_compare.py defend $b --games 12 --json $L/ingame_defend_$b.json > $L/ingame_defend_$b.txt 2>&1 &
done
.venv/bin/python -u $D/ingame_compare.py assault dummy stormer marauder --games 12 --json $L/ingame_assault.json > $L/ingame_assault.txt 2>&1 &
wait
echo ALL DONE
