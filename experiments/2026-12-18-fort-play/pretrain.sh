#!/bin/bash
# Pretrained units for the playable fort (run after both instructors exist):
#   marauder  enemy attacker (the AI sends it in raids from wave 3; met -> sparring partner)
#   warden    player guard, the brief's example text, vs scripted raiders
#   stormer   player attacker vs dummy guards
#   gatekeeper player guard trained against the marauder (sparring ladder: an enemy unit you've met)
# All drills on the game's starting map (world.json, exported from Game()).
set -e
cd "$(dirname "$0")/../.."
P=".venv/bin/python -u -m hexgather.fort"
D=experiments/2026-12-18-fort-play
L=$D/results
.venv/bin/python -c "import json; from hexgather.fort.game import Game; print(json.dumps(Game().export_layout()))" > $D/world.json
$P research "raid their base: burn the granary first, then everything else" --objective attack --vs dummy --side enemy --name marauder --world $D/world.json > $L/research_marauder.log 2>&1
$P research "guard the base, chase off anything that comes close, protect the granary first" --objective guard --vs raider,dummy --name warden --world $D/world.json > $L/research_warden.log 2>&1
$P research "take the enemy camp: push in together and burn the tents" --objective attack --vs dummy --name stormer --world $D/world.json > $L/research_stormer.log 2>&1
$P research "hold the base against the marauders" --objective guard --vs marauder --name gatekeeper --world $D/world.json > $L/research_gatekeeper.log 2>&1
echo ALL DONE
