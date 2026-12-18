---
kind: experiment
slug: "text-units"
date: "2026-12-18"
status: done     # running | done | abandoned
hypothesis: "A unit described in one line of text can be made real in a few minutes: an LLM maps the text to weights on a small reward menu, and a 2.5-minute PPO fine-tune of a base policy on that reward produces a unit whose menu counts move the way the text asked (a careful farmer strips less, a scout goes far, a berserker closes in, a counter-unit beats the unit it was trained against more often than the base does)."
result: "Yes for 5 of 6 units, with literal-minded failures. Farmer: 0% of fertile hexes stripped (base 22%) but delivers 22 per worker (base 90). Scout: never delivers, roams the rim. Hauler: the same as the base, which already maximises deliveries. Berserker: half the distance to the enemy, fights over in 11.7 turns (base 16.5). Anti-berserker: beats the berserker 82% (base 62%). Archer only partly: it takes 28% less damage but does not kite. With allies in front it camps at spawn and never fires, and it draws every fight with anything that won't come to it."
related_concepts: []
related_literature: []
tags: [hexgather, arena, reward-design, llm, fine-tuning, multi-agent]
---

# text-units

## Hypothesis

See frontmatter. Eric's brief (voice design chat, relayed; go-ahead given): "text-prompted trained
units". Creating a unit works like researching a technology. The player types instructions, one
LLM call turns them into weights on a small menu of things the game already counts, and the game
trains the unit for a few minutes. The wait is the training run. Fail conditions: the counts don't
move in the asked direction, or the fine-tune breaks the unit (it stops doing anything useful
without the text asking for that).

## Setup

- Code: `hexgather/menu.py` (the menu and validation), `hexgather/arena.py` (combat env + scripted
  bots), `hexgather/units.py` (buildings, timed PPO, store, LLM call, eval, skirmish, league,
  viewer recording), `hexgather/replay.py` (HTML replays), `tests/units_check.py` (`make units-check`).
- Bases: the gatherer was warm-started from `2026-12-02-gather-fertility-field/results/own_long`
  and trained 3 min on `delivered +1` (4 workers per map, 256 turns). The fighter was trained
  from scratch for 8 min against a mix of rusher, kiter and turret bots (3 v 3, 48 turns).
  Logs: `results/base_*.log`.
- Research: `research_all.sh`, six units at 2.5 min each (gatherers ~33M agent-steps, fighters
  ~15M). The LLM is `claude -p --model opus`, since this box has no API key. Logs:
  `results/research_*.log`.
- Eval: held-out seeds (maps 777000, fights 777000+). Gatherers: 64 maps, 4 workers of the unit.
  Fighters: 512 fights, 3 v 3, against the unit's own sparring partner. The base is evaluated on
  the same maps and fights.
- Skirmishes and field tests: `results/skirmish_*.txt|json`, `results/field_*.txt|json`.
  League: `results/league.txt|json` (all pairs, 3 v 3, 512 fights).
- Viewer: `docs/gather-data/units.js` (tab "Text units", 6 maps, gatherers + base + bots).
  Unit replays: `units/<name>/replay.html`. Fight replay: `results/skirmish_berserker_archer_vs_anti_kiter.html`.
- Checkpoints: `units/*/policy.pt` and `units/_base/*/policy.pt` are git-ignored (`*.pt`). They exist only on this box.

## Result

All numbers are from `metrics.json` and are per unit per game unless marked as team totals.

| unit (text, abridged) | LLM weights | what changed vs the base |
|---|---|---|
| hauler: "haul as many minerals ... as fast as you can" | delivered +3, idle −1 | nothing: delivered 90.1 vs 89.4, stripped 24% vs 22% |
| farmer: "harvest steadily but never strip a hex bare" | delivered +1, depletion −2.5, idle −0.5 | stripped **0%** (22%), minerals left 98% (51%), delivered **22** (90), far from base 176 (92) |
| scout: "roams as far from base as it can" | far_from_base +3, walked +1 | delivered 0, far 319 (92), walked 249 (188) |
| berserker: "charge straight at the enemy ..." (vs rusher) | damage_dealt +3, kills +1, win +1, enemy_dist −2, idle −1 | enemy_dist 34.5 (67.5), idle 0.8 (5.0), fight 11.7 turns (16.5), damage taken 5.1 (3.6) |
| archer: "keep your distance and shoot ..." (vs rusher) | damage_dealt +1, enemy_dist +2, damage_taken −1.5 | damage taken 2.6 (3.6), distance per live turn 4.8 (4.3), shots 5.6 (6.6), melee 2.0 (1.7), moves 2.5 (2.8) |
| anti_berserker: "beat the berserker" (vs berserker) | win +3, kills +1.5, damage_dealt +1, damage_taken −1 | vs berserker win/draw/loss **82/4/14%** (base 62/7/31%) |

League (3 v 3, score = win + ½ draw, mean over opponents): anti_berserker 0.68, base 0.68, archer
0.66, berserker 0.62, kiter 0.50, turret 0.45, dummy 0.25, rusher 0.16. The berserker is the only
learned unit that beats bots that won't come to it (dummy 1.00, turret 0.89). It loses to every
learned unit (0.16–0.32). Anti-berserker, archer and the dummy and turret bots score exactly 0.50
against each other: every one of those fights is a draw, and nobody moves.

Skirmishes, 512 fights each:
- 2 berserker + 2 archer vs 2 anti_berserker + 2 kiter: A 38%, draw 44%, B 18%. Berserkers and
  kiters fight in the middle. Archers (0.7 damage dealt each) and anti-berserkers (1.5) stay home all game.
- 2 berserker + 2 archer vs 2 rusher + 2 turret: A 98%. The berserkers do the work (15.5 damage
  each), and the archers deal 0.9 each.
- 3 anti_berserker vs 3 archer: 100% draws, 0 damage.
- 3 berserker + 2 archer vs 4 anti_berserker + 1 dummy: B 60%, A 35%.

Gatherer field tests, 64 maps:
- 2 hauler + 2 farmer: haulers 113 each, farmers 24. Team 273, 12% stripped.
- 2 hauler + 2 scout: haulers 114, scouts 0.

## Interpretation

- **The menu works as a design space.** Every unit's weighted terms moved in the asked direction
  within 2.5 minutes. The LLM's weights were legible and literal. "Beat the berserker" became
  `win +3`. "Haul as fast as you can" became the base's own reward, so the hauler shows that a
  text which asks for what the base already does gives the base back.
- **Units do what the reward says, not what the name means.** The farmer is careful to a fault.
  At depletion −2.5 one pick from a full hex barely pays, so it walks the map taking one pick per
  rich hex: 0% stripped, a quarter of the deliveries. The scout's text dropped the job entirely,
  and the LLM said so in its explanation. The archer's `enemy_dist +2` pays for every turn it
  stays alive far from the enemy. It learned to wait and to drag fights out (19.8 turns vs 16.6),
  not to kite. Once there is anyone else to fight, it stays at spawn.
- **Counters are real but narrow.** The anti-berserker exploits the berserker's charge: it waits
  and lets it come. That counter-strategy makes it a camper against everything else.
- **Camping is the arena's attractor.** Rushers, kiters and berserkers come to you, so waiting
  is safe. The fighter base itself barely moves (2.8 hexes per game), and every unit fine-tuned
  without a pull toward the enemy inherits that. Two camping teams draw. The base sparred with a
  turret so it would learn to engage, and it does beat turrets (0.71). The fine-tunes lost this
  again because their partners always come to them.
- **Training speed is fine for the RTS framing.** A unit takes 2.5 min on a GPU shared with two
  other jobs at 99% utilisation. Gatherers ran ~220k agent-steps/s, fighters ~100k.

## Diagnostics

- intended_effect_confirmed: partial — 5 of 6 units move their weighted counts in the asked direction (metrics.json:units.*.eval vs units.*.base_eval); the archer is the partial case (metrics.json:units.archer.eval["(shots hit)"] 5.55 vs base 6.62)
- leakage_check: seeds disjoint — training uses 1e6·seed + k (`hexgather/units.py` train), eval 777000 (+1 skirmish, +2 league); fighters are evaluated against their own training partner on new maps, which is the point of a counter, not leakage
- overfitting_signal: train=last research curve rows, val=held-out eval — farmer curve delivered ~21.6 (results/research_farmer.log) vs held-out 21.8; anti_berserker trains vs berserker 82% held-out but 0.50 vs every non-charging opponent (metrics.json:league_3v3) — overfit to its sparring partner by design
- delta_from_prior: vs gather-base-signals, n/a for the bank (new game mode); the gatherer base is 90 delivered per worker on 4-worker 256-turn maps (metrics.json:bases.gatherer)
- unexpected_findings: the archer camps instead of kiting, and every unit without a pull toward the enemy draws against campers (metrics.json:skirmishes.skirmish_3, 100% draws); the hauler is identical to the base
- next_candidates:
  - Add a terminal "lose" term or a per-turn time cost to the fighter menu so camping stops being free, then re-research the archer with the same text and compare.
  - Spar fine-tunes against a mix (their named partner 50% + the base pool) to keep counters from becoming campers, and measure league score vs the narrow counter.
  - Let the gatherer field test pit two bases' teams on one map (F = 2) so gatherer types can compete for the same minerals.

## Follow-up

- Eric: try `python -m hexgather.units research "<your text>" --type fighter --vs berserker` and the viewer tab "Text units".
