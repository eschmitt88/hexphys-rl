---
kind: experiment
slug: "fort-play"
date: "2026-12-18"
status: done     # running | done | abandoned
hypothesis: "In a small playable hex RTS, a warrior whose objective (guard or attack) picks its drills, built from the player's own base, beats the dumb scripted warrior (the bar) after a few minutes of text-prompted training. This should hold in the real game, not only in drills, and the objective should remove the camping and draws of the text-units arena."
result: "Yes, after three reward fixes found by playing the real game. Attack: the stormer razes the whole enemy camp in 12 of 12 games (about 56 ticks); dummy attackers manage 1 of 12. Guard v4 in the game (12 games, 720 ticks): the warden lasts 591 ticks and holds 3.5 raids, the gatekeeper 642 and 3.9; the dummy lasts 427 and holds 2.3. In drills, trained guards and attackers succeed 94-99% (dummy 23-53%), and draws drop from 33-66% to 1-12%. The first three guard versions beat the dummy in drills but lost sooner in the game: they marched off to the enemy camp. Text changes behaviour beyond the objective only a little."
related_concepts: []
related_literature: []
tags: [hexgather, fort, rts, reward-design, llm, objectives, domain-randomization, sim-to-game]
---

# fort-play

## Hypothesis

See frontmatter. This is Eric's next round after text-units (voice design chat, relayed;
go-ahead given). The design: blank units commanded by hand; training that buys back the player's
attention; objectives (GUARD, ATTACK) that decide the drill; buildings with values and priorities;
drills built on the player's base with exact, tweaked and random layouts; orders as a verb plus
an area; a playable page. Fail conditions:
- Trained units don't beat the scripted dummy in the real game.
- Camping and draws persist.

## Setup

- Code: `hexgather/fort/`.
  - `env.py`: the sim, shared by drills and the game.
  - `bots.py`: the dummy, raider and worker bots.
  - `world.py`: layouts, tweaks, random bases.
  - `drills.py`: guard and attack drills.
  - `train.py`: menu, LLM, timed PPO, eval, CLI.
  - `game.py`: the live game.
  - `server.py` and `static/fort.html`: the page.
  - Checks: `tests/fort_check.py`, run with `make fort-check`.
- Play: `make fort-serve`, then open http://aiserver2026:8765/ over Tailscale.
- Instructors: one per objective, 6 min from scratch on the objective (+ damage_dealt 0.5)
  against scripted opponents. Guard drills use raider and dummy raiders; attack drills use
  dummy guards. Logs: `results/instructor_*.log`.
- Pretrained units: `pretrain.sh` and `retrain_guards.sh`, 2.5 min each, on the game's starting
  map (`world.json`).
  - marauder: enemy attacker, "raid their base: burn the granary first, then everything else".
  - warden: guard, "guard the base, chase off anything that comes close, protect the granary
    first".
  - stormer: attacker, "take the enemy camp: push in together and burn the tents".
  - gatekeeper: guard, "hold the base against the marauders", sparring against the marauder.
- Drill eval: 1024 held-out drills on seed 777000, with a layout pool separate from training's.
- In-game eval: `ingame_compare.py`, headless, 12 games per brain.
  - defend: a fixed scripted player keeps 2 workers, spends the rest on warriors and orders
    every warrior to guard the hall at radius 3, for 720 ticks.
  - assault: 6 warriors get an attack order on the camp, with raids off.

## Result

All numbers are from `metrics.json`.

**Attack, in the game:**

| brain | camp razed | ticks | warriors left |
|---|---|---|---|
| dummy | 1/12 | 187 | 3.8/6 |
| stormer | 12/12 | 56 | 5.7/6 |
| marauder | 12/12 | 38 | 5.7/6 |

The marauder is the enemy's attacker, set loose on the enemy's own camp.

**Guard, in the game** (v4 guards; earlier versions are in `results/v1`–`v3`):

| brain | survived 720 ticks | lasted (ticks) | raids held | value lost | enemies killed |
|---|---|---|---|---|---|
| dummy | 0/12 | 427 | 2.3 | 6.25 | 4.8 |
| warden | 2/12 | 591 | 3.5 | 5.0 | 11.2 |
| gatekeeper | 3/12 | 642 | 3.9 | 5.3 | 12.7 |

**Drills, held out:**

| unit | success | dummy | instructor | draws (timeout) | dummy draws |
|---|---|---|---|---|---|
| warden (guard vs raider bots) | 96% | 47% | 94% | 11% | 33% |
| gatekeeper (guard vs marauder) | 56% | 6% | 51% | 14% | 30% |
| stormer (attack vs dummy guards) | 98% | 23% | 98% | 2% | 66% |
| marauder (attack vs dummy guards) | 99% | 23% | 99% | 1% | 66% |

Success means held for guards and area taken for attackers. A guard "draw" is a drill where
raiders were still alive at time-out but no building was lost.

**What text did on top of the objective:**
- The marauder's granary priority ×4 did not make it burn the granary first more often: 36%,
  against the instructor's 34%.
- The stormer's "push in together" (near_allies +1.5) added about 12% more time next to allies.
- The gatekeeper's "hold" (in_area +1.5) kept it in its area 27 turns per drill, against the
  instructor's 21.
- The warden's granary ×3 gives the same granary-loss rate as the instructor, 2% against 4%.
- The clearest text effect came from a test unit that was not kept: "stand on the gate and never
  leave it" produced a camper again (38% draws).

**Sim-to-game: three guard versions beat the dummy in drills and lost sooner in the game.**
- **v1.** Wardens marched across the map at tick 0, killed the 4 camp guards and died. The base
  fell earlier than with dummies: 303 ticks against 353. Drill raiders always came at the base,
  so "kill every enemy" was never wrong in a drill.
- **v2.** Drills gained far sentries that never come and raiders that wait 0–30 turns. The
  crusade persisted, 302 ticks against 435. Cause: the guard objective is a penalty, and a dead
  unit receives no future penalties, so dying was free.
- **v3.** A standing wage was added: 0.1 per turn × the share of the base still standing, with
  the rest paid at the end. Guards still hunted, 383 ticks against 426, because the LLM's
  `damage_dealt` and `kills` weights paid for any kill anywhere.
- **v4.** For guards, damage and kills count only near home: within 3 hexes of the area or of an
  own building. The wardens no longer go more than 6 hexes from the hall (0 of the warrior-turns
  in 3 traced games) and leave the camp alone. They now beat the dummy in the game.

## Play-test round (Eric: "pathing is pretty shit", "too manual", "everything just gets jammed up")

**The stuck wood collector, reproduced headless before any change** (`tests/fort_soak.py`): six
workers delivered 10 wood in 1,500 ticks. Every unit blocked every other, and a unit stepped only
if a free neighbour was strictly closer. New workers spawned in the pocket between the hall, a hut
and the palisade and never moved. Loaded workers then couldn't reach the hall, because every hex
next to it was taken by stuck workers. It was a permanent deadlock. Once that was fixed, a second
cause appeared: trees never regrew, so six workers stripped the map in about 100 ticks and stood
idle.

**What changed** (details in ADR 0011's update):
- **Stacking rule:** at most one warrior per hex, friend or foe. Workers pass through their own
  side's units. Enemy units, buildings, rocks, trees and walls block.
- **Movement:**
  - Paths follow a walking-distance field across the whole map.
  - A unit blocked by other units sidesteps.
  - When several warriors want the same hex, the lowest slot gets it.
  - A dummy warrior fills its order circle from the middle and makes room for waiting allies.
- **Workers gather by default** with no orders, walking by path to a tree, then to the hall.
- **Trees regrow.**
- **The map is 2× larger:** radius 8 → 16, 217 → 817 hexes, with the bases, woods and camp spread
  out.
- **Pacing:** raids every 160 ticks, growing to 2+n raiders.
- **Page:** a status for every unit; one-click defend and attack-camp buttons; zoom and pan.
- **Drills scaled to match.** Attack drills gained 2–4 defenders and a sooner-is-better capture
  bonus.

**Worker soak** (`make fort-check`): 8 workers, 800–1,200 ticks, warriors marching through the
base. No worker is ever stuck, the longest a load is held is 41–54 ticks, and about 1,000 wood is
delivered per 800 ticks. The same holds with raids on.

**Warrior pathing:**
- 10 warriors ordered to radius-3 circles across the map all arrive in 21–26 ticks.
- Radius-2 circles that contain trees or the hall leave 1–3 of 10 at the edge marked
  "waiting: area full", sometimes even with a few hexes still free inside. This is a known
  limitation.

**Retrained at R = 16** (`retrain_r16.sh`, `retrain_attack_r16.sh`; the R = 8 round is in
`results/r8`):
- **Drills:**
  - Warden holds 93%; dummy guards hold 51%.
  - Gatekeeper holds 81% against the marauder; dummy guards hold 5%.
  - Stormer and marauder take the area 100% of the time; dummy attackers take it 34%.
- **In the game, 12 games:**

  | test | dummy | warden | gatekeeper | stormer | marauder |
  |---|---|---|---|---|---|
  | defend, survived 1,200 ticks | 0/12 (falls ~tick 990) | 12/12 | 11/12 | | |
  | building value lost | 7.8 | 0 | 0.7 | | |
  | raids held | 4.6/4.8 | 6.9/6.9 | 6.75/6.8 | | |
  | warriors lost | 33 | 0.3 | 10 | | |
  | assault, camp razed | 11/12 in 72 ticks | | | 12/12 in 51 ticks | 12/12 in 50 ticks |
  | warriors left of 6 | 3 | | | 5.8 | 6 |

- The first R = 16 attackers (before the attack fix) beat dummies 94% to 49% in drills but
  milled around 7–20 hexes from the camp in the game. Taking the area ended the drill, which also
  ended per-turn rewards such as `near_allies`. Archived in `results/r16a`.
- The R = 8 units still ran on the new map but don't read its orders the same way (radius
  normalisation changed), so they were retrained.

## Interpretation

- **Objectives fix camping.** An attacker that never goes earns nothing. A guard that sits still
  while the granary burns loses value, and in v4 one that wanders off forfeits its wage and gets
  nothing for distant kills. Draws dropped from 33–66% (dummy) to 1–14%.
- **The drill has to contain whatever makes the real game different.**
  - Real-game enemies include a camp that never comes.
  - A guard's death has to cost it something.
  - A menu term can't pay for the wrong thing.

  Each of these was invisible in drill success, which stayed at 94–96% across v1–v4. Each was
  obvious after one game played to the end. The in-game check (`ingame_compare.py`) is the real
  bar, not drill success.
- **Text is a modest modifier on a strong instructor.** 2.5 min of fine-tuning moves the
  instructor where the text pulls against the objective (staying in the area, camping), and
  barely moves it where it agrees (granary first). The objective dominates the reward.
- **The ladder works.** Against the enemy's trained marauder, dummy guards hold 6% of drills.
  The gatekeeper, which sparred against it, holds 56–82% depending on the version, a little
  above the untrained instructor.

## Diagnostics

- intended_effect_confirmed: yes — in-game trained beats the dummy in both objectives (metrics.json:in_game.assault_stormer.razed_all 1.0 vs assault_dummy 0.083; in_game.defend_gatekeeper.end_tick 642 vs defend_dummy 427)
- leakage_check: held-out drill seeds (777000) and a separate layout pool (pool seed 777000 vs training 1-2); in-game eval runs the actual game, not drills; the game's starting map is one of the training layouts (exact copies are 1/3 of drills), by design (point 6)
- overfitting_signal: drill success 94-96% vs in-game wins: v1-v3 guards overfit to drills (better in drills, worse in game: metrics.json:superseded_guard_versions); v4 closes the gap
- delta_from_prior: vs text-units, draws (arena) 100% between campers -> 1-14% timeouts here (metrics.json:units.*.eval.timeout)
- unexpected_findings: trained guards went on a crusade to the enemy camp in the real game (v1-v3); a penalty-only objective makes dying free; granary priority x4 barely changes what attackers burn first
- next_candidates:
  - Make the hall worth the most (it decides the game), or make losing depend on total value lost; re-measure whether a guard told "protect the granary first" can still lose the game for it.
  - Add the in-game defend/assault check as the research eval in the barracks (a few headless games on the player's map), so the shown numbers are game numbers, not drill numbers.
  - Raid as a third objective (hit workers and run), with workers in the drills.

## Follow-up

- Eric: play at http://aiserver2026:8765/ (server in tmux session `fort`).
