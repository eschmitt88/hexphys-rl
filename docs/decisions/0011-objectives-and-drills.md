# 0011 — Blank units commanded by hand; the objective decides the drill

- **Date:** 2026-12-18
- **Status:** accepted for points 1–8 (Eric's design, decided in a voice design chat and relayed
  with the go-ahead). The implementation choices under "How" were made by Claude; Eric to confirm.
- **Experiment:** `experiments/2026-12-18-fort-play/`
- **Builds on:** ADR 0010 (a unit = weights on a reward menu, research = a timed fine-tune; still
  proposed). Supersedes nothing.

## Decision (Eric)

1. Units start blank: a freshly built worker or warrior runs a scripted policy and is commanded by
   hand. Training is how a unit learns to act without supervision.
2. The scripted base is dumb and predictable, with no training. A warrior walks at the nearest
   enemy and hits it; a worker chops the nearest tree and carries the wood home. The scripted
   warrior is what a fresh unit does, the first sparring partner and the bar a trained unit must
   beat. Sparring ladder: the dummy, then your own trained units, then enemy units you've met.
3. Training is deliberate: text in the barracks becomes menu weights, followed by a few minutes
   of real training. Nothing is learned from the player's clicks.
4. The objective is part of the unit and decides the training game. There are two objectives,
   GUARD and ATTACK; RAID is postponed.
5. Drills need buildings and incoming enemies. Each building has a value the unit can see, and
   the text can raise a building's priority.
6. Drill maps mix copies of the player's base, tweaked copies and fully random maps.
7. An order is a verb plus an area (a centre hex and a radius). In drills the area is random and
   is an input to the policy; in the game the player drags a circle.
8. The game uses a hex grid that is hidden on screen. Units glide between hexes, and trees and
   rocks are drawn as raised sprites.

## How (Claude's implementation, measured in the experiment)

- **Sim and game share one env.** `hexgather/fort/env.py` runs the drills (B=512, GPU) and the
  live game (B=1, CPU). The game server steps the sim and the page only draws it, so an order
  reaches the policy exactly as drill orders did.
- **The objective term is always in the reward.** The LLM may raise its weight to between 1 and
  3, but not remove it.
  - Attack: priority × value × share of hp burned, +5 for taking the area.
  - Guard: −priority × value × share of hp lost, plus a standing wage of 0.1 per turn × the share
    of the base still standing (the rest is paid at the end), +2 if no building is lost.
- **Guard drills include traps for crusaders:** far enemy sentries that never attack, and raiders
  that wait a random 0–30 turns before coming. For guards, damage and kills count only near home:
  within 3 hexes of the area or of an own building.
- **Research** fine-tunes a drill instructor (one per objective, trained for 6 minutes on the
  objective alone) for 2.5 minutes.

These three guard features each fixed a failure that appeared in the real game but not in the
drills:
- (v1) Trained guards marched across the map to the enemy camp and died there.
- (v2) Dying ended the penalties the dead unit would otherwise receive, so a suicide run cost
  the guard nothing.
- (v3) `damage_dealt` and `kills` paid for hunting distant enemies.

## Open (for Eric)

- The hall decides the game but is worth 3, less than the granary (5). A guard told to protect the
  granary first can lose the game protecting the granary. Should the hall be worth the most, or
  should losing the game depend on total value lost?
- Text mostly fine-tunes the instructor. Changes are clear only where the text pulls against the
  objective (see the experiment README).
