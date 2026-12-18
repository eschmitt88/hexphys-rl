# 0010 — Text-prompted units: a unit is a set of weights on a small reward menu

- **Date:** 2026-12-18
- **Status:** proposed (Eric's idea, from a voice design chat; the prototype was built and measured by
  Claude with his go-ahead; Eric to confirm the menu and the defaults below)
- **Experiment:** `experiments/2026-12-18-text-units/`
- **Builds on:** ADR 0008 (fertility-field maps, used unchanged by the gatherer training house)

## Decision

1. **Reward menu, not reward code.** A unit's reward is `sum_k w_k * scale_k * count_k` over a fixed menu
   of things the game counts (`hexgather/menu.py`):
   - gatherer: delivered, gathered, walked, idle, depletion, far_from_base
   - fighter: damage_dealt, damage_taken, kills, alive, near_allies, enemy_dist, walked, idle, win

   The menu is the whole design space. Each weight is clamped to ±3, the L1 norm is capped at 10,
   and at least one term must be non-zero.
2. **Text → weights by one LLM call** that returns JSON with a name, the weights and a one-line
   explanation, then validation. `--weights` bypasses the LLM.
3. **Research = a timed PPO fine-tune** of one base policy per unit type. The default is 2.5 min, and
   the learning rate decays over the time budget. A unit is saved as text + weights + checkpoint
   + curve + replay.
4. **Buildings are environment generators.** The training house makes random fertility-field
   worlds with 4 workers of the unit. The barracks is the Arena (`hexgather/arena.py`): 3 of the
   unit against 3 sparring partners, which can be a scripted bot or a saved unit's frozen policy.
5. **Combat stays minimal**: hp 10, melee 3 on the weakest adjacent enemy, a shot of 1 on the
   nearest enemy within 4 hexes, moves that bounce on conflict, 48 turns, and the larger hp share
   wins at timeout. All units have the same body; only the policy differs.

## Why

Weights on a legible menu can be silly but never broken. They can be shown to the player, and they
make units comparable: the readout of any unit is its menu counts against the base. The measured
units did what their weights said within 2.5 minutes (experiment README). Several did it more
literally than their text meant, and that is the interesting part of the game.

## Open (for Eric)

- Camping is free in the arena. Units without a pull toward the enemy draw against each other.
  Options: a `lose` term or a time cost on the menu, or sparring against a mix of partners.
- Should the menu grow? Combat units can't express roles such as "protect the archers", because
  allies have no type in the observation.
- Gatherer-vs-gatherer competition needs two bases on one map (F = 2); this is not built yet.
