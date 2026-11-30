# 0004 — Pivot: one hex grid, RTS-style gathering, regrowing patches, RL first

- **Date:** 2026-11-30
- **Status:** accepted
- **Supersedes (as the active track, nothing deleted):** the Watershed three-level work under ADR 0003

## Context

Eric playtested the Watershed prototypes (`docs/watershed.html`,
`realm.html`, `works.html`) on the night of 2026-11-29 and rejected them as the
direction for now. He found them too complicated: he could not tell what
was going on or get them to do anything, and none of it felt fun. The
project is also called hexphys-*rl* and had never run any RL: there was
no Python, and `experiments/` was empty.

## Decision

1. **One large top-down hex grid.** Axial coordinates on a hexagon map
   whose radius is a parameter. There are no levels, no cards, and no
   multi-scale machinery. Multi-scale (ADR 0003) is paused, not
   abandoned: the env keeps its fields on a plain grid, so a level above
   could later read a board's summary statistics.
2. **The game is the mining half of an RTS.** It has a base, scattered
   mineral patches, and workers. A worker has 8 discrete actions (6 moves,
   gather, drop off) plus a no-op, and a carry limit. Score is the
   minerals delivered before the time limit.
3. **One physics rule: regrowing patches.** Each cell's minerals grow
   logistically up to the cell's fertility, plus a small seeding term
   from the neighbour mean, which spreads minerals onto a fertile fringe.
   A cell stripped to zero regrows only from its neighbours, so stripping
   a whole patch kills it. Eric chose this over static patches.
   Slow-to-cross terrain is deferred.
4. **RL first, in Python/PyTorch on the GPU.** The env is batched over
   thousands of maps (`hexgather/env.py`). The observation is egocentric:
   a radius-4 hex patch, carry, a base compass, and a 6-sector resource
   radar. This makes the policy independent of grid size. Training uses
   a small PPO (`hexgather/ppo.py`). Every result is reported against a
   random baseline and against greedy scripted baselines with full map
   knowledge.
5. **The browser viewer re-simulates and does not re-implement the
   rules.** `docs/gather-sim.js` mirrors `env.step`, and
   `tests/viewer_check.mjs` checks every recorded episode against
   Python's score, so a human playing in `docs/gather.html` plays exactly
   the trained agent's game.
6. **The rungs form a ladder inside this one game:**
   1. one worker;
   2. many workers sharing a policy (crowding, the commons);
   3. the base buys workers or banks minerals;
   4. a second faction.

   The data layout already carries what rungs 3 and 4 need: an
   `alive[B,W]` worker mask, a `team[B,W]` faction id, `base[B,F]`, and
   `delivered[B,F]`.

## Consequences

- Each rung should be playable and legible in seconds before the next
  one is built. The viewer is the fun check, and the bots cannot judge
  fun.
- Rung 2 turned the regrowth rule into a commons problem: per-worker pay
  strips patches, and team pay keeps them alive. See
  `experiments/2026-11-30-gather-rung2-shared-workers/`. The episode
  horizon decides whether stripping pays, so `T` is a design lever and
  not just a budget.
- The Watershed and earlier prototypes stay in `docs/` untouched.
