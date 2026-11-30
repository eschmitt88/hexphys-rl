---
kind: experiment
slug: "gather-rung2-shared-workers"
date: "2026-11-30"
status: done     # running | done | abandoned
hypothesis: "Eight workers sharing one PPO policy will beat the greedy scripts by not crowding; with regrowing patches, per-worker pay will over-harvest (a commons problem) while team pay will keep patches alive, and whether stripping actually costs anything depends on the episode horizon."
result: "Commons confirmed. T=256: per-worker pay 506 vs careful bot 396 and greedy 362, but it strips patches (2.6/4 alive); team pay 410 with 3.96/4 alive. T=1024: stripping backfires, so per-worker pay falls to 1154 (0.7/4 alive) while team pay reaches 1236 (3.97/4 alive); careful bot 1312 still best. A deterministic shared policy clumps (argmax 358 vs sampled 506)."
related_concepts: [action-interface-locality]
related_literature: []
tags: [hexgather, ppo, rung2, multi-agent, commons, rl]
---

# gather-rung2-shared-workers

## Hypothesis

1. Eight workers in one env, one shared PPO policy (parameter sharing; each worker is
   an agent with its own egocentric observation, which shows other workers as a channel),
   beat the full-map greedy scripts, which all head for the same nearest cell.
2. With regrowth, a worker paid for its *own* drop-offs over-harvests: stripping a
   cell pays the stripper while the lost regrowth is shared. *Team* pay, where every
   worker gets the team mean, removes that externality and keeps patches alive.
3. Whether stripping actually costs score depends on the horizon. Recovery takes
   ~200 turns (logistic rate 0.01), so in a 256-turn game stripping is nearly free,
   and in a 1024-turn game it is not.

## Setup

- Config: `config.yaml`. The shared block is the rung-1 env with `n_workers: 8`, 1024 envs and
  120M agent-steps. Four `runs:` vary pay and horizon:
  `own`, `team` (T=256, γ=0.995), `own_long`, `team_long` (T=1024, γ=0.999).
- Code: `hexgather/env.py` (`reward_mode`), `hexgather/ppo.py --run <name>`,
  `hexgather/evaluate.py --run <name>`.
- Eval: 1024 held-out maps (seed 777) per setting: `base`, `big_map` (R=20, 12 patches),
  `scarce` (2 small patches), `crowd16` (16 workers, never trained on).
- Each run takes 1.5–2.6 min on the RTX 5080 at 0.7–1.3M agent-steps/s. `results/<run>/train.log`
  and `train_curve.json` hold the curves; `policy.pt` is gitignored.
- Provenance note: the `own` run was trained from an identical temp copy of this config
  with `reward_mode: own`, before the `runs:` block existed, then moved into
  `results/own/`.

## Result

Mean team delivery per episode on 1024 held-out maps, with patches alive (of 4) and end/start
mineral stock (`metrics.json:<run>.base`):

| run | PPO (sampled) | PPO argmax | Greedy strip | Careful | Random |
|---|---|---|---|---|---|
| own, T=256 | **506** · 2.61 · 0.36 | 358 · 3.92 | 362 · 3.79 · 0.70 | 396 · 4.00 · 0.81 | 2 |
| team, T=256 | 410 · 3.96 · 0.73 | 218 | 362 | 396 | 2 |
| own_long, T=1024 | 1154 · **0.72** · 0.09 | 809 | 1072 · 3.70 · 0.51 | **1312** · 4.00 · 0.93 | 10 |
| team_long, T=1024 | 1236 · **3.97** · 0.73 | 332 | 1072 | **1312** | 10 |

Other settings (`metrics.json`):

- **scarce, T=1024:** own_long 216 (0.09 patches alive), team_long 470 (1.98 alive),
  careful 474, strip 374.
- **scarce, T=256:** own 172, team 181, strip 188, careful 147.
- **big map, T=1024**, where minerals are abundant: own_long 1460 beats careful 1343.
- **crowd16, T=256:** own 591 (0.12 patches alive), team 569 (3.42), careful 469.

## Interpretation

- **The commons is real, and team pay fixes it.** Over 1024 turns, eight workers paid for
  their own drop-offs strip the map to 9% stock and kill most patches. They still edge
  the greedy script (1154 vs 1072) but lose 12% to the careful script (1312).
  The same network trained on team pay keeps ~4/4 patches alive and out-scores selfish pay
  by 7%. On scarce maps it scores more than double (470 vs 216).
- **The horizon decides whether stripping is smart.** At T=256 stripping is the winning
  strategy (506 vs 396 for careful), because the episode ends before the dead patch
  costs anything. It also wins on the big map at T=1024, where minerals are abundant.
  `T` and the regrowth rate are therefore design levers for "is greed punished?".
- **Identical brains clump when they act deterministically.** All eight start on the base with nearly
  identical observations, so argmax sends them as a pack. The sampled policy (506) beats
  argmax (358) by 41% at T=256; team argmax collapses to 218. Sampling breaks the symmetry.
  This is the crowding problem from the rung-2 brief, and stochastic policies are
  the current fix.
- **Team pay learns more slowly** (entropy 1.3 vs 0.56 at the end, `results/*/train_curve.json`).
  This is credit assignment over eight agents. At T=256 it delivers 410, below selfish pay's 506,
  partly because it has not converged and partly because preserving patches does not pay at T=256.
- Neither learned policy beats the hand-written careful rule at T=1024. "Never take a
  cell below 4" is a strong prior that PPO has not discovered in 120M steps.

## Diagnostics

- intended_effect_confirmed: yes. Selfish pay over-harvests (own_long 0.72 patches alive vs team_long 3.97, `metrics.json:own_long.base.ppo.patches_alive`, `metrics.json:team_long.base.ppo.patches_alive`) and scores less (1154 vs 1236).
- leakage_check: eval map seeds (777) are disjoint from training seeds (`hexgather/ppo.py:58`); `crowd16` and `big_map` are configurations never seen in training.
- overfitting_signal: train=509/414/1197/1234 (own/team/own_long/team_long, last training episodes, `results/*/train_curve.json`), val=506/410/1154/1236, gap≤4%. No overfitting.
- delta_from_prior: vs gather-rung1-single-worker, the per-worker PPO edge over the best script grew from +3% (102.4 vs 99.3) to +28% (506 vs 396) at T=256 (`metrics.json:own.base`). Attributed to multi-agent coordination that the greedy scripts lack: they all chase the same nearest cell.
- unexpected_findings: the argmax collapse (team argmax 218 vs sampled 410); and selfish pay winning outright on big abundant maps at T=1024 (1460 vs careful 1343).
- next_candidates:
  - Train team pay longer or with a centralised critic (MAPPO-style value on the team stock) to test whether it closes the gap to the careful rule (1236 → 1312+).
  - Mix horizons and map scarcity in training (T∈{256,1024}, 2–12 patches) so one policy learns when to strip and when to conserve, and test it on the viewer maps.
  - Rung 3: the base spends minerals to buy workers, with `alive[B,W]` already in the env; the worker count becomes the lever on the commons.

## Follow-up

- Viewer: `docs/gather.html` tabs "Eight workers" (own, T=256), "Long game, selfish pay"
  (own_long) and "Long game, team pay" (team_long). The last two use the same 6 maps, so
  patches visibly die in one and survive in the other.
