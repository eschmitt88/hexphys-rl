---
kind: experiment
slug: "gather-rung1-single-worker"
date: "2026-11-30"
status: done     # running | done | abandoned
hypothesis: "PPO on a 61-hex egocentric view learns the out-gather-return loop in minutes and at least matches a full-map greedy script; one worker cannot threaten regrowing patches, so regrowth will not shape its behaviour."
result: "Learned in ~12M steps (~20 s); 102.4 delivered vs 99.3 greedy, 98.2 careful, 0.2 random on 2048 held-out maps; transfers to a 4x-area map (93 vs 93); one worker never kills a patch."
related_concepts: [axial-hex-storage, action-interface-locality]
related_literature: [matthews2024kinetix]
tags: [hexgather, ppo, rung1, rl]
---

# gather-rung1-single-worker

## Hypothesis

One worker starts at the base. It gets an egocentric 61-hex view (minerals, fertile
ground, map edge, base, other workers), its carry, the time left, a compass to
the base and a 6-sector resource radar. Given that, PPO learns
walk out → pick up until full → walk home → drop off within a few minutes of GPU
time. It at least matches a scripted greedy worker that sees the whole map.
With one worker the patches are far larger than what it can carry home in 256
turns, so regrowth should not change its behaviour.

## Setup

- Config: `config.yaml` (env R=10 → 331 hexes, 4 patches of radius 1–2, T=256;
  4096 envs × 64-step rollouts, 40M agent-steps).
- Code: `hexgather/env.py` (env), `hexgather/ppo.py` (PPO), `hexgather/baselines.py`
  (random, greedy "strip", greedy "careful"), `hexgather/evaluate.py` (held-out eval +
  viewer recording).
- Run: `uv run python -u -m hexgather.ppo --config <this>/config.yaml` then
  `uv run python -u -m hexgather.evaluate --exp <this> --record docs/gather-data/rung1.js`.
- Data: none; maps are procedurally generated. Training uses seeds 42e6+k and evaluation
  uses 2048 maps from seed 777, so no evaluation map was seen in training.
  `policy.pt` is gitignored and is reproducible in about 1 minute.

## Result

`metrics.json`, base setting, mean minerals delivered per episode (± std across maps):

| agent | delivered | patches alive (of 4) | end stock / start |
|---|---|---|---|
| PPO (sampled) | **102.4 ± 21.9** | 4.00 | 1.27 |
| PPO (argmax) | 102.3 | 4.00 | 1.27 |
| Greedy "strip" (full map) | 99.3 ± 19.6 | 4.00 | 1.25 |
| Greedy "careful" (full map) | 98.2 ± 19.8 | 4.00 | 1.33 |
| Random | 0.2 ± 1.1 | 4.00 | 1.41 |

- Learning curve (`results/train_curve.json`): delivered was 0.6 at 8M steps, 36 at 10.7M,
  87 at 16M, 97 at 21M and 102 at 40M. Wall time was 65 s at about 0.6–0.8M agent-steps/s
  on the RTX 5080.
- Grid-size transfer (`metrics.json:big_map`, R=20 with 12 patches, never seen in
  training): PPO 93.0, strip 93.2, careful 92.2.
- Scarce maps (`metrics.json:scarce`, 2 small patches): PPO 77.5, argmax 80.8, strip 80.3,
  careful 77.1.

## Interpretation

The loop is easy for PPO once the base compass and the radar are in the observation.
The ~3% edge over a script that sees the whole map is small but consistent over 2048 maps
(std error about 0.5). The edge most likely comes from shorter trips: the policy will take a partial
load from a cell on the way rather than detour. Regrowth does not bite with one
worker. Stock *grows* over the episode in every setting, because the fertile fringe
fills, and no agent kills a patch. The policy's harvesting sits between the two scripts:
10% of its gathers empty a cell, against 23% for strip and 0% for careful. That rises to 17% in the last
20% of the episode (`metrics.json:base.ppo.gather_empties_frac_last20pct`): a mild
end-game liquidation, which is rational because time left is observed.

## Diagnostics

- intended_effect_confirmed: yes. PPO 102.4 vs strip 99.3 / careful 98.2 / random 0.2 (`metrics.json:base`).
- leakage_check: train and eval map seeds are disjoint (`hexgather/ppo.py:58` seed_ctr = 42e6+k; eval seed 777). Eval uses `torch.Generator` sampling with a fixed seed.
- overfitting_signal: train=102.3 (last training episodes, `results/train_curve.json`), val=102.4, gap=0.1. No overfitting on maps.
- delta_from_prior: first RL experiment in the repo; no prior.
- unexpected_findings: argmax and sampled policies score the same for one worker; in rung 2 they diverge sharply.
- next_candidates:
  - Rung 2: 8 workers with one shared policy, comparing per-worker vs team pay (done: `experiments/2026-11-30-gather-rung2-shared-workers/`).
  - Make one worker able to over-harvest (longer T, scarcer maps) to test whether a single agent learns sustainable yield on its own.

## Follow-up

- Viewer: `docs/gather.html`, "One worker" tab, with replays of PPO and the bots on 8 held-out maps plus "You play".
