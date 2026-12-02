---
kind: experiment
slug: "gather-fertility-field"
date: "2026-12-02"
status: done     # running | done | abandoned
hypothesis: "On smooth fertility-field maps (capacity varies gradually, 45-75% barren), the standard buying game (start 1, T=1024, cost 20) still has an interior best workforce that beats never-buy and buy-ASAP by about half, and a retrained base still sizes its workforce to map richness from field-level inputs alone."
result: "Holds. Best buy-to-N: Careful 7 (921), trained workers 4 (901); never-buy and ASAP 47-87% behind. Trained base 919 vs buy-to-4 899 / never 424 / ASAP 117 on held-out maps; its workforce correlates 0.67 with map capacity (4.1 / 4.8 / 5.7 workers on poor / mid / rich)."
related_concepts: []
related_literature: []
tags: [hexgather, rung3b, map-generation, logistic-growth]
---

# gather-fertility-field

ADR `docs/decisions/0008-smooth-fertility-field.md`. Eric's request: replace the hard-edged
deposit discs with a smooth random fertility field that has real barren ground, and keep
growth logistic. Every rung was retrained on the new maps.

## Hypothesis

See frontmatter. The fail conditions: the curve peaks at the cap or at 1, or either trivial
strategy comes within ~20% of the best; or the retrained base no longer adapts its workforce
to the map.

## Setup

- Config: `config.yaml` (`runs:` rung1, own, own_long, team_long, std)
- Code: `hexgather/env.py` (`generate`, `regrow`, `base_obs`), `hexgather/tune.py`,
  `hexgather/ppo.py`, `hexgather/evaluate.py`, `base_adapts_to_map.py`
- Maps: generated from seeds. Training uses seed·1e6 + k, tuning 555, held-out eval 777,
  viewer recordings 778.

## Result

- Tuning curves: `results/sweep{0,1}_scripted.jsonl`, `results/sweep2_with_trained.jsonl`,
  `results/tune_final_workers.jsonl` (table in ADR 0008).
- Held-out eval, 1024 maps (`metrics.json:std.base`), final bank: **Trained AI 919**;
  trained workers + buy-to-4 899, never 424, ASAP 117. Careful workers: trained base 923,
  buy-to-7 930, never 414, ASAP 510. Greedy: buy-to-7 776, never 398, ASAP 346.
- Map adaptation (`results/base_adapts_to_map.json`): final workers vs total capacity r = 0.67.
  Poor / mid / rich thirds: 4.07 / 4.83 / 5.67 workers; bank 716 / 899 / 1141. Best fixed N
  per third: 4 (721), 4 (918), 5 (1141). Best fixed N per map (oracle) 992.
- Rungs 1–2 (`metrics.json:{rung1,own,own_long,team_long}`): one worker 130 (Greedy 126,
  Careful 110; 130 on R = 20 maps too). Eight selfish workers, T = 256: 556 (Careful 403);
  T = 1024: 894, 92% of fertile hexes stripped (Careful 1126, 8%). Team pay, T = 1024: 926,
  21% stripped (Greedy 949).

## Interpretation

The game survives the new map: the threshold comes from regrowth, not from deposit
geometry. The base's edge over the best fixed rule shrank (+20, about 2%, against +52 on the
deposit maps). All of it comes from the rich third, where it buys a fifth worker. On poor and
mid maps it is 5–19 below buy-to-4. With Careful workers it buys 5.7 and falls 7 short
of buy-to-7, where on the deposit maps it tied. On the smooth field, team pay no longer
beats the Greedy bot.

## Diagnostics

- intended_effect_confirmed: yes — interior optimum with large gaps for all three gatherers (`results/sweep2_with_trained.jsonl`, `results/tune_final_workers.jsonl`); base adapts (`results/base_adapts_to_map.json:corr_workers_capacity` = 0.665)
- leakage_check: map seeds disjoint — rules tuned on seed 555, policies trained on 42e6+k, evaluated on 777 (`config.yaml:eval.seed`, `hexgather/tune.py:--seed`)
- overfitting_signal: train=~930 (last training games, `results/std/train.log`) val=919 (`metrics.json:std.base.ppo/ppo`) gap=~10 — none to speak of
- delta_from_prior: vs gather-rung3b-threshold-game, trained base 893→919 and margin over the tuned rule +52→+20, attributed to the new map (richer on average, best N 4–5 instead of 4) and to the field-level base inputs (metrics.json)
- unexpected_findings: the Careful bot still strips 7–11% of fertile hexes: crowded workers split a hex and take it below K/2 together (`metrics.json:std.base.careful/rule:7:0.stripped_frac`). Recording capacities at 4 decimals broke JS/Python parity for the relative Careful bot (`hexgather/evaluate.py` record)
- next_candidates:
  - Hide map richness (drop the total-capacity input) and see whether the base can still infer it from regrowth_frac and returns.
  - Team-paid workers under the learned base: Careful-like gathering supports ~7 workers, so the bank could go above 919.

## Follow-up

- Eric to look at the viewer tabs and confirm ADR 0008.
