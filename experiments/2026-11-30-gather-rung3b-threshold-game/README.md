---
kind: experiment
slug: "gather-rung3b-threshold-game"
date: "2026-11-30"
status: done     # running | done | abandoned
hypothesis: "One standard game (start 1 worker, T=1024, cost 20, 3 patches, cap 32) makes the workforce size a real decision: the best buy-to-N is interior (well under the cap) and both never-buy and buy-ASAP lose to it by a wide margin, for Careful and trained selfish gatherers. A learned base finds the threshold: it builds up, then stops."
result: "Yes. It scales its workforce to the map (4.2 workers on poor maps, 6.1 on rich ones; corr 0.65 with starting stock). Tuning curves (seed 555): Careful peaks at 8 (905; never -61%, ASAP -48%), the trained workers at 4 (843; never -57%, ASAP -92%). Held-out (777, 1024 maps): the trained AI banks 893 vs buy-to-4 841 / never 367 / ASAP 58. It buys ~3.3 workers in the first quarter, ~0.9 after, and ends with 5.2. It lets patches die late (1.3/3 alive at the end vs 2.0 for buy-to-4). With Careful workers it gets 902 vs buy-to-8 896."
related_concepts: [action-interface-locality]
related_literature: []
tags: [hexgather, ppo, rung3, economy, game-design, rl]
# members: only set when kind: ensemble — list parent experiment slugs.
# parent:  only set when this experiment was produced via /propose --expand.
---

# gather-rung3b-threshold-game

Second setup of rung 3 (the base buys workers), after Eric's playtest verdict that the
256-turn game "felt badly set up rather than interesting". The first setup is in
`experiments/2026-11-30-gather-rung3-buy-workers/` and stays on record; ADR 0006 explains
the change.

## Hypothesis

With **one** standard game (start with 1 worker, 1024 turns, a worker costs 20, radius-10
map with 3 patches, 32 worker slots), the size of the workforce is a real decision. The best
fixed "buy to N" sits well inside the cap, and both trivial strategies (never buy, buy as soon
as affordable) lose to it by a wide margin. This holds for the Careful bot and for the trained
selfish workers. What punishes over-buying is the map (regrowth saturates, and stripping
workers kill patches), not the cap. A learned base should find that threshold: build up,
then stop.

## Setup

- Env unchanged (`hexgather/env.py`); only the constants moved (`config.yaml`, ADR 0006).
- Tuning by measurement first: `hexgather/tune.py` plays every "buy to N" rule at once on the
  same tuning maps (seed 555) and reports the bank-versus-N curve and the two gaps
  (best − never)/best and (best − ASAP)/best. Ten setups were measured over cost (12–30),
  number of patches (2–4) and map radius (8, 10). Every number is in `log.md` and
  `results/sweep*.jsonl`.
- Training: the rung-3 learner, unchanged (`hexgather/ppo.py`). A buy/bank base head is
  updated once per finished game on the exact return-to-go and reconsiders every 16 turns.
  The shared worker policy (paid its own drop-offs, i.e. selfish) is warm-started from
  rung-3 `long` and fine-tuned jointly. 256 envs × 32 slots, 320M worker-slot steps,
  314 s on the RTX 5080.
- Eval: 1024 held-out maps (seed 777). The tuned rules come from seed 555: buy-to-8 for the
  Careful bot, and buy-to-4 for the final trained workers (`results/tune_final_workers.jsonl`).

## Result

**The game reaches the threshold.** Mean final bank against "buy to N" on 512 tuning maps
(`results/confirm_R10np3cost20_512maps.jsonl`; SE ≤ 12 per point):

| N (1 = never, 32 = ASAP) | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Careful bot | 351 | 587 | 740 | 798 | 852 | 884 | **905** | 891 | 863 | 791 | 632 | 475 |
| trained selfish workers (rung 3) | 364 | 591 | 757 | **843** | 842 | 786 | 643 | 541 | 466 | 354 | 179 | 64 |
| trained, patches alive at end (of 3) | 3.0 | 2.98 | 2.71 | 2.04 | 1.15 | 0.53 | 0.06 | 0 | 0 | 0 | 0 | 0 |
| Greedy (strip) bot | 344 | 508 | 609 | 671 | 716 | 736 | **748** | 732 | 699 | 621 | 452 | 289 |

How much the decision matters, as (best − trivial) / best:

| setup (start 1, T=1024, cap 32) | Careful: best N · vs never · vs ASAP | trained: best N · vs never · vs ASAP |
|---|---|---|
| rung-3 map (4 patches), cost 12 | 14 · −69% · **−15%** | 5 · −64% · −69% |
| rung-3 map (4 patches), cost 20 | 12 · −67% · −29% | 6 · −65% · −82% |
| rung-3 map (4 patches), cost 30 | 8 · −61% · −61% | 5 · −61% · −96% |
| **R10, 3 patches, cost 20 (chosen)** | **8 · −61% · −48%** | **4 · −57% · −92%** |
| R10, 3 patches, cost 15 | 10 · −63% · −32% | 5 · −57% · −84% |
| R8, 3 patches, cost 20 | 7 · −59% · −50% | 4 · −54% · −95% |
| R8, 4 patches, cost 20 | 10 · −65% · −34% | 4 · −62% · −88% |
| R10, 2 patches, cost 20 | 5 · −52% · −71% | 3 · −44% · −98% |

Held-out evaluation, 1024 unseen maps (`metrics.json:std.base`; SE of each mean ≈ 2–8):

| gatherers + base | bank | workers at end | patches alive at end (of 3) |
|---|---|---|---|
| **Trained workers + trained base (Trained AI)** | **893** | 5.2 | 1.31 |
| Trained workers + buy to 4 (tuned) | 841 | 4.0 | 1.97 |
| Trained workers + never buy | 367 | 1 | 3.00 |
| Trained workers + buy ASAP | 58 | 28.4 | 0.00 |
| Careful bot + trained base | 902 | 7.5 | 3.00 |
| Careful bot + buy to 8 (tuned) | 896 | 8 | 3.00 |
| Careful bot + never / ASAP | 352 / 467 | 1 / 31.9 | 3.00 |
| Greedy bot + buy to 8 / never / ASAP | 738 / 343 / 287 | | 2.73 / 2.99 / 2.54 |

What the trained base does (`metrics.json:std.base.ppo/ppo`):
- It **builds up** in the first quarter: 3.3 purchases, the first at turn ~84 on average
  (ASAP's first is at turn 59, so it holds a little longer before the first buy).
- It **stops** at about 5 workers: 0.56 purchases in the second quarter, then 0.19 and 0.13.
  It ends with 5.2 ± 1.3 (std across maps), more than the best fixed count of 4, because
  it scales the workforce to the map: 4.2 on poor maps and 6.1 on rich ones
  (`results/base_adapts_to_map.json`). Every game buys.
- **Patches:** 2.98 → 2.79 → 2.16 → 1.31 alive at the end of each quarter. It lets the
  workers strip patches late, when there is no time left for a stripped patch to matter.
  Buy-to-4 keeps 1.97 and banks 52 less. Buy-ASAP kills all three in the first quarter.
- With Careful-bot workers it never saw, it buys more (7.5) and ties the rule tuned for
  them (902 vs 896). It reads its own workforce.

## Interpretation

- **The re-setup does what Eric asked.** With one starting worker and a cost of 20, the
  first purchase comes at turn ~60, and growing the workforce is worth +130–160% over never
  buying. On a 3-patch map the curve turns over at 8 for careful workers and at 4 for the
  selfish trained ones. Past that, one more worker costs more than it brings back, either
  because regrowth is saturated (Careful) or because it strips a patch dead (trained). Buy-ASAP
  loses 48–92%, and the loss is visible long before the cap: by 16 workers the curve has
  already fallen 13% (Careful) and 58% (trained).
- **Where the optimum sits depends on how the workers gather.** Careful gatherers support
  twice the workforce of selfish strippers on the same map. The learned base finds this
  without being told (5.2 vs 7.5 workers for the two workforces).
- **The base beats every fixed N because it reads the map.** The threshold moves with how
  rich the map is, and the base tracks it (`results/base_adapts_to_map.json`, 1024 held-out
  maps split into thirds by starting stock). Its final workforce correlates 0.65 with the
  map's starting stock: it keeps 4.2 workers on poor maps, 5.2 on middling ones and 6.1 on
  rich ones. The best fixed N per third is 3, 4 and 5, and the base beats each third's best
  fixed rule (poor 673 vs 651, mid 883 vs 863, rich 1103 vs 1086). Timing explains little.
  A scripted "buy to 4, then top up to 5 or 6 in the last 300–400 turns" adds only
  +8 to +11 over buy-to-4 on the tuning maps (`results/two_phase_rules.json`: 863 vs 852,
  SE ~9), even though the base does let patches die late (1.31 alive vs 1.97 for buy-to-4).
- Learning was easy with the rung-3 machinery: whole-game returns, no new tricks. The
  first purchase is cheaper and sooner (turn ~60 vs ~77) and the payback is quicker.

## Diagnostics

- intended_effect_confirmed: yes. The best buy-to-N is interior (Careful 8, trained 4, cap 32) and both trivial rules lose ≥48% (`metrics.json:tuning_seed555`). The trained base beats all three baselines on held-out maps: 893 vs 841 / 367 / 58 (`metrics.json:std.base.ppo/ppo.bank`, `metrics.json:std.base.ppo/rule:4:0.bank`).
- leakage_check: setup and rule tuning used seed-555 maps only (`hexgather/tune.py:main`). Training used seed*1e6+k (`hexgather/ppo.py`), eval seed 777, and the viewer recordings seed 778.
- overfitting_signal: train=911 (last training game, `results/std/train_curve.json`) val=893 (`metrics.json:std.base.ppo/ppo.bank`), gap 2%. No overfitting.
- delta_from_prior: vs gather-rung3-buy-workers, the scores are not comparable (different start, cost and map). The analogous margin over the tuned rule is +6% here vs +4% there. The margin over never-buy grew from +62% to +143%, because the game now starts with 1 worker (`metrics.json:std.base`).
- unexpected_findings: the learned base sizes its workforce to the map. Its final worker count correlates 0.65 with the starting stock: 4.2 / 5.2 / 6.1 workers on poor / mid / rich thirds, beating the best fixed N on each (`results/base_adapts_to_map.json`). A late top-up, which I expected to be its edge, is worth only ~+10 (`results/two_phase_rules.json`).
- next_candidates:
  - Team-paid workers under the learned base on this game: careful-like gathering supports about 8 workers, so a conserving workforce should let the base buy more and bank above 893.
  - Make the threshold harder to read from the starting stock: vary regrowth rate per map (growth 0.005–0.02, unobserved), so the base must infer saturation from deliveries per worker rather than from map size.

## Follow-up

- Viewer `docs/gather.html`, tab **"Buy workers"** (6 held-out maps, seed 778). Rows: Trained AI;
  trained workers + buy to 4 / never / ASAP; Careful bot + never / ASAP / buy to 8; and
  "▶ You run the base" (Careful-bot workers, start with 1, B to buy). The old 256- and
  1024-turn tabs are no longer shown. Their recordings stay in `docs/gather-data/rung3*.js`
  and are still parity-checked.
