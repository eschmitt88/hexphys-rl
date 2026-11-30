---
kind: experiment
slug: "gather-rung3-buy-workers"
date: "2026-11-30"
status: done     # running | done | abandoned
hypothesis: "With buyable workers (cost 40, start 2, cap 16) and score = the final bank, a learned base trained jointly with the shared worker policy learns an in-between strategy: buy early, stop, then bank. It beats never-buy and buy-ASAP in the long game and buys little in the short game, where a worker barely pays back."
result: "Yes. Held-out banks: long (T=1024) trained AI 1073 vs never 662, ASAP 349, and the rule tuned for its workers (buy to 5) 1029; the best Careful-bot player gets 973. Short (T=256): 201 vs never 185, ASAP 23, tuned rule 204 (a tie). It buys ~4 workers in the long game, mostly before turn 250, and ~1.4 around turns 60-80 in the short game. Patches still die: 2.2/4 alive at the end of the long game (ASAP with the same workers: 0/4)."
related_concepts: [action-interface-locality]
related_literature: []
tags: [hexgather, ppo, rung3, economy, multi-agent, rl]
# members: only set when kind: ensemble — list parent experiment slugs.
# parent:  only set when this experiment was produced via /propose --expand.
---

# gather-rung3-buy-workers

## Hypothesis

The base can turn 40 banked minerals into one more worker (start 2, cap 16). The score is the
bank at the end (ADR 0005), so a worker is an investment that must pay back before the clock
runs out. Two things make "buy everything" wrong: returns saturate (regrowth limits what a
map yields), and more workers press harder on the same patches. A learned base, trained jointly
with the shared worker policy, should find an in-between strategy: buy early, stop, then bank.
It should beat never-buy and buy-ASAP in the long game, and buy little in the short game,
where a worker barely pays back.

## Setup

- Env: `hexgather/env.py`. `n_start: 2`, `n_workers: 16` (the cap), `worker_cost: 40`, and a buy
  step (step 4, after drop-offs: the first free slot comes alive on the base). `env.bank` =
  delivered − spent. `env.base_obs()` is 12 global numbers: time, bank/cost, worker count,
  stock and patch status, and map richness.
- Constants were chosen by measurement first (`hexgather/economy.py`, 512 tuning maps, seed 555;
  numbers in `log.md`). With the Careful bot at T=1024: never 670, ASAP 801, buy-to-8 1001.
  At T=256: never 174, ASAP 21, buy-to-3-then-bank 184.
- Learner (`hexgather/ppo.py`): the shared worker policy is warm-started from rung 2 (`own` /
  `own_long`, paid its own drop-offs). A separate 2-action base head (MLP 64, bank or buy)
  reconsiders every 16 turns and is paid the bank change. It is updated **once per finished
  game** on the exact undiscounted return-to-go, with an initial P(buy) of ~12%. `log.md` lists
  the four designs that collapsed to never-buy, and why.
- Runs: `short` (T=256, 160M worker-slot steps, 228 s) and `long` (T=1024, 320M, 342 s) on the RTX 5080.
- Eval (`hexgather/evaluate.py --run <name>`): 1024 held-out maps (seed 777). Each agent pairs a
  gatherer (trained workers, Careful bot, Greedy bot) with a base (trained, never, ASAP,
  or a tuned rule). The tuned rules were tuned on seed-555 maps, separately for the Careful
  bot (short `rule:3:150`, long `rule:8:300`) and for the trained workers (`rule:5:150`,
  `rule:5:300`). `rule:N:L` = buy whenever affordable until N workers, never in the last L turns.

## Result

Mean bank (the score) on 1024 held-out maps, with end-of-game workers and patches alive (of 4)
(`metrics.json:<run>.base.<agent>`):

| gatherer + base | short T=256 | long T=1024 |
|---|---|---|
| **Trained workers + trained base** | **201** · 3.4 w · 3.88 p | **1073** · 5.9 w · 2.20 p |
| Trained workers + tuned rule (buy to 5) | 204 · 4.0 · 3.79 | 1029 · 5.0 · 2.72 |
| Trained workers + never buy | 185 · 2 · 3.98 | 662 · 2 · 3.98 |
| Trained workers + buy ASAP | 23 · 10.9 · 3.12 | 349 · 15.9 · **0.00** |
| Careful bot + trained base | 180 · 3.2 · 4.00 | 1001 · 7.7 · 4.00 |
| Careful bot + tuned rule | 183 · 3.0 · 4.00 | 973 · 8.0 · 4.00 |
| Careful bot + never buy | 174 · 2 · 4.00 | 661 · 2 · 4.00 |
| Careful bot + buy ASAP | 22 · 8.5 · 4.00 | 772 · 16.0 · 4.00 |
| Greedy bot + tuned rule | 161 · 3.0 · 3.92 | 775 · 8.0 · 3.74 |
| Greedy bot + never / ASAP | 163 / 21 | 572 / 576 |

Standard deviation across maps is ~50 (short) and ~200 (long), so the standard error of
each mean is ~1.6 and ~6.5.

What the trained base does (`metrics.json:<run>.base.ppo/ppo`):

- **Long game:** buys 3.3 workers in the first quarter, starting around turn 77, then 0.45
  in the second quarter and almost none after. Its last buy averages turn 246, and it ends
  with 5.9 workers. Patches alive by quarter: 3.94, 3.66, 3.04, 2.20.
- **Short game:** buys 1.4 workers between turns ~60 and ~80, nothing after turn ~100, and
  ends with 3.4. Patches alive: 3.88 at the end.

## Interpretation

- **The base learns a sensible buying strategy:** invest early, stop, then bank. It does this
  in both horizons with the same machinery, and it buys far less when the game is short.
  In the long game it beats the rule tuned for its own workers by 4%
  (1073 vs 1029, ~5 SE apart). In the short game it ties (201 vs 204). Both never-buy and
  ASAP are beaten by a wide margin.
- **The commons comes back through the workforce.** The workers are rung-2 selfish strippers.
  Buying all 16 of them (ASAP) kills every patch by mid-game and scores 349, less than
  never buying. The base's answer is to stop at ~6 workers rather than to protect patches,
  so it still loses about half the patches late in the game. That is cheap late on, because
  there is no time left to regrow anyway.
- **The base transfers to gatherers it never saw.** With Careful-bot workers it scores 1001,
  beating the buy-to-8 rule tuned for the Careful bot (973). It buys 7.7 workers instead of 5.9,
  so it reads the faster regrowth and the higher patch stock.
- **The short game is nearly a banking game.** One early worker pays (+16 over never), and
  anything after turn ~100 cannot pay back 40.
- **Learning the buy decision was the hard part, not the decision itself.** Rollout-truncated
  advantages could never see a worker's payback, which comes 100+ turns later, so every such
  variant collapsed to never-buy (`log.md`). Whole-game returns fixed it at once.

## Diagnostics

Fill in after the run. One line per field; leave `n/a` rather than
blank. `next_candidates` must list ≥2 concrete one-sentence proposals.
Every concrete claim below needs a **citation anchor** — a code
reference like `train.py:42-58`, a metrics file path like
`metrics.json:val_acc`, or a wikilink into `literature/`. Unanchored
assertions are flagged by `/lint` (Kosmos, arXiv 2511.02824).

Unless otherwise noted, metric numbers here reference `metrics.json`
(validation split). Cite `final_metrics.json` only if this experiment
is itself the final-scoring pass.

- intended_effect_confirmed: yes. Trained base 1073 vs never 662 and ASAP 349 at T=1024 (`metrics.json:long.base.ppo/ppo.bank`, `metrics.json:long.base.ppo/never.bank`, `metrics.json:long.base.ppo/asap.bank`); at T=256 it buys ~1.4 workers and ties the tuned rule (201 vs 204, `metrics.json:short.base`).
- leakage_check: eval maps (seed 777) are disjoint from training (`seed*1e6+k`, `hexgather/ppo.py`) and from rule-tuning maps (seed 555, `hexgather/economy.py`). Both tuned rules were chosen on seed 555 only.
- overfitting_signal: train=197/1080 (short/long, last training game, `results/*/train_curve.json`), val=201/1073, gap<2%. No overfitting.
- delta_from_prior: vs gather-rung2-shared-workers, the same selfish workers now bank 1073 with a learned workforce of ~6, against 1154 delivered with 8 free workers in rung 2. The numbers are not comparable (rung 3 starts with 2 and pays 40 per worker). Within rung 3, the learned base adds +62% over never-buy (`metrics.json:long.base`).
- unexpected_findings: the trained base, given Careful-bot workers it never trained with, beats the rule tuned for them (1001 vs 973, `metrics.json:long.base.careful/ppo.bank`). Buy-ASAP with Careful workers is not catastrophic (772), because they never kill patches. Only stripping workers turn over-buying into a dead map (349, 0/4 patches).
- next_candidates:
  - Team-paid workers (rung 2 `team_long`) under the same learned base: does a workforce that conserves patches let the base buy more and score above 1073?
  - One base policy trained on mixed horizons (T∈{256,512,1024}, with turns-left in its observation) should buy a horizon-appropriate number of workers without per-horizon runs.
  - Give the base a second spend, "seed a patch" (raise fertility), so it can repair the commons instead of only throttling the workforce.

## Follow-up

- Viewer: `docs/gather.html` tabs "Buy workers (256 turns)" and "Buy workers (1024 turns)", 6 held-out
  maps each (seed 778). Rows: Trained AI, trained workers + tuned rule, trained workers + ASAP (the
  dead-map case), Careful bot + never / ASAP / tuned rule, and "▶ You run the base" (Careful-bot
  workers, press B to buy). The JS rules and the JS port of the scripted bots reproduce every
  recorded episode (`tests/viewer_check.mjs`).
