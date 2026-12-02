---
kind: experiment
slug: "gather-base-signals"
date: "2026-12-02"
status: done     # running | done | abandoned
hypothesis: "In the standard buying game, workers that can read what the base posts (A: bank, workforce, minerals left, stripped share, regrowth) or dials the base sets (B) gather with more restraint (lower stripped share at the end), support a bigger workforce and raise the bank above the current trained AI (919); the gain should be larger with team pay. Ablating the signals at evaluation removes the gain if it comes from reading them."
result: "Partly. Posted numbers (A) raise the bank 916 -> 984 (A+B 991) with slightly less stripping (60% -> 53-55%) and ~5 workers, but blanking or shuffling them at evaluation costs nothing; a critic-only control gives the same 982, so the gain is a better critic in training, not workers reading the base. The base never learned to use its dials (uniformly random). Team pay restrains (12-17% stripped, ~11.5 workers) but banks 769-811. The base edge over the best buy-to-N stays ~+17."
related_concepts: []
related_literature: []
tags: [hexgather, rung3b, communication, multi-agent]
# members: only set when kind: ensemble — list parent experiment slugs.
# parent:  only set when this experiment was produced via /propose --expand.
---

# gather-base-signals

## Hypothesis

See frontmatter. Eric's request (voice, relayed): "Let's add some parameters to the base that can
be read by a worker." Two readings, run as steps: A, the base posts plain numbers about its state
and the map; B, the base also sets dials with no assigned meaning that both sides learn from reward.
Fail conditions: no gain over the retrained baseline beyond seed noise, or a gain that survives
zeroing / shuffling the signals (then it does not come from reading them).

## Setup

- Config: `config.yaml` (`runs:` own_base, own_A, own_AB, team_base, team_A, team_AB; seeds 1 and 2)
- Code: `hexgather/env.py` (`EnvConfig.post_state`, `n_dials`, `posted()`, `signals()`),
  `hexgather/ppo.py` (`base_policy`, `warm_start`), `hexgather/evaluate.py` (`run(ablate=, trace=)`),
  `train_all.sh`, `analyze.py`, `analyze_queue.sh`, `summarize.py`, `record_viewer.py`
- Maps: generated from seeds. Training seed·1e6 + k, buy-to-N tuning 555 (256 maps), held-out 777
  (1024 maps), viewer recordings 778.

## Result

All numbers: 1024 held-out maps (seed 777), mean of seeds 1 and 2; `metrics.json:variants`
(per run: `metrics.json:runs.<run>_s<seed>`, from `results/<run>_s<seed>/signals.json`).

| workers paid | variant | bank | stripped at end | minerals left | workers at end | best buy-to-N (these workers) | base edge |
|---|---|---|---|---|---|---|---|
| own | baseline | 916 (924, 909) | 60% | 13% | 4.7 | N=4: 899 | +18 |
| own | A | 984 (990, 978) | 53% | 16% | 4.9 | N=5: 968 | +16 |
| own | A, critic only | 982 (992, 972) | 55% | 16% | 4.9 | N=5: 964 | +18 |
| own | A + B | 991 (995, 987) | 55% | 15% | 5.1 | N=5: 973 | +18 |
| team | baseline | 769 (778, 759) | 17% | 37% | 11.6 | N=9: 759 | +9 |
| team | A | 811 (811, 812) | 12% | 42% | 11.5 | N=9: 797 | +14 |
| team | A + B | 796 (793, 798) | 11% | 45% | 11.5 | N=9: 792 | +4 |

The Trained AI's workers (own A+B, seed 1) with never-buy bank 442, and with buy-ASAP 199
(`results/own_AB_s1/never_asap.json`).

**Ablations** (bank change when the workers read zeros, or another map's values at the same turn;
the base still sees the truth). Resampled-action noise: 1–6. Every average drop is ≤ 2.6, and
several are negative (the bank went up): own A zero −6.7 / shuffle −2.9; own A+B posted zero −4.8,
dials zero +1.8, dials shuffle +1.1, both shuffled −2.2; team A zero +2.6; team A+B posted zero −11.0
(seeds −1.1, −20.9). The critic-only run is exactly 0, as it must be.

**Weights** (first layer, column norms): the policy puts 0.1–0.5 on the posted inputs against
1.5–2.9 on its original inputs, while the value net puts 1.5–2.5 on workers, minerals and stripped
share. Seed 1 measurements are in `log.md`.

**Dials** (`metrics.json:runs.own_AB_s*.trace`, `team_AB_s*`): about a third of turns at each level,
the setting changes at 66% of decisions (uniform chance: 67%), the largest correlation with time,
minerals, stripped share, regrowth, workforce, bank or map capacity is 0.10, and map-to-map spread of a
game's mean dial is 0.09–0.10 (chance level for 64 random draws). Worker behaviour at each level,
pooled (own A+B seed 1): picking 16–17% of turns, 54–56% of picks on a hex below half its capacity, at every level.
Holding a setting all game (`metrics.json:variants.own_AB.dials_fixed`): own A+B seed 1 strips 64%
at (−1, −1) and 38% at (+1, +1), bank 988 → 972. Seed 2 gives a different ordering
((−1, ·) strips least, at 48%). Team A+B: 9–12%, bank 787–801.

## Interpretation

The posted numbers are useful, but not as communication. A worker's future pay depends on how
many co-workers it competes with and how much is left on the map. The critic needs exactly those
numbers to judge a turn. With them the advantage estimates are sharper, so the policy learns to
gather better: fewer picks on empty hexes (empties 34–36% against 41–43%), more delivered (1059–1079
against 983–998), and slightly less stripping. When it plays, the policy already gets what it
needs from its own view and the mineral radar. This is the centralised-critic effect (as in
MAPPO), found by accident.

The dials failed in the usual way for learned communication from reward alone. A random dial
gives workers nothing to learn from, and workers that ignore the dials give the base nothing to
learn from. Neither side moves. The base does have a lever: held at one setting, a dial can
change stripping by 25 points. But that sensitivity is arbitrary, and with own pay, restraint
does not raise the bank anyway.

Team pay brings the restraint Eric hoped for. Workers paid the team total strip 12–17%, leave
about 40% of the minerals, and the base buys about 11.5 of them. But each delivers less: about
1,000 delivered with 11.5 workers against about 1,070 with 5. The six or seven extra workers
also cost about 130, so the bank falls by ~170. Posted numbers help team pay too (+42). The base's edge over
the best fixed rule is +16 to +18 with own pay, whatever the signals: they improved the workers,
not the base.

## Diagnostics

- intended_effect_confirmed: partial — bank +68 with A (`metrics.json:variants.own_A.bank` 984.1 vs `own_base` 916.3), stripping 60% → 53%; but the ablations show workers do not read the signals (`metrics.json:variants.own_A.ablate`), and the critic-only control matches (`metrics.json:variants.own_Acritic.bank` 982.3); dials never learned (`metrics.json:runs.own_AB_s1.trace.dial1.changes_per_decision` 0.657)
- leakage_check: map seeds disjoint — training seed·1e6 + k, buy-to-N tuned on 555 (`analyze.py:analyze`), held-out 777, recordings 778
- overfitting_signal: train=last training game ~980 (own A, `results/own_A_s1/train.log`) val=984 held-out gap≈0 — none
- delta_from_prior: vs gather-fertility-field, trained AI 919 → 991 (A+B) / 984 (A), attributed to the posted numbers reaching the critic (`metrics.json:variants.own_Acritic`)
- unexpected_findings: the signals help only through the value function; ablating them at play changes nothing. Team pay achieves the restraint (12% stripped, 11.5 workers) but banks ~170 less.
- next_candidates:
  - Give the dials a learning signal: a differentiable message from the base, trained by the workers' PPO loss (DIAL), and test with the same ablations whether workers then rely on it.
  - Feed the critic the full base observation (map capacity, carry, time to go) as a centralised critic for workers, and check whether the gain grows past +68.
  - Team pay with credit assignment (difference rewards or per-worker baselines) to keep the restraint without the ~170 bank loss.

## Follow-up

- ADR `docs/decisions/0009-base-posts-to-workers.md`. Viewer "Buy workers" re-recorded: Trained AI = own A+B seed 1.
