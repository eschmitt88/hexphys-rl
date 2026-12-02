# 0009 — The base posts its state to its workers; dials stay optional

- **Date:** 2026-12-02
- **Status:** accepted (Eric asked for "parameters on the base that a worker can read" on a call and
  gave the go-ahead; implemented and measured by Claude; Eric to confirm)
- **Experiment:** `experiments/2026-12-02-gather-base-signals/`
- **Builds on:** ADR 0008 (the standard buying game on fertility-field maps; rules unchanged here)

## Context

Until now a worker's only link to the base was where it is: the compass and the base flag in
its view. Eric: "Let's add some parameters to the base that can be read by a worker." Two
readings were built, both switchable in `EnvConfig` and off by default:

- **A, `post_state`:** every worker also reads five numbers the base posts, the same for all its
  workers: bank in units of worker cost, workers / 8, minerals on the map / capacity, share of
  fertile hexes stripped, regrowth now / its maximum (`HexGather.posted()`, mirrored by
  `Game.posted()` in `docs/gather-sim.js`).
- **B, `n_dials`:** the base also sets dials (3 levels each: −1, 0, +1) every 16 turns, held in between,
  that every worker reads. No meaning assigned; the base is paid the bank, workers their pay.

## Measured (held-out, 1024 maps, 2 seeds each, same 320M-step budget)

| workers paid | variant | bank | stripped | workers at end | best buy-to-N with these workers |
|---|---|---|---|---|---|
| own deliveries | baseline (retrained) | 916 | 60% | 4.7 | N=4: 899 |
| own | A | 984 | 53% | 4.9 | N=5: 968 |
| own | A, critic only | 982 | 55% | 4.9 | N=5: 964 |
| own | A + B | **991** | 55% | 5.1 | N=5: 973 |
| team total | baseline | 769 | 17% | 11.6 | N=9: 759 |
| team | A | 811 | 12% | 11.5 | N=9: 797 |
| team | A + B | 796 | 11% | 11.5 | N=9: 792 |

- Blanking or shuffling what workers read never lowers the bank by more than 3 on average (the
  resampling noise is up to 6). Some ablations raised it, by up to 11 on average and 21 in one seed.
  The workers do not rely on the signals when they play.
- The gain from A comes from the **critic**. With the posted numbers fed to the value net only,
  so the policy cannot see them, training gives the same 982. The value net puts large weight on
  them; the policy barely does.
- The base never learned to use the dials. In all four A+B runs they change at the uniform-chance
  rate (about two-thirds of decisions) and correlate under 0.11 with any game state. Holding one
  setting all game does change how hard the workers pick: stripping ranges 38–65% across the 9
  settings. But the settings have no consistent meaning across seeds, and the bank moves by at most
  about 10. The workers picked up an arbitrary sensitivity to a random input.
- Team pay gives the restraint we hoped for: 11–17% of fertile hexes stripped, about 40% of the
  minerals left, and about 11.5 workers. But each worker brings back less, and the bank falls by
  ~170.

## Decision

1. **The standard buying game trains workers with A on** (`post_state: true`). It adds +68 bank (+7%)
   and slightly less stripping, robustly across seeds, at no cost. Rules, map and score are unchanged.
2. **B stays available, off by default.** On its own it adds nothing measurable (+7, within seed spread).
   The viewer's Trained AI is the A + B run (seed 1, 995), the best scorer, tied with A. It was
   picked so the dials can be watched. They are noise.
3. Workers stay paid for their own deliveries. Team pay is kept as a switch.
4. The base's edge over the best fixed rule is unchanged (+16 to +18). The signals made the
   workers better, not the base.

## Consequences

- Worker observation grows from 318 to 323 inputs (330 with B). Warm starts from older 318-input
  policies pad the new input columns with zero weight (`hexgather/ppo.py: warm_start`).
- `tests/viewer_check.mjs` also checks the JS posted numbers against Python (worst 5e-6).
- Open: a channel the base can actually learn to use needs a learning signal from the
  workers' side. One option is a differentiable message, trained by the workers' loss. The other
  is pay that rewards workers for obeying.
