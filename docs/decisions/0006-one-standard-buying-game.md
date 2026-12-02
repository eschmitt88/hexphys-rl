# 0006 — One standard buying game: start with 1 worker, 1024 turns, cost 20, 3 patches

- **Date:** 2026-11-30
- **Status:** accepted (made by Claude on Eric's go-ahead; Eric to confirm). Rules unchanged by ADR 0007, which drops patches from the display and the metrics ("3 patches" = minerals start in 3 deposits). **The map (3 deposits) and the tuning table below are superseded by ADR 0008** (smooth fertility field); the game itself (start 1, T = 1024, cost 20, cap 32) is kept and was re-measured there.
- **Supersedes:** the economy constants of ADR 0005 (decision 2). ADR 0005's score rule
  (score = the bank at the end) and the dead-patch display contract still stand.

## Context

Eric's verdict on rung 3: the 256-turn game felt badly set up rather than interesting,
because a worker paid back too slowly to matter. His brief for the re-setup:

- start with one worker;
- a game that "just reaches that threshold": long enough that growing the workforce
  clearly pays, on a map small enough that you actually reach the point where one more
  worker starts to hurt;
- "just spamming build more workers is boring, there's no decisions". Having to find
  the right number is what makes it a game, so a setup where buy-as-soon-as-affordable
  is near-optimal fails, and so does one where never-buy is near-optimal.

## Decision

1. **One standard game:** start with **1** worker, **T = 1024** turns, a worker costs
   **20**, and the map is radius 10 with **3** regrowing patches (rung 3 had 4).
   The 256-turn game leaves the standard set. Its results and replays stay in the
   record (`experiments/2026-11-30-gather-rung3-buy-workers/`, `docs/gather-data/rung3*.js`),
   but it is no longer a target.
2. **The cap is 32 worker slots, chosen so it does not bind.** It sits at 4× the best
   workforce for the Careful bot and 8× the best for the trained selfish workers.
   Over-buying is punished by the map itself: past ~8 workers the patches' regrowth is
   the limit, so each extra worker costs 20 and brings back almost nothing. With
   stripping workers, the patches die. The slots are a tensor size, not a game rule.
   The only strategy that reaches the cap is buy-ASAP, and it is already far behind
   by 16 workers.
3. **Chosen by measurement** (`hexgather/tune.py`, 512 tuning maps, seed 555;
   `experiments/2026-11-30-gather-rung3b-threshold-game/results/`). Mean final bank
   for "buy to N" (buy whenever affordable until N workers are alive; N=1 is never-buy,
   N=32 is ASAP):

   | N | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 16 | 24 | 32 |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|
   | Careful bot | 351 | 587 | 740 | 798 | 852 | 884 | **905** | 891 | 863 | 791 | 632 | 475 |
   | trained selfish workers (rung 3) | 364 | 591 | 757 | **843** | 842 | 786 | 643 | 541 | 466 | 354 | 179 | 64 |
   | Greedy (strip) bot | 344 | 508 | 609 | 671 | 716 | 736 | **748** | 732 | 699 | 621 | 452 | 289 |

   "How much the decision matters" = (best − trivial) / best. Careful: never −61%,
   ASAP −48%. Trained: never −57%, ASAP −92%. Greedy: never −54%, ASAP −61%.
   The first purchase comes around turn 60.
   Rejected candidates: the rung-3 map at cost 12 or 20 (Careful peak at 12–14 and
   ASAP only 15–29% behind; too close to "just spam"); cost 30 (the first buy waits until
   turn ~70); 2 patches (the peak drops to 3–5 and the whole game is small).
4. **The optimum depends on who gathers.** It is about 8 for workers that never strip
   a cell and about 4 for the trained selfish workers, who kill patches once there are
   more than about 4 of them. A base has to read its own workforce, and that is the
   decision rung 3b trains.

## Consequences

- Rung 3b (`experiments/2026-11-30-gather-rung3b-threshold-game/`) trains the base and
  the workers on this game. The viewer's "Buy workers" tab shows this game only.
- Each extra worker slot costs compute even while dead, because the env is vectorized
  over all 32 slots. That is acceptable at this size.
- Rung 4 (a second faction) inherits this game as its starting point.
