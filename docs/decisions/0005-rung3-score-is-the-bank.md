# 0005 — Rung 3: the score is the bank; a worker costs 40

- **Date:** 2026-11-30
- **Status:** accepted; decision 2 (economy constants) **superseded by ADR 0006** (start 1, T=1024, cost 20, 3 patches). The score rule still stands; the patch-display contract is **superseded by ADR 0007** (no patches, hexes only).
- **Refines:** ADR 0004, rung 3 of the ladder

## Context

Rung 3 adds the first economy decision: the base can spend delivered
minerals on another worker or bank them. Once minerals can be spent,
"minerals delivered" no longer measures how well a player did, because
a player who buys sixteen workers delivers the most while ending with
nothing. The score needs to stay one number Eric can read at a glance.

## Decision

1. **Score = minerals in the bank when the clock runs out** =
   delivered − 40 × workers bought. A worker has no resale value, and
   minerals still being carried at the end are lost, as before. Buying
   is an investment that must pay back before the end.
2. **Economy constants:** start with 2 workers, cap 16 (the worker
   slots `alive[B,16]`), and a worker costs 40. A purchase happens at
   step 4, after drop-offs: the first free slot comes alive on the base
   with an empty load and acts next turn. These were chosen by
   measurement with scripted players on tuning maps (seed 555), so that
   in the 1024-turn game both never-buy (670) and buy-ASAP (801) lose
   clearly to buy-to-8 (1001) with the Careful bot as gatherer. In the
   256-turn game buying barely pays: the best rule, buy 1 early then
   bank, gets 184 against 174 for never-buy, and ASAP gets 21. The
   horizon decides whether to invest, just as it decided whether to
   strip in rung 2.
3. **Patch status is part of the display contract.** A patch is *dead*
   when it holds under 10% of its starting minerals, the same rule as
   `env.end_stats()`. The viewer marks dead patches in red with a DEAD
   label on every tab, and the recordings carry the per-cell patch id
   (`pid`) needed for that.

## Consequences

- Rung-3 metrics report `bank`. `delivered` stays available, and the
  gap between them is the money spent on workers.
- Rung 4, the second faction, inherits the bank as its score. Whether
  a faction can spend on other things later, such as an expansion
  base, is open.
- Cost 40 is a tuning constant, not physics. At cost 30 ASAP gets close
  to the best rule in the long game, and at cost 50 or more the short
  game is pure banking.
