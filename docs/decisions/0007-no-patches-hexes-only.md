# 0007 — No patches: minerals are shown and measured hex by hex

- **Date:** 2026-12-02
- **Status:** accepted; decision 3 (map generation unchanged) and the remaining deposit inputs of `base_obs` are **superseded by ADR 0008** (smooth fertility field; field-level base inputs). (Eric agreed to "drop the patch concept and show depletion hex by
  hex" on a call; implemented by Claude, Eric to look)
- **Supersedes:** the dead-patch display contract of ADR 0005 and the "3 patches" wording
  of ADR 0006. The rules and constants of the standard game (ADR 0006) are unchanged, so
  the trained policies and the rung 3b results stand.

## Context

Eric played `docs/gather.html` and objected to patches: "Why does a patch contain, I don't
know, like eight hexes, but not the ones next to it? Why is there a concept of patches at
all?" Two clusters side by side read as one blob of minerals, yet one could go red and
"DEAD" while its neighbour stayed alive.

He was right. **The physics has no patches.** Each hex regrows logistically from what it
holds, gets a trickle from the mean of its six neighbours, and is capped by its own
capacity. "Patch" was only a label for the hexes seeded together at map generation. It
fed the patches-alive count (a patch was dead under 10% of its starting stock), the red
outline, the DEAD label and the "patch died" flash. The boundary meant nothing to the
game, so the display claimed a structure that does not exist.

## Decision

1. **Nothing in the viewer or the metrics treats a cluster as a unit.** The viewer shows
   each hex on its own:
   - fill from dark brown (empty) to gold (full) = what the hex holds / what it can hold;
   - **stripped** = dark red with a red ×: the hex has held minerals and now holds less
     than 5% of its capacity. It refills only from its neighbours, so a stripped area
     visibly creeps back in from its edges, or stays red if nothing around it is left;
   - slate = ground where nothing grows.
   Edge ground that starts empty is not "stripped" (it shows as empty brown) until it has
   grown some minerals and lost them. Otherwise every cluster would start with a red rim.
2. **Two map-level measures replace patches-alive**, in the eval (`env.end_stats`,
   `evaluate.py`, `tune.py`), the viewer data and the viewer's tiles and timelines:
   - `stock_frac`: minerals on the map / minerals at the start. This can exceed 100%,
     because empty edge ground fills up when nobody gathers.
   - `stripped_frac`: stripped hexes / hexes that have held minerals so far.
   The same definitions are in `hexgather/env.py` and `docs/gather-sim.js`.
   `tests/viewer_check.mjs` and the in-page self-test check them against a float64
   Python replay of every recorded episode (`python -m hexgather.viewer_data hex-stats`).
3. **Map generation is unchanged.** Minerals still start in `n_patches` clusters, now
   called *deposits* wherever a person reads it. The config key keeps its name so saved
   configs and checkpoints load.
4. **Old records keep their numbers.** `metrics.json` files with `patches_alive` are not
   rewritten. The rung 2 and rung 3b experiments gain a `metrics_hex.json` from a re-run of
   the same held-out eval (same seeds, identical scores) with the hex measures.

## What still refers to deposits, and why

`HexGather.base_obs` (what the rung-3 base sees) includes two deposit-level inputs: the
share of deposits above 10% of their start, and the mean per-deposit stock. The trained
bases of rung 3 and rung 3b learned on them, so they stay until the base is retrained,
and they are shown nowhere. Replacing them with `stripped_frac` / `stock_frac` is a
one-line change plus a base retrain (~5 min). That is Eric's call.

## Side fix

The JS port zeroed sub-1e-4 minerals only on hexes just gathered from, while
`env.py` zeroes every hex. This was harmless for scores (worst 1.8e-3 relative) but
visible on near-bare maps. It now matches `env.py`, and the worst replay error dropped
to 5e-5.
