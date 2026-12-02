# 0008 — Maps are a smooth fertility field; growth is plain logistic

- **Date:** 2026-12-02
- **Status:** accepted (Eric asked for it on a call and gave the go-ahead; implemented and
  measured by Claude, Eric to look)
- **Supersedes:** the map of ADR 0006 (3 hard-edged deposits) and its tuning table, and
  decision 3 of ADR 0007 ("map generation is unchanged"). ADR 0006's game (start 1 worker,
  T = 1024, a worker costs 20, cap 32) is **kept, re-measured on the new maps**. ADR 0007
  (no patches; hexes shown and measured one by one) stands in full, and this ADR removes the
  last deposit inputs it left in the base's observation.
- **Experiment:** `experiments/2026-12-02-gather-fertility-field/`

## Context

After ADR 0007 the starting layout still looked stamped on: every deposit was a disc of
capacity-10 hexes inside a ring of empty capacity-5 hexes, on ground where nothing else
could grow. Eric (voice): "What if we did a smooth fertility field that's like random, and I
want places that do go to zero. ... exponential growth, ... when the resource becomes
oversubscribed it slows down as it reaches capacity."

The ODE he describes is logistic growth, dr/dt = g·r·(1 − r/K). That was already the regrowth
rule, so the change is to the map, plus removing what was not the plain rule.

## Decision

1. **Growth is the plain logistic law plus spread**, applied every turn to every hex:
   `r ← r + (growth·r + seed_rate·n̄)·(1 − r/K)`, where n̄ is the mean of the six
   neighbours. Growth slows softly to zero as a hex nears its capacity. A hex picked to zero
   has no growth of its own and comes back only by spread. The old `min(max(·, 0), K)` clamp
   is gone. It never acted for K ≥ 1, because the step stays in [0, K] whenever
   `growth + seed_rate·kmax/k_min < 1`, which is now an assert in `HexGather.__init__`.
   The fringe special case is gone (empty capacity-5 rings around deposits). Constants:
   growth 0.01, **seed_rate 0.002** (was 0.005), so the logistic term dominates: spread adds
   at most 0.02 per turn, against the logistic peak of 0.025 for a K = 10 hex.
2. **The map is a smooth random fertility field** (`env.generate`). White noise on the padded
   grid is blurred by 10 passes of hex-neighbour averaging, wrapped so that the rim is not
   special, then standardised per map. Each map draws a barren share q ~ U[0.45, 0.75];
   K = 10·clip((z − quantile(z, q)) / (quantile(z, 0.95) − quantile(z, q)), 0, 1), and
   K < 1 becomes 0. The result:
   - rich areas (the top 5% at K = 10) shade gradually into thin edges and then into
     barren ground (K = 0, nothing ever grows);
   - barren ground is 45–75% of the map. Total capacity varies about ±20% from map to map
     (poor / mid / rich thirds of held-out maps: 492 / 623 / 785);
   - **every hex starts full** (res = K), so "minerals on the map, % of start" is also the
     share of total capacity, and every fertile hex counts for "stripped" from turn 0.
   There is no cluster, deposit or patch object in generation, env state, observations,
   metrics or the viewer. The old config keys (`n_patches`, `patch_r_*`, `fringe_k`,
   `base_min_dist`) are gone. `EnvConfig.from_dict` drops them when it loads old checkpoints.
3. **Base placement:** chosen uniformly among hexes at most R − 2 from the centre whose
   capacity within 4 hexes ranks between the 40th and 90th percentile on that map. The base
   is always 1–3 hexes from fertile ground, but not always on the richest spot. The base
   hex itself is barren.
4. **The base sees field-level numbers only** (`base_obs`, still 12 inputs): minerals on
   the map as a share of total capacity, **share of fertile hexes stripped**, **current
   logistic regrowth as a share of its maximum** (every hex at K/2), and total capacity /
   1000 as map richness. These replace the share of deposits above 10% of their start and
   the mean per-deposit stock. All other inputs are as before.
5. **The Careful bot is relative to capacity:** it gathers or targets a hex only if the hex
   holds ≥ K/2 + 2, so it never takes a hex below K/2, where logistic regrowth is fastest.
   The old absolute "holds ≥ 6" would never touch a hex with K < 6, which is most of a
   smooth field.
6. **The buying game is unchanged and still at the threshold** (`hexgather/tune.py`, 256
   tuning maps, seed 555, `results/sweep2_with_trained.jsonl`; the final trained workers in `results/tune_final_workers.jsonl`). Mean final bank for "buy
   to N":

   | N | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 16 | 24 | 32 |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
   | Careful bot | 408 | 659 | 773 | 838 | 885 | 908 | **921** | 919 | 903 | 874 | 803 | 650 | 492 |
   | Greedy bot | 396 | 553 | 648 | 708 | 750 | 769 | 775 | **776** | 760 | 734 | 666 | 505 | 344 |
   | trained workers (final, rung 3b run) | 423 | 660 | 818 | **901** | 898 | 846 | 780 | 722 | 629 | 557 | 444 | 259 | 117 |

   Gap from the best, never-buy / buy-ASAP: Careful −56% / −47%; Greedy −49% / −56%;
   trained −53% / −87%. The first purchase comes around turn 45. Richer maps (barren 30–60%,
   spread 0.005) failed: Careful peaked at 16 and ASAP was only 15% behind. Cost 25 or 30 would
   also work, but it delays the first purchase to turn 55–63.
   Eval rules: Careful `rule:7:0`, trained `rule:4:0`.

## Consequences

- Every rung was retrained on the new maps in the experiment above (rung 1, rung 2 own /
  own_long / team_long, rung 3b std; 159–289 s each). The viewer's tabs all show the new
  maps. The old deposit-map recordings (`rung3*.js` and the earlier versions of every tab) are
  in git history before this ADR, not on the page.
- Old checkpoints load (`from_dict`) but play on maps they were not trained on, and the
  rung-3 / 3b bases would get different observations. Their recorded numbers stand as
  records of the old maps. The rung 3b helper scripts (`two_phase_rules.py`,
  `base_adapts_to_map.py`) use the removed `n_patches` key and are historical.
- Recordings store capacities to 7 decimals (was 4). The Careful bot's K/2 + 2 test can
  land within 5e-5 of a hex's holding, and the 4-decimal rounding made the live JS bot
  diverge from Python on one map.
- Rung 4 (a second faction), when it starts, inherits these maps and this game.
