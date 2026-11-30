# NOTES

Running log of work sessions. `/wrap` appends a new dated section at the
end of each session with **Did / Findings / Next** subsections. The
SessionEnd hook backstops this if you forget.

<!-- entries go below this line, newest at bottom -->

## 2026-11-24 — Watershed: three levels, autonomous iteration with Fable

### Did
- Built `docs/watershed.html`: one island tile, water and lava simulated across the whole tile, intent earthworks (channel, dam, levee, basin), sluice gate, export gates or capital, a flow lens, channel and dam readouts, blueprints.
- Built `docs/realm.html` (the level above): three contiguous tiles from one global terrain, one-way edge coupling, a headless survey and year close, and a capital demand pegged to the measured wild dry-season flow. The map shows rivers and seasonal flow charts.
- Built `docs/works.html` (the level below): a quench device board whose card is a measured test year with dredging.
- Ran three rounds of Fable review (0, 1, 2) and adopted most of the advice. Scripted headless players measured every claim.

### Findings
- The scripted players caught eight physics bugs that playtesting by eye would have missed. All are fixed:
  - gates drank seawater;
  - a channel cut through its own dam;
  - contour channels spilled over their banks;
  - dam siting walked downhill;
  - reservoirs leaked round a lower saddle;
  - natural lakes counted as dam storage;
  - the sluice read the banks instead of the water level;
  - the main thread dropped worker terrain updates.
- After the fixes, island deliveries were: nothing built 4–125; channel only 121–247; dam plus channel 276–470 water/yr.
- Storage is physically honest but weak, because catchments carry about 1–5/day. It was demoted to the realm's surplus contract.
- Getting water to the destination is the real game. Graded canals plus a low weir delivered 260 dry-season water against a demand of 268 on the realm 12 coast; before the fixes it was 0.
- Blueprints re-solved on five unseen islands reached 130–651 water/yr from baselines of 1–9, a median of 44% of the source.
- A predictive works card failed (110–234% error) because where the basalt sits matters. A measured test year with dredging works: 13.2 vs 19.7 obsidian per 100 lava for two designs, with card and board 29–44% apart.

### Next
- Owner playtest of all three levels; the bots cannot judge fun.
- Terraform-to-template (not built).
- Better blueprint re-anchoring (44% → 60%+).
- Scale the realm beyond 3 tiles only once the 3-tile loop is proven.

## 2026-11-30 — Pivot to Hex Gather: one hex map, RTS gathering, first RL

### Did
- Recorded the pivot away from the Watershed prototypes in `docs/decisions/0004-hex-gather-rl-first.md`. After Eric's playtest the new direction is one top-down hex grid, the mining half of an RTS, regrowing patches, and RL first. The prototypes are untouched.
- Built `hexgather/`, the repo's first Python. It holds a batched PyTorch env (`env.py`), PPO (`ppo.py`), random and greedy baselines (`baselines.py`), and held-out eval plus an episode recorder (`evaluate.py`). The env is managed with uv (torch, numpy, pyyaml).
- Rung 1: `experiments/2026-11-30-gather-rung1-single-worker/` (40M steps, 65 s).
- Rung 2: `experiments/2026-11-30-gather-rung2-shared-workers/`, with 8 workers sharing one policy and four runs: own and team pay, each at T=256 and T=1024.
- Built the viewer `docs/gather.html`: replays on held-out maps plus "You play" against a ghost of the trained AI. Its rules live in `docs/gather-sim.js`. `tests/viewer_check.mjs` checks them against Python (130 episodes, worst drift 6e-4), and `tests/viewer_headless.mjs` loads the page in headless Chromium. Both run via `make gather-check`. Linked from `docs/index.html` and the README.

### Findings
- **Rung 1:** the worker learns the out, gather, return loop in about 12M steps (~20 s). On 2048 held-out maps it delivers 102.4, against 99.3 for the full-map greedy bot, 98.2 for the careful bot and 0.2 for random. It transfers to a 4× map without retraining (93 vs 93). One worker never threatens a patch.
- **Rung 2 is a commons problem.** In a 256-turn game, selfish pay wins by stripping patches: 506 vs 396 for careful, with 2.6/4 patches left. Over 1024 turns stripping backfires: selfish 1154 (0.7/4 alive), team pay 1236 (3.97/4 alive), careful bot 1312. The horizon T is a design lever for whether greed is punished.
- When eight identical policies act deterministically (argmax) they clump: 358 vs 506 sampled. Sampling is what spreads them out.
- Tuning note: spread (seed_rate) above ~0.01 refills stripped cells so fast that no patch can die. 0.005 makes "dead patch" real.

### Next
- **Eric's playtest of `docs/gather.html`:** is it legible within seconds, and is it fun? The bots can't judge that.
- Team pay with a centralised critic, or longer training, to beat the careful rule (1236 → 1312+). Mix T and scarcity in training so one policy learns when to strip and when to conserve.
- Rung 3, once Eric is happy with rung 2: the base buys workers or banks minerals, using the `alive[B,W]` mask the env already has.
- Optional: slow terrain, a D₆ symmetry augmentation, and a live JS policy so the AI can play fresh maps in the browser.
