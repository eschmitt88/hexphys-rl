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

### Did (later, rung 3: the base buys workers)
- Rung 3 in `experiments/2026-11-30-gather-rung3-buy-workers/`. The env gained `n_start`, `worker_cost`, a bank, a buy step and `base_obs` (`hexgather/env.py`). Added scripted base rules and a sweep (`hexgather/economy.py`) and a base buy/bank head in `hexgather/ppo.py`. The eval now pairs a gatherer with a base (`hexgather/evaluate.py`).
- Chose the constants by measurement before training: cost 40, start 2, cap 16. Recorded the score rule (score = the bank at the end) in ADR `docs/decisions/0005-rung3-score-is-the-bank.md`.
- Viewer `docs/gather.html`: two new tabs, "Buy workers (256 / 1024 turns)", with bank, worker and patches-alive timelines, a purchase flash, and "▶ You run the base" (Careful-bot workers, B to buy). Dead patches are now red with a DEAD label, a "patch died" flash and a patches-alive tile on **every** tab. Old recordings got per-cell patch ids (`hexgather/viewer_data.py add-pid`, maps regenerated and checked identical).
- `tests/viewer_check.mjs` now also checks the bank and every buy, and that the JS port of the scripted bots reproduces Python live: 202 + 88 episodes, 0 mismatches. Verified headless locally and on the live site.

### Findings
- **The trained base learns invest-then-bank.** Long game (1024 turns, held-out maps): 1073, against 1029 for the rule tuned for its workers (buy to 5), 662 never-buy, 349 buy-ASAP. Short game: 201 against 204 / 185 / 23, a tie with the tuned rule. In the long game it buys ~4 workers, mostly before turn 250, and ends with 5.9. In the short game it buys ~1.4 around turns 60–80.
- **Over-buying kills the map only with stripping workers.** The rung-2 selfish workers, bought to 16 (ASAP), leave 0/4 patches alive by mid-game. Careful-bot workers never kill a patch, even at 16. The trained base throttles the workforce rather than protecting patches: 2.2/4 alive at the end of the long game, with most of the loss late.
- The base transfers to gatherers it never trained with. With Careful-bot workers it scores 1001, beating the rule tuned for the Careful bot (973).
- **RL lesson:** a buy decision whose payback is 100+ turns away cannot be learned from rollout-truncated advantages. Four variants (GAE 0.95; λ=1 per rollout; a 16-turn decision interval; value warm-up) all collapsed to never-buy. Training the base on whole-game returns fixed it. A dropped `optimizer.step()` was caught because the base entropy sat at exactly its initial value.
- With cost 40, the short game is nearly pure banking (best scripted rule +6% over never-buy). The horizon decides whether to invest, as it decided whether to strip in rung 2.

### Next
- **Eric:** confirm ADR 0005 (bank score; cost 40 / start 2 / cap 16) and look at the "Buy workers (1024 turns)" tab. Compare "Trained workers: buys ASAP" (the map dies) with the Trained AI.
- Team-paid workers under the learned base: does a conserving workforce let the base buy more and beat 1073?
- One base for mixed horizons (T ∈ {256, 1024}), rather than one run per horizon.
- Rung 4 (a second faction) inherits the bank as its score.

## 2026-11-30 — Rung 3b: one standard buying game that reaches the threshold

### Did
- Re-set up the buying game on Eric's brief (relayed; he was on a call): start with 1 worker, one standard 1024-turn game, drop the 256-turn game from the standard set, cheaper workers, and a map where one more worker starts to hurt. Experiment `experiments/2026-11-30-gather-rung3b-threshold-game/`, ADR `docs/decisions/0006-one-standard-buying-game.md`. It supersedes ADR 0005's constants; the bank score stands.
- New `hexgather/tune.py` measures the final-bank-versus-"buy to N" curve for every N at once, for scripted or trained gatherers. Ten setups were measured over cost, patches and radius.
- Chose **start 1, T=1024, cost 20, radius 10, 3 patches, cap 32**. Retrained the base and fine-tuned the selfish workers (314 s). Evaluated on 1024 held-out maps.
- Viewer: one **"Buy workers"** tab with the new game, including "▶ You run the base" from one worker. The old rung-3 tabs are hidden, and their recordings are kept and still parity-checked. Recordings drop never-alive worker slots. The headless tolerance now matches the parity test.

### Findings
- **The game reaches the threshold.** Bank vs N (tuning maps): Careful 351 (N=1) → **905 (N=8)** → 791 (16) → 475 (32). Trained selfish workers 364 → **843 (N=4)** → 354 (16) → 64 (32); the patches are dead by N≈7. "How much the decision matters": Careful never −61%, ASAP −48%; trained never −57%, ASAP −92%. The first purchase comes at turn ~60.
- **Trained base on held-out maps: 893** vs tuned buy-to-4 841, never 367, buy-ASAP 58. It buys ~3.3 workers in the first quarter, ~0.9 after, and ends with 5.2. It lets patches die late (1.3/3 alive at the end vs 2.0 for buy-to-4; ASAP kills all three in the first quarter).
- **Its edge is reading the map, not timing.** Final workforce correlates 0.65 with starting stock (4.2 / 5.2 / 6.1 workers on poor / mid / rich maps), and it beats the best fixed N on each third. A scripted late top-up adds only ~+10.
- With Careful workers it never trained with, it buys 7.5 and ties buy-to-8 (902 vs 896). The optimum depends on how the workers gather: about 8 for careful ones, about 4 for strippers.

### Next
- **Eric:** play "Buy workers" → "▶ You run the base". Is finding the number fun? Confirm ADR 0006.
- Team-paid workers under the learned base: careful-like gathering supports ~8 workers, so the bank could go above 893.
- Hide map richness from the threshold (per-map regrowth rate, unobserved) so the base has to infer saturation from returns.
- Rung 4 (second faction) starts from this game. Not started, per Eric.

## 2026-12-02 — No patches: minerals shown and measured hex by hex

### Did
- On Eric's complaint after playing the viewer ("Why is there a concept of patches at all?"; relayed, he agreed to drop it), removed patches from everything a person sees and from the metrics. ADR `docs/decisions/0007-no-patches-hexes-only.md`. The rules, constants and map generation are unchanged, so every trained policy and the rung 3b result stand.
- Viewer `docs/gather.html`, all tabs: each hex is filled from dark brown (empty) to gold (full, relative to what **that** hex can hold). A **stripped** hex (has held minerals, now under 5% of its capacity) is dark red with a red ×. Plain slate means nothing grows. A one-line legend sits under the board. Gone: patch outlines, the DEAD label, the "patch died" flash, the patches-alive tile and timeline, per-cell patch ids in the data. New tiles and timelines: **minerals on the map (% of start)** and **stripped hexes (% of hexes that have held minerals)**. The tab notes were rewritten with the new numbers.
- Eval: `end_stats` / `evaluate.py` / `tune.py` report `stock_frac` and `stripped_frac` (and by quarter) instead of `patches_alive`. Re-ran the held-out eval (eval only; scores identical to the record) into `metrics_hex.json` for rung 2 and rung 3b.
- Parity: `python -m hexgather.viewer_data hex-stats` replays every recorded episode in Python (float64) and stores the end measures. `evaluate.py --record` now does this itself. `tests/viewer_check.mjs` and the headless self-test compare the JS against them: worst error 5e-5, 0 mismatches. Found and fixed a JS port bug along the way: it zeroed sub-1e-4 minerals only on the hexes just gathered from, while env.py zeroes every hex. Score drift fell from 1.8e-3 to 4.7e-5.

### Findings
- The hex measures tell the patches-alive story with more resolution. Standard game, end of game, share of mineral hexes stripped: trained base 60% (9/20/37/60% by quarter), buy-to-4 40%, buy-ASAP 98% by mid-game, never-buy 3%, Careful workers 3–4% under any base. Rung 2 long game: selfish 79% (9% of minerals left), team pay 13%, Careful 3%.
- The Careful bot is not at 0% stripped: crowded workers split a hex proportionally and can empty it together.
- "Minerals on the map" can exceed 100% of the start (up to ~140% when no one gathers), because empty edge ground around each deposit fills up.
- With the labels gone, the starting layout still looks stamped on: every deposit is a hard-edged disc of full capacity-10 hexes inside a ring of empty capacity-5 hexes, on ground where nothing else can grow. A smooth fertility field (e.g. blurred noise, capacity varying continuously, starting near capacity) would look natural and make the "how full of what it can hold" shading carry more information. Not changed: it needs a retune of the buying game and retraining. Eric's call.

### Next
- **Eric:** look at "Buy workers" (Trained AI vs "Trained workers: buys ASAP") and "Long game, selfish pay". Can you read stripping at a glance? Decide on a smooth fertility field.
- The trained bases still observe two deposit-level numbers in `base_obs` (deposits above 10% of start, mean per-deposit stock). They are invisible, but they are the last trace of patches. Swapping them for `stripped_frac` / `stock_frac` is a one-line change plus a ~5 min base retrain. Do it together with any map-generation change.
- Earlier Next items still stand (team-paid workers under the learned base; hidden map richness). Rung 4 not started, per Eric.

### Did (later: smooth fertility-field maps, ADR 0008)
- On Eric's request (voice, relayed; go-ahead given), replaced the deposit discs with a **smooth random fertility field**: blurred noise → per-hex capacity K (0–10), 45–75% of each map barren (K = 0, never grows), soft edges, every hex starts full. Base placed next to fertile ground (40th–90th percentile of local capacity), not always on the richest spot. ADR `docs/decisions/0008-smooth-fertility-field.md`; experiment `experiments/2026-12-02-gather-fertility-field/`.
- Growth is now the plain logistic law plus spread, `r += (0.01·r + 0.002·neighbour mean)·(1 − r/K)`. Dropped the inert `[0, K]` clamp (an assert now guarantees the step stays in range) and the empty "fringe" rings. Spread lowered from 0.005 to 0.002 so the logistic term dominates. Python and JS both changed.
- Removed the base's two per-deposit inputs; it now sees stock / total capacity, share of fertile hexes stripped, and regrowth now / its maximum. The Careful bot is now relative: it never takes a hex below K/2.
- Tuned by measurement (`hexgather/tune.py`, three sweeps), then retrained every rung on the new maps (rung 1, rung 2 own / own_long / team_long, rung 3b std; 159–289 s each). Evaluated on 1024 held-out maps, re-recorded every viewer tab.
- Viewer `docs/gather.html`: soil colour = capacity (dim → light brown), gold core = minerals held (size = how full, always leaving a soil rim), dotted dark slate = barren, red × = stripped. Legend and notes rewritten. Old deposit-map recordings dropped (in git history). Recordings now store K to 7 decimals (4 decimals broke parity for the relative Careful bot). `make gather-check` and the live site (https://eschmitt88.github.io/hexphys-rl/gather.html): 172 replays and 70 live bot replays with 0 mismatches; 146 in-page replays with 0 problems.

### Findings
- **The buying game still reaches the threshold** with start 1, T = 1024 and cost 20 unchanged. Bank vs buy-to-N (tuning maps): Careful 408 (N=1) → **921 (N=7)** → 803 (16) → 492 (32); final trained workers 423 → **901 (N=4)**, 898 (5) → 444 (16) → 117 (32). Never-buy loses 53–56%, buy-ASAP loses 47% (Careful) / 87% (trained).
- The first, richer field (30–60% barren, spread 0.005) failed: Careful peaked at 16 and ASAP was only 15% behind. Barren share and spread set the threshold.
- **Trained base 919** vs tuned buy-to-4 899, never 424, ASAP 117 (held-out). It buys ~3.6 workers in the first quarter, ends with 4.9, and lets 65% of fertile hexes get stripped by the end (buy-to-4: 50%).
- **It still sizes its workforce to the map:** final workers correlate 0.67 with total capacity (4.1 / 4.8 / 5.7 on poor / mid / rich maps). But its edge shrank to +20 (+52 on the deposit maps), all from rich maps. With Careful workers it buys 5.7 and gets 923, short of buy-to-7 (930).
- Rungs 1–2 on the new maps: one worker 130 (Greedy 126, Careful 110). Selfish 8 workers at T = 1024: 894, 92% of fertile hexes stripped, Careful 1126. Team pay: 926, 21% stripped, now behind the Greedy bot (949).

### Next
- **Eric:** look at any tab (start with "Buy workers": Trained AI vs "Trained workers: buys ASAP"). Can you read capacity (soil rim) and fullness (gold core) at a glance? Confirm ADR 0008. Two choices were made for you: spread 0.002 and the 45–75% barren range.
- Hide map richness: drop the total-capacity input and see whether the base can infer it from regrowth / returns.
- Team-paid workers under the learned base (Careful-like gathering supports ~7 workers, so the bank could exceed 919).
- Rung 4 not started, per Eric.

### Structured
```yaml
intended_effect_confirmed: yes
leakage_check: "map seeds disjoint: tuning 555, training 42e6+k, eval 777, recordings 778"
overfitting_signal: "train ~930 vs held-out 919; none"
delta_from_prior: "vs gather-rung3b-threshold-game: trained base 893 -> 919; margin over tuned rule +52 -> +20 (new map + field-level base inputs)"
unexpected_findings: "Careful bot still strips 7-11% (crowding); 4-decimal K in recordings broke JS/Python parity for the relative Careful bot"
next_candidates:
  - "hide map richness from the base"
  - "team-paid workers under the learned base"
```

### Did (later: the base posts to its workers, ADR 0009)
- On Eric's request (voice, relayed; go-ahead given): "Let's add some parameters to the base that can be read by a worker." Built both readings, switchable and off by default (`EnvConfig.post_state`, `n_dials`). **A**: every worker reads five numbers the base posts (bank in workers' worth, workers, minerals / capacity, stripped share, regrowth share; `env.posted()`, JS `Game.posted()`). **B**: the base also sets 2 dials (−1/0/+1) every 16 turns, held in between, with no meaning assigned (`ppo.base_policy` factored buy + dial heads). Checked that the old game evaluates bit-identically with both off.
- Experiment `experiments/2026-12-02-gather-base-signals/`: own pay and team pay × baseline / A / A+B, plus an A-to-critic-only control, 2 seeds each (14 runs, 320M steps each, 8–13 min). Evaluated on 1024 held-out maps, with buy-to-N tuned per variant, ablations (zero / shuffle posted numbers and dials, every dial setting held all game) and a dial trace analysis (`analyze.py`, `summarize.py` → `metrics.json`).
- Viewer "Buy workers": re-recorded with Trained AI = own A+B seed 1. Kept "Trained AI before (no signals)", "posted numbers only" and "team pay + posted numbers". New readout "What the base posts to its workers (this turn)", regrowth timeline and dial timeline. Viewer check also compares the JS posted numbers with Python (5e-6). `make gather-check` passes, and the live site has 0 problems.
- Sped up dial training ~1.6× by turning off `torch.distributions` argument validation (a GPU sync per Categorical; no numerical effect).

### Findings
- **The bank rose, but not because workers read the base.** Own pay: 916 → 984 (A) → 991 (A+B). Stripped 60% → 53–55%. Workers at end 4.7 → 4.9–5.1. Blanking or shuffling the signals at play never lowers the bank by more than 3. **The A-to-critic-only control gives the same 982**: the posted numbers sharpen the workers' value function in training (critic weights 1.5–2.5 on them, policy 0.1–0.5), and the better-trained policy does not need them when it plays.
- **The base never learned to use the dials.** In every run they are uniformly random (66% of decisions change; |corr| ≤ 0.10 with any game state). Held at one setting all game, they move stripping between 38% and 65%, with no consistent meaning across seeds and little effect on the bank.
- **The base's edge over the best buy-to-N is unchanged** (+16 to +18). The best N for the new workers is 5 (973).
- **Team pay gives the restraint, but not the bank:** 11–17% stripped, ~40% of minerals left, ~11.5 workers, but bank 769 / 811 / 796 (baseline / A / A+B). Each worker delivers less, and the extra ones cost ~130.

### Next
- **Eric:** watch "Buy workers" → Trained AI, and the readout and dial timeline under the charts. Choices made for you: dials discrete (3 levels) and set every 16 turns; Trained AI = A+B (tied with A; picked to show the dials); A adopted as the standard for future training (ADR 0009); team runs warm-started from team_long. Confirm ADR 0009, and say whether to keep the dials in the shown Trained AI.
- To give the dials a real chance: a differentiable message trained by the workers' loss (DIAL), or pay that rewards obeying. Then the same ablations.
- Team pay with better credit assignment, to keep the restraint without losing ~170 bank.
- Earlier items stand (hide map richness from the base). Rung 4 not started, per Eric.

### Structured
```yaml
intended_effect_confirmed: partial
leakage_check: "map seeds disjoint: training seed*1e6+k, tuning 555, held-out 777, recordings 778"
overfitting_signal: "last training game ~980 vs held-out 984 (own A); none"
delta_from_prior: "vs gather-fertility-field: trained AI 919 -> 991 (A+B) / 984 (A), via the critic (critic-only control 982)"
unexpected_findings: "signals help only through the value function; ablation at play changes nothing; dials stay uniformly random; team pay restrains but banks ~170 less"
next_candidates:
  - "differentiable base->worker message (DIAL) with the same ablations"
  - "team pay with per-worker credit assignment"
  - "full base observation to the workers' critic (centralised critic)"
```

## 2026-12-18 — Text-prompted trained units (prototype, branch `text-units`)

### Did
- At Eric's request (voice design chat, relayed; go-ahead given), built "text-prompted trained units" alongside the gather game, without changing it. Text goes to one LLM call (`claude -p`; this box has no API key), which returns weights on a small reward menu (`hexgather/menu.py`, validated and clamped). A timed PPO fine-tune of a base policy follows (`hexgather/units.py`, default 2.5 min). Buildings are env generators: the training house (fertility-field worlds) and the barracks (new `hexgather/arena.py`: hp, melee 3, shot 1, rocks, scripted dummy/rusher/kiter/turret, or a saved unit as sparring partner).
- CLI `python -m hexgather.units`: `menu`, `base`, `research`, `units`, `inspect`, `skirmish` (mixed types and counts; gatherers get a shared-map field test), `league`, `viewer`. HTML replays (`hexgather/replay.py`), tab "Text units" in docs/gather.html (`make gather-check` passes), `make units-check`.
- Experiment `experiments/2026-12-18-text-units/`: bases (gatherer warm-started from own_long, 3 min; fighter from scratch, 8 min), six researched units (hauler, farmer, scout, berserker, archer, anti_berserker), 4 skirmishes, 2 field tests, a 3 v 3 league. ADR 0010 is proposed.

### Findings
- The weighted counts moved the asked way in 2.5 min, for 5 of 6 units.
  - Farmer: 0% of fertile hexes stripped (base 22%), but it delivers 22 per worker (base 90).
  - Scout: delivers 0 and roams the rim.
  - Hauler: identical to the base, since "haul a lot" is the base reward.
  - Berserker: half the distance to the enemy; fights end in 11.7 turns (base 16.5).
  - Anti-berserker: beats the berserker 82% (base 62%).
- The archer only partly matches its text. It takes 28% less damage but doesn't kite: it waits and drags fights out, since `enemy_dist` pays per turn alive. With allies in front it camps at spawn and deals 0.7 damage.
- Camping is the arena's attractor. Anti-berserker vs archer is 100% draws. The berserker is the only learned unit that beats the dummy and turret bots, but it loses to every learned unit. League means: anti_berserker 0.68, base 0.68, archer 0.66, berserker 0.62.

### Next
- **Eric:** try `research "<text>" --type fighter --vs berserker`, the `skirmish` command, and the viewer tab "Text units". Confirm ADR 0010 (menu contents, ±3 clamp, 2.5 min default). Choices made for you:
  - The unit store is under the experiment folder.
  - The arena is R=6, 48 turns, and a timeout is won on hp share.
  - The base fighter spars with rusher, kiter and turret.
- Stop free camping: add a `lose` term or a time cost on the menu, or spar against a mix. Then re-research the archer with the same text.
- Gatherer competition needs two bases on one map (F = 2).
- Merge `text-units` into main once Eric has looked.

### Structured
```yaml
intended_effect_confirmed: partial
leakage_check: "seeds disjoint: training 1e6*seed+k, eval 777000 (+1 skirmish, +2 league)"
overfitting_signal: "anti_berserker 82% vs its sparring partner, 0.50 vs every non-charging opponent (narrow counter)"
delta_from_prior: "n/a (new game mode); gatherer base 90 delivered per worker on 4-worker 256-turn maps"
unexpected_findings: "archer camps instead of kiting; units without a pull toward the enemy draw against campers; hauler = base"
next_candidates:
  - "lose term / time cost on the fighter menu, then re-research the archer"
  - "spar fine-tunes against a mix (named partner + base pool) to keep counters general"
  - "two bases on one map so gatherer types compete"
```

### Did (later: Fort, a playable round, branch `fort-play` off `text-units`)
- At Eric's request (voice design chat, relayed; go-ahead given), built a playable hex RTS in `hexgather/fort/`.
  - Blank hand-commanded units: a dummy warrior walks at the nearest enemy and hits it; a worker chops and carries wood.
  - Orders are a verb plus an area, given by dragging a circle.
  - GUARD and ATTACK objectives decide the drills. Buildings have visible values and text-set priorities.
  - Drills are built on the player's current base: exact, tweaked and random layouts.
  - In the barracks, text goes to the LLM, which returns weights, an objective weight and priorities; 2.5 min of PPO follow.
  - The enemy raids, and from wave 4 sends its trained `marauder`. Met enemy units become sparring partners.
  - The page has a hidden grid, gliding units and raised tree and rock sprites.
- The sim runs on the server with the same env as the drills (`env.py`), and the page only draws, so orders are identical in play and in training. Stdlib server (`server.py`); research runs as a GPU subprocess.
- `make fort-serve` (Tailscale 100.70.9.10:8765, http://aiserver2026:8765/) is left running in tmux session `fort`; `make fort-check`.
- Experiment `experiments/2026-12-18-fort-play/`:
  - Drill instructors, guard and attack, 6 min each.
  - Pretrained `marauder` (enemy), `warden`, `stormer` and `gatekeeper` (trained against the marauder).
  - An in-game comparison (`ingame_compare.py`) and ADR 0011 (Eric's design accepted; implementation choices to confirm).

### Findings
- **Attack, in the game:** the stormer razes the whole enemy camp in 12 of 12 games (~56 ticks); 6 dummies manage 1 of 12.
- **Guard v4, in the game (12 games):** the warden and gatekeeper hold 3.5 and 3.9 raids and last 591 and 642 ticks; the dummy holds 2.3 and lasts 427.
- **Drills:** 94–99% success against the dummy's 23–53%. Draws (timeouts) fall from 33–66% to 1–14%, so objectives fix camping.
- **Sim-to-game:** guard v1–v3 beat the dummy in drills (94–96%) but lost sooner in the game.
  - They crusaded to the enemy camp.
  - With a penalty-only objective, dying was free.
  - The damage and kill terms paid for distant kills.
  - The fixes: far sentries and late raiders, a standing wage, and damage and kills counted only near home (v4). Only playing the real game revealed each of these.
- **Text** moves the instructor only where it pulls against the objective (in_area, camping). Granary ×4 priority barely changes what an attacker burns first (36% vs 34%).

### Next
- **Eric:** play at http://aiserver2026:8765/. Decide whether to make the hall the most valuable building: it decides the game but is worth 3, against the granary's 5. Confirm ADR 0011's implementation choices. ADR 0010 and the merges to main stay his decision.
- Show in-game numbers (a few headless games on the player's map) in the barracks result card, not just drill numbers.
- Raid as a third objective, with workers in the drills.

### Structured
```yaml
intended_effect_confirmed: yes
leakage_check: "held-out drill seeds 777000 + separate layout pool; in-game eval is the real game; the start map is one of the exact-copy layouts by design"
overfitting_signal: "guard v1-v3: 94-96% in drills but lost sooner than dummies in the game; v4 closes the gap (591-642 vs 427 ticks)"
delta_from_prior: "vs text-units: camper-vs-camper draws 100% -> drill timeouts 1-14%"
unexpected_findings: "trained guards crusaded to the enemy camp; penalty-only objective makes dying free; priorities barely change targeting"
next_candidates:
  - "hall worth the most (or lose on total value lost), then re-test 'protect the granary first'"
  - "in-game numbers in the barracks result card"
  - "raid objective with workers in drills"
```

### Did (later: Fort play-test fixes, branch `fort-play`)
- After Eric played the page ("pathing is pretty shit", a wood collector sitting there, "too manual", "everything just gets jammed up"), I reproduced the stuck worker headless (`tests/fort_soak.py`) before changing anything. Fixed it, changed the stacking rule to Eric's spec, made workers gather with no orders, made trees renewable, grew the map from radius 8 to 16 (217 to 817 hexes), and added unit statuses, one-click defend / attack-camp and zoom/pan to the page.
- Retrained both instructors and the 4 pretrained units at radius 16, with attack drills reworked. In-game comparison done; the radius-8 round is archived in `experiments/2026-12-18-fort-play/results/r8`. ADR 0011 has an update section; the README Fort section was rewritten. The server was restarted in tmux `fort` with the fixes.

### Findings
- **The stuck worker was a deadlock:** every unit blocked every other, and units only stepped to a free, strictly closer hex. New workers boxed in next to the hall never moved, and loaded workers couldn't reach the hall. Six workers delivered 10 wood in 1,500 ticks. Then the woods ran out in about 100 ticks because trees never regrew.
- **Soak after the fixes:** with 8 workers and warrior traffic, no worker was ever stuck, no load was held longer than 41–54 ticks, and about 1,000 wood was delivered per 800 ticks.
- **Warriors** fill circles across the map in 21–26 ticks, after fixing a livelock where two warriors kept bouncing off the same free hex. Small circles with trees or the hall inside can leave 1–3 of 10 marked "waiting: area full".
- **Trained attackers at radius 16 milled about outside the camp:** taking the area ended per-turn income. Fixed with 2–4 drill defenders and a capture bonus of 5 + 0.05 per turn left.
- **Final in-game results:**
  - The stormer and marauder raze the camp 12/12 in about 50 ticks; dummies 11/12 in 72.
  - The warden survives 12/12 with 0 value lost and 0.3 warriors lost; the dummy defence survives 0/12 and loses 33 warriors.

### Next
- **Eric:** play again at http://aiserver2026:8765/. Confirm the ADR 0011 update: the stacking details, renewable trees, raid pacing and the radius-16 map. Hall vs granary value is still open.
- Partly fill small circles that contain obstacles; trained-brain jitter is not looked at.
- In-game numbers in the barracks card; a raid objective.

### Structured
```yaml
intended_effect_confirmed: yes
leakage_check: "headless soak and in-game comparisons run the real game; drills held out (seed 777000)"
overfitting_signal: "first R16 attackers: 94% in drills, milled about in the game (capture ended per-turn income); fixed"
delta_from_prior: "worker throughput 10 wood/1500 ticks (deadlock) -> ~1000/800 ticks; dummy defence 0/12 vs warden 12/12 survived"
unexpected_findings: "deadlock at the hall; trees ran out; warrior bounce livelock; attackers dithered when capture ended per-turn income"
next_candidates:
  - "fill small obstacle-filled circles fully"
  - "in-game numbers in the barracks result card"
  - "raid objective with workers in the drills"
```

### Did (later, 2026-12-19: Fort round 3, branch `fort-play`)
- Eric's third play-test: "I have to assign each warrior", workers clump "like kids chasing a soccer ball", standard RTS controls, right-click to send. This was a UI and behaviour round only; the warriors' sim was not changed, so nothing was retrained.
- **New warriors:** they get the default brain (new dropdown) and guard the rally point with radius 3 (select the hall and right-click to move it).
- **Workers** claim trees, with a penalty for trees other workers have already claimed.
- **Right-click context orders:**
  - Ground: warriors guard there with radius 3; workers walk there, then gather.
  - An enemy: attack around it with radius 4.
  - A tree: workers gather there.
  - Right-drag sets a custom radius.
- **Other controls:** double- or ctrl-click selects all of a type; shift-click toggles; control groups; G/A/S/H; Q/E; W/I/D; Space/F/P/Esc; edge pan; a minimap; a "?" help overlay; an idle-worker count.
- **Tests:** `tests/fort_controls*.mjs` drives the page headless (23 checks). The soak fails on clumping.
- The server was restarted in tmux `fort`.

### Findings
- **Clumping, before → after** (8 workers, 800 ticks):
  - Other gathering workers within 2 hexes: 3.8 → 0.64.
  - Mean pairwise distance: 1.6 → 9.2 hexes.
  - Choppers on distinct hexes: 36% → 97%.
  - Wood: about 970 → 1,165 (+20%).
- **A bug found by driving the page:** the minimap canvas inherited the full-size canvas CSS and swallowed every left-click on the map.

### Next
- **Eric:** play. Possible decisions:
  - Whether right-click on a friendly warrior or building should mean "follow / guard it".
  - Ctrl+1–9 may switch browser tabs; Shift+1–9 also works.
- **Still left:**
  - "Waiting: area full" with free hexes left inside small circles.
  - Trained-brain jitter.
  - In-game numbers in the barracks card.
