# Project log

One line per mutation — ingests, new experiments, wrap entries. Written by
skills; read by `/lint`.
2026-08-14 20:10 fetch-paper XPBD (Macklin et al. 2016) → raw/papers/macklin2016xpbd.pdf
2026-08-14 20:10 fetch-paper arXiv 2201.09863 (EvoGym) → raw/papers/bhatia2021evolution.pdf
2026-08-14 20:10 fetch-paper arXiv 2410.23208 (Kinetix) → raw/papers/matthews2024kinetix.pdf
2026-08-14 20:11 fetch-paper github.com/MichaelTMatthews/Jax2D → raw/repos/michaeltmatthews-jax2d.md
2026-08-14 20:15 ingest raw/papers/macklin2016xpbd.pdf → literature/papers/macklin2016xpbd.md
2026-08-14 20:15 ingest raw/papers/bhatia2021evolution.pdf → literature/papers/bhatia2021evolution.md
2026-08-14 20:15 ingest raw/papers/matthews2024kinetix.pdf → literature/papers/matthews2024kinetix.md
2026-08-14 20:15 ingest raw/repos/michaeltmatthews-jax2d.md → literature/repos/michaeltmatthews-jax2d.md
2026-08-14 20:15 ingest seeded 11 concepts; solver/engine MoC candidate noted in index
2026-08-14 21:00 fetch-paper arXiv 2211.13051 (Powderworld) → raw/papers/frans2022powderworld.pdf
2026-08-14 21:00 fetch-paper arXiv 2212.07906 (Flow-Lenia) → raw/papers/plantec2022flow.pdf
2026-08-14 21:00 fetch-paper arXiv 2311.16080 (XLB) → raw/papers/ataei2023xlb.pdf
2026-08-14 21:00 fetch-paper dgp.toronto.edu ns.pdf (Stable Fluids) → raw/papers/stam1999stable.pdf
2026-08-14 21:12 ingest raw/papers/stam1999stable.pdf → literature/papers/stam1999stable.md
2026-08-14 21:12 ingest raw/papers/frans2022powderworld.pdf → literature/papers/frans2022powderworld.md
2026-08-14 21:12 ingest raw/papers/plantec2022flow.pdf → literature/papers/plantec2022flow.md
2026-08-14 21:12 ingest raw/papers/ataei2023xlb.pdf → literature/papers/ataei2023xlb.md
2026-08-14 21:12 ingest seeded 13 Eulerian-track concepts; solver MoC now cross-track and ripe
2026-08-15 02:25 fetch-paper inria-00402079 (Mei pipe-model erosion) → raw/papers/mei2007fast.pdf
2026-08-15 02:26 fetch-paper redblobgames.com/grids/hexagons → raw/web/redblobgames-hexagons.md
2026-08-15 02:27 ingest raw/web/redblobgames-hexagons.md → literature/posts/redblobgames-hexagons.md
2026-08-15 02:40 ingest raw/papers/mei2007fast.pdf → literature/papers/mei2007fast.md
2026-08-15 02:40 ingest seeded 3 concepts (axial-hex-storage, virtual-pipe-shallow-water, outflow-scaling-clamp)
2026-08-15 02:40 ADR 0001 top-down hex arena; CLAUDE.md mission updated
2026-08-15 03:05 fix: arena row-wraparound (guard columns); pitfall recorded in concepts/axial-hex-storage.md
2026-08-15 04:05 foundry: multiscale prototype (docs/foundry.html) + tile-homogenization concept
2026-08-15 04:20 concept: flower tiling (aperture 3R²+3R+1) recorded as the hex-nesting fix for Foundry v2
2026-08-15 05:10 foundry v2: aperture-37 flower tiling + seam characterization; twin 14.7% err @ 26x; tiling exactness asserted in harness
2026-08-15 05:50 foundry v2.1: two-port identification fix — twin error 50%→2.0% steady, channel directionality 2.3x→1783x
2026-08-15 07:10 foundry v2.2: user-found 32% steady leak → chain-calibrated conductances (all-open 7.6%, dam 1.2%); full-G runtime + mode toggle; fine view rotation-aligned
2026-08-18 concept: adaptive-surrogate-fallback (ISAT-style trust-region + on-demand refit) — vision capture, prior art, 8 design constraints
2026-08-18 foundry v3: adaptive runtime shipped — ISAT trust regions + audits + fine patches; 6x compute cut at 15.5% error; transient-dominance prediction falsified
2026-08-18 a-priori flux diagnosis: model form (not calibration) dominates; per-seam (donor,receiver) features 29.6%->9.5%; scale-separation criterion named
2026-08-18 foundry v3.1: per-seam keyed records + grid-convergence study; closure IS convergent (order ~1.6); a-priori 4x gain does NOT transfer a-posteriori
2026-08-18 diagnosis: residual is star-form error — per-seam k is ill-posed in a 6-port environment (negative conductances measured); Jensen/clamps/transient-dwell all falsified; ratio-estimator replaced with regression
2026-08-18 foundry v3.2: full port matrix (offline shape + online amplitude) — records 749->50, learning 260x, accuracy flat; spatial map localises error to steep-gradient region near the source
2026-08-18 foundry v3.3: MUSCL face reconstruction + exact fine-side port response — adaptive error 15.5% -> 7.7% at unchanged 6x compute
2026-08-19 concept: foundry-testbed-physics — fine sim identified as degenerate nonlinear diffusion (porous medium eq m=2 / Richards-like), single phase, no momentum; measured R~t^0.22 vs Barenblatt t^0.25
2026-08-20 reactor: Tier-1 chemistry (A+B->C) shipped at docs/reactor.html; reaction closure 1.17x->12.23x with Damkohler CONFIRMED; transport closure only 3.9%; CSTR hypothesis killed (1%)
2026-08-22 closure race shipped (reactor.html): naive/moment/GNN. GNN 320-param message-passer wins fast regime (2.51x->1.31x, 1.01x at k=0.24); moment wins slow; low-k GNN failure proven to be feedback drift (a-priori uniform 11-15%); DAgger-lite tried and reverted
2026-08-22 oscillatory closure limits measured (diag17): sync regime lumps fine (rho 0.9-1.0); heterogeneity across Hopf + weak coupling -> rho 0.21, lumped 5.5x too strong at 40%-low frequency; criterion is Kuramoto-style synchrony, not wavelength
2026-08-22 foundry v4 (ports) shipped: docs/ports.html + ADR 0002; P1 confirmed 0.00%, P2 failed-as-stated (5.3%, bounded), P3 failed-as-stated/succeeded-in-substance (naive 0.76x = wide-seam trained GNN)
2026-08-22 SPICE loop shipped on ports.html: design->characterize (15 linear probes)->cast->board-on-macromodels->in-circuit device check; heterogeneous board 3.5% flow err; per-port fluxes ~20% (cancel in aggregate)
2026-08-22 SPICE+oscillations (diag19): wild-het failure identical to wide seams (interface-independence proven); ENGINEERED uniform-material chambers essentially exact (0.97x amp, 1.00x freq, r=0.94, 11/11 dead chambers); phase drift = residual, PLL-resync = fix
2026-08-22 scaling studies: board error SHRINKS with size (3.8->1.7% at R4->R8, ~26x speedup flat); level-3 recursion VIABLE — super-SPICE error 0.39x tile-SPICE (no compounding); two instructive harness bugs recorded
2026-08-22 zoom station shipped on ports.html: three altitudes lockstep (1177 cells / 61 nodes / 7 supers), altitude slider crossfade with true aperture rotations (25.3 deg, 19.1 deg), live err+cost chips; harness14 green (L2 7.7%, cost ladder 17x/5x)
2026-08-23 replication + rung 3: L2<L1 in 8/8 random configs (median ratio 0.60); four-level chain 17353 cells -> 469 -> 21 -> 3 nodes at 1.0%/0.3%/1.0% — no compounding across three rungs
2026-09-04 design: six game concepts scored against game-fun-rubric v0.5 prototype gate (docs/design/2026-09-04-six-games.md); recommend greyboxing Foundry Contracts + The Inspector
2026-09-04 greyboxes shipped: docs/greybox.html — six playable core loops (Contracts, Watershed, Clockwork, Descent, Creep Wars, Inspector) on the shared ported engine; headless smoke suite green; tuned via random-search/curve sweeps
2026-09-15 terrain test shipped: docs/terrain.html — richness as a slow depletable fluid on 469 tiles with exact aperture-7/49 partitions, one noise octave per altitude (L3 variation 24% three-octave vs 11% single), basins scale with extractor level (L1 cones ~4-13 tiles, L2 basin ~51, 6x), spreading hive scars ~340 tiles
2026-09-15 terrain v2: 7651 tiles (101 across), 5 recursive aperture-7 levels, octave ladder generalized (x3 per level), contrast gamma; single fine octave collapses to 0% at top vs 20-29% (γ=1) / 33-47% (γ=2) / 40-60% (γ=3); basins L1 5 → L2 14 → L3 114 tiles; R=100 verified headless
2026-09-15 ascent shipped: docs/ascent.html — L1 r=50 world with material economy; Seal & ascend characterizes the world through six gates (15 CG solves, 1.1 s at 7,651 nodes) and reveals an r=50 world of worlds with the same fractal field (origin richness = exact mean of L1 tiles); copies yield ∝ local/origin richness; L2 basins form; L2 income ~10× L1
2026-09-18 ascent II shipped: two richness fluids (A local, B regional), four rim springs draining to a central lake, streamline advection of leached A/B, 7-tile graded reactors (18/35/60% from the Contracts greybox) making C only where both streams pass, conduits/dams for routing, raw A/B collected at the lake, seal priced in C, L2 copies yield A/B/C scaled by local richness
2026-11-17 17:38 design: physics ladder — 6-level multiscale map (BOND→MATTER→DEVICE→LAND→WORLD→SYSTEM), 5-kernel catalogue, engine survey, bridge-memory rule
2026-11-17 18:02 ADR 0003 physics-ladder scope: top-down everywhere, physics spine first (life later on L2-L4), one game, cards up only, lives in hexphys-rl
2026-11-17 18:41 ladder shipped: docs/ladder.html — Forge (lattice MC, cards) → Flood Works (top-down MLS-MPM); 3 contracts each favour a different card property (stiff/cost, cheapness, toughness); headless play-through green, ~7ms/frame
2026-11-20 05:46 frontier shipped: docs/frontier.html — open-world god's-eye settlement on a ~609k-hex continent (100x Forge&Flood); worker sim: virtual-pipe water + seasons, soil moisture, vegetation spread + wildfire, raised-bank breach; fog + ragged reveal + rumoured map; outposts/scouts/prospecting, buried ferrite + river silica; forge reused for bank materials; 17 ms/step, 60 fps headless
2026-11-20 14:34 concept (parked idea): physics-adversary-blight — environmental adversary that grows by physics/chemistry, destroys resources, reversed by cultivation; revisit after Frontier playtest
2026-11-21 04:29 frontier legibility pass (playtest: 'interesting, but unexplained; no idea why things get worked on'): workforce priority panel (reorder/pause types, pause buildings), click-to-inspect with status reasons + yield arithmetic + work radius + demolish, per-day income rates with hover breakdown, advisor line, lenses (moisture/forest/height/ore) with legends, placement yield preview, rewritten guide, day counter
2026-11-21 04:48 frontier: population growth exponential (1%/day of pop + 0.03 trickle, doubling ~69 days, housing hard cap; starvation scales the same); verified 8→59 in 178 days uncapped
2026-11-21 04:52 frontier forge fix (user: 'forge isn't working'): default batch needed 11 Fe+11 Si+3 Rs and Load silently greyed out; ore/atom 0.04→0.015, stock line + plain-language shortfalls, 'Use my stock' recipe fit, anneal/quench/seal disabled until loaded, periodic resync while open; verified Fe7/Rs1.2 → 7.5 m batch
2026-11-21 05:10 frontier dead-trap fixes (user: no stone → no lumber camp; flooded settlement vanishes → can't build): lumber wood-only; quarry anywhere (0.25 lowland / 0.7 ≥30 m); camp forages +0.1 stone, +0.25 wood; camp indestructible + Move camp; territory never shrinks; gentler flood damage; start site ≥3 m above nearby water; advisor names shortages + exits. Verified 3 seeds: no camp flooding over a year, all exits work
2026-11-21 17:37 design proposal: watershed pivot (user critique of Frontier: ladder copy problem, no goal, click-heavy terraforming; ideas: water collection as goal, moving rain field, lava second resource, many channels, terraform-diff/rules copy) + synthesis: intent tools, lava replaces forge, channel ports, seasonal export card
2026-11-23 19:07 watershed prototype shipped: docs/watershed.html — island megatile (68k hexes), drifting storm cells, lava fluid (heat, air/water cooling → basalt/obsidian, steam), rumble→eruption vents, deep-dig breach vents, flow erosion of built ground, intent earthworks (channel/dam/levee/basin) dug by settler crew, export gates (cap 8/day, dry coast) replacing collectors after a natural-lake exploit, lava traps, obsidian quarries, charter 600/2400/5000; ~3.5 ms/step, 60 fps at 10x
2026-11-23 21:52 watershed three levels (autonomous run, Fable round 0 review adopted): island fixes (lava traps as freezing basins, seasonal water price, dam head failure, hired crews, runoff-scaled charter, lake depth cap, flow lens + discharge field); physics bugs found by bots: gate seawater leak, channel cutting through its own dam, contour channels spilling (now aqueduct banks), broken dam siting (now cross-section solver); realm.html = 3 contiguous tiles N/C/S from one global terrain, one-way edge coupling, headless runYear cards, capital with growing demand, credits, settle; blueprints = feature-anchored intents re-solved per terrain with headless with/without preview (median 44% of source on 5 unseen islands, baselines 1-9 -> 130-651); works.html = fine quench device board, state-dependent card (rate x clog), honesty check shows large card error; Quench works building uses the card
2026-11-23 22:13 watershed round-1 fixes (Fable review 1): sluice = gate block in a channel intake (closed/open/auto: hold wet, release dry, spill before overtopping); dams default to a safe crest; reservoir spill/capacity analysis (only ADDED storage counts) in the dam preview + capacity-ranked sites; channels avoid dams and reservoirs; worker terrain always applied (seq bug dropped nearly all terrain updates); dry evaporation halved; realm survey at creation, demand = 10/40/80/120/160% of measured wild dry flow at the coast, lava/obsidian only once a vent tile is settled, credits sized so a met year buys a tile; works card keyed by basalt on board + dredging + seeded honesty check + trust discount (error still 110-234%: where basalt sits matters); realm rivers on survey maps + seasonal sparklines with demand line; island works drawn on map with progress, compact workforce, starter farm. Storage gains remain modest (catchments small, reservoirs spill-full in wet).
2026-11-23 22:20 watershed round-2 fixes (Fable review 2): channel readout (available/carrying/arriving + diagnosis); realm demand advances on met years, capped at 100% of wild dry flow, surplus contract beyond; capital sparkline shows arrival vs delivery; works card = measured test year with dredging (default 13.2 vs variant 19.7 obsidian/100 lava; dev check 29-44%); blueprint dialog opens on fresh tiles. Open: realm-12 coast capital far from the inflow lake (0 dry delivery in bot runs).
2026-11-23 22:24 watershed: capital placed ~32 hexes from the main river mouth (flow accumulation incl. upstream inflow); graded canals (cut/fill to a steady fall); low diversion weirs when banks are low. Realm-12 coast: weir + graded canal delivers 260/268 dry (was 0).
2026-11-30 03:34 new-experiment gather-rung1-single-worker
2026-11-30 03:42 new-experiment gather-rung2-shared-workers
2026-11-30 04:03 hex gather pivot (ADR 0004): hexgather/ env + PPO + baselines; rung 1 (one worker: PPO 102.4 vs greedy 99.3 / careful 98.2 / random 0.2) and rung 2 (8 workers: selfish pay strips patches, team pay keeps them alive; T=1024 careful bot 1312 > team 1236 > selfish 1154); docs/gather.html replay + play viewer, JS rules verified against Python
2026-11-30 wrap hex gather pivot: env + PPO rungs 1-2 + gather.html viewer; commons finding (team pay keeps patches alive)
2026-11-30 04:39 new-experiment gather-rung3-buy-workers
2026-11-30 wrap hex gather rung 3: base buys workers (score = bank, ADR 0005); trained base 1073 vs never 662 / ASAP 349 at T=1024; dead patches marked on every viewer tab
2026-11-30 05:36 new-experiment gather-rung3b-threshold-game
2026-11-30 06:19 rung 3b (ADR 0006): one buying game, start 1 / T=1024 / cost 20 / 3 patches; best buy-to-N Careful 8 (905), trained 4 (843); trained base 893 vs 841 / never 367 / ASAP 58; base sizes workforce to map richness
2026-12-02 02:40 ADR 0007 no patches: gather viewer + eval measure minerals hex by hex (fill = held/capacity, red × = stripped; tiles/timelines: minerals on map % of start, stripped hexes %); metrics_hex.json for rung 2 / 3b; JS sub-1e-4 zeroing fixed to match env.py
2026-12-02 02:29 new-experiment gather-fertility-field
2026-12-02 wrap fertility-field maps (ADR 0008): smooth K field, 45-75% barren, plain logistic growth; all rungs retrained; buying game still at threshold (Careful 7, trained 4); trained base 919 vs 899/424/117; adapts to capacity r=0.67
2026-12-02 04:17 new-experiment gather-base-signals
2026-12-02 05:30 ADR 0009 base posts its state to workers (A on as standard; dials B optional, unused): bank 916 -> 984 (A) / 991 (A+B) via the critic, not by workers reading it (ablations ~0, critic-only control 982); team pay restrains (12% stripped, 11.5 workers) but banks 811; viewer Buy workers readout + dial timeline
2026-12-02 wrap base->worker signals (ADR 0009): posted numbers raise bank 916->984 (A+B 991) via the workers' critic, not by being read (ablations ~0, critic-only 982); dials never learned; team pay restrains but banks 811; viewer readout + dial timeline
2026-12-18 17:08 new-experiment text-units
2026-12-18 wrap text-prompted units prototype (branch text-units, ADR 0010 proposed): LLM -> menu weights -> 2.5-min fine-tune; farmer 0% stripped / 22 delivered, anti-berserker 82% vs berserker, archer camps
2026-12-18 18:46 new-experiment fort-play
2026-12-18 wrap fort-play: playable hex RTS (server :8765 in tmux 'fort'), guard/attack objectives + drills on the player's base; trained beat dummy in game after 3 guard-reward fixes (crusade)
2026-12-18 wrap fort play-test fixes: worker deadlock fixed (stacking rule + path walking + renewable trees), map R 8->16, statuses/one-click orders/zoom; R16 retrain: warden 12/12 survived vs dummy 0/12, stormer razes camp 12/12
2026-12-19 wrap fort round 3: zero-click warriors (rally + default brain), tree claims end worker clumping (crowding 3.8 -> 0.64, wood +20%), RTS controls + minimap + help; server restarted
