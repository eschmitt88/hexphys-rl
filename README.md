# hexphys-rl

**Learning reinforcement learning by building a fast, vectorized 2D hex-lattice
physics engine where embodied agents build bodies, locomote, and compete.**

📂 **[Browse this repo →](https://eschmitt88.github.io/hexphys-rl/)** —
interactive, always-live view of experiments, concepts, literature, and maps of
content. Served via GitHub Pages from `docs/index.html`; reads the live file
tree, no build step.

## What this is

A learn-by-building RL project. The **Lagrangian track** is a hex/triangular
lattice of point masses solved XPBD-style, trading error tolerance for speed.
Agents are embodied as nodes that act on their six edges — actuate a bond's rest
length to push, create or destroy bonds to glue and unglue — and a simple
element-type chemistry (bond-affinity matrix plus energy) drives foraging and
competition. Curriculum: engine, scripted agents, single-agent locomotion RL,
construction, multi-agent self-play. The sibling **Eulerian gym** is a top-down,
StarCraft-like hex map with layered fields — terrain, shallow water, spreading
cellular-automaton chemistry, wind via a hex lattice-Boltzmann scheme — where
agents are units, creep factions, or spells, covering the value-based half of
the curriculum. Shared lessons throughout: fixed computation graphs vectorize
into fleets, deliberate under-convergence is the speed dial, and hex symmetry
is free augmentation.

## Current track: Hex Gather (RL first)

▶ **[Play / watch it →](https://eschmitt88.github.io/hexphys-rl/gather.html)**: one top-down
hex map, a base, minerals that regrow hex by hex, and workers that step, pick up and drop off
(ADR 0004; no patch objects, ADR 0007). The env is `hexgather/env.py` (PyTorch, ~1M agent-steps/s on one GPU), with PPO in
`hexgather/ppo.py` and baselines in `hexgather/baselines.py`. Train and evaluate:

```sh
make env
uv run python -u -m hexgather.ppo --config experiments/2026-11-30-gather-rung1-single-worker/config.yaml
uv run python -u -m hexgather.evaluate --exp experiments/2026-11-30-gather-rung1-single-worker
make gather-check                  # JS viewer rules == Python env; page loads headless
```

Rungs so far: 1 one worker; 2 eight workers sharing one policy (a commons problem);
3 the base spends its bank on more workers (score = the bank at the end, ADR 0005). The standard
buying game (ADR 0006) starts with 1 worker, runs 1024 turns, a worker costs 20, and the minerals
start in 3 deposits. `hexgather/tune.py` measures the bank-versus-workforce curve that sets these.
Experiments are under `experiments/2026-11-30-gather-rung*/`.

## Text-prompted trained units (prototype)

Researching a unit works like researching a technology in an RTS. You type what you want, one LLM
call turns your text into weights on a small **reward menu**, and the game trains the unit for
a few minutes as a PPO fine-tune of a base policy. The wait is the training run. Code is in
`hexgather/units.py`, `menu.py`, `arena.py` and `replay.py`; units are saved in
`experiments/2026-12-18-text-units/units/` (override with `HEXUNITS_STORE`); ADR 0010.

```sh
U=".venv/bin/python -m hexgather.units"
$U menu                                                    # the menu
$U base --type gatherer --minutes 3; $U base --type fighter --minutes 8   # once (already done here)
$U research "careful farmer: never strip a hex bare" --type gatherer       # ~2.5 min
$U research "beat the berserker" --type fighter --vs berserker             # spar vs a saved unit
$U research "x" --type fighter --weights "damage_dealt=2,enemy_dist=-1"   # no LLM
$U units                                                   # list saved units
$U inspect farmer                                          # menu counts vs the base + replay.html
$U skirmish --a berserker:2,archer:2 --b anti_berserker:2,kiter:2 --replay fight.html
$U skirmish --a hauler:2,farmer:2                          # gatherers: a shared-map field test
$U league                                                  # every fighter against every other, 3 v 3
$U viewer                                                  # gatherer units -> docs/gather.html, tab "Text units"
make units-check
```

**The menu.** Each term is counted per unit per turn and pre-scaled so that weight 1 is worth a
few points per game. Weights are clamped to ±3, with the sum of |w| at most 10.
- Gatherers: `delivered`, `gathered`, `walked`, `idle`, `depletion` (on each pick, the share of
  the hex's capacity left missing), `far_from_base`.
- Fighters: `damage_dealt`, `damage_taken`, `kills`, `alive`, `near_allies`, `enemy_dist`,
  `walked`, `idle`, `win`.

The LLM is `claude -p` when no `ANTHROPIC_API_KEY` is set.

**Buildings.**
- Training house: random fertility-field worlds with 4 of the unit.
- Barracks: the arena, 3 of the unit against 3 sparring partners. A partner is a scripted
  `dummy`, `rusher`, `kiter` or `turret`, or any saved fighter.

The arena itself:
- Map: a radius-6 hex map with rocks.
- Units: hp 10. Melee hits the weakest adjacent enemy for 3; a shot hits the nearest enemy
  within 4 hexes for 1.
- A fight lasts 48 turns. At timeout, the larger hp share wins.

**What the first six units did** (held-out maps and fights;
`experiments/2026-12-18-text-units/README.md`):
- **Farmer** ("never strip a hex bare"): 0% of hexes stripped, against 22% for the base, but it
  delivers 22 per worker, against 90.
- **Scout:** never delivers, roams the rim.
- **Hauler:** the same as the base.
- **Berserker:** fights end in 11.7 turns instead of 16.5.
- **Anti-berserker,** trained against the berserker: beats it 82% of the time (base 62%).
- **Archer:** doesn't kite; it camps. Two camping teams draw every fight.

## Fort: a playable round (hand-commanded warriors, guard / attack objectives)

▶ **Play:** `make fort-serve`, then open **http://aiserver2026:8765/** (Tailscale). The server runs in
tmux (`tmux attach -t fort`; stop with Ctrl-C). It is stdlib only, and its game loop pauses by
itself when no page is open. Code is in `hexgather/fort/`; see ADR 0011 and
`experiments/2026-12-18-fort-play/`.

- **The map** has radius 16: 33 hexes across, 817 hexes. It was radius 8 before Eric's play-test
  and everything jammed. The bases, woods and enemy camp are spread out with wide lanes.
  - Zoom with the mouse wheel; pan with right-drag or the arrow keys; **Fit** (F) shows the
    whole map.
- **Workers run themselves.** New and starting workers each claim a tree (nearest, with a penalty
  for trees other workers have claimed, so they fan out), chop, haul to the hall and repeat. Trees
  regrow.
- **New warriors need no clicks.** They get the default brain ("New warriors use", dummy or a
  trained guard) and walk to the rally point (flag; select the hall, then right-click to move it)
  to guard it with radius 3.
- **Controls follow RTS conventions** (press **?** in the game for the full list):
  - **Selecting:**
    - Left-click selects; shift-click adds or removes.
    - Double-click or ctrl-click selects all units of that type on screen.
    - Left-drag box-selects.
  - **Right-click sends the selection:**
    - Ground: warriors guard there with radius 3; workers walk there, then gather.
    - An enemy: attack around it with radius 4.
    - A tree: workers gather there.
    - Right-drag sets your own radius.
  - **Order keys:**
    - **G** / **A** + click or drag: guard area / attack-move.
    - **S** stop, **H** hold.
    - **Q** / **E** build a worker / a warrior.
    - **W** selects all warriors, **I** the next idle worker (Shift+I all idle workers), **D**
      sends all warriors to defend.
  - **Control groups:** Ctrl or Shift + **1–9** saves the selection; **1–9** recalls it, and a
    double tap centres the view on it.
  - **Camera:** wheel zoom; middle-drag, arrows or the screen edge pan; minimap click looks there;
    **Space** jumps to the base, **F** fits the map, **P** pauses, **Esc** cancels or deselects.
- **Status:** every unit shows what it is doing ("chopping", "hauling wood home", "waiting:
  trees regrowing", "guarding", "waiting: area full", "stuck: …"). Hover over a unit or select it
  to see its status; the panel groups the selected units by status.
- **The barracks trains new brains.** Pick Guard or Attack, type what the warrior should do and
  start the research. One LLM call turns the text into menu weights, an objective weight and
  building priorities, shown with a one-line reason. Then 2.5 minutes of real PPO run in drills
  built from your base as it is now. The game keeps running meanwhile.
- **The enemy raids every 40 s.** Wave n has 2+n units, and from wave 4 it adds its trained
  `marauder`. Once you've met an enemy unit, you can spar against it in the barracks.
- **Pretrained:** `warden` and `gatekeeper` (guard), `stormer` (attack).
- **CLI:**

  ```sh
  .venv/bin/python -m hexgather.fort research "<text>" --objective guard|attack [--vs raider,dummy|<unit>]
  .venv/bin/python -m hexgather.fort eval dummy instructor warden --objective guard
  make fort-check            # includes a worker soak: no worker stuck or holding a load
  ```

## How it's organized

Plain Markdown + flat YAML frontmatter, cross-linked with `[[wikilinks]]`:

- `concepts/` / `mocs/` — atomic ideas; promoted to a map of content when ≥5 cluster.
- `literature/` — processed notes on papers, repos, posts (0–5 relevance scored).
- `experiments/YYYY-MM-DD-<slug>/` — self-contained runs (hypothesis → result, config, metrics, log).
- `raw/` — immutable source captures · `docs/decisions/` — ADRs · `_meta/` — index, log, templates.

## Local use

```sh
make env    # uv sync
make lint   # knowledge-graph / experiment health check
```

Built on the [claude-system](https://github.com/eschmitt88/claude-system)
research framework (upstream attribution — this project is its own repo).
See `CLAUDE.md` for the agent-facing orientation and `~/.claude/CLAUDE.md`
for the framework's durable principles.
