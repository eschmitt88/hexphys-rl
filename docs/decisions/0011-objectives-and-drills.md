# 0011 — Blank units commanded by hand; the objective decides the drill

- **Date:** 2026-12-18
- **Status:** accepted for points 1–8 (Eric's design, decided in a voice design chat and relayed
  with the go-ahead). The implementation choices under "How" were made by Claude; Eric to confirm.
- **Experiment:** `experiments/2026-12-18-fort-play/`
- **Builds on:** ADR 0010 (a unit = weights on a reward menu, research = a timed fine-tune; still
  proposed). Supersedes nothing.

## Decision (Eric)

1. Units start blank: a freshly built worker or warrior runs a scripted policy and is commanded by
   hand. Training is how a unit learns to act without supervision.
2. The scripted base is dumb and predictable, with no training. A warrior walks at the nearest
   enemy and hits it; a worker chops the nearest tree and carries the wood home. The scripted
   warrior is what a fresh unit does, the first sparring partner and the bar a trained unit must
   beat. Sparring ladder: the dummy, then your own trained units, then enemy units you've met.
3. Training is deliberate: text in the barracks becomes menu weights, followed by a few minutes
   of real training. Nothing is learned from the player's clicks.
4. The objective is part of the unit and decides the training game. There are two objectives,
   GUARD and ATTACK; RAID is postponed.
5. Drills need buildings and incoming enemies. Each building has a value the unit can see, and
   the text can raise a building's priority.
6. Drill maps mix copies of the player's base, tweaked copies and fully random maps.
7. An order is a verb plus an area (a centre hex and a radius). In drills the area is random and
   is an input to the policy; in the game the player drags a circle.
8. The game uses a hex grid that is hidden on screen. Units glide between hexes, and trees and
   rocks are drawn as raised sprites.

## How (Claude's implementation, measured in the experiment)

- **Sim and game share one env.** `hexgather/fort/env.py` runs the drills (B=512, GPU) and the
  live game (B=1, CPU). The game server steps the sim and the page only draws it, so an order
  reaches the policy exactly as drill orders did.
- **The objective term is always in the reward.** The LLM may raise its weight to between 1 and
  3, but not remove it.
  - Attack: priority × value × share of hp burned, +5 for taking the area.
  - Guard: −priority × value × share of hp lost, plus a standing wage of 0.1 per turn × the share
    of the base still standing (the rest is paid at the end), +2 if no building is lost.
- **Guard drills include traps for crusaders:** far enemy sentries that never attack, and raiders
  that wait a random 0–30 turns before coming. For guards, damage and kills count only near home:
  within 3 hexes of the area or of an own building.
- **Research** fine-tunes a drill instructor (one per objective, trained for 6 minutes on the
  objective alone) for 2.5 minutes.

These three guard features each fixed a failure that appeared in the real game but not in the
drills:
- (v1) Trained guards marched across the map to the enemy camp and died there.
- (v2) Dying ended the penalties the dead unit would otherwise receive, so a suicide run cost
  the guard nothing.
- (v3) `damage_dealt` and `kills` paid for hunting distant enemies.

## Open (for Eric)

- The hall decides the game but is worth 3, less than the granary (5). A guard told to protect the
  granary first can lose the game protecting the granary. Should the hall be worth the most, or
  should losing the game depend on total value lost?
- Text mostly fine-tunes the instructor. Changes are clear only where the text pulls against the
  objective (see the experiment README).

## Update 2026-12-18 (Eric's play-test: "pathing is pretty shit", "too manual", "everything just gets jammed up")

Decided by Eric, relayed with the go-ahead:

- **Workers are not blank slates.** Gathering is the basic job that comes with them: a new worker
  (and the starting ones) gathers and hauls with no orders and keeps going. The player steps in
  only to change that, e.g. with a gather-area override. Warriors are unchanged: you point them
  somewhere.
- **Stacking rule:**
  - At most one warrior per hex, friend or foe, so power can't be stacked.
  - Workers never block and are never blocked by their own side. Any number of workers can share a
    hex, and workers and friendly warriors pass through each other.
  - Enemy units block (a guard can hold a gate), and so do buildings, rocks, trees and walls.
- **A much bigger map**, with wide lanes and no corridors: radius 8 → 16 (33 hexes across instead
  of 17; 817 hexes instead of 217), with the bases, woods and camp spread out.

Implemented by Claude (choices for Eric to confirm):

- **Movement** (`env.py`):
  - When several warriors want the same free hex, the lowest slot gets it, so they don't all
    bounce forever. Two warriors may swap hexes.
  - Walking follows a path-distance field across the whole map (2R+6 steps), not greedy hex
    distance.
  - A unit blocked by other units sidesteps to a hex that is no farther from its target.
- **Scripted brains** (`bots.py`):
  - A worker walks by path to the nearest reachable tree that has a full log, then to the nearest
    own hall. A gather area falls back to any tree once it has no trees left.
  - A dummy warrior with an order and nothing to fight fills its circle from the middle: it walks
    to the nearest free hex of the area. Inside the area it steps inward while a closer hex is
    free; it makes room when a friendly warrior is waiting next to it; newcomers route around
    warriors already holding.
- **Trees are renewable:** a tree holds up to 20 wood, regrows 0.05 per tick and never disappears.
  Otherwise the wood ran out in about 25 s of play and every worker stood idle.
- **Pacing for the bigger map:**
  - First raid at tick 160, then one every 160 ticks (40 s at normal speed).
  - Wave n has 2+n raiders, up to 12. Raids must grow now that the economy works.
  - New warriors rally on the hall with radius 6; raids target the hall with radius 6.
  - Drills last 112 turns. Drill areas, spawn distances and the guard "home" radius are doubled.
- **Page:**
  - Each unit shows a status ("chopping", "hauling wood home", "waiting: trees regrowing",
    "guarding", "waiting: area full", "stuck: …").
  - One-click "All warriors: defend base (D)" and "Attack enemy camp" buttons.
  - Zoom and pan; stacked units fan out with a count badge.

## Update 2026-12-19 (third play-test: "I have to assign each warrior", workers clump "like kids chasing a soccer ball", "standard gaming conventions")

UI and behaviour only; the warriors' sim and training were not changed.

- **New warriors need no clicks.** They get the default brain (a dropdown: dummy or any trained
  guard) and guard the rally point with radius 3. The rally point is the hall unless moved:
  select the hall and right-click.
- **Default radii for one-click orders**, chosen inside the ranges the trained warriors saw in
  drills:
  - Right-click on the ground: guard there with radius 3 (guard drills used 0–8).
  - Right-click on an enemy: attack around it with radius 4 (attack drills used 4–8).
  - Right-drag, or G/A + drag, sets a custom radius.
- **Workers claim trees:** the nearest tree, plus a 3-hex penalty for each other worker already
  claiming it. A right-click on bare ground gives workers a new `move` order (walk there, then
  gather again). Warriors never get `move`, so trained policies see no new input.
- **Page controls follow RTS conventions:** click, shift-click, double- or ctrl-click, box-select,
  right-click context orders, G/A/S/H, Q/E build, W/I/D, control groups (Ctrl or Shift + 1–9),
  Space/F/P/Esc, edge and arrow pan, a minimap, a "?" help overlay and an idle-worker count.
  Ctrl+1–9 may switch browser tabs, so Shift+1–9 also saves a group.
