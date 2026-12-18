"""World layouts: the default map, layout tweaks and random layouts (domain randomization for drills).

A layout is plain JSON-able data (axial coordinates):
  {"rock": [[q, r], ...], "wall": [[q, r], ...], "tree": [[q, r, wood], ...],
   "buildings": [[q, r, kind, team], ...]}           kind: 1 hall, 2 granary, 3 hut, 4 tent
The live game exports its current layout this way; drills are built from it.
"""
from __future__ import annotations

import copy
import random

import torch

from .env import BNAME, GROUND, ROCK, TREE, WALL, Fort

R_DEFAULT = 16


def hexd(a, b):
    dq, dr = a[0] - b[0], a[1] - b[1]
    return (abs(dq) + abs(dr) + abs(dq + dr)) // 2


def cells(R=R_DEFAULT):
    return [(q, r) for q in range(-R, R + 1) for r in range(-R, R + 1) if hexd((q, r), (0, 0)) <= R]


def xof(c):
    return c[0] + c[1] / 2.0


def default_world():
    """R = 16 (817 hexes; was R = 8, 217 hexes, which jammed). Player base in the west: hall, granary and
    two huts 3 hexes apart, a palisade 6 hexes east of the hall with a 3-hex gate, woods north-west and
    south-west of the base. Enemy camp in the east: a hall and three tents. Two more woods in the middle,
    a few rocks, wide open lanes between everything."""
    H, G, U, T = BNAME["hall"], BNAME["granary"], BNAME["hut"], BNAME["tent"]
    woods = [(-13, -1), (-14, 0), (-12, -2), (-13, -2), (-11, -3), (-12, -3), (-14, -1), (-15, 1),   # NW of base
             (-9, 10), (-10, 11), (-8, 10), (-9, 11), (-10, 12), (-8, 11),                         # SW of base
             (0, -10), (1, -11), (-1, -9), (0, -9), (2, -11),                                       # middle north
             (1, 9), (0, 10), (2, 9), (-1, 11)]                                                     # middle south
    return {
        "rock": [[2, 0], [6, -8], [4, 6], [10, 4], [-4, -6], [-3, 8], [8, -2]],
        "wall": [[-6, 0], [-6, 1], [-6, 2], [-6, 6], [-6, 7], [-6, 8]],
        "tree": [[q, r, 20.0] for q, r in woods],
        "buildings": [[-12, 4, H, 0], [-13, 7, G, 0], [-10, 1, U, 0], [-15, 5, U, 0],
                      [14, -4, H, 1], [12, -4, T, 1], [13, -1, T, 1], [11, -6, T, 1]],
    }


def reflect(lay):
    """Point reflection (q, r) -> (-q, -r): the map seen from the other side."""
    out = copy.deepcopy(lay)
    for k in ("rock", "wall"):
        out[k] = [[-q, -r] for q, r in lay[k]]
    out["tree"] = [[-q, -r, w] for q, r, w in lay["tree"]]
    out["buildings"] = [[-q, -r, k, t] for q, r, k, t in lay["buildings"]]
    return out


def occupied(lay):
    s = {(q, r) for q, r in lay["rock"]} | {(q, r) for q, r in lay["wall"]}
    s |= {(q, r) for q, r, _ in lay["tree"]} | {(q, r) for q, r, _, _ in lay["buildings"]}
    return s


def free_near(lay, c, rmin, rmax, rng, R=R_DEFAULT):
    occ = occupied(lay)
    opts = [x for x in cells(R) if rmin <= hexd(x, c) <= rmax and x not in occ]
    return rng.choice(opts) if opts else None


def tweak(lay, rng: random.Random, team=0, R=R_DEFAULT):
    """Small changes to a base: maybe drop a non-hall building, move a building, move some wall
    hexes, thin or add trees, add rocks."""
    out = copy.deepcopy(lay)
    own = [b for b in out["buildings"] if b[3] == team and b[2] != BNAME["hall"]]
    if own and rng.random() < 0.4:
        out["buildings"].remove(rng.choice(own))
    sc = max(1, R // 8)
    own = [b for b in out["buildings"] if b[3] == team]
    if own and rng.random() < 0.5:
        b = rng.choice(own)
        c = free_near(out, (b[0], b[1]), 1, 2 * sc, rng, R)
        if c:
            b[0], b[1] = c
    for _ in range(rng.randint(0, 3)):
        if out["wall"] and rng.random() < 0.7:
            w = rng.choice(out["wall"])
            c = free_near(out, tuple(w), 1, 2 * sc, rng, R)
            if c:
                w[0], w[1] = c
    rng.shuffle(out["tree"])
    out["tree"] = out["tree"][: int(len(out["tree"]) * rng.uniform(0.6, 1.0))]
    for _ in range(rng.randint(0, 3 * sc)):
        c = free_near(out, (0, 0), 0, R, rng, R)
        if c:
            out["rock"].append(list(c))
    return out


def random_base(rng: random.Random, team=0, kinds=None, R=R_DEFAULT):
    """A fresh random layout: a base of `kinds` buildings for `team` in the west, rocks, a short wall,
    clumps of trees."""
    kinds = kinds or [BNAME["hall"], BNAME["granary"], BNAME["hut"], BNAME["hut"]]
    lay = {"rock": [], "wall": [], "tree": [], "buildings": []}
    west = [c for c in cells(R) if xof(c) <= -R / 2 and hexd(c, (0, 0)) <= R - 1]
    centre = rng.choice(west)
    sc = max(1, R // 8)
    lay["buildings"].append([centre[0], centre[1], kinds[0], team])
    for k in kinds[1:]:
        if rng.random() < 0.15 and k != kinds[0]:
            continue
        c = free_near(lay, centre, 2, 3 * sc, rng, R)
        if c:
            lay["buildings"].append([c[0], c[1], k, team])
    for _ in range(rng.randint(0, 2)):  # short wall segments
        c = free_near(lay, centre, 3 * sc, 4 * sc, rng, R)
        if not c:
            continue
        dq, dr = rng.choice([(1, 0), (0, 1), (1, -1)])
        for i in range(rng.randint(2, 3)):
            w = (c[0] + i * dq, c[1] + i * dr)
            if hexd(w, (0, 0)) <= R and w not in occupied(lay):
                lay["wall"].append(list(w))
    for _ in range(rng.randint(4 * sc, 9 * sc)):
        c = free_near(lay, (0, 0), 0, R, rng, R)
        if c:
            lay["rock"].append(list(c))
    for _ in range(rng.randint(sc, 3 * sc)):  # tree clumps
        c = free_near(lay, (0, 0), 0, R, rng, R)
        if not c:
            continue
        for _ in range(rng.randint(3, 6)):
            t = free_near(lay, c, 0, 2, rng, R)
            if t:
                lay["tree"].append([t[0], t[1], 20.0])
    return lay


def split(world, team):
    """The part of a world that belongs to one side: all terrain + that team's buildings."""
    out = copy.deepcopy(world)
    out["buildings"] = [b for b in out["buildings"] if b[3] == team]
    return out


def as_target(base, team_from=0):
    """A base turned into an attack target: its buildings become team 1, seen from the east."""
    out = reflect(base)
    out["buildings"] = [[q, r, k, 1] for q, r, k, t in out["buildings"] if t == team_from]
    return out


def tensorize(layouts, env: Fort):
    """List of layouts -> terrain [P, n], wood [P, n], bpos/bkind/bteam [P, NB] (CPU tensors)."""
    P, n, NB = len(layouts), env.n, env.NB
    terrain = torch.zeros(P, n, dtype=torch.long)
    wood = torch.zeros(P, n)
    bpos = torch.full((P, NB), env.cell(0, 0), dtype=torch.long)
    bkind = torch.zeros(P, NB, dtype=torch.long)
    bteam = torch.zeros(P, NB, dtype=torch.long)
    for i, lay in enumerate(layouts):
        for q, r in lay["rock"]:
            terrain[i, env.cell(q, r)] = ROCK
        for q, r in lay["wall"]:
            terrain[i, env.cell(q, r)] = WALL
        for q, r, w in lay["tree"]:
            terrain[i, env.cell(q, r)] = TREE
            wood[i, env.cell(q, r)] = w
        for k, (q, r, kind, team) in enumerate(lay["buildings"][:NB]):
            c = env.cell(q, r)
            terrain[i, c] = GROUND
            bpos[i, k], bkind[i, k], bteam[i, k] = c, kind, team
    return dict(terrain=terrain, wood=wood, bpos=bpos, bkind=bkind, bteam=bteam)
