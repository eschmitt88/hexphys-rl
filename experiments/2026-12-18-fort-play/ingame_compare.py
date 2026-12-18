"""Trained vs dummy in the actual game (headless, CPU), not just in drills.

  .venv/bin/python -u experiments/2026-12-18-fort-play/ingame_compare.py defend <brain> [<brain> ...] [--games 12] [--ticks 600]
  .venv/bin/python -u experiments/2026-12-18-fort-play/ingame_compare.py assault <brain> [<brain> ...] [--games 12]

defend: a fixed scripted player: keeps 2 workers, spends the rest on warriors; every warrior gets
  `brain` and the same hand order, guard the hall with radius 6. Raids come as in the game (enemy
  trained attackers from wave 4). Reports per game: survived?, end tick, building value lost, raids held
  (a raid that ended with no building value lost), raiders killed, warriors lost.
assault: raids off; 6 warriors with `brain` get an attack order on the enemy camp (radius 5) at
  tick 0. Reports: camp razed (all enemy buildings) and by when, value razed, warriors lost.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hexgather.fort.env import WARRIOR, WORKER  # noqa: E402
from hexgather.fort.game import Game  # noqa: E402


def warriors(g, team=0):
    e = g.env
    return [i for i in range(e.U) if bool(e.ualive[0, i]) and int(e.uteam[0, i]) == team and int(e.ukind[0, i]) == WARRIOR]


def defend(brain, seed, ticks):
    g = Game(seed=seed)
    e = g.env
    hall = g.hall(0)
    v0 = g.value(0)
    lost_w = 0
    for _ in range(ticks):
        ws = warriors(g)
        for i in ws:
            g.brain[i] = brain
            g.set_order([i], "guard", hall, 6)
        workers = sum(1 for i in range(e.U) if bool(e.ualive[0, i]) and int(e.uteam[0, i]) == 0 and int(e.ukind[0, i]) == WORKER)
        if workers < 2 and g.bank[0] >= 10:
            g.cmd({"type": "build", "kind": "worker"})
        elif g.bank[0] >= 15:
            g.cmd({"type": "build", "kind": "warrior"})
        before = len(warriors(g))
        g.step()
        lost_w += max(0, before - len(warriors(g)))
        if g.status != "playing":
            break
    killed = sum(1 for m in g.log if "enemy warrior" in m and "died" in m)
    over = [m for m in g.log if "over:" in m]
    held = sum(1 for m in over if "value lost 0." in m)
    return dict(survived=g.status == "playing", end_tick=g.tick, value_lost=v0 - g.value(0), waves=g.wave,
                raids_held=held, raids_over=len(over), enemy_killed=killed, warriors_lost=lost_w)


def assault(brain, seed, ticks=300, n=6):
    g = Game(seed=seed)
    g.next_raid = 10 ** 9
    camp = g.camp_centre()
    for _ in range(n - len(warriors(g))):
        g.spawn(0, WARRIOR, g.hall(0), brain)
    for i in warriors(g):
        g.brain[i] = brain
        g.set_order([i], "attack", camp, 5)
    v1 = g.value(1)
    for t in range(ticks):
        g.step()
        if g.status == "won" or not warriors(g):
            break
    return dict(razed_all=g.status == "won", end_tick=g.tick, value_razed=v1 - g.value(1),
                warriors_left=len(warriors(g)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["defend", "assault"])
    ap.add_argument("brains", nargs="+")
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--ticks", type=int, default=1200)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    out = {}
    for b in a.brains:
        rows = [defend(b, s, a.ticks) if a.mode == "defend" else assault(b, s) for s in range(a.games)]
        agg = {k: round(sum(float(r[k]) for r in rows) / len(rows), 3) for k in rows[0]}
        out[b] = dict(mean=agg, games=rows)
        print(f"{a.mode} {b:<16} " + "  ".join(f"{k} {v}" for k, v in agg.items()), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
