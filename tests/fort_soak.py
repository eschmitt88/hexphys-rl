"""Worker soak test for the Fort game: long games, several workers, warriors criss-crossing the base.

  .venv/bin/python tests/fort_soak.py [--games 3] [--ticks 1500] [--workers 8] [--raids]

Fails if any worker
  - wants to move or work (its plan has a target) but makes no progress (no step, chop or drop) for
    more than MAX_STILL ticks, or
  - holds a load for more than MAX_LOAD ticks.
Workers waiting for trees to regrow are allowed and counted. With --raids, ticks where an enemy is
within 3 hexes of the worker don't count (it may be blocked by, or fleeing from, a fight).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hexgather.env import hex_dist  # noqa: E402
from hexgather.fort.env import WARRIOR, WORKER  # noqa: E402
from hexgather.fort.game import Game  # noqa: E402

MAX_STILL, MAX_LOAD = 15, 150


def soak(seed, ticks, n_workers, raids):
    g = Game(seed=seed)
    e = g.env
    if not raids:
        g.next_raid = 10 ** 9
    g.bank[0] = 500
    for _ in range(n_workers - 2):
        g.cmd({"type": "build", "kind": "worker"})
    for _ in range(4):
        g.cmd({"type": "build", "kind": "warrior"})
    still, load_since = {}, {}
    worst_still, worst_load, waiting, delivered = (0, None), (0, None), 0, 0.0
    spots = [(-12, 4), (-5, 4), (-13, -1), (-9, 9)]
    for t in range(ticks):
        if t % 40 == 0:  # warriors criss-cross the base and the woods: traffic through the workers
            ws = [u["id"] for u in g.state()["units"] if u["team"] == 0 and u["kind"] == "warrior"]
            q, r = spots[(t // 40) % len(spots)]
            g.cmd({"type": "order", "ids": ws, "verb": "guard", "q": q, "r": r, "rad": 1})
        g.step()
        delivered += float((e.dropped[0] * (e.uteam[0] == 0)).sum())
        enemies = [int(e.upos[0, j]) for j in range(e.U) if bool(e.ualive[0, j]) and int(e.uteam[0, j]) == 1]
        for i in range(e.U):
            if not (bool(e.ualive[0, i]) and int(e.ukind[0, i]) == WORKER and int(e.uteam[0, i]) == 0):
                still.pop(i, None)
                load_since.pop(i, None)
                continue
            st = g.ustatus[i]
            if st.startswith("waiting: trees"):
                waiting += 1
            near_enemy = any(int(hex_dist(e.cq[c] - e.cq[e.upos[0, i]], e.cr[c] - e.cr[e.upos[0, i]])) <= 3 for c in enemies)
            stuck = g.still[i] > 0 and not near_enemy
            still[i] = still.get(i, 0) + 1 if stuck else 0
            if still[i] > worst_still[0]:
                worst_still = (still[i], dict(t=t, id=g.uid[i], at=g.qr(int(e.upos[0, i])), status=st))
            if float(e.ucarry[0, i]) > 0:
                load_since.setdefault(i, t)
                if t - load_since[i] > worst_load[0] and not near_enemy:
                    worst_load = (t - load_since[i], dict(t=t, id=g.uid[i], at=g.qr(int(e.upos[0, i])), status=st))
            else:
                load_since.pop(i, None)
        if g.status != "playing":
            break
    ok = worst_still[0] <= MAX_STILL and worst_load[0] <= MAX_LOAD
    print(f"seed {seed}: {g.tick} ticks, {n_workers} workers, delivered {delivered:.0f} wood, worker-ticks waiting for trees "
          f"{waiting}; longest stuck {worst_still[0]} {worst_still[1] or ''}; longest load held {worst_load[0]} "
          f"{worst_load[1] or ''} -> {'ok' if ok else 'FAIL'}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--ticks", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--raids", action="store_true")
    a = ap.parse_args()
    results = [soak(s, a.ticks, a.workers, a.raids) for s in range(a.games)]
    if not all(results):
        sys.exit(1)
    print("worker soak passed")


if __name__ == "__main__":
    main()
