"""Checks for the text-units prototype (menu validation, arena rules, menu counts). CPU, a few seconds.

  .venv/bin/python tests/units_check.py
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hexgather import menu as M  # noqa: E402
from hexgather.arena import FIGHT_COUNTS, Arena, ArenaConfig  # noqa: E402
from hexgather.units import GATHER_COUNTS, TrainingHouse  # noqa: E402


def check_menu():
    w, notes = M.validate({"delivered": 9, "Depletion": "-1.5", "fly": 2, "idle": float("nan")}, "gatherer")
    assert w == {"delivered": 3.0, "depletion": -1.5}, w
    assert any("fly" in n for n in notes) and any("clamped" in n for n in notes)
    w, notes = M.validate({k: 3 for k in M.FIGHT_MENU}, "fighter")
    assert abs(sum(abs(x) for x in w.values()) - M.L1_MAX) < 0.05, w
    for bad in ({}, {"delivered": 0}, {"kills": 1}):
        try:
            M.validate(bad, "gatherer")
            raise AssertionError(f"accepted {bad}")
        except M.MenuError:
            pass
    assert M.parse_weights("delivered=1, walked:-0.5") == {"delivered": "1", "walked": "-0.5"}
    assert len(M.vector({"delivered": 2}, "gatherer")) == len(GATHER_COUNTS)


def check_arena():
    torch.manual_seed(0)
    ar = Arena(ArenaConfig(), 64, "cpu")
    ar.reset(3)
    dealt = taken = 0.0
    stacked = 0
    while ar.t < ar.cfg.T:
        a = torch.randint(0, 9, (ar.B, ar.U))
        _, c, m, d = ar.step(a)
        dealt += float(c[..., FIGHT_COUNTS.index("damage_dealt")].sum())
        taken += float(c[..., FIGHT_COUNTS.index("damage_taken")].sum())
        assert (c[~m] == 0).all(), "inactive units must count nothing"
        for b in range(ar.B):  # no two live units on one hex (chains longer than 4 could break this; count them)
            p = ar.pos[b][ar.alive[b]]
            stacked += len(p) - len(set(p.tolist()))
        assert ar.free.gather(1, ar.pos).all(), "a unit stands on a rock or off the map"
    assert math.isclose(dealt, taken, rel_tol=1e-6), (dealt, taken)
    assert stacked == 0, f"{stacked} stacked units"
    # a melee hit: put a team-0 unit next to a team-1 unit
    ar = Arena(ArenaConfig(n_a=1, n_b=1, rock_frac=0.0), 1, "cpu")
    ar.reset(0)
    S = ar.S
    c0 = (ar.cfg.R + ar.P) * S + (ar.cfg.R + ar.P)  # map centre
    ar.pos = torch.tensor([[c0, c0 + 1]])          # (0,0) and (0,1): adjacent
    _, c, _, _ = ar.step(torch.tensor([[7, 0]]))
    assert float(ar.hp[0, 1]) == ar.cfg.hp - ar.cfg.melee_dmg and float(c[0, 0, 0]) == ar.cfg.melee_dmg
    _, c, _, _ = ar.step(torch.tensor([[0, 8]]))
    assert float(ar.hp[0, 0]) == ar.cfg.hp - ar.cfg.shoot_dmg
    # scripted bots all run
    ar = Arena(ArenaConfig(), 8, "cpu")
    ar.reset(1)
    for k in ("dummy", "rusher", "kiter", "turret"):
        assert ar.scripted(k).shape == (8, 6)


def check_house():
    h = TrainingHouse(4, "cpu")
    h.reset(5)
    tot = torch.zeros(len(GATHER_COUNTS))
    while h.t < h.T:
        _, c, _, _ = h.step(torch.randint(0, 9, (4, 4)))
        tot += c.sum((0, 1))
    assert math.isclose(float(tot[0]), float(h.env.delivered.sum()), rel_tol=1e-4), "delivered count != env"
    assert float(tot[1]) >= float(tot[0]) - 1e-3, "delivered more than gathered"


if __name__ == "__main__":
    check_menu()
    check_arena()
    check_house()
    print("units checks passed")
