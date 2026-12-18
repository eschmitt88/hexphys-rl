"""Checks for the Fort game (CPU, ~1 min): menu validation, drills, the live game, layout export.

  .venv/bin/python tests/fort_check.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hexgather.fort.drills import Drill, Scripted  # noqa: E402
from hexgather.fort.env import WARRIOR  # noqa: E402
from hexgather.fort.game import Game  # noqa: E402
from hexgather.fort.train import validate  # noqa: E402
from hexgather.fort.world import default_world, reflect  # noqa: E402


def check_validate():
    w, prio, notes = validate({"weights": {"in_area": 9, "fly": 1}, "objective": 0, "priority": {"granary": 10, "moat": 2}}, "guard")
    assert w == {"in_area": 3.0, "objective": 1.0}, w      # objective can't drop below 1
    assert prio == {"granary": 4.0}, prio
    assert len(notes) >= 4


def run(obj, learner, n=128):
    d = Drill(obj, n, "cpu", default_world(), [Scripted("raider"), Scripted("dummy")] if obj == "guard" else [Scripted("dummy")], pool=48)
    d.reset(3)
    while d.t < d.T:
        a = Scripted("dummy").act(d.env, d._obs, slice(0, 3)) if learner else torch.zeros(n, 3, dtype=torch.long)
        _, c, m, _ = d.step(a)
        assert (c[~m] == 0).all()
    return d.outcome()


def check_drills():
    g_d, g_0 = run("guard", True), run("guard", False)
    assert g_d["success"].mean() > g_0["success"].mean(), "dummy guards should beat no guards"
    a_d, a_0 = run("attack", True), run("attack", False)
    assert float(a_0["success"].mean()) == 0.0 and float(a_d["success"].mean()) > 0.05


def check_game():
    g = Game(seed=1)
    e = g.env
    assert e.obs_dim == Drill("guard", 2, "cpu", default_world(), [Scripted("dummy")], pool=6).obs_dim
    ws = [u["id"] for u in g.state()["units"] if u["team"] == 0 and u["kind"] == "warrior"]
    assert g.cmd({"type": "order", "ids": ws, "verb": "attack", "q": 13, "r": -4, "rad": 4}) == "ok"
    for _ in range(150):
        g.step()
    lay = g.export_layout()
    assert any(b[3] == 0 for b in lay["buildings"]) or g.status == "lost"
    assert reflect(reflect(lay)) == lay
    st = g.state()
    assert {"units", "buildings", "terrain", "log"} <= set(st)


if __name__ == "__main__":
    check_validate()
    check_drills()
    check_game()
    print("fort checks passed")
