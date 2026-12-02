"""Viewer data maintenance.

  uv run python -m hexgather.viewer_data hex-stats docs/gather-data/*.js

hex-stats: replay every recorded episode in the Python env (CPU, float64, from the
recorded maps and actions, exactly what the browser replays) and write the
map-level measures at the end of the game into each run:
    run.end = {stock: minerals on the map / at the start,
               stripped: share of mineral hexes stripped,      (ADR 0007)
               posted: (buying game) the 5 numbers the base posts to workers, env.posted()}
tests/viewer_check.mjs checks the JS rules reproduce them. It also drops the
per-cell patch ids older recordings carried (`pid`): the viewer no longer has
patches.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .env import EnvConfig, HexGather


def read_js(path: Path):
    txt = path.read_text()
    head, body = txt.split("] = ", 1)
    return head + "] = ", json.loads(body.rstrip().rstrip(";"))


def write_js(path: Path, head: str, data: dict):
    path.write_text(head + json.dumps(data, separators=(",", ":")) + ";\n")


@torch.no_grad()
def replay(cfg: EnvConfig, maps: list[dict], agent: str):
    """Replay one agent's recorded actions on every map at once; return end stats per map."""
    env = HexGather(cfg, len(maps), "cpu")
    B, n, T, W = len(maps), env.S * env.S, cfg.T, cfg.n_workers
    vi = env.valid_idx
    res = torch.zeros(B, n)
    fert = torch.zeros(B, n)
    base = torch.zeros(B, dtype=torch.long)
    off = cfg.R + env.P
    for b, m in enumerate(maps):
        res[b, vi] = torch.tensor(m["res0"])
        fert[b, vi] = torch.tensor(m["fert"])
        base[b] = (m["base"][0] + off) * env.S + (m["base"][1] + off)
    env.load(dict(res=res, fert=fert, base=base))
    # float64 like the browser, so the end measures match it (float32 drifts on near-bare maps)
    for k in ("res", "fert", "carry", "spent", "delivered", "delivered_w", "stock0"):
        setattr(env, k, getattr(env, k).double())
    env.cap_total = env.fert.sum(1)
    env.obs = lambda: None  # replaying recorded actions: no policy, no observations
    acts = torch.zeros(B, W, T, dtype=torch.long)
    buys = torch.zeros(B, T, dtype=torch.bool)
    for b, m in enumerate(maps):
        run = m["runs"][agent]
        a = torch.tensor([int(c) for c in run["actions"]], dtype=torch.long).view(-1, T)
        acts[b, :a.shape[0]] = a
        if "buys" in run:
            buys[b] = torch.tensor([c == "1" for c in run["buys"]])
    econ = cfg.worker_cost > 0
    for t in range(T):
        env.step(acts[:, :, t], buys[:, t] if econ else None)
    s = env.end_stats()
    s["posted"] = env.posted()
    return s


def hex_stats(path: Path):
    head, data = read_js(path)
    cfg = EnvConfig.from_dict(data["cfg"])
    maps = data["maps"]
    worst = 0.0
    for ag in maps[0]["runs"]:
        s = replay(cfg, maps, ag)
        for b, m in enumerate(maps):
            run = m["runs"][ag]
            py = float(s["bank"][b] if cfg.worker_cost > 0 else s["delivered"][b])
            rec = (run["bank"] if "bank" in run else run["delivered"])[-1]
            worst = max(worst, abs(py - rec) / max(1.0, abs(rec), run["delivered"][-1]))
            run["end"] = dict(stock=round(float(s["stock_frac"][b]), 4), stripped=round(float(s["stripped_frac"][b]), 4))
            if cfg.worker_cost > 0:  # A: what the base posts, at the end (docs/gather-sim.js Game.posted())
                run["end"]["posted"] = [round(float(x), 5) for x in s["posted"][b]]
    for m in maps:
        m.pop("pid", None)
    write_js(path, head, data)
    print(f"{path}: {len(maps)} maps x {len(maps[0]['runs'])} agents; replayed score vs record, worst rel err {worst:.1e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["hex-stats"])
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    for f in a.files:
        hex_stats(Path(f))


if __name__ == "__main__":
    main()
