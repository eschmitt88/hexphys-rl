"""Viewer data maintenance.

  uv run python -m hexgather.viewer_data add-pid docs/gather-data/rung1.js [--seed 778]

add-pid: older recordings (rung 1/2) lack the per-cell patch id the viewer
needs to say which patch is dead. Regenerate the same maps from their seed,
check they are identical to the recorded ones, and write `pid` into each map.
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


def add_pid(path: Path, seed: int):
    head, data = read_js(path)
    cfg = EnvConfig(**data["cfg"])
    env = HexGather(cfg, len(data["maps"]), "cpu")
    maps = env.generate(seed)
    vi = env.valid_idx
    for b, m in enumerate(data["maps"]):
        res0 = maps["res"][b, vi]
        assert max(abs(float(x) - y) for x, y in zip(res0, m["res0"])) < 1e-3, f"map {b} differs; wrong seed?"
        m["pid"] = [int(x) for x in maps["patch_id"][b, vi]]
    path.write_text(head.split("\n", 1)[0] + "\n" + head.split("\n", 1)[1]
                    + json.dumps(data, separators=(",", ":")) + ";\n")
    print("added pid to", path, len(data["maps"]), "maps")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["add-pid"])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--seed", type=int, default=778)
    a = ap.parse_args()
    for f in a.files:
        add_pid(Path(f), a.seed)


if __name__ == "__main__":
    main()
