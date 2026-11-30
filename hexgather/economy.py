"""Rung 3 scripted base rules (buy a worker or bank) and a tuning sweep.

A base rule maps the env state to buy[B] (bool). Paired with a scripted
gatherer (baselines.greedy_actions 'careful' or 'strip') it is a full
scripted player.
  never        never buys
  asap         buys whenever it can afford one and a slot is free
  rule:N:L     buys until N workers are alive, never in the last L turns
  two:A:B:L    buys until A are alive, then tops up to B in the last L turns

  uv run python -u -m hexgather.economy --T 256 --cost 50 --cap 16 --start 2
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace

import torch

from .baselines import greedy_actions
from .env import EnvConfig, HexGather


def base_rule(env: HexGather, rule: str):
    B = env.B
    if rule == "never":
        return torch.zeros(B, dtype=torch.bool, device=env.device)
    if rule == "asap":
        return torch.ones(B, dtype=torch.bool, device=env.device)
    n = env.alive.sum(1)
    if rule.startswith("two:"):  # two:N1:N2:L  buy to N1, then top up to N2 in the last L turns
        _, N1, N2, L = rule.split(":")
        late = env.cfg.T - env.t <= int(L)
        return n < (int(N2) if late else int(N1))
    _, N, L = rule.split(":")
    return (n < int(N)) & (env.cfg.T - env.t > int(L))


def play(env: HexGather, maps, gatherer: str, rule: str):
    env.load(maps)
    done = False
    while not done:
        a = greedy_actions(env, gatherer)
        _, _, done = env.step(a, base_rule(env, rule))
    return {k: v.float().mean().item() for k, v in env.end_stats().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--cost", type=float, default=50)
    ap.add_argument("--cap", type=int, default=16)
    ap.add_argument("--start", type=int, default=2)
    ap.add_argument("--maps", type=int, default=512)
    ap.add_argument("--seed", type=int, default=555)  # tuning seeds, disjoint from eval (777) and training
    ap.add_argument("--fixed", action="store_true", help="fixed worker counts, no buying (delivered vs n)")
    ap.add_argument("--rules", default="never,asap")
    a = ap.parse_args()
    cfg = EnvConfig(R=10, obs_k=4, T=a.T, n_workers=a.cap, n_start=a.start, worker_cost=a.cost)
    env = HexGather(cfg, a.maps, "cuda")
    maps = env.generate(a.seed)
    if a.fixed:
        for n in [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24]:
            e = HexGather(replace(cfg, n_workers=n, n_start=n, worker_cost=0.0), a.maps, "cuda")
            for g in ["careful", "strip"]:
                r = play(e, maps, g, "never")
                print(json.dumps(dict(T=a.T, n=n, g=g, **{k: round(v, 2) for k, v in r.items()})), flush=True)
        return
    for g in ["careful", "strip"]:
        for rule in a.rules.split(","):
            r = play(env, maps, g, rule)
            print(json.dumps(dict(T=a.T, cost=a.cost, cap=a.cap, start=a.start, g=g, rule=rule,
                                  **{k: round(v, 2) for k, v in r.items()})), flush=True)


if __name__ == "__main__":
    main()
