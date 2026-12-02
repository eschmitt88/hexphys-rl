"""Rung 3b tuning: the final-bank-versus-N curve for one economy setup.

For each setup (map + worker cost + cap) and each gatherer, play every map
under every "buy to N" rule at once (one env per (rule, map) pair) and report
the mean final bank per N. N=1 is never-buy (the game starts with 1 worker),
N=cap is buy-as-soon-as-affordable.

  uv run python -u -m hexgather.tune --setups 'cost=20' 'cost=20,bmin=0.4,bmax=0.7' \
      --gatherers careful,strip,ppo:experiments/.../policy.pt --out curves.jsonl

Prints one JSON line per (setup, gatherer): the curve, the best N, and the
"decision matters" gaps: (best - never) / best and (best - ASAP) / best.
Tuning maps use seed 555, disjoint from eval (777/778) and training.
Keys: R blur bmin bmax cost cap T growth spread kmax start (EnvConfig fields in KEYS).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace

import torch

from .baselines import greedy_actions
from .env import EnvConfig, HexGather

# map keys are the fertility field's (ADR 0008): blur passes, per-map barren share range, peak capacity
KEYS = {"R": ("R", int), "blur": ("fert_blur", int), "bmin": ("barren_min", float), "bmax": ("barren_max", float),
        "cost": ("worker_cost", float), "cap": ("n_workers", int), "T": ("T", int), "growth": ("growth", float),
        "spread": ("seed_rate", float), "kmax": ("kmax", float), "start": ("n_start", int)}


def parse_setup(s: str, base: EnvConfig) -> EnvConfig:
    kw = {}
    for part in s.split(","):
        k, v = part.split("=")
        name, typ = KEYS[k]
        kw[name] = typ(v)
    return replace(base, **kw)


def tile_maps(maps: dict, reps: int) -> dict:
    return {k: v.repeat(reps, *([1] * (v.dim() - 1))) for k, v in maps.items()}


def load_gatherer(spec: str, dev):
    if not spec.startswith("ppo:"):
        return spec, None
    from .evaluate import load_policy
    net, _ = load_policy(spec[4:], dev)
    return "ppo", net


@torch.no_grad()
def curve(cfg: EnvConfig, Ns: list[int], n_maps: int, seed: int, gatherer: str, net=None):
    dev = torch.device("cuda")
    env = HexGather(cfg, n_maps, dev)
    maps = env.generate(seed)
    env = HexGather(cfg, n_maps * len(Ns), dev)
    env.load(tile_maps(maps, len(Ns)))
    target = torch.tensor(Ns, device=dev).repeat_interleave(n_maps)  # env b plays rule Ns[b // n_maps]
    gen = torch.Generator(device=dev).manual_seed(seed)
    B, W = env.B, cfg.n_workers
    obs = env.obs()
    peak_stripped = torch.zeros(B, device=dev)  # the largest share of mineral hexes stripped at once
    first_buy = torch.full((B,), -1.0, device=dev)
    done = False
    while not done:
        if gatherer == "ppo":
            logits, _ = net(obs.view(B * W, -1))
            a = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).squeeze(-1).view(B, W)
        else:
            a = greedy_actions(env, gatherer)
        buy = env.alive.sum(1) < target
        obs, _, done = env.step(a, buy)
        first_buy = torch.where(env.last_buy & (first_buy < 0), torch.full_like(first_buy, env.t), first_buy)
        if env.t % 32 == 0:
            peak_stripped = torch.maximum(peak_stripped, env.stripped_frac())
    s = env.end_stats()
    out = []
    for i, N in enumerate(Ns):
        sl = slice(i * n_maps, (i + 1) * n_maps)
        bank = s["bank"][sl]
        out.append(dict(N=N, bank=round(bank.mean().item(), 1), se=round((bank.std() / n_maps ** 0.5).item(), 1),
                        delivered=round(s["delivered"][sl].mean().item(), 1),
                        workers=round(s["workers"][sl].mean().item(), 2),
                        stock=round(s["stock_frac"][sl].mean().item(), 3),
                        stripped=round(s["stripped_frac"][sl].mean().item(), 3),
                        first_buy=round(first_buy[sl][first_buy[sl] >= 0].mean().item(), 1) if N > 1 else None,
                        peak_stripped=round(peak_stripped[sl].mean().item(), 3)))
    return out


def summarize(rows):
    best = max(rows, key=lambda r: r["bank"])
    never, asap = rows[0], rows[-1]
    return dict(best_N=best["N"], best=best["bank"], never=never["bank"], asap=asap["bank"],
                gap_never=round((best["bank"] - never["bank"]) / best["bank"], 3),
                gap_asap=round((best["bank"] - asap["bank"]) / best["bank"], 3),
                first_buy=asap["first_buy"], best_stripped=best["stripped"], asap_stripped=asap["stripped"],
                # how sharp the peak is: the bank one step either side of best, relative to best
                within5pct=[r["N"] for r in rows if r["bank"] >= 0.95 * best["bank"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setups", nargs="+", required=True)
    ap.add_argument("--gatherers", default="careful,strip")
    ap.add_argument("--Ns", default="1,2,3,4,5,6,7,8,10,12,14,16,20,24,32")
    ap.add_argument("--maps", type=int, default=256)
    ap.add_argument("--seed", type=int, default=555)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda")
    base = EnvConfig(R=10, obs_k=4, T=1024, n_workers=32, n_start=1, worker_cost=20.0)
    gath = [load_gatherer(g, dev) for g in a.gatherers.split(",")]
    fh = open(a.out, "a") if a.out else None
    for s in a.setups:
        cfg = parse_setup(s, base)
        Ns = [n for n in map(int, a.Ns.split(",")) if n < cfg.n_workers] + [cfg.n_workers]
        for (g, net), gspec in zip(gath, a.gatherers.split(",")):
            rows = curve(cfg, Ns, a.maps, a.seed, g, net)
            rec = dict(setup=s, gatherer="trained" if g == "ppo" else g, **summarize(rows),
                       curve={r["N"]: r["bank"] for r in rows}, rows=rows)
            print(json.dumps({k: v for k, v in rec.items() if k != "rows"}), flush=True)
            if fh:
                fh.write(json.dumps(rec) + "\n"); fh.flush()


if __name__ == "__main__":
    main()
