"""Evaluate one trained run of the base-signals experiment and test whether the signals are used.

  .venv/bin/python -u experiments/2026-12-02-gather-base-signals/analyze.py results/<run>_s<seed> [...]

Per run directory, writes <run_dir>/signals.json:
  tune      bank of the run's own workers under buy-to-N (N = 2..9) on 256 tuning maps (seed 555),
            with the trained base still setting the dials when there are any; best N picked here
  heldout   on 1024 held-out maps (seed 777): the trained base ("ppo/ppo") and the best buy-to-N
  ablate    the trained base and workers with what the workers READ changed (the base sees the truth):
            post=zero / post=shuffle (posted numbers set to 0 / taken from another map at the same turn),
            dials=zero / dials=shuffle, both shuffled, and every dial held at a fixed setting all game
  dials     what the dials do in the unablated held-out games: setting shares, how often they change,
            profile over the game, correlation with the game state, worker behaviour at each setting
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hexgather.env import DIAL_LEVELS, EnvConfig, HexGather  # noqa: E402
from hexgather.evaluate import load_base, load_policy, run  # noqa: E402

KEYS = ("bank", "delivered", "workers", "stripped_frac", "stock_frac")


def short(r: dict) -> dict:
    out = {k: r[k]["mean"] for k in KEYS}
    out["stripped_q"] = r["stripped_frac_by_quarter"]
    out["workers_q"] = r["workers_by_quarter"]
    out["gather_res_mean"] = r["gather_res_mean"]
    out["empties_frac"] = r["gather_empties_frac"]
    return out


def corr(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.double().flatten(), y.double().flatten()
    x, y = x - x.mean(), y - y.mean()
    d = (x.norm() * y.norm()).item()
    return round((x @ y).item() / d, 3) if d > 0 else 0.0


def dial_analysis(tr: list[dict], env: HexGather, T: int) -> dict:
    """tr: one dict of per-env tensors per turn (evaluate.run trace)."""
    st = {k: torch.stack([d[k] for d in tr]).cpu() for k in tr[0]}  # [T, B, ...]
    dl, po = st["dials"], st["posted"]                                # [T, B, nd], [T, B, 5]
    nd = dl.shape[-1]
    tt = torch.arange(T, dtype=torch.float64)[:, None].expand(T, dl.shape[1]) / T
    cap = (env.cap_total.cpu() / 1000.0)[None].expand(T, -1)
    state = dict(time=tt, minerals_share=po[..., 2], stripped_share=po[..., 3], regrowth_share=po[..., 4],
                 workers=st["workers"], bank_in_workers=po[..., 0] * 4.0, map_capacity=cap)
    lv = torch.tensor(DIAL_LEVELS)
    out = {}
    low_share = st["low"] / st["n_g"].clamp(min=1)
    for k in range(nd):
        d = dl[..., k]
        idx = (d[..., None] - lv).abs().argmin(-1)
        every = 16
        dec = d[1::every]  # the value read right after each decision
        changed = (dec[1:] != dec[:-1]).double().mean().item()
        per_env_mean = d.double().mean(0)
        o = dict(
            share_at_level={str(v): round((idx == i).double().mean().item(), 3) for i, v in enumerate(DIAL_LEVELS)},
            mean=round(d.double().mean().item(), 3),
            changes_per_decision=round(changed, 3),
            mean_by_eighth=[round(x, 3) for x in d.double().view(8, T // 8, -1).mean((1, 2)).tolist()],
            corr_with={n: corr(d, v) for n, v in state.items()},
            game_mean_corr_with_capacity=corr(per_env_mean, env.cap_total.cpu()),
            between_map_sd_of_game_mean=round(per_env_mean.std().item(), 3),
            behaviour_at_level={},
        )
        for i, v in enumerate(DIAL_LEVELS):
            m = idx == i
            if m.sum() < 100:
                continue
            o["behaviour_at_level"][str(v)] = dict(
                turns=int(m.sum()),
                picking=round(st["gather"][m].double().mean().item(), 3),
                picks_below_half=round((st["low"][m].sum() / st["n_g"][m].sum().clamp(min=1)).item(), 3),
                on_base=round(st["home"][m].double().mean().item(), 3),
                idle=round(st["idle"][m].double().mean().item(), 3),
                # the same behaviour inside each quarter of the game (time is a confounder)
                picks_below_half_by_quarter=[
                    round((st["low"][q * T // 4:(q + 1) * T // 4][m[q * T // 4:(q + 1) * T // 4]].sum()
                           / st["n_g"][q * T // 4:(q + 1) * T // 4][m[q * T // 4:(q + 1) * T // 4]].sum().clamp(min=1)).item(), 3)
                    for q in range(4)],
            )
        out[f"dial{k + 1}"] = o
    if nd == 2:
        out["corr_dial1_dial2"] = corr(dl[..., 0], dl[..., 1])
    out["overall"] = dict(picks_below_half=round((st["low"].sum() / st["n_g"].sum()).item(), 3),
                          picking=round(st["gather"].double().mean().item(), 3))
    del low_share
    return out


def analyze(run_dir: Path, fixed_combos: bool = True) -> dict:
    dev = torch.device("cuda")
    net, ck = load_policy(run_dir / "policy.pt", dev)
    bnet = load_base(run_dir, dev)
    ecfg = EnvConfig.from_dict(ck["env"])
    nd = ecfg.n_dials
    out = dict(run=run_dir.name, post_state=ecfg.post_state, n_dials=nd, reward_mode=ecfg.reward_mode)
    # 1. tune buy-to-N for these workers on the tuning maps
    env = HexGather(ecfg, 256, dev)
    maps = env.generate(555)
    tune = {}
    for N in range(2, 10):
        tune[N] = run(env, maps, f"ppo/rule:{N}:0", net, seed=555, bnet=bnet)["bank"]["mean"]
    nbest = max(tune, key=tune.get)
    out["tune"] = dict(bank_by_N={str(k): round(v, 1) for k, v in tune.items()}, best_N=nbest)
    print(run_dir.name, "tune", out["tune"], flush=True)
    # 2. held-out maps
    env = HexGather(ecfg, 1024, dev)
    maps = env.generate(777)
    tr = []
    ho = {"ppo/ppo": short(run(env, maps, "ppo/ppo", net, seed=777, bnet=bnet, trace=tr))}
    # same maps, different action sampling: the noise floor for the ablation drops below
    ho["ppo/ppo resampled"] = short(run(env, maps, "ppo/ppo", net, seed=4242, bnet=bnet))
    ho[f"ppo/rule:{nbest}:0"] = short(run(env, maps, f"ppo/rule:{nbest}:0", net, seed=777, bnet=bnet))
    if nbest != 4:
        ho["ppo/rule:4:0"] = short(run(env, maps, "ppo/rule:4:0", net, seed=777, bnet=bnet))
    out["heldout"] = ho
    print(run_dir.name, "heldout", json.dumps({k: round(v["bank"], 1) for k, v in ho.items()}), flush=True)
    # 3. ablations of what the workers read
    abl = {}
    settings = []
    if ecfg.post_state:
        settings += [dict(post="zero"), dict(post="shuffle")]
    if nd:
        settings += [dict(dials="zero"), dict(dials="shuffle")]
        if fixed_combos:
            settings += [dict(dials="fixed:" + ",".join(map(str, c))) for c in itertools.product(range(3), repeat=nd)]
    if ecfg.post_state and nd:
        settings += [dict(post="shuffle", dials="shuffle")]
    for a in settings:
        name = " ".join(f"{k}={v}" for k, v in a.items())
        abl[name] = short(run(env, maps, "ppo/ppo", net, seed=777, bnet=bnet, ablate=a))
        abl[name]["bank_drop"] = round(ho["ppo/ppo"]["bank"] - abl[name]["bank"], 1)
        print(run_dir.name, "ablate", name, abl[name]["bank"], "stripped", round(abl[name]["stripped_frac"], 3), flush=True)
    out["ablate"] = abl
    # 4. what the dials do
    out["trace"] = dial_analysis(tr, env, ecfg.T) if nd else dial_analysis(tr, env, ecfg.T)["overall"]
    (run_dir / "signals.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]:
        p = Path(d)
        if not p.is_absolute():
            p = Path(__file__).parent / p
        analyze(p)
