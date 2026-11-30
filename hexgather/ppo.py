"""Small clean PPO for HexGather (parameter-shared across worker slots).

  uv run python -u -m hexgather.ppo --config experiments/<exp>/config.yaml

Every worker is one agent; all agents share one actor-critic MLP on the
egocentric observation. Episodes are synchronized (all envs share T), so a
rollout boundary never splits a step and the time-limit is a true terminal
(time-left is in the observation).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from .env import N_ACTIONS, EnvConfig, HexGather


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 256):
        super().__init__()

        def layer(i, o, std=math.sqrt(2)):
            l = nn.Linear(i, o)
            nn.init.orthogonal_(l.weight, std)
            nn.init.zeros_(l.bias)
            return l

        self.pi = nn.Sequential(layer(obs_dim, hidden), nn.ReLU(), layer(hidden, hidden), nn.ReLU(),
                                layer(hidden, N_ACTIONS, 0.01))
        self.v = nn.Sequential(layer(obs_dim, hidden), nn.ReLU(), layer(hidden, hidden), nn.ReLU(),
                               layer(hidden, 1, 1.0))

    def forward(self, x):
        return self.pi(x), self.v(x).squeeze(-1)


def train(cfg: dict, out_dir: Path, log=print):
    torch.manual_seed(cfg["seed"])
    dev = torch.device("cuda")
    ecfg = EnvConfig(**cfg.get("env", {}))
    p = cfg["ppo"]
    B, nT = p["n_envs"], p["n_steps"]
    env = HexGather(ecfg, B, dev)
    W = ecfg.n_workers
    N = B * W
    D = env.obs_dim
    net = ActorCritic(D, p["hidden"]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=p["lr"], eps=1e-5)
    total = p["total_steps"]  # agent-steps
    n_updates = max(1, total // (nT * N))
    seed_ctr = 1_000_000 * cfg["seed"]
    obs = env.reset(seed_ctr).view(N, D)
    buf_o = torch.zeros(nT, N, D, device=dev)
    buf_a = torch.zeros(nT, N, dtype=torch.long, device=dev)
    buf_lp = torch.zeros(nT, N, device=dev)
    buf_r = torch.zeros(nT, N, device=dev)
    buf_v = torch.zeros(nT, N, device=dev)
    buf_d = torch.zeros(nT, device=dev)
    history, ep_stats = [], []
    t0 = time.time()
    steps = 0
    for upd in range(n_updates):
        frac = 1.0 - upd / n_updates
        for g in opt.param_groups:
            g["lr"] = p["lr"] * frac
        with torch.no_grad():
            for t in range(nT):
                logits, v = net(obs)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                buf_o[t], buf_a[t], buf_lp[t], buf_v[t] = obs, a, dist.log_prob(a), v
                obs, r, done = env.step(a.view(B, W))
                buf_r[t] = r.view(N)
                buf_d[t] = float(done)
                if done:
                    s = env.end_stats()
                    ep_stats.append({k: v.mean().item() for k, v in s.items()})
                    seed_ctr += 1
                    obs = env.reset(seed_ctr)
                obs = obs.view(N, D)
            _, last_v = net(obs)
            adv = torch.zeros_like(buf_r)
            gae = torch.zeros(N, device=dev)
            for t in reversed(range(nT)):
                nv = last_v if t == nT - 1 else buf_v[t + 1]
                nonterm = 1.0 - buf_d[t]
                delta = buf_r[t] + p["gamma"] * nv * nonterm - buf_v[t]
                gae = delta + p["gamma"] * p["lam"] * nonterm * gae
                adv[t] = gae
            ret = adv + buf_v
        steps += nT * N
        bo, ba, blp = buf_o.view(-1, D), buf_a.view(-1), buf_lp.view(-1)
        badv, bret = adv.view(-1), ret.view(-1)
        mb = bo.shape[0] // p["n_minibatches"]
        for _ in range(p["n_epochs"]):
            perm = torch.randperm(bo.shape[0], device=dev)
            for i in range(p["n_minibatches"]):
                ix = perm[i * mb:(i + 1) * mb]
                logits, v = net(bo[ix])
                dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(ba[ix])
                ratio = (lp - blp[ix]).exp()
                aa = badv[ix]
                aa = (aa - aa.mean()) / (aa.std() + 1e-8)
                pl = -torch.min(ratio * aa, ratio.clamp(1 - p["clip"], 1 + p["clip"]) * aa).mean()
                vl = 0.5 * (v - bret[ix]).pow(2).mean()
                ent = dist.entropy().mean()
                loss = pl + p["vf_coef"] * vl - p["ent_coef"] * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), p["max_grad_norm"])
                opt.step()
        if ep_stats and (upd % p.get("log_every", 5) == 0 or upd == n_updates - 1):
            last = ep_stats[-1]
            row = dict(update=upd, agent_steps=steps, sps=int(steps / (time.time() - t0)),
                       ent=round(ent.item(), 3), vloss=round(vl.item(), 4),
                       **{k: round(v, 3) for k, v in last.items()})
            history.append(row)
            log(json.dumps(row))
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "obs_dim": D, "hidden": p["hidden"], "env": ecfg.to_dict()},
               out_dir / "policy.pt")
    (out_dir / "train_curve.json").write_text(json.dumps(history))
    return net, history, time.time() - t0


def deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = deep_merge(out.get(k, {}), v) if isinstance(v, dict) else v
    return out


def load_config(path, run: str | None = None) -> dict:
    """config.yaml, optionally with one entry of its `runs:` block merged on top."""
    cfg = yaml.safe_load(open(path))
    runs = cfg.pop("runs", {}) or {}
    if run:
        cfg = deep_merge(cfg, runs[run])
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None, help="name of an entry under runs: in the config")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config, a.run)
    out = Path(a.out or Path(a.config).parent / "results" / (a.run or ""))
    _, hist, secs = train(cfg, out)
    print(f"done in {secs:.0f}s, final {hist[-1] if hist else None}")


if __name__ == "__main__":
    main()
