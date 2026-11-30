"""Held-out evaluation of PPO vs random / greedy baselines, plus episode
recording for the browser viewer (docs/gather.html).

  uv run python -u -m hexgather.evaluate --exp experiments/<exp> [--record docs/gather-data/<name>.js]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
import yaml

from .baselines import greedy_actions, random_actions
from .env import A_GATHER, EnvConfig, HexGather
from .ppo import ActorCritic, load_config

AGENTS = ["ppo", "ppo_argmax", "strip", "careful", "random"]
LABELS = {"ppo": "Trained AI", "ppo_argmax": "Trained AI (argmax)", "strip": "Greedy bot",
          "careful": "Careful bot", "random": "Random"}


def load_policy(path, dev):
    ck = torch.load(path, map_location=dev)
    net = ActorCritic(ck["obs_dim"], ck["hidden"]).to(dev)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, ck


def run(env: HexGather, maps, agent: str, net=None, seed=0, record=False):
    gen = torch.Generator(device=env.device).manual_seed(seed)
    obs = env.load(maps)
    B, W = env.B, env.cfg.n_workers
    acts, cum = [], []
    g_n = g_res = g_empty = g_late_n = g_late_empty = 0.0
    done = False
    while not done:
        with torch.no_grad():
            if agent.startswith("ppo"):
                logits, _ = net(obs.view(B * W, -1))
                if agent == "ppo_argmax":
                    a = logits.argmax(-1)
                else:
                    a = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).squeeze(-1)
                a = a.view(B, W)
            elif agent == "random":
                a = random_actions(env, gen)
            else:
                a = greedy_actions(env, agent)
        here = env.res.gather(1, env.pos)
        isg = (a == A_GATHER) & (here > 0)
        empties = isg & (here <= env.cfg.gather_rate + 1e-6)
        g_n += isg.sum().item(); g_res += (here * isg).sum().item(); g_empty += empties.sum().item()
        if env.t >= 0.8 * env.cfg.T:
            g_late_n += isg.sum().item(); g_late_empty += empties.sum().item()
        if record:
            acts.append(a.cpu())
        obs, _, done = env.step(a)
        if record:
            cum.append(env.delivered[:, 0].cpu())
    s = {k: v.float() for k, v in env.end_stats().items()}
    out = {k: dict(mean=round(v.mean().item(), 3), std=round(v.std().item(), 3)) for k, v in s.items()}
    out["gather_res_mean"] = round(g_res / max(g_n, 1), 3)
    out["gather_empties_frac"] = round(g_empty / max(g_n, 1), 3)
    out["gather_empties_frac_last20pct"] = round(g_late_empty / max(g_late_n, 1), 3)
    if record:
        return out, torch.stack(acts, 1), torch.stack(cum, 1)  # [B, T, W], [B, T]
    return out


def evaluate(run_dir: Path, n_maps: int, seed: int, env_over: dict | None = None, tag="base", agents=AGENTS):
    dev = torch.device("cuda")
    net, ck = load_policy(run_dir / "policy.pt", dev)
    ecfg = replace(EnvConfig(**ck["env"]), **(env_over or {}))
    env = HexGather(ecfg, n_maps, dev)
    maps = env.generate(seed)
    res = {}
    for ag in agents:
        res[ag] = run(env, maps, ag, net, seed=seed)
        print(tag, ag, json.dumps(res[ag]), flush=True)
    return res, ecfg


def record(run_dir: Path, out_js: Path, n_maps: int, seed: int, name: str, agents=AGENTS, env_over=None):
    """Write a small JS data file: initial maps + per-agent action streams.
    The viewer re-simulates them with the same rules (checked by tests/viewer_check.mjs)."""
    dev = torch.device("cuda")
    net, ck = load_policy(run_dir / "policy.pt", dev)
    ecfg = replace(EnvConfig(**ck["env"]), **(env_over or {}))
    env = HexGather(ecfg, n_maps, dev)
    maps = env.generate(seed)
    vi = env.valid_idx.cpu()
    cq, cr = env.cq.cpu(), env.cr.cpu()
    data = dict(name=name, cfg=ecfg.to_dict(), labels=LABELS, maps=[])
    runs = {}
    for ag in agents:
        _, acts, cum = run(env, maps, ag, net, seed=seed + 1, record=True)
        runs[ag] = (acts, cum)
    for b in range(n_maps):
        base = int(maps["base"][b])
        m = dict(base=[int(cq[base]), int(cr[base])],
                 res0=[round(float(x), 4) for x in maps["res"][b, vi]],
                 fert=[round(float(x), 4) for x in maps["fert"][b, vi]],
                 runs={})
        for ag in agents:
            acts, cum = runs[ag]
            a = acts[b]  # [T, W]
            m["runs"][ag] = dict(
                actions="".join(str(int(x)) for x in a.T.reshape(-1)),  # worker-major digit string
                delivered=[round(float(x), 3) for x in cum[b]],
            )
        data["maps"].append(m)
    out_js.parent.mkdir(parents=True, exist_ok=True)
    out_js.write_text(f"window.GATHER_DATA = window.GATHER_DATA || {{}};\nwindow.GATHER_DATA[{json.dumps(name)}] = "
                      + json.dumps(data, separators=(",", ":")) + ";\n")
    print("wrote", out_js, out_js.stat().st_size // 1024, "KB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--run", default=None, help="entry under runs: (policy in results/<run>/)")
    ap.add_argument("--record", default=None)
    ap.add_argument("--record-name", default="rung1")
    ap.add_argument("--record-maps", type=int, default=8)
    a = ap.parse_args()
    exp = Path(a.exp)
    cfg = load_config(exp / "config.yaml", a.run)
    run_dir = exp / "results" / (a.run or "")
    ev = cfg.get("eval", {})
    metrics = {}
    for tag, over in ev.get("settings", {"base": {}}).items():
        r, _ = evaluate(run_dir, ev.get("n_maps", 2048), ev.get("seed", 777), over, tag)
        metrics[tag] = r
    mpath = exp / "metrics.json"
    if a.run:
        allm = json.loads(mpath.read_text()) if mpath.exists() else {}
        allm[a.run] = metrics
        metrics = allm
    mpath.write_text(json.dumps(metrics, indent=1))
    if a.record:
        record(run_dir, Path(a.record), a.record_maps, ev.get("seed", 777) + 1, a.record_name)


if __name__ == "__main__":
    main()
