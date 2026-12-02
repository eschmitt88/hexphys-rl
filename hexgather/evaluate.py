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
from .economy import base_rule
from .env import A_GATHER, DIAL_LEVELS, EnvConfig, HexGather
from .ppo import ActorCritic, base_policy, load_config

AGENTS = ["ppo", "ppo_argmax", "strip", "careful", "random"]
LABELS = {"ppo": "Trained AI", "ppo_argmax": "Trained AI (argmax)", "strip": "Greedy bot",
          "careful": "Careful bot", "random": "Random"}


# rung 3: an agent is "<gatherer>/<base>", gatherer in ppo|careful|strip, base in ppo|never|asap|rule:N:L
# RULE = the buy rule tuned for the Careful bot, PRULE = tuned for the trained workers (both on seed-555 maps)
ECON_AGENTS = ["ppo/ppo", "ppo/never", "ppo/asap", "ppo/PRULE", "careful/ppo",
               "careful/never", "careful/asap", "careful/RULE", "strip/never", "strip/asap", "strip/RULE"]


def econ_label(ag: str, T: int = 0) -> str:
    g, b = ag.split("/")
    gl = {"ppo": "Trained workers", "careful": "Careful bot", "strip": "Greedy bot"}[g]
    if b == "ppo":
        bl = "trained base"
    elif b in ("never", "asap"):
        bl = {"never": "never buys", "asap": "buys ASAP"}[b]
    else:
        _, n, l = b.split(":")
        bl = f"buys to {n}" + (f" by turn {T - int(l)}" if int(l) and T else "")
    if ag == "ppo/ppo":
        return "Trained AI"
    return f"{gl}: {bl}"


def load_policy(path, dev):
    ck = torch.load(path, map_location=dev)
    net = ActorCritic(ck["obs_dim"], ck["hidden"], ck.get("n_actions", 9), pi_cut=ck.get("pi_cut")).to(dev)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, ck


def run(env: HexGather, maps, agent: str, net=None, seed=0, record=False, bnet=None, ablate=None, trace=None):
    """ablate: dict(post=real|zero|shuffle, dials=real|zero|shuffle|fixed:<i,j,..>) changes only what the
    workers read (the base still sees the truth and chooses as usual). trace: a list to which per-turn
    tensors are appended (dials, posted numbers, state, worker actions) for the signal analysis."""
    base_every = getattr(bnet, "every", 1)
    nd = env.cfg.n_dials
    gen = torch.Generator(device=env.device).manual_seed(seed)
    obs = env.load(maps)
    ablate = ablate or {}
    env.post_mode = ablate.get("post", "real")
    dmode = ablate.get("dials", "real")
    fixed = None
    if dmode.startswith("fixed:"):  # hold every dial at a given setting for the whole game
        fixed = torch.tensor([int(x) for x in dmode[6:].split(",")], device=env.device).expand(env.B, nd)
        dmode = "real"
    env.dial_mode = dmode
    pg = torch.Generator().manual_seed(seed + 99)
    perm = torch.randperm(env.B, generator=pg)
    perm = torch.where(perm == torch.arange(env.B), torch.roll(perm, 1), perm)  # (near-)derangement
    env.perm = perm.to(env.device)
    if fixed is not None:
        env.dials = torch.tensor(DIAL_LEVELS, device=env.device)[fixed]
        obs = env.obs()
    B, W = env.B, env.cfg.n_workers
    acts, cum, buys, banks, dial_rec, post_rec = [], [], [], [], [], []
    base = None
    if "/" in agent:
        agent, base = agent.split("/")
    T = env.cfg.T
    first_buy = torch.full((B,), -1.0, device=env.device)
    last_buy = torch.full((B,), -1.0, device=env.device)
    buys_q = [0.0] * 4          # purchases per quarter of the game
    workers_q, stock_q, stripped_q = [], [], []  # at the end of each quarter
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
            buy = dials = None
            if bnet is not None and base is not None and (base == "ppo" or nd):
                # the trained base: buys (unless a rule replaces it) and, with B, always sets the dials
                is_dec = env.t % base_every == 0
                ok = env.can_buy() & is_dec
                ba, _, _, _ = base_policy(bnet, env.base_obs(), ok, torch.full_like(ok, is_dec), nd, gen=gen)
                buy = ba[:, 0].bool()
                if nd and is_dec and fixed is None:
                    dials = ba[:, 1:]
            if base is not None and base != "ppo":
                buy = base_rule(env, base)
        a = torch.where(env.alive, a, torch.zeros_like(a))
        here = env.res.gather(1, env.pos)
        isg = (a == A_GATHER) & (here > 0)
        empties = isg & (here <= env.cfg.gather_rate + 1e-6)
        g_n += isg.sum().item(); g_res += (here * isg).sum().item(); g_empty += empties.sum().item()
        if env.t >= 0.8 * env.cfg.T:
            g_late_n += isg.sum().item(); g_late_empty += empties.sum().item()
        if record:
            acts.append(a.cpu())
        t_now = env.t
        if trace is not None:  # per env, this turn: what the workers read and what they did
            K = env.fert.gather(1, env.pos)
            na = env.alive.float().sum(1)
            ng = isg.float().sum(1)
            trace.append(dict(
                dials=env.dials.clone(), posted=env.posted(), workers=na,
                gather=ng / na,                                                      # share of workers picking
                low=((isg & (here < 0.5 * K)).float().sum(1)), n_g=ng,               # picks on a hex below K/2
                home=((env.pos == env.base[:, :1]) & env.alive).float().sum(1) / na,  # share standing on the base
                idle=((a == 0) & env.alive).float().sum(1) / na))                    # share doing nothing
        if record:
            dial_rec.append(env.dials.cpu())
            post_rec.append(env.posted().cpu())
        obs, _, done = env.step(a, buy, dials)
        if base is not None:
            nb = env.last_buy
            first_buy = torch.where(nb & (first_buy < 0), torch.full_like(first_buy, t_now), first_buy)
            last_buy = torch.where(nb, torch.full_like(last_buy, t_now), last_buy)
            buys_q[min(3, 4 * t_now // T)] += nb.float().mean().item()
        if env.t % (T // 4) == 0:
            workers_q.append(round(env.alive.float().sum(1).mean().item(), 2))
            stock_q.append(round(env.stock_frac().mean().item(), 3))
            stripped_q.append(round(env.stripped_frac().mean().item(), 3))
        if record:
            cum.append(env.delivered[:, 0].cpu())
            buys.append(env.last_buy.cpu())
            banks.append(env.bank.cpu())
    s = {k: v.float() for k, v in env.end_stats().items()}
    out = {k: dict(mean=round(v.mean().item(), 3), std=round(v.std().item(), 3)) for k, v in s.items()}
    out["gather_res_mean"] = round(g_res / max(g_n, 1), 3)
    out["gather_empties_frac"] = round(g_empty / max(g_n, 1), 3)
    out["gather_empties_frac_last20pct"] = round(g_late_empty / max(g_late_n, 1), 3)
    out["workers_by_quarter"] = workers_q
    out["stock_frac_by_quarter"], out["stripped_frac_by_quarter"] = stock_q, stripped_q
    if base is not None:
        bought = first_buy >= 0
        out["frac_games_buying"] = round(bought.float().mean().item(), 3)
        out["first_buy_turn_mean"] = round(first_buy[bought].mean().item(), 1) if bought.any() else None
        out["last_buy_turn_mean"] = round(last_buy[bought].mean().item(), 1) if bought.any() else None
        out["buys_by_quarter"] = [round(x, 2) for x in buys_q]
    env.post_mode = env.dial_mode = "real"
    if record:
        return out, torch.stack(acts, 1), torch.stack(cum, 1), torch.stack(buys, 1), torch.stack(banks, 1), \
            torch.stack(dial_rec, 1), torch.stack(post_rec, 1)
    return out


def load_base(run_dir: Path, dev):
    p = run_dir / "base_policy.pt"
    if not p.exists():
        return None
    net, ck = load_policy(p, dev)
    net.every = ck.get("every", 1)
    net.n_dials = ck.get("n_dials", 0)
    return net


def evaluate(run_dir: Path, n_maps: int, seed: int, env_over: dict | None = None, tag="base", agents=AGENTS,
             bnet=None):
    dev = torch.device("cuda")
    net, ck = load_policy(run_dir / "policy.pt", dev)
    ecfg = replace(EnvConfig.from_dict(ck["env"]), **(env_over or {}))
    env = HexGather(ecfg, n_maps, dev)
    maps = env.generate(seed)
    res = {}
    for ag in agents:
        res[ag] = run(env, maps, ag, net, seed=seed, bnet=bnet)
        print(tag, ag, json.dumps(res[ag]), flush=True)
    return res, ecfg


def record(run_dir: Path, out_js: Path, n_maps: int, seed: int, name: str, agents=AGENTS, env_over=None,
           bnet=None):
    """Write a small JS data file: initial maps + per-agent action streams.
    The viewer re-simulates them with the same rules (checked by tests/viewer_check.mjs)."""
    dev = torch.device("cuda")
    net, ck = load_policy(run_dir / "policy.pt", dev)
    ecfg = replace(EnvConfig.from_dict(ck["env"]), **(env_over or {}))
    env = HexGather(ecfg, n_maps, dev)
    maps = env.generate(seed)
    vi = env.valid_idx.cpu()
    cq, cr = env.cq.cpu(), env.cr.cpu()
    labels = {a: (econ_label(a, ecfg.T) if "/" in a else LABELS[a]) for a in agents}
    data = dict(name=name, cfg=ecfg.to_dict(), labels=labels, maps=[])
    runs = {}
    for ag in agents:
        runs[ag] = run(env, maps, ag, net, seed=seed + 1, record=True, bnet=bnet)[1:]
    for b in range(n_maps):
        base = int(maps["base"][b])
        m = dict(base=[int(cq[base]), int(cr[base])],
                 # 7 decimals ~ float32 precision: the Careful bot compares a hex's holding with K/2 + 2,
                 # so the JS port must see the same K as the env (4 decimals broke a near-tie, ADR 0008)
                 res0=[round(float(x), 7) for x in maps["res"][b, vi]],
                 fert=[round(float(x), 7) for x in maps["fert"][b, vi]],
                 runs={})
        for ag in agents:
            acts, cum, buys, banks, dials, posted = runs[ag]
            a = acts[b]  # [T, W]
            # slots come alive in order, so only a prefix is ever used: drop the never-alive tail
            # (the viewer reads missing digits as noop)
            used = int((a != 0).any(0).nonzero().max()) + 1 if (a != 0).any() else 1
            m["runs"][ag] = dict(
                actions="".join(str(int(x)) for x in a[:, :used].T.reshape(-1)),  # worker-major digit string
                delivered=[round(float(x), 3) for x in cum[b]],
            )
            if ecfg.worker_cost > 0:
                m["runs"][ag]["buys"] = "".join("1" if x else "0" for x in buys[b])
                m["runs"][ag]["bank"] = [round(float(x), 3) for x in banks[b]]
            if ag.startswith("ppo") and (ecfg.post_state or ecfg.n_dials):  # what these workers read from the base
                m["runs"][ag]["reads"] = dict(post=ecfg.post_state, dials=ecfg.n_dials)
            if ecfg.n_dials:  # B: the dial setting workers read on each turn, one digit string per dial
                lv = torch.tensor(DIAL_LEVELS)
                idx = (dials[b][..., None] - lv).abs().argmin(-1)  # [T, n_dials]
                m["runs"][ag]["dials"] = ["".join(str(int(x)) for x in idx[:, k]) for k in range(ecfg.n_dials)]
        data["maps"].append(m)
    out_js.parent.mkdir(parents=True, exist_ok=True)
    out_js.write_text(f"window.GATHER_DATA = window.GATHER_DATA || {{}};\nwindow.GATHER_DATA[{json.dumps(name)}] = "
                      + json.dumps(data, separators=(",", ":")) + ";\n")
    from .viewer_data import hex_stats
    hex_stats(out_js)  # the end-of-game hex measures the viewer check compares against
    print("wrote", out_js, out_js.stat().st_size // 1024, "KB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--run", default=None, help="entry under runs: (policy in results/<run>/)")
    ap.add_argument("--record", default=None)
    ap.add_argument("--record-name", default="rung1")
    ap.add_argument("--record-maps", type=int, default=8)
    ap.add_argument("--metrics-out", default="metrics.json",
                    help="file in the experiment folder (e.g. metrics_hex.json to add measures without touching the record)")
    a = ap.parse_args()
    exp = Path(a.exp)
    cfg = load_config(exp / "config.yaml", a.run)
    run_dir = exp / "results" / (a.run or "")
    ev = cfg.get("eval", {})
    metrics = {}
    dev = torch.device("cuda")
    bnet = load_base(run_dir, dev)
    def sub(x):
        return x.replace("PRULE", ev.get("ppo_rule", "rule:8:0")).replace("RULE", ev.get("rule", "rule:8:0"))
    agents = [sub(x) for x in ECON_AGENTS] if bnet else AGENTS
    for tag, over in ev.get("settings", {"base": {}}).items():
        r, _ = evaluate(run_dir, ev.get("n_maps", 2048), ev.get("seed", 777), over, tag, agents=agents, bnet=bnet)
        metrics[tag] = r
    mpath = exp / a.metrics_out
    if a.run:
        allm = json.loads(mpath.read_text()) if mpath.exists() else {}
        allm[a.run] = metrics
        metrics = allm
    mpath.write_text(json.dumps(metrics, indent=1))
    if a.record:
        rec_agents = agents
        if bnet:  # the viewer shows a smaller set
            rec_agents = [sub(x) for x in
                          ["ppo/ppo", "ppo/PRULE", "ppo/never", "ppo/asap", "careful/never", "careful/asap", "careful/RULE"]]
        record(run_dir, Path(a.record), a.record_maps, ev.get("seed", 777) + 1, a.record_name, agents=rec_agents,
               bnet=bnet)


if __name__ == "__main__":
    main()
