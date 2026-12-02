"""Small clean PPO for HexGather (parameter-shared across worker slots).

  uv run python -u -m hexgather.ppo --config experiments/<exp>/config.yaml

Every worker is one agent; all agents share one actor-critic MLP on the
egocentric observation. Rung 3 (env.worker_cost > 0) adds one more agent
per env, the base: a small actor-critic on env.base_obs() choosing
bank (0) or buy (1), paid the change in the bank. Its policy loss only
counts turns where buying is possible; dead worker slots are masked out of
the worker loss. Episodes are synchronized (all envs share T), so a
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

from .env import DIAL_LEVELS, N_ACTIONS, EnvConfig, HexGather

NL = len(DIAL_LEVELS)
# argument checks on every Categorical force a GPU sync each turn (about half the step time with dials);
# they only validate, so turning them off changes no number
torch.distributions.Distribution.set_default_validate_args(False)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 256, n_actions: int = N_ACTIONS, pi_cut: int | None = None):
        """pi_cut: if set, the policy sees only inputs [:pi_cut] (the rest zeroed); the value net sees all.
        Used to give the base's posted numbers to the critic only (a centralised-critic control)."""
        super().__init__()
        self.pi_cut = pi_cut

        def layer(i, o, std=math.sqrt(2)):
            l = nn.Linear(i, o)
            nn.init.orthogonal_(l.weight, std)
            nn.init.zeros_(l.bias)
            return l

        self.pi = nn.Sequential(layer(obs_dim, hidden), nn.ReLU(), layer(hidden, hidden), nn.ReLU(),
                                layer(hidden, n_actions, 0.01))
        self.v = nn.Sequential(layer(obs_dim, hidden), nn.ReLU(), layer(hidden, hidden), nn.ReLU(),
                               layer(hidden, 1, 1.0))

    def forward(self, x):
        xp = x
        if self.pi_cut is not None:
            xp = torch.cat([x[..., :self.pi_cut], torch.zeros_like(x[..., self.pi_cut:])], -1)
        return self.pi(xp), self.v(x).squeeze(-1)


def warm_start(net: ActorCritic, path, dev, log=print):
    """Load an earlier worker policy. If this env gives workers more inputs (posted numbers, dials:
    appended at the end of the observation), the new input columns start at zero weight, so the
    warm-started policy acts exactly as before until it learns to use them."""
    sd = torch.load(path, map_location=dev)["state_dict"]
    own = net.state_dict()
    for k, v in sd.items():
        if v.shape != own[k].shape:
            assert k.endswith("0.weight") and v.shape[0] == own[k].shape[0] and v.shape[1] < own[k].shape[1], k
            w = torch.zeros_like(own[k])
            w[:, :v.shape[1]] = v
            sd[k] = w
            log(f"warm start: {k} {tuple(v.shape)} -> {tuple(w.shape)} (new inputs at zero weight)")
    net.load_state_dict(sd)


def base_policy(bnet, bo, ok, decide, n_dials, act=None, gen=None):
    """The base's factored action: buy (2-way, forced to bank unless ok) and n_dials dials
    (len(DIAL_LEVELS)-way each, only chosen on decision turns). Returns (act [B, 1+n_dials],
    log-prob, entropy, value); act is sampled unless given. On a turn that is not a decision
    turn the dials' terms are 0 (they are held, not chosen); masked buys contribute 0 too."""
    logits, v = bnet(bo)
    neg = torch.tensor([0.0, -1e9], device=bo.device)
    lb = torch.where(ok[:, None], logits[:, :2], neg)
    heads = [lb] + [logits[:, 2 + NL * k: 2 + NL * (k + 1)] for k in range(n_dials)]
    if act is None:
        cols = []
        for h in heads:
            pr = torch.softmax(h, -1)
            cols.append(torch.multinomial(pr, 1, generator=gen).squeeze(-1) if gen is not None
                        else torch.distributions.Categorical(probs=pr).sample())
        act = torch.stack(cols, -1)
    lp = torch.zeros(bo.shape[0], device=bo.device)
    ent = torch.zeros_like(lp)
    dm = decide.float()
    for k, h in enumerate(heads):
        d = torch.distributions.Categorical(logits=h)
        m = 1.0 if k == 0 else dm
        lp = lp + m * d.log_prob(act[:, k])
        ent = ent + m * d.entropy()
    return act, lp, ent, v


def masked_ppo_loss(net, o, a, lp_old, adv, ret, pmask, p):
    """PPO clip loss; pmask selects samples that count for the policy (value uses all with pmask_v)."""
    logits, v = net(o)
    dist = torch.distributions.Categorical(logits=logits)
    lp = dist.log_prob(a)
    ratio = (lp - lp_old).exp()
    m = pmask.float()
    nm = m.sum().clamp(min=1.0)
    mu = (adv * m).sum() / nm
    sd = (((adv - mu) ** 2 * m).sum() / nm).sqrt()
    aa = (adv - mu) / (sd + 1e-8)
    pl = -(torch.min(ratio * aa, ratio.clamp(1 - p["clip"], 1 + p["clip"]) * aa) * m).sum() / nm
    ent = (dist.entropy() * m).sum() / nm
    return pl, v, ent


def gae(r, v, last_v, d, gamma, lam):
    adv = torch.zeros_like(r)
    g = torch.zeros_like(r[0])
    for t in reversed(range(r.shape[0])):
        nv = last_v if t == r.shape[0] - 1 else v[t + 1]
        nonterm = 1.0 - d[t]
        delta = r[t] + gamma * nv * nonterm - v[t]
        g = delta + gamma * lam * nonterm * g
        adv[t] = g
    return adv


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
    econ = ecfg.worker_cost > 0
    # signals_critic_only: the posted numbers / dials reach the value net but not the policy
    pi_cut = D - env.n_posted - ecfg.n_dials if p.get("signals_critic_only") else None
    net = ActorCritic(D, p["hidden"], pi_cut=pi_cut).to(dev)
    if p.get("init_workers"):  # warm start the worker policy from an earlier run
        warm_start(net, p["init_workers"], dev, log)
    opt = torch.optim.Adam(net.parameters(), lr=p["lr"], eps=1e-5)
    if econ:
        bp = cfg.get("base", {})
        ND = ecfg.n_dials
        bnet = ActorCritic(env.base_obs_dim, bp.get("hidden", 64), 2 + NL * ND).to(dev)
        with torch.no_grad():  # start mostly banking, so an early buy is judged against a banking baseline
            bnet.pi[-1].bias[1] = bp.get("init_buy_bias", 0.0)
        b_lr, b_vlr = bp.get("lr", p["lr"]), bp.get("v_lr", bp.get("lr", p["lr"]))
        bopt = torch.optim.Adam([{"params": bnet.pi.parameters(), "lr": b_lr, "base_lr": b_lr},
                                 {"params": bnet.v.parameters(), "lr": b_vlr, "base_lr": b_vlr}], eps=1e-5)
        b_rscale = bp.get("reward_scale", ecfg.reward_scale) / ecfg.reward_scale
        DB = env.base_obs_dim
        every = bp.get("every", 1)
        TT = ecfg.T  # the base learns from whole games: buffers span one episode, not one rollout
        bb_o = torch.zeros(TT, B, DB, device=dev)
        bb_a = torch.zeros(TT, B, 1 + ND, dtype=torch.long, device=dev)
        bb_lp = torch.zeros(TT, B, device=dev)
        bb_r = torch.zeros(TT, B, device=dev)
        bb_ok = torch.zeros(TT, B, dtype=torch.bool, device=dev)   # may buy this turn
        bb_dec = torch.zeros(TT, B, dtype=torch.bool, device=dev)  # a decision turn (sets dials)
        bent = torch.zeros(())

        def base_update():
            """PPO on one finished game per env, advantage = exact return-to-go (final-bank change) - V."""
            nonlocal bent
            ret_all = bb_r.flip(0).cumsum(0).flip(0)  # undiscounted return-to-go
            xo, xa, xlp = bb_o.view(-1, DB), bb_a.view(-1, 1 + ND), bb_lp.view(-1)
            xret, xok, xdec = ret_all.view(-1), bb_ok.view(-1), bb_dec.view(-1)
            # the policy counts a turn if the base chose anything on it: a possible buy, or the dials
            xpm = (xok | xdec) if ND else xok
            with torch.no_grad():
                xv = bnet(xo)[1]
            xadv = xret - xv
            nmb = bp.get("n_minibatches", 4)
            bmb = xo.shape[0] // nmb
            pol_on = float(n_games >= bp.get("warmup", 0))  # value-only warm-up: no policy step on a blind baseline
            for _ in range(bp.get("n_epochs", p["n_epochs"])):
                perm = torch.randperm(xo.shape[0], device=dev)
                for i in range(nmb):
                    ix = perm[i * bmb:(i + 1) * bmb]
                    _, lp_new, ent_, v = base_policy(bnet, xo[ix], xok[ix], xdec[ix], ND, act=xa[ix])
                    ratio = (lp_new - xlp[ix]).exp()
                    mk = xpm[ix].float(); nm = mk.sum().clamp(min=1.0)
                    aa = xadv[ix]
                    mu = (aa * mk).sum() / nm
                    sd = (((aa - mu) ** 2 * mk).sum() / nm).sqrt()
                    aa = (aa - mu) / (sd + 1e-8)
                    bpl = -(torch.min(ratio * aa, ratio.clamp(1 - p["clip"], 1 + p["clip"]) * aa) * mk).sum() / nm
                    bent = (ent_ * mk).sum() / nm
                    bvl = 0.5 * (v - xret[ix]).pow(2).mean()
                    bloss = pol_on * (bpl - bp.get("ent_coef", p["ent_coef"]) * bent) + p["vf_coef"] * bvl
                    bopt.zero_grad(set_to_none=True)
                    bloss.backward()
                    nn.utils.clip_grad_norm_(bnet.pi.parameters(), p["max_grad_norm"])  # separately, so the
                    nn.utils.clip_grad_norm_(bnet.v.parameters(), p["max_grad_norm"])   # large-return value grads don't mute the policy
                    bopt.step()
    n_games = 0
    total = p["total_steps"]  # agent-steps (worker slots x env steps)
    n_updates = max(1, total // (nT * N))
    seed_ctr = 1_000_000 * cfg["seed"]
    obs = env.reset(seed_ctr).view(N, D)
    buf_o = torch.zeros(nT, N, D, device=dev)
    buf_a = torch.zeros(nT, N, dtype=torch.long, device=dev)
    buf_lp = torch.zeros(nT, N, device=dev)
    buf_r = torch.zeros(nT, N, device=dev)
    buf_v = torch.zeros(nT, N, device=dev)
    buf_m = torch.ones(nT, N, dtype=torch.bool, device=dev)
    buf_d = torch.zeros(nT, device=dev)
    history, ep_stats = [], []
    t0 = time.time()
    steps = 0
    for upd in range(n_updates):
        frac = 1.0 - upd / n_updates
        for g in opt.param_groups:
            g["lr"] = p["lr"] * frac
        if econ:
            for g in bopt.param_groups:
                g["lr"] = g["base_lr"] * frac
        with torch.no_grad():
            for t in range(nT):
                logits, v = net(obs)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                buf_o[t], buf_a[t], buf_lp[t], buf_v[t] = obs, a, dist.log_prob(a), v
                buf_m[t] = env.alive.view(N)
                buy = dials = None
                if econ:
                    bo_ = env.base_obs()
                    is_dec = env.t % every == 0  # base reconsiders every k turns
                    ok = env.can_buy() & is_dec
                    dec = torch.full_like(ok, is_dec)
                    ba, blp, _, _ = base_policy(bnet, bo_, ok, dec, ND)
                    tt = env.t
                    bb_o[tt], bb_a[tt], bb_lp[tt], bb_ok[tt], bb_dec[tt] = bo_, ba, blp, ok, dec
                    buy = ba[:, 0].bool()
                    if ND and is_dec:
                        dials = ba[:, 1:]
                obs, r, done = env.step(a.view(B, W), buy, dials)
                buf_r[t] = r.view(N)
                if econ:
                    bb_r[env.t - 1] = env.base_reward * b_rscale
                buf_d[t] = float(done)
                if done:
                    s = env.end_stats()
                    ep_stats.append({k: v.mean().item() for k, v in s.items()})
                    if econ:
                        with torch.enable_grad():
                            base_update()
                        n_games += 1
                    seed_ctr += 1
                    obs = env.reset(seed_ctr)
                obs = obs.view(N, D)
            _, last_v = net(obs)
            adv = gae(buf_r, buf_v, last_v, buf_d[:, None].expand(nT, N), p["gamma"], p["lam"])
            ret = adv + buf_v
        steps += nT * N
        bo, ba, blp = buf_o.view(-1, D), buf_a.view(-1), buf_lp.view(-1)
        badv, bret, bm = adv.view(-1), ret.view(-1), buf_m.view(-1)
        mb = bo.shape[0] // p["n_minibatches"]
        for _ in range(p["n_epochs"]):
            perm = torch.randperm(bo.shape[0], device=dev)
            for i in range(p["n_minibatches"]):
                ix = perm[i * mb:(i + 1) * mb]
                m = bm[ix]
                pl, v, ent = masked_ppo_loss(net, bo[ix], ba[ix], blp[ix], badv[ix], bret[ix], m, p)
                vl = 0.5 * ((v - bret[ix]).pow(2) * m.float()).sum() / m.float().sum().clamp(min=1.0)
                loss = pl + p["vf_coef"] * vl - p["ent_coef"] * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), p["max_grad_norm"])
                opt.step()
        if ep_stats and (upd % p.get("log_every", 5) == 0 or upd == n_updates - 1):
            last = ep_stats[-1]
            row = dict(update=upd, agent_steps=steps, sps=int(steps / (time.time() - t0)),
                       ent=round(ent.item(), 3), vloss=round(vl.item(), 4),
                       **({"base_ent": round(bent.item(), 3)} if econ else {}),
                       **{k: round(v, 3) for k, v in last.items()})
            history.append(row)
            log(json.dumps(row))
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "obs_dim": D, "hidden": p["hidden"], "env": ecfg.to_dict(), "pi_cut": pi_cut},
               out_dir / "policy.pt")
    if econ:
        torch.save({"state_dict": bnet.state_dict(), "obs_dim": env.base_obs_dim,
                    "hidden": bp.get("hidden", 64), "n_actions": 2 + NL * ND, "n_dials": ND,
                    "every": bp.get("every", 1)}, out_dir / "base_policy.pt")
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
    ap.add_argument("--seed", type=int, default=None, help="override the config seed; output goes to results/<run>_s<seed>")
    a = ap.parse_args()
    cfg = load_config(a.config, a.run)
    name = a.run or ""
    if a.seed is not None:
        cfg["seed"] = a.seed
        name = f"{name}_s{a.seed}"
    out = Path(a.out or Path(a.config).parent / "results" / name)
    _, hist, secs = train(cfg, out)
    print(f"done in {secs:.0f}s, final {hist[-1] if hist else None}")


if __name__ == "__main__":
    main()
