"""Text-prompted trained units (experiments/2026-12-18-text-units).

Creating a unit works like researching a technology in an RTS: you type what you want, one LLM
call turns it into weights on a small reward menu (hexgather/menu.py), and the game then really
trains the unit, for a few minutes, as a PPO fine-tune of a base policy. The wait is the training.

  python -m hexgather.units menu
  python -m hexgather.units base --type gatherer|fighter [--minutes M]
  python -m hexgather.units research "<text>" --type gatherer|fighter [--vs <unit|rusher|kiter|dummy>]
                                     [--weights "delivered=1,depletion=-2"] [--name N] [--minutes 2.5]
  python -m hexgather.units units
  python -m hexgather.units inspect <name>
  python -m hexgather.units skirmish --a unitX:3,unitY:2 --b unitZ:4,rusher:1 [--games 256]
  python -m hexgather.units skirmish --a hauler:2,farmer:2          (gatherers: a shared-map field test)

Buildings are environment generators attached to a unit type:
  training house (gatherer)  random fertility-field worlds (HexGather.generate), 4 workers of the unit
                             share each map, 256 turns
  barracks (fighter)         the Arena (hexgather/arena.py), 3 of the unit against 3 sparring partners:
                             a scripted bot (dummy / rusher / kiter) or a saved unit (its frozen policy)

Units are saved under $HEXUNITS_STORE (default experiments/2026-12-18-text-units/units/<name>/):
unit.json (text, weights, explanation, sparring partner, budget, eval), policy.pt, curve.json,
replay.html.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

from . import menu as M
from .arena import SCRIPTED, Arena, ArenaConfig, FIGHT_COUNTS
from .env import EnvConfig, HexGather, hex_dist
from .ppo import ActorCritic, gae, masked_ppo_loss

torch.distributions.Distribution.set_default_validate_args(False)

ROOT = Path(__file__).resolve().parent.parent
STORE = Path(os.environ.get("HEXUNITS_STORE", ROOT / "experiments/2026-12-18-text-units/units"))
GATHER_WARM = ROOT / "experiments/2026-12-02-gather-fertility-field/results/own_long/policy.pt"
GATHER_COUNTS = list(M.GATHER_MENU)
HELD_OUT = 777_000          # evaluation map / arena seeds (training uses 1e6 * seed + k)
DEFAULT_MINUTES = 2.5
BASE_POOL = ("rusher", "kiter", "turret")  # the fighter base spars with a mix of scripted bots

HP = dict(  # PPO for both buildings
    gatherer=dict(n_envs=128, hidden=256, gamma=0.99),
    fighter=dict(n_envs=512, hidden=128, gamma=0.98),
    n_steps=64, lr=3e-4, lam=0.95, clip=0.2, n_epochs=4, n_minibatches=4, vf_coef=0.5,
    ent_coef=0.01, max_grad_norm=0.5, vf_warmup=3,
)


# ---------------------------------------------------------------------------- actors
class NetActor:
    def __init__(self, net, greedy=False):
        self.net, self.greedy = net, greedy

    def reset(self, env, seed):
        pass

    @torch.no_grad()
    def act(self, env, obs, sl):
        logits, _ = self.net(obs[:, sl])
        if self.greedy:
            return logits.argmax(-1)
        return torch.distributions.Categorical(logits=logits).sample()


class Scripted:
    def __init__(self, kind):
        assert kind in SCRIPTED, kind
        self.kind = kind

    def reset(self, env, seed):
        pass

    def act(self, env, obs, sl):
        return env.scripted(self.kind)[:, sl]


class Pool:
    """A different sparring partner per env, drawn at every reset."""

    def __init__(self, actors):
        self.actors = actors

    def reset(self, env, seed):
        g = torch.Generator().manual_seed(seed + 17)
        self.pick = torch.randint(len(self.actors), (env.B,), generator=g).to(env.device)
        for a in self.actors:
            a.reset(env, seed)

    def act(self, env, obs, sl):
        A = torch.stack([a.act(env, obs, sl) for a in self.actors])  # [K, B, n]
        return A.gather(0, self.pick[None, :, None].expand(1, *A.shape[1:]))[0]


# ---------------------------------------------------------------------------- buildings
class TrainingHouse:
    """Gatherer building: random fertility-field worlds, n workers of the unit per map."""
    kind = "gatherer"

    def __init__(self, B, dev, n_workers=4, T=256):
        self.env = HexGather(EnvConfig(R=10, T=T, n_workers=n_workers), B, dev)
        self.B, self.L, self.T = B, n_workers, T
        self.obs_dim = self.env.obs_dim

    @property
    def t(self):
        return self.env.t

    def reset(self, seed):
        return self.env.reset(seed)

    def step(self, a):
        e = self.env
        pos0, carry0, dw0 = e.pos.clone(), e.carry.clone(), e.delivered_w.clone()
        obs, _, done = e.step(a)
        dropped = e.delivered_w - dw0
        take = (e.carry - carry0 + dropped).clamp(min=0)
        moved = e.pos != pos0
        picked = take > 1e-6
        K = e.fert.gather(1, e.pos)
        res = e.res.gather(1, e.pos)
        depl = torch.where(picked & (K > 0), (1.0 - res / K.clamp(min=1e-6)).clamp(0, 1), torch.zeros_like(K))
        idle = ~moved & ~picked & (dropped <= 1e-6)
        base = e.base[:, :1]
        far = hex_dist(e.cq[e.pos] - e.cq[base], e.cr[e.pos] - e.cr[base]).float() / e.cfg.R
        counts = torch.stack([dropped, take, moved.float(), idle.float(), depl, far], -1)
        active = torch.ones_like(moved)
        return obs, counts, active, torch.full_like(moved, done)


class Barracks:
    """Fighter building: the arena, L of the unit against L sparring partners."""
    kind = "fighter"

    def __init__(self, B, dev, opponent, n=3, cfg: ArenaConfig | None = None):
        cfg = cfg or ArenaConfig(n_a=n, n_b=n)
        self.arena = Arena(cfg, B, dev)
        self.opp = opponent
        self.B, self.L, self.T = B, cfg.n_a, cfg.T
        self.obs_dim = self.arena.obs_dim
        self.osl = slice(cfg.n_a, cfg.n_a + cfg.n_b)

    @property
    def t(self):
        return self.arena.t

    def reset(self, seed):
        o = self.arena.reset(seed)
        self.opp.reset(self.arena, seed)
        self._obs = o
        return o[:, :self.L].contiguous()

    def step(self, a):
        oa = self.opp.act(self.arena, self._obs, self.osl)
        o, c, m, d = self.arena.step(torch.cat([a, oa], 1))
        self._obs = o
        L = self.L
        return o[:, :L].contiguous(), c[:, :L].contiguous(), m[:, :L].contiguous(), d[:, :L].contiguous()


def counts_of(kind):
    return GATHER_COUNTS if kind == "gatherer" else FIGHT_COUNTS


FIGHT_EXTRA = ["(melee hits)", "(shots hit)"]  # printed under the menu counts; not rewardable


def shown(kind):
    return GATHER_COUNTS if kind == "gatherer" else FIGHT_COUNTS + FIGHT_EXTRA


# ---------------------------------------------------------------------------- PPO with a time budget
def train(house, net, weights: dict, minutes: float, seed: int, log=print, hp=HP):
    """PPO on reward = counts . (weight * scale), until the wall-clock budget is spent (lr decays
    linearly to 10% over the budget). Returns the curve: one row per update."""
    dev = next(net.parameters()).device
    kind = house.kind
    B, L, D = house.B, house.L, house.obs_dim
    N = B * L
    names = counts_of(kind)
    MM = len(names)
    wv = torch.tensor(M.vector(weights, kind), device=dev)
    nT = hp["n_steps"]
    opt = torch.optim.Adam(net.parameters(), lr=hp["lr"], eps=1e-5)
    gamma = hp[kind]["gamma"]
    buf_o = torch.zeros(nT, N, D, device=dev)
    buf_a = torch.zeros(nT, N, dtype=torch.long, device=dev)
    buf_lp = torch.zeros(nT, N, device=dev)
    buf_r = torch.zeros(nT, N, device=dev)
    buf_v = torch.zeros(nT, N, device=dev)
    buf_m = torch.zeros(nT, N, dtype=torch.bool, device=dev)
    buf_d = torch.zeros(nT, N, device=dev)
    seed_ctr = 1_000_000 * seed
    obs = house.reset(seed_ctr).reshape(N, D)
    ep_acc = torch.zeros(N, MM, device=dev)
    last_ep = None
    curve = []
    budget = minutes * 60.0
    t0 = time.time()
    upd = steps = 0
    last_print = 0.0
    while time.time() - t0 < budget:
        frac = max(0.1, 1.0 - (time.time() - t0) / budget)
        for g in opt.param_groups:
            g["lr"] = hp["lr"] * frac
        with torch.no_grad():
            for t in range(nT):
                logits, v = net(obs)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                o2, c, m, d = house.step(a.view(B, L))
                c = c.view(N, MM)
                buf_o[t], buf_a[t], buf_lp[t], buf_v[t] = obs, a, dist.log_prob(a), v
                buf_r[t] = c @ wv
                buf_m[t] = m.reshape(N)
                buf_d[t] = d.reshape(N).float()
                ep_acc += c
                if house.t >= house.T:
                    last_ep = ep_acc.mean(0)
                    ep_acc.zero_()
                    seed_ctr += 1
                    o2 = house.reset(seed_ctr)
                obs = o2.reshape(N, D)
            _, last_v = net(obs)
            adv = gae(buf_r, buf_v, last_v, buf_d, gamma, hp["lam"])
            ret = adv + buf_v
        steps += nT * N
        bo, ba, blp = buf_o.view(-1, D), buf_a.view(-1), buf_lp.view(-1)
        badv, bret, bm = adv.view(-1), ret.view(-1), buf_m.view(-1)
        mb = bo.shape[0] // hp["n_minibatches"]
        pol_on = float(upd >= hp["vf_warmup"])  # a few critic-only updates: the old critic knew another reward
        for _ in range(hp["n_epochs"]):
            perm = torch.randperm(bo.shape[0], device=dev)
            for i in range(hp["n_minibatches"]):
                ix = perm[i * mb:(i + 1) * mb]
                mk = bm[ix]
                pl, v, ent = masked_ppo_loss(net, bo[ix], ba[ix], blp[ix], badv[ix], bret[ix], mk, hp)
                vl = 0.5 * ((v - bret[ix]).pow(2) * mk.float()).sum() / mk.float().sum().clamp(min=1.0)
                loss = pol_on * (pl - hp["ent_coef"] * ent) + hp["vf_coef"] * vl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), hp["max_grad_norm"])
                opt.step()
        upd += 1
        el = time.time() - t0
        if last_ep is not None:
            row = dict(update=upd, seconds=round(el, 1), agent_steps=steps,
                       reward=round(float(last_ep @ wv), 3), entropy=round(ent.item(), 3),
                       **{k: round(float(x), 3) for k, x in zip(names, last_ep)})
            curve.append(row)
            if el - last_print > 15 or not last_print:
                last_print = el
                top = ", ".join(f"{k} {row[k]:.2f}" for k in names[:5])
                log(f"  [{el:5.0f}s / {budget:.0f}s] {steps / 1e6:6.1f}M steps  reward/game {row['reward']:7.2f}  ({top})")
    return curve


# ---------------------------------------------------------------------------- store
def unit_dir(name):
    return STORE / name


def load_unit(name):
    p = unit_dir(name) / "unit.json"
    if not p.exists():
        raise SystemExit(f"no unit {name!r} in {STORE} (see `units`)")
    return json.loads(p.read_text())


def load_net(path, dev):
    ck = torch.load(path, map_location=dev)
    net = ActorCritic(ck["obs_dim"], ck["hidden"]).to(dev)
    net.load_state_dict(ck["state_dict"])
    return net


def base_path(kind):
    return STORE / "_base" / kind / "policy.pt"


def save_policy(net, path, kind, obs_dim, hidden):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "obs_dim": obs_dim, "hidden": hidden, "kind": kind}, path)


def all_units():
    if not STORE.exists():
        return []
    out = []
    for p in sorted(STORE.glob("*/unit.json")):
        if p.parent.name.startswith("_"):
            continue
        out.append(json.loads(p.read_text()))
    return out


def make_actor(spec: str, dev, kind="fighter"):
    """A sparring partner / skirmish member: a scripted bot name, `base`, or a saved unit name."""
    if spec in SCRIPTED:
        return Scripted(spec), dict(name=spec, type="fighter", scripted=True)
    if spec == "base":
        return NetActor(load_net(base_path(kind), dev)), dict(name="base", type=kind)
    u = load_unit(spec)
    return NetActor(load_net(unit_dir(spec) / "policy.pt", dev)), u


# ---------------------------------------------------------------------------- text -> weights
PROMPT = """You design the reward for one unit type in a small hex-grid strategy game.
The unit is a {kind}. {context}
Its reward is a weighted sum of quantities the game counts for it every turn (this list is the whole menu):
{menu}
Each term is pre-scaled so that weight 1 is worth a few points per game for an ordinary unit.
A {kind} that should still do its job needs the job's term(s) ({job}); the base unit uses: {base}.

The player typed: "{text}"

Choose weights in [-3, 3] for the terms the text implies (leave the rest out). Positive = the unit wants
more of it, negative = less. Follow the text literally, even if it is odd or a bad idea.
Reply with only a JSON object, no other text:
{{"name": "<short snake_case unit name, 1-2 words>", "weights": {{"<term>": <number>, ...}},
 "explanation": "<one line: how these weights express the text>"}}"""

CONTEXT = {
    "gatherer": "Gatherers walk a hex map from their base, pick up minerals from hexes (each hex regrows "
                "slowly toward its own capacity; a hex picked bare regrows only from its neighbours) "
                "and drop them off at the base. Several gatherers of the same type share a map.",
    "fighter": "Fighters fight in small teams on a hex map. Every fighter has 10 hp, can step to a "
               "neighbouring hex, melee an adjacent enemy for 3 damage, or shoot the nearest enemy "
               "within 4 hexes for 1 damage. A fight ends when one team is wiped out or after 48 turns.",
}
JOB = {"gatherer": "delivered", "fighter": "damage_dealt, kills or win"}


def find_claude():
    exe = shutil.which("claude")
    if exe:
        return exe
    p = Path.home() / ".local/bin/claude"
    return str(p) if p.exists() else None


def llm_weights(text: str, kind: str, model: str = "opus") -> dict:
    """One LLM call: text -> {name, weights, explanation}. Uses the Anthropic SDK if it is installed and
    a key is set, otherwise `claude -p` (Claude Code, headless). Never prints credentials."""
    prompt = PROMPT.format(kind=kind, context=CONTEXT[kind], menu=M.describe(kind), job=JOB[kind],
                           base=M.fmt_weights(M.BASE_WEIGHTS[kind]), text=text.replace('"', "'"))
    raw, via = None, None
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            import anthropic  # optional
            client = anthropic.Anthropic()
            r = client.messages.create(model="claude-opus-5-6", max_tokens=2000,
                                       output_config={"effort": "low"},
                                       messages=[{"role": "user", "content": prompt}])
            raw = "".join(b.text for b in r.content if b.type == "text")
            via = "anthropic-sdk:claude-opus-5-6"
        except ImportError:
            pass
    if raw is None:
        exe = find_claude()
        if exe is None:
            raise SystemExit("no LLM available (no ANTHROPIC_API_KEY + anthropic package, no `claude` CLI): "
                             "pass --weights term=value,... instead")
        cmd = [exe, "-p", "--model", model, "--output-format", "json", "--no-session-persistence",
               "--max-turns", "1"]
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=300,
                           cwd=tempfile.gettempdir())
        if r.returncode != 0:
            raise SystemExit(f"`claude -p` failed (exit {r.returncode}): {r.stderr.strip()[:300]}")
        raw = json.loads(r.stdout).get("result", "")
        via = f"claude -p --model {model}"
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise SystemExit(f"LLM reply had no JSON object: {raw[:300]!r}")
    obj = json.loads(m.group(0))
    obj["via"] = via
    return obj


def slug(s: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", s.lower()).strip("_")
    return s[:24] or "unit"


def unique_name(name):
    n, k = name, 2
    while unit_dir(n).exists():
        n = f"{name}_{k}"
        k += 1
    return n


# ---------------------------------------------------------------------------- evaluation
@torch.no_grad()
def eval_gather(actors: list[tuple], dev, n_maps=64, seed=HELD_OUT, T=256, record=False):
    """actors: [(actor, n_workers)], sharing each map. Returns per-group menu counts per worker per game,
    map stats, and (record) one game's frames for the replay."""
    W = sum(n for _, n in actors)
    house = TrainingHouse(n_maps, dev, n_workers=W, T=T)
    obs = house.reset(seed)
    acc = torch.zeros(n_maps, W, len(GATHER_COUNTS), device=dev)
    sls, k = [], 0
    for _, n in actors:
        sls.append(slice(k, k + n))
        k += n
    e = house.env
    frames = []
    vi = e.valid_idx
    while house.t < T:
        a = torch.zeros(n_maps, W, dtype=torch.long, device=dev)
        for (act, _), sl in zip(actors, sls):
            a[:, sl] = act.act(e, obs, sl)
        if record:
            frames.append(dict(res=[round(x, 1) for x in e.res[0, vi].tolist()],
                               u=[[int(e.cq[p]), int(e.cr[p]), round(float(c), 1)]
                                  for p, c in zip(e.pos[0].tolist(), e.carry[0].tolist())],
                               a=a[0].tolist()))
        obs, c, _, _ = house.step(a)
        acc += c
    s = e.end_stats()
    groups = [{k2: round(float(acc[:, sl, j].mean()), 2) for j, k2 in enumerate(GATHER_COUNTS)} for sl in sls]
    out = dict(groups=groups, delivered_total=round(float(s["delivered"].mean()), 1),
               stripped=round(float(s["stripped_frac"].mean()), 3), stock_left=round(float(s["stock_frac"].mean()), 3))
    if record:
        out["replay"] = dict(kind="gather", R=e.cfg.R, kmax=e.cfg.kmax,
                             cells=[[int(e.cq[i]), int(e.cr[i])] for i in vi.tolist()],
                             cap=[round(x, 1) for x in e.fert[0, vi].tolist()],
                             base=[int(e.cq[e.base[0, 0]]), int(e.cr[e.base[0, 0]])],
                             slot_group=[gi for gi, (_, n) in enumerate(actors) for _ in range(n)],
                             frames=frames)
    return out


@torch.no_grad()
def eval_fight(team_a: list[tuple], team_b: list[tuple], dev, n_games=256, seed=HELD_OUT, record=False):
    """team_x: [(actor, count)]. Returns win/draw/loss for team A, per-group menu counts per unit per game."""
    na, nb = sum(n for _, n in team_a), sum(n for _, n in team_b)
    cfg = ArenaConfig(n_a=na, n_b=nb)
    ar = Arena(cfg, n_games, dev)
    obs = ar.reset(seed)
    groups, k = [], 0
    for side in (team_a, team_b):
        for act, n in side:
            groups.append((act, slice(k, k + n)))
            act.reset(ar, seed)
            k += n
    acc = torch.zeros(n_games, ar.U, len(FIGHT_COUNTS), device=dev)
    hits = torch.zeros(n_games, ar.U, 2, device=dev)  # not on the menu, shown for reading behaviour
    frames = []
    def snap():
        return [[int(ar.cq[p]), int(ar.cr[p]), round(float(h), 1), int(al)] for p, h, al in
                zip(ar.pos[0].tolist(), ar.hp[0].tolist(), ar.alive[0].tolist())]

    while ar.t < cfg.T:
        a = torch.zeros(n_games, ar.U, dtype=torch.long, device=dev)
        for act, sl in groups:
            a[:, sl] = act.act(ar, obs, sl)
        rec = record and not bool(ar.over[0])
        if rec:
            fr = dict(u=snap(), a=a[0].tolist())
        obs, c, _, _ = ar.step(a)
        if rec:
            fr["hit"] = [[i, j, float(ar.last_hits[0, i, j])] for i, j in (ar.last_hits[0] > 0).nonzero().tolist()]
            frames.append(fr)
            if ar.over[0]:
                frames.append(dict(u=snap(), a=[0] * ar.U, hit=[]))
        acc += c
        hits += torch.stack([ar._dm, ar._ds], -1).float()
    w = ar.winner
    res = dict(win=round(float((w == 0).float().mean()), 3), draw=round(float((w == -1).float().mean()), 3),
               loss=round(float((w == 1).float().mean()), 3), turns=round(float(ar.end_t.float().mean()), 1),
               hp_left_a=round(float((ar.hp.clamp(min=0) * ar.alive)[:, :na].sum(1).mean()), 1),
               hp_left_b=round(float((ar.hp.clamp(min=0) * ar.alive)[:, na:].sum(1).mean()), 1))
    res["groups"] = [{**{k2: round(float(acc[:, sl, j].mean()), 2) for j, k2 in enumerate(FIGHT_COUNTS)},
                      **{k2: round(float(hits[:, sl, j].mean()), 2) for j, k2 in enumerate(FIGHT_EXTRA)}}
                     for _, sl in groups]
    if record:
        valid = ar.valid.nonzero().squeeze(1)
        res["replay"] = dict(kind="fight", R=cfg.R,
                             cells=[[int(ar.cq[i]), int(ar.cr[i])] for i in valid.tolist()],
                             rock=[bool(x) for x in ar.rock[0, valid].tolist()],
                             team=ar.team.tolist(),
                             slot_group=[gi for gi, (_, sl) in enumerate(groups) for _ in range(sl.stop - sl.start)],
                             winner=int(ar.winner[0]), frames=frames)
    return res


# ---------------------------------------------------------------------------- printing
def spark(xs, width=40):
    if not xs:
        return ""
    bars = "▁▂▃▄▅▆▇█"
    n = len(xs)
    pts = [xs[min(n - 1, int(i * n / width))] for i in range(min(width, n))]
    lo, hi = min(pts), max(pts)
    return "".join(bars[int((x - lo) / (hi - lo + 1e-9) * (len(bars) - 1))] for x in pts)


def table(rows: list[tuple[str, dict]], names, weights_by_row=None):
    """Menu counts, one column per row label."""
    w = max(12, *(len(r[0]) for r in rows))
    out = ["  " + "per unit per game".ljust(16) + "".join(lbl.rjust(w + 2) for lbl, _ in rows)]
    for k in names:
        line = "  " + k.ljust(16)
        for i, (_, g) in enumerate(rows):
            mark = ""
            if weights_by_row and weights_by_row[i] and k in weights_by_row[i]:
                mark = "*"
            line += (f"{g[k]:.2f}{mark}").rjust(w + 2)
        out.append(line)
    return "\n".join(out)


# ---------------------------------------------------------------------------- commands
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_house(kind, dev, opponent=None):
    if kind == "gatherer":
        return TrainingHouse(HP["gatherer"]["n_envs"], dev)
    return Barracks(HP["fighter"]["n_envs"], dev, opponent)


def cmd_menu(a):
    for kind in ("gatherer", "fighter"):
        print(f"{kind} menu (base unit: {M.fmt_weights(M.BASE_WEIGHTS[kind])}):")
        print(M.describe(kind))
        print()
    print(f"weights are clamped to [-{M.W_MAX:g}, {M.W_MAX:g}], sum of |w| <= {M.L1_MAX:g}")


def cmd_base(a):
    dev = device()
    kind = a.type
    house = make_house(kind, dev, Pool([Scripted(k) for k in BASE_POOL]) if kind == "fighter" else None)
    hid = HP[kind]["hidden"]
    net = ActorCritic(house.obs_dim, hid).to(dev)
    src = "from scratch"
    if kind == "gatherer" and GATHER_WARM.exists():
        sd = torch.load(GATHER_WARM, map_location=dev)
        net.load_state_dict(sd["state_dict"])
        src = f"warm start {GATHER_WARM.relative_to(ROOT)}"
    w = M.BASE_WEIGHTS[kind]
    print(f"training the {kind} base ({src}) on {M.fmt_weights(w)} for {a.minutes:g} min"
          + (f" vs {'/'.join(BASE_POOL)} bots" if kind == "fighter" else " in random fertility-field worlds"))
    curve = train(house, net, w, a.minutes, seed=a.seed)
    p = base_path(kind)
    save_policy(net, p, kind, house.obs_dim, hid)
    (p.parent / "curve.json").write_text(json.dumps(curve))
    ev = evaluate_unit(kind, NetActor(net), dev, vs=None)
    (p.parent / "unit.json").write_text(json.dumps(dict(name="base", type=kind, weights=w, source=src,
                                                        minutes=a.minutes, eval=strip_replay(ev)), indent=1))
    print(f"saved {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}")
    print_eval(kind, [("base", ev)], [w])


def strip_replay(ev):
    return {k: v for k, v in ev.items() if k != "replay"}


def evaluate_unit(kind, actor, dev, vs=None, record=False, n=None):
    if kind == "gatherer":
        return eval_gather([(actor, 4)], dev, n_maps=n or 64, record=record)
    opp, _ = make_actor(vs or "rusher", dev)
    return eval_fight([(actor, 3)], [(opp, 3)], dev, n_games=n or 512, record=record)


def print_eval(kind, rows, weights=None):
    print(table([(lbl, ev["groups"][0]) for lbl, ev in rows], shown(kind), weights))
    for lbl, ev in rows:
        if kind == "gatherer":
            print(f"  {lbl}: team delivered {ev['delivered_total']}, fertile hexes stripped {ev['stripped']:.0%}, "
                  f"minerals left {ev['stock_left']:.0%}")
        else:
            print(f"  {lbl}: win {ev['win']:.0%}  draw {ev['draw']:.0%}  loss {ev['loss']:.0%}  "
                  f"(fight lasts {ev['turns']} turns; hp left {ev['hp_left_a']} vs {ev['hp_left_b']})")


def cmd_research(a):
    dev = device()
    kind = a.type
    if not base_path(kind).exists():
        raise SystemExit(f"no {kind} base yet: run `python -m hexgather.units base --type {kind}` first")
    if a.weights:
        raw = dict(weights=M.parse_weights(a.weights), explanation="weights given by hand", name=a.name or slug(a.text or "unit"),
                   via="manual")
    else:
        if not a.text:
            raise SystemExit("give a text prompt or --weights")
        print(f'asking the LLM to turn "{a.text}" into {kind} menu weights ...')
        raw = llm_weights(a.text, kind, model=a.model)
    try:
        w, notes = M.validate(raw.get("weights", {}), kind)
    except M.MenuError as e:
        raise SystemExit(f"rejected: {e} (LLM reply: {json.dumps(raw)[:300]})")
    name = unique_name(slug(a.name or raw.get("name") or "unit"))
    print(f"unit {name!r} ({kind}): {M.fmt_weights(w)}")
    print(f"  why: {raw.get('explanation', '')}")
    for n_ in notes:
        print(f"  note: {n_}")
    if a.dry_run:
        return
    vs = a.vs or ("rusher" if kind == "fighter" else None)
    opp = None
    if kind == "fighter":
        opp, oinfo = make_actor(vs, dev)
        if oinfo.get("type") != "fighter":
            raise SystemExit(f"{vs!r} is not a fighter")
        print(f"  barracks: 3 x {name} vs 3 x {vs}" + (" (scripted)" if vs in SCRIPTED else " (its frozen policy)"))
    else:
        print("  training house: 4 x {name} per random fertility-field world".format(name=name))
    house = make_house(kind, dev, opp)
    net = load_net(base_path(kind), dev)
    print(f"researching for {a.minutes:g} min (fine-tune of the {kind} base) ...")
    t0 = time.time()
    curve = train(house, net, w, a.minutes, seed=a.seed)
    secs = time.time() - t0
    d = unit_dir(name)
    save_policy(net, d / "policy.pt", kind, house.obs_dim, HP[kind]["hidden"])
    (d / "curve.json").write_text(json.dumps(curve))
    ev = evaluate_unit(kind, NetActor(net), dev, vs=vs, record=True)
    bev = evaluate_unit(kind, NetActor(load_net(base_path(kind), dev)), dev, vs=vs)
    unit = dict(name=name, type=kind, text=a.text, weights=w, explanation=raw.get("explanation", ""),
                weight_notes=notes, llm=raw.get("via"), llm_raw_weights=raw.get("weights"), vs=vs,
                minutes=a.minutes, trained_seconds=round(secs), agent_steps=curve[-1]["agent_steps"] if curve else 0,
                created=datetime.now().isoformat(timespec="seconds"), eval=strip_replay(ev), base_eval=strip_replay(bev))
    (d / "unit.json").write_text(json.dumps(unit, indent=1))
    from .replay import write_replay
    title = f"{name}: {a.text or M.fmt_weights(w)}"
    write_replay(d / "replay.html", ev["replay"], title=title, legend=[name] if kind == "gatherer" else [name, vs],
                 curve=[r["reward"] for r in curve], summary=summary_lines(kind, name, ev, w))
    print(f"\ndone: {name} trained {secs:.0f}s, {unit['agent_steps'] / 1e6:.0f}M agent-steps; "
          f"reward/game {spark([r['reward'] for r in curve])} {curve[0]['reward']:.2f} -> {curve[-1]['reward']:.2f}")
    print(f"held-out {'maps' if kind == 'gatherer' else 'fights vs ' + vs}: {name} vs the base it was tuned from (* = on its menu)")
    print_eval(kind, [(name, ev), ("base", bev)], [w, None])
    print(f"replay: {(d / 'replay.html')}")


def summary_lines(kind, name, ev, w):
    g = ev["groups"][0]
    s = [f"weights: {M.fmt_weights(w)}" if w else "", "per unit per game: " + ", ".join(f"{k} {v}" for k, v in g.items())]
    if kind == "gatherer":
        s.append(f"team delivered {ev['delivered_total']}, stripped {ev['stripped']:.0%}, minerals left {ev['stock_left']:.0%}")
    else:
        s.append(f"win {ev['win']:.0%} draw {ev['draw']:.0%} loss {ev['loss']:.0%}")
    return [x for x in s if x]


def cmd_units(a):
    us = all_units()
    if not us:
        print(f"no units yet in {STORE}")
        return
    for u in us:
        ev = u.get("eval", {})
        if u["type"] == "gatherer":
            res = f"delivers {ev['groups'][0]['delivered']:.0f}/worker, strips {ev['stripped']:.0%}"
        else:
            res = f"vs {u['vs']}: win {ev['win']:.0%} / draw {ev['draw']:.0%} / loss {ev['loss']:.0%}"
        print(f"{u['name']:<16} {u['type']:<9} \"{u.get('text') or ''}\"")
        print(f"{'':16} {M.fmt_weights(u['weights'])}")
        print(f"{'':16} {res}; {u['trained_seconds']}s research")


def cmd_inspect(a):
    dev = device()
    u = load_unit(a.name)
    kind = u["type"]
    vs = a.vs or u.get("vs")
    actor = NetActor(load_net(unit_dir(a.name) / "policy.pt", dev))
    ev = evaluate_unit(kind, actor, dev, vs=vs, record=True, n=a.games)
    bev = evaluate_unit(kind, NetActor(load_net(base_path(kind), dev)), dev, vs=vs, n=a.games)
    print(f"{u['name']} ({kind}): \"{u.get('text')}\"")
    print(f"  weights: {M.fmt_weights(u['weights'])}   ({u.get('explanation', '')})")
    curve = json.loads((unit_dir(a.name) / "curve.json").read_text())
    if curve:
        print(f"  research curve, reward/game: {spark([r['reward'] for r in curve])} "
              f"{curve[0]['reward']:.2f} -> {curve[-1]['reward']:.2f} over {u['trained_seconds']}s")
    print_eval(kind, [(u["name"], ev), ("base", bev)], [u["weights"], None])
    from .replay import write_replay
    out = Path(a.replay) if a.replay else unit_dir(a.name) / "replay.html"
    write_replay(out, ev["replay"], title=f"{u['name']}: {u.get('text')}",
                 legend=[u["name"]] if kind == "gatherer" else [u["name"], vs],
                 curve=[r["reward"] for r in curve], summary=summary_lines(kind, u["name"], ev, u["weights"]))
    print(f"replay: {out}")


def parse_team(s):
    out = []
    for part in s.split(","):
        if not part.strip():
            continue
        nm, _, n = part.strip().partition(":")
        out.append((nm, int(n or 1)))
    return out


def cmd_skirmish(a):
    dev = device()
    A = parse_team(a.a)
    Bt = parse_team(a.b) if a.b else []

    def kind_of(nm):
        if nm in SCRIPTED:
            return "fighter"
        return load_unit(nm)["type"] if nm != "base" else None

    kinds = {kind_of(nm) for nm, _ in A + Bt} - {None} or {"fighter"}  # `base` takes the type of the others
    if kinds == {"gatherer"}:
        if Bt:
            raise SystemExit("gatherers have no opposing side yet: give only --a for a shared-map field test")
        actors = [(make_actor(nm, dev, "gatherer")[0], n) for nm, n in A]
        ev = eval_gather(actors, dev, n_maps=a.games or 64, seed=a.seed, record=True)
        labels = [f"{nm} x{n}" for nm, n in A]
        print(f"field test: {' + '.join(labels)} sharing each of {a.games or 64} held-out maps")
        print(table(list(zip(labels, ev["groups"])), GATHER_COUNTS))
        print(f"  team delivered {ev['delivered_total']}, fertile hexes stripped {ev['stripped']:.0%}, "
              f"minerals left {ev['stock_left']:.0%}")
        legend = [nm for nm, _ in A]
    elif kinds == {"fighter"}:
        if not Bt:
            raise SystemExit("give --b for the other team")
        ta = [(make_actor(nm, dev, "fighter")[0], n) for nm, n in A]
        tb = [(make_actor(nm, dev, "fighter")[0], n) for nm, n in Bt]
        ng = a.games or 512
        ev = eval_fight(ta, tb, dev, n_games=ng, seed=a.seed, record=True)
        la = " + ".join(f"{n} {nm}" for nm, n in A)
        lb = " + ".join(f"{n} {nm}" for nm, n in Bt)
        print(f"skirmish over {ng} fights (random maps, sides swapped at random): A = {la}  vs  B = {lb}")
        print(f"  A wins {ev['win']:.0%}   draws {ev['draw']:.0%}   B wins {ev['loss']:.0%}   "
              f"(fight lasts {ev['turns']} turns; hp left A {ev['hp_left_a']} / B {ev['hp_left_b']})")
        labels = [f"A:{nm}" for nm, _ in A] + [f"B:{nm}" for nm, _ in Bt]
        print(table(list(zip(labels, ev["groups"])), shown("fighter")))
        legend = [nm for nm, _ in A] + [nm for nm, _ in Bt]
    else:
        raise SystemExit("a skirmish is all fighters (A vs B) or all gatherers (field test, --a only)")
    if a.replay:
        from .replay import write_replay
        write_replay(Path(a.replay), ev["replay"], title=f"skirmish: {a.a}" + (f" vs {a.b}" if a.b else ""),
                     legend=legend, summary=[])
        print(f"replay: {a.replay}")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(a=a.a, b=a.b, **strip_replay(ev)), indent=1))


def cmd_league(a):
    """Round robin, 3 v 3 (or --n), every pair of fighters: win rate of the row against the column."""
    dev = device()
    names = a.names or ([u["name"] for u in all_units() if u["type"] == "fighter"] + ["base", *SCRIPTED])
    actors = {nm: make_actor(nm, dev, "fighter")[0] for nm in names}
    W = {}
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            ev = eval_fight([(actors[x], a.n)], [(actors[y], a.n)], dev, n_games=a.games, seed=a.seed)
            W[x, y] = ev["win"] + 0.5 * ev["draw"]
            W[y, x] = ev["loss"] + 0.5 * ev["draw"]
    w = max(8, *(len(n) for n in names))
    print(f"league, {a.n} v {a.n}, {a.games} fights per pair: score of the row against the column (win 1, draw 1/2)")
    print(" " * (w + 2) + "".join(n[:w].rjust(w + 1) for n in names) + "    mean")
    for x in names:
        row = [W.get((x, y)) for y in names]
        vals = [v for v in row if v is not None]
        print(x.ljust(w + 2) + "".join(("-" if v is None else f"{v:.2f}").rjust(w + 1) for v in row)
              + f"    {sum(vals) / len(vals):.2f}")
    if a.json:
        Path(a.json).write_text(json.dumps({f"{x} vs {y}": v for (x, y), v in W.items()}, indent=1))


def cmd_viewer(a):
    """Record every gatherer unit (plus the base and the scripted bots) on the same few maps into
    docs/gather-data/units.js: the browser viewer (docs/gather.html, tab "Text units") replays them
    with its JS copy of the rules, and `make gather-check` checks it matches Python."""
    from .evaluate import run
    from .viewer_data import hex_stats
    dev = device()
    ecfg = EnvConfig(R=10, T=256, n_workers=4)
    env = HexGather(ecfg, a.maps, dev)
    maps = env.generate(a.seed)
    vi = env.valid_idx.cpu()
    cq, cr = env.cq.cpu(), env.cr.cpu()
    gs = [u for u in all_units() if u["type"] == "gatherer"]
    agents = [("ppo", "Base gatherer (delivered +1)", load_net(base_path("gatherer"), dev)),
              ("careful", "Careful bot", None), ("strip", "Greedy bot", None)]
    for u in gs:
        agents.append((f"unit:{u['name']}", f"{u['name']}: \"{u.get('text') or M.fmt_weights(u['weights'])}\"",
                       load_net(unit_dir(u["name"]) / "policy.pt", dev)))
    data = dict(name="units", cfg=ecfg.to_dict(), labels={k: lbl for k, lbl, _ in agents}, maps=[],
                units={f"unit:{u['name']}": dict(text=u.get("text"), weights=u["weights"],
                                                 explanation=u.get("explanation")) for u in gs})
    recs = {k: run(env, maps, "ppo" if net is not None else k, net, seed=a.seed + 1, record=True)[1:3]
            for k, _, net in agents}
    for b in range(a.maps):
        base = int(maps["base"][b])
        m = dict(base=[int(cq[base]), int(cr[base])],
                 res0=[round(float(x), 7) for x in maps["res"][b, vi]],
                 fert=[round(float(x), 7) for x in maps["fert"][b, vi]], runs={})
        for k, _, _ in agents:
            acts, cum = recs[k]
            m["runs"][k] = dict(actions="".join(str(int(x)) for x in acts[b].T.reshape(-1)),
                                delivered=[round(float(x), 3) for x in cum[b]])
        data["maps"].append(m)
    out = ROOT / "docs/gather-data/units.js"
    out.write_text("window.GATHER_DATA = window.GATHER_DATA || {};\nwindow.GATHER_DATA[\"units\"] = "
                   + json.dumps(data, separators=(",", ":")) + ";\n")
    hex_stats(out)
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size // 1024} KB): {len(agents)} players x {a.maps} maps")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m hexgather.units", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("menu", help="print the reward menu")
    p = sub.add_parser("base", help="train the base policy a unit type is fine-tuned from")
    p.add_argument("--type", choices=["gatherer", "fighter"], required=True)
    p.add_argument("--minutes", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=1)
    p = sub.add_parser("research", help="research (train) a unit from a text prompt")
    p.add_argument("text", nargs="?", default="")
    p.add_argument("--type", choices=["gatherer", "fighter"], required=True)
    p.add_argument("--vs", default=None, help="fighters: sparring partner (rusher | kiter | dummy | a saved fighter)")
    p.add_argument("--weights", default=None, help="skip the LLM: term=value,...")
    p.add_argument("--name", default=None)
    p.add_argument("--minutes", type=float, default=DEFAULT_MINUTES, help="research time budget")
    p.add_argument("--model", default="opus", help="claude -p model alias")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--dry-run", action="store_true", help="only show the weights")
    sub.add_parser("units", help="list saved units")
    p = sub.add_parser("inspect", help="held-out menu counts vs the base, and a replay")
    p.add_argument("name")
    p.add_argument("--vs", default=None)
    p.add_argument("--games", type=int, default=None)
    p.add_argument("--replay", default=None)
    p = sub.add_parser("skirmish", help="team A vs team B (fighters), or a gatherer field test")
    p.add_argument("--a", required=True, help="name:count,... (saved units, base, or rusher/kiter/dummy)")
    p.add_argument("--b", default=None)
    p.add_argument("--games", type=int, default=None)
    p.add_argument("--seed", type=int, default=HELD_OUT + 1)
    p.add_argument("--replay", default=None, help="write one game as an HTML replay")
    p.add_argument("--json", default=None, help="write the result as JSON")
    p = sub.add_parser("league", help="round robin of fighters (saved units, base, scripted bots)")
    p.add_argument("names", nargs="*")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--games", type=int, default=512)
    p.add_argument("--seed", type=int, default=HELD_OUT + 2)
    p.add_argument("--json", default=None)
    p = sub.add_parser("viewer", help="record gatherer units for the browser viewer (docs/gather.html)")
    p.add_argument("--maps", type=int, default=6)
    p.add_argument("--seed", type=int, default=778)
    a = ap.parse_args(argv)
    {"menu": cmd_menu, "base": cmd_base, "research": cmd_research, "units": cmd_units,
     "inspect": cmd_inspect, "skirmish": cmd_skirmish, "viewer": cmd_viewer,
     "league": cmd_league}[a.cmd](a)


if __name__ == "__main__":
    main()
