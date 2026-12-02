"""HexGather: a vectorized top-down hex-grid resource-gathering environment.

One hexagon-shaped map (axial coords, pointy-top), one base, and minerals
that start in a few clusters ("deposits") and live hex by hex: each hex
REGROWS (logistic, from what it holds) and gets SPREAD (seeding from the
neighbour mean) up to its own capacity (fert). A stripped hex never regrows on
its own, only from its neighbours. There is no patch object in the rules:
the clusters are only where the minerals start (ADR 0007).

Map-level measures (ADR 0007), the same in docs/gather-sim.js:
  stock_frac     minerals on the map / minerals at the start
  stripped_frac  share of mineral hexes that are stripped: a hex is a mineral
                 hex once it has held >= STRIP_FRAC of its capacity, and is
                 stripped while it holds less than that (edge ground that
                 starts empty is not "stripped" until it has grown some).

Data layout (built for the later rungs, only rung 1/2 are used now):
  B envs, W worker slots per env, F factions (F=1 for now).
  Grid: flat padded square of side S = 2R+1+2P, P = obs radius, so every
  egocentric patch gather stays in bounds; padding is invalid ground.
  res[B, S*S], fert[B, S*S] (capacity K), pos[B, W] flat index,
  carry[B, W], alive[B, W] (rung 3: buy workers), team[B, W] (rung 4),
  base[B, F] flat index, delivered[B, F].

Step order (mirrored exactly by docs/gather-sim.js):
  1. moves  2. gathers (shared cells split proportionally)  3. drop-offs
  4. buy (rung 3)  5. regrowth  6. t += 1.  Episode ends when t == T.

Rung 3 economy (worker_cost > 0): n_workers is the cap (slots); n_start
slots are alive at t=0. The base's bank is delivered - spent. Each turn the
base may buy one worker: if bank >= worker_cost and a slot is free, the
first dead slot comes alive on the base (empty-handed, acts next turn) and
the bank pays worker_cost. Score = the bank at the end.

Actions: 0 noop, 1..6 move along DIRS[a-1], 7 gather, 8 drop off.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
import torch

# axial (dq, dr), pointy-top, screen y down: E, NE, NW, W, SW, SE
DIRS = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
N_ACTIONS = 9
A_NOOP, A_GATHER, A_DROP = 0, 7, 8
STRIP_FRAC = 0.05  # a hex holding under 5% of its capacity holds "essentially none"


@dataclass
class EnvConfig:
    R: int = 10              # map radius in hexes (map has 3R(R+1)+1 cells)
    obs_k: int = 4           # egocentric patch radius (61 cells at k=4)
    T: int = 256             # steps per episode
    n_workers: int = 1
    n_patches: int = 4       # number of starting deposits (clusters); the name is kept so saved configs load
    patch_r_min: int = 1     # deposit radius range
    patch_r_max: int = 2
    base_min_dist: int = 4   # deposit centre at least this far from the base
    kmax: float = 10.0       # capacity of a deposit's core hexes (they start full)
    fringe_k: float = 5.0    # capacity of the ring just outside a deposit (starts empty)
    growth: float = 0.01     # logistic regrowth rate per step
    seed_rate: float = 0.005  # spread: growth from the neighbour mean
    gather_rate: float = 2.0
    carry_cap: float = 6.0
    reward_scale: float = 0.1
    reward_mode: str = "own"  # own: a worker is paid for its own drop-offs; team: every worker gets the team mean
    n_start: int = 0          # rung 3: workers alive at t=0 (0 = all n_workers slots)
    worker_cost: float = 0.0  # rung 3: bank cost of one more worker (0 = no buying)

    def to_dict(self):
        return asdict(self)


def hex_dist(dq, dr):
    return (dq.abs() + dr.abs() + (dq + dr).abs()) // 2


def sector_of(dq: np.ndarray, dr: np.ndarray) -> np.ndarray:
    """Which of the 6 direction sectors (centred on DIRS) an offset falls in.
    float64 with a fixed tie bias so the JS viewer reproduces it exactly."""
    x = math.sqrt(3.0) * (dq + dr / 2.0)
    y = 1.5 * dr
    a = np.arctan2(y, x) * 180.0 / math.pi
    return np.mod(np.floor(-a / 60.0 + 0.5 + 1e-9), 6).astype(np.int64)


class HexGather:
    def __init__(self, cfg: EnvConfig, B: int, device="cuda"):
        self.cfg, self.B, self.device = cfg, B, torch.device(device)
        R, P = cfg.R, cfg.obs_k
        self.P = P
        self.S = S = 2 * R + 1 + 2 * P
        idx = torch.arange(S * S)
        self.cq = (idx // S - (R + P)).to(self.device)  # axial q of each flat cell
        self.cr = (idx % S - (R + P)).to(self.device)
        self.valid = hex_dist(self.cq, self.cr) <= R
        self.valid_idx = torch.nonzero(self.valid).squeeze(1)
        self.dir_off = torch.tensor([0] + [dq * S + dr for dq, dr in DIRS] + [0, 0], device=self.device)
        # egocentric patch offsets (row-major over dq then dr, hex-clipped)
        offs = [(dq, dr) for dq in range(-P, P + 1) for dr in range(-P, P + 1)
                if (abs(dq) + abs(dr) + abs(dq + dr)) // 2 <= P]
        self.patch_dqdr = offs
        self.patch_off = torch.tensor([dq * S + dr for dq, dr in offs], device=self.device)
        # sector table over all offsets in [-2R, 2R]^2
        rng = np.arange(-2 * R, 2 * R + 1)
        DQ, DR = np.meshgrid(rng, rng, indexing="ij")
        self.sec_table = torch.tensor(sector_of(DQ, DR), device=self.device).reshape(-1)
        self.n_patch_cells = len(offs)
        self.n_ch = 5
        self.obs_dim = self.n_patch_cells * self.n_ch + 13
        self.t = 0

    # ------------------------------------------------------------------ maps
    def generate(self, seed: int, B: int | None = None):
        """Random maps, deterministic in seed (generated on CPU)."""
        cfg, S = self.cfg, self.S
        B = B or self.B
        g = torch.Generator().manual_seed(seed)
        cq, cr, valid = self.cq.cpu(), self.cr.cpu(), self.valid.cpu()
        n = S * S
        # base: any cell at most R-2 from the centre
        w = (valid & (hex_dist(cq, cr) <= cfg.R - 2)).float().expand(B, n)
        base = torch.multinomial(w, 1, generator=g).squeeze(1)  # [B]
        bq, br = cq[base], cr[base]
        dist_base = hex_dist(cq[None] - bq[:, None], cr[None] - br[:, None])  # [B, n]
        ok = valid[None] & (dist_base >= cfg.base_min_dist) & (hex_dist(cq, cr) <= cfg.R - 1)[None]
        centres = torch.multinomial(ok.float(), cfg.n_patches, replacement=False, generator=g)  # [B, np]
        rad = torch.randint(cfg.patch_r_min, cfg.patch_r_max + 1, (B, cfg.n_patches), generator=g)
        pq, pr = cq[centres], cr[centres]
        d = hex_dist(cq[None, None] - pq[..., None], cr[None, None] - pr[..., None])  # [B, np, n]
        core = (d <= rad[..., None]) & valid[None, None]
        ring = (d == rad[..., None] + 1) & valid[None, None]
        fert = torch.where(core.any(1), torch.tensor(cfg.kmax),
                           torch.where(ring.any(1), torch.tensor(cfg.fringe_k), torch.tensor(0.0)))
        fert[torch.arange(B), base] = 0.0
        res = torch.where(core.any(1), fert, torch.zeros(()))
        res[torch.arange(B), base] = 0.0
        # deposit id per cell (nearest centre among deposits covering it), -1 none. Only the trained
        # rung-3 bases read it (base_obs); nothing else may treat a deposit as a unit (ADR 0007)
        dd = torch.where(core | ring, d, torch.full_like(d, 10_000))
        pid = dd.argmin(1)
        pid = torch.where((core | ring).any(1), pid, torch.full_like(pid, -1))
        return dict(base=base, res=res, fert=fert, patch_id=pid)

    def load(self, maps: dict):
        dev, cfg = self.device, self.cfg
        B = maps["res"].shape[0]
        self.B = B
        self.res = maps["res"].to(dev).float().clone()
        self.fert = maps["fert"].to(dev).float().clone()
        pid = maps.get("patch_id")
        self.patch_id = pid.to(dev) if pid is not None else torch.full_like(self.res, -1, dtype=torch.long)
        self.base = maps["base"].to(dev).long().view(B, 1)  # [B, F]
        W = cfg.n_workers
        self.pos = self.base[:, :1].expand(B, W).clone()
        self.carry = torch.zeros(B, W, device=dev)
        n0 = cfg.n_start or W
        self.alive = (torch.arange(W, device=dev) < n0)[None].expand(B, W).clone()
        self.spent = torch.zeros(B, device=dev)
        self.bought = torch.zeros(B, dtype=torch.long, device=dev)
        self.last_buy = torch.zeros(B, dtype=torch.bool, device=dev)
        self.team = torch.zeros(B, W, dtype=torch.long, device=dev)
        self.delivered = torch.zeros(B, 1, device=dev)
        self.delivered_w = torch.zeros(B, W, device=dev)
        self.stock0 = self.res.sum(1).clone()
        self.patch_stock0 = self.patch_stock()
        self.held = self.holding()  # hexes that have held minerals (>= STRIP_FRAC of capacity) so far
        self.t = 0
        return self.obs()

    def reset(self, seed: int):
        return self.load(self.generate(seed))

    def holding(self):
        return (self.fert > 0) & (self.res >= STRIP_FRAC * self.fert)

    def stripped(self):
        """[B, S*S] bool: mineral hexes that now hold essentially nothing."""
        return self.held & ~self.holding()

    def stripped_frac(self):
        return self.stripped().float().sum(1) / self.held.float().sum(1).clamp(min=1.0)

    def stock_frac(self):
        return self.res.sum(1) / self.stock0.clamp(min=1e-6)

    def patch_stock(self):
        """Per-deposit stock. Legacy: an input of the trained rung-3 bases only (base_obs)."""
        npch = self.cfg.n_patches
        out = torch.zeros(self.B, npch + 1, device=self.device)
        out.scatter_add_(1, (self.patch_id + 1).clamp(min=0), self.res)
        return out[:, 1:]

    # ------------------------------------------------------------------ step
    @property
    def bank(self):
        return self.delivered[:, 0] - self.spent

    def can_buy(self):
        c = self.cfg
        return (c.worker_cost > 0) & (self.bank + 1e-3 >= c.worker_cost) & ~self.alive.all(1)

    def step(self, a: torch.Tensor, buy: torch.Tensor | None = None):
        """a: [B, W] long; buy: [B] bool (rung 3). Returns obs, reward [B, W], done (bool).
        The base's own reward (bank change) is in self.base_reward [B]."""
        cfg, B, W = self.cfg, self.B, self.cfg.n_workers
        a = torch.where(self.alive, a, torch.zeros_like(a))
        # 1. moves
        new = self.pos + self.dir_off[a]
        self.pos = torch.where(self.valid[new], new, self.pos)
        # 2. gathers, split proportionally on shared cells
        want = torch.where(a == A_GATHER, (cfg.carry_cap - self.carry).clamp(min=0).clamp(max=cfg.gather_rate),
                           torch.zeros_like(self.carry))
        demand = torch.zeros_like(self.res).scatter_add_(1, self.pos, want)
        avail = self.res
        frac = torch.where(demand > 0, (avail / demand.clamp(min=1e-9)).clamp(max=1.0), torch.zeros_like(avail))
        take = want * frac.gather(1, self.pos)
        self.carry = self.carry + take
        taken = torch.zeros_like(self.res).scatter_add_(1, self.pos, take)
        self.res = self.res - taken
        self.res = torch.where(self.res < 1e-4, torch.zeros_like(self.res), self.res)
        # 3. drop-offs at own base
        at_base = self.pos == self.base.gather(1, self.team)
        dropped = torch.where((a == A_DROP) & at_base, self.carry, torch.zeros_like(self.carry))
        self.carry = self.carry - dropped
        self.delivered_w += dropped
        self.delivered.scatter_add_(1, self.team, dropped)
        # 4. buy: first dead slot comes alive on the base
        if buy is not None and cfg.worker_cost > 0:
            ok = buy.bool() & self.can_buy()
            slot = (~self.alive).float().argmax(1)  # first dead slot
            hot = torch.nn.functional.one_hot(slot, W).bool() & ok[:, None]
            self.alive = self.alive | hot
            self.pos = torch.where(hot, self.base[:, :1].expand(B, W), self.pos)
            self.carry = torch.where(hot, torch.zeros_like(self.carry), self.carry)
            self.spent = self.spent + ok.float() * cfg.worker_cost
            self.bought = self.bought + ok.long()
            self.last_buy = ok
        else:
            self.last_buy = torch.zeros(B, dtype=torch.bool, device=self.device)
        self.base_reward = (dropped.sum(1) - self.last_buy.float() * cfg.worker_cost) * cfg.reward_scale
        # 5. regrowth + spread
        self.regrow()
        self.held |= self.holding()
        self.t += 1
        done = self.t >= cfg.T
        if cfg.reward_mode == "team":
            dropped = dropped.mean(1, keepdim=True).expand_as(dropped)
        return self.obs(), dropped * cfg.reward_scale, done

    def regrow(self):
        cfg, S = self.cfg, self.S
        r = self.res
        nb = torch.zeros_like(r)
        for dq, dr in DIRS:
            nb += torch.roll(r, -(dq * S + dr), dims=1)
        nb = nb / 6.0
        K = self.fert
        room = torch.where(K > 0, 1.0 - r / K.clamp(min=1e-9), torch.zeros_like(r))
        self.res = torch.minimum(torch.clamp(r + (cfg.growth * r + cfg.seed_rate * nb) * room, min=0.0), K)

    # ------------------------------------------------------------------ obs
    def obs(self):
        cfg, B, W, S = self.cfg, self.B, self.cfg.n_workers, self.S
        idx = self.pos[..., None] + self.patch_off  # [B, W, C]
        flat = idx.view(B, -1)
        res = self.res.gather(1, flat).view(B, W, -1) / cfg.kmax
        fert = self.fert.gather(1, flat).view(B, W, -1) / cfg.kmax
        valid = self.valid[idx].float()
        mybase = self.base.gather(1, self.team)  # [B, W]
        isbase = (idx == mybase[..., None]).float()
        occ = torch.zeros_like(self.res).scatter_add_(1, self.pos, self.alive.float())
        others = occ.gather(1, flat).view(B, W, -1) - (self.patch_off == 0).float()
        others = (others / 4.0).clamp(max=1.0)
        patch = torch.stack([res, fert, valid, isbase, others], -1).view(B, W, -1)
        # base compass
        q, r = self.cq[self.pos], self.cr[self.pos]
        dq, dr = self.cq[mybase] - q, self.cr[mybase] - r
        x = math.sqrt(3.0) * (dq + dr / 2.0)
        y = 1.5 * dr
        nrm = torch.sqrt(x * x + y * y).clamp(min=1e-6)
        bd = hex_dist(dq, dr).float()
        onb = (bd == 0).float()
        ux, uy = torch.where(bd > 0, x / nrm, 0.0), torch.where(bd > 0, y / nrm, 0.0)
        # resource radar: res / (kmax * dist) summed in 6 direction sectors
        vq, vr = self.cq[self.valid_idx], self.cr[self.valid_idx]
        oq, or_ = vq[None, None] - q[..., None], vr[None, None] - r[..., None]  # [B, W, N]
        d = hex_dist(oq, or_).float()
        sec = self.sec_table[(oq + 2 * cfg.R) * (4 * cfg.R + 1) + (or_ + 2 * cfg.R)]
        vres = self.res[:, self.valid_idx][:, None, :].expand(B, W, -1)
        wgt = torch.where(d > 0, vres / (cfg.kmax * d.clamp(min=1.0)), torch.zeros_like(vres))
        radar = torch.zeros(B, W, 6, device=self.device).scatter_add_(2, sec, wgt)
        radar = torch.log1p(radar)
        scal = torch.stack([
            self.carry / cfg.carry_cap,
            (self.carry >= cfg.carry_cap - 1e-6).float(),
            torch.full_like(self.carry, self.t / cfg.T),
            onb, ux, uy,
        ], -1)
        scal = torch.cat([scal, radar], -1)
        dist_feat = torch.log1p(bd)[..., None] / 3.0
        return torch.cat([patch, scal, dist_feat], -1)

    def base_obs(self):
        """What the base sees (rung 3): a few global numbers, no map.
        Two inputs (alive_p, the per-deposit stock mean) still summarise deposits; the trained
        bases were trained on them, so they stay until a retrain (ADR 0007). Not shown anywhere."""
        cfg = self.cfg
        n = self.alive.float().sum(1)
        W = cfg.n_workers
        st = self.patch_stock()
        alive_p = (st >= 0.1 * self.patch_stock0).float().mean(1)
        cost = max(cfg.worker_cost, 1e-6)
        return torch.stack([
            torch.full_like(n, self.t / cfg.T),
            torch.full_like(n, 1.0 - self.t / cfg.T) * cfg.T / 1024.0,  # turns left, absolute scale
            (self.bank / cost).clamp(max=8.0) / 4.0,
            n / W,
            n / 8.0,
            self.can_buy().float(),
            self.res.sum(1) / self.stock0.clamp(min=1e-6),
            alive_p,
            (st / self.patch_stock0.clamp(min=1e-6)).clamp(max=2.0).mean(1),
            self.carry.sum(1) / (cfg.carry_cap * 8.0),
            self.stock0 / 500.0,           # how rich this map was at the start
            self.res.sum(1) / 500.0,       # minerals on the map now
        ], -1)

    BASE_OBS_DIM = 12

    # ------------------------------------------------------------------ eval helpers
    def end_stats(self):
        return dict(
            delivered=self.delivered[:, 0],
            bank=self.bank,
            workers=self.alive.float().sum(1),
            bought=self.bought.float(),
            stock_frac=self.stock_frac(),
            stripped_frac=self.stripped_frac(),
            from_regrowth=self.delivered[:, 0] + self.carry.sum(1) - (self.stock0 - self.res.sum(1)),
        )
