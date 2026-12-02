"""HexGather: a vectorized top-down hex-grid resource-gathering environment.

One hexagon-shaped map (axial coords, pointy-top), one base, and minerals that
live hex by hex on a smooth random FERTILITY FIELD (ADR 0008): every hex has its
own capacity K (fert), varying gradually across the map, with real barren
ground (K = 0, nothing ever grows) between rich and thin areas. Each hex starts
full (res = K). Growth per turn is the plain logistic law plus a spread term:

    r <- r + (growth * r + seed_rate * mean of the 6 neighbours) * (1 - r / K)

no clamps: with K >= k_min the step never overshoots K (see regrow()). A hex
picked to zero has no growth of its own and refills only by spread from its
neighbours. There is no patch, cluster or deposit object anywhere.

Map-level measures (ADR 0007), the same in docs/gather-sim.js:
  stock_frac     minerals on the map / minerals at the start (= share of total
                 capacity, since every hex starts full)
  stripped_frac  share of fertile hexes that are stripped: holding less than
                 STRIP_FRAC of their capacity (every fertile hex starts full,
                 so every fertile hex counts from turn 0).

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

Base -> worker signals (rung 3, off by default; experiments/2026-12-02-gather-base-signals):
  post_state (A)  every worker's observation ends with N_POSTED numbers the base posts, the same for
                  all its workers: bank / worker cost (capped at 8, /4), workers / 8, minerals on the
                  map / total capacity, share of fertile hexes stripped, regrowth now / its maximum.
  n_dials (B)     then n_dials dial values in DIAL_LEVELS. The base sets them on its decision turns
                  (step(..., dials=)), they hold in between, and workers read them from the next turn.
                  No meaning is assigned: base and workers learn it from reward.
  post_mode / dial_mode ("real" | "zero" | "shuffle") ablate what workers read, for evaluation only.

Actions: 0 noop, 1..6 move along DIRS[a-1], 7 gather, 8 drop off.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch

# axial (dq, dr), pointy-top, screen y down: E, NE, NW, W, SW, SE
DIRS = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
N_ACTIONS = 9
A_NOOP, A_GATHER, A_DROP = 0, 7, 8
STRIP_FRAC = 0.05  # a hex holding under 5% of its capacity holds "essentially none"
N_POSTED = 5      # A: bank (in workers' cost), workforce, minerals / capacity, stripped share, regrowth share
DIAL_LEVELS = (-1.0, 0.0, 1.0)  # B: the value a worker reads for dial setting 0, 1, 2


@dataclass
class EnvConfig:
    R: int = 10              # map radius in hexes (map has 3R(R+1)+1 cells)
    obs_k: int = 4           # egocentric patch radius (61 cells at k=4)
    T: int = 256             # steps per episode
    n_workers: int = 1
    # fertility field (ADR 0008): blurred white noise -> capacity K per hex
    fert_blur: int = 10      # hex-neighbour smoothing passes (length scale ~ sqrt(passes) hexes)
    barren_min: float = 0.45  # per-map share of the map left barren (K = 0), drawn uniformly in [min, max]
    barren_max: float = 0.75
    fert_top: float = 0.95   # noise quantile at which K reaches kmax (the top 5% of hexes are at kmax)
    kmax: float = 10.0       # highest capacity of any hex
    k_min: float = 1.0       # a hex whose K would be under this is barren (keeps the logistic step from overshooting)
    growth: float = 0.01     # logistic regrowth rate per step
    seed_rate: float = 0.002  # spread: growth from the neighbour mean (ADR 0008: was 0.005)
    gather_rate: float = 2.0
    carry_cap: float = 6.0
    reward_scale: float = 0.1
    reward_mode: str = "own"  # own: a worker is paid for its own drop-offs; team: every worker gets the team mean
    n_start: int = 0          # rung 3: workers alive at t=0 (0 = all n_workers slots)
    worker_cost: float = 0.0  # rung 3: bank cost of one more worker (0 = no buying)
    # base -> worker signals (rung 3; both off = the game of ADR 0008, unchanged)
    post_state: bool = False  # A: every worker also sees N_POSTED numbers the base posts (posted())
    n_dials: int = 0          # B: dials the base sets (DIAL_LEVELS each), held between its decisions, every worker reads them

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "EnvConfig":
        """Load a saved config, dropping keys of the old deposit map generator (n_patches, ...)."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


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
        # the no-clamp logistic step (regrow) stays inside [0, K] only under this bound
        assert cfg.growth + cfg.seed_rate * cfg.kmax / cfg.k_min < 1.0, "growth/spread too fast for k_min"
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
        self.n_posted = N_POSTED if cfg.post_state else 0
        self.obs_dim = self.n_patch_cells * self.n_ch + 13 + self.n_posted + cfg.n_dials
        self.base_obs_dim = self.BASE_OBS_DIM + cfg.n_dials
        # evaluation ablations of what workers read (the base always sees the truth):
        # "real" | "zero" | "shuffle" (workers in env b read env perm[b]'s numbers at the same turn)
        self.post_mode = self.dial_mode = "real"
        self.perm = None
        self.t = 0

    # ------------------------------------------------------------------ maps
    def blur(self, z: torch.Tensor, valid: torch.Tensor, passes: int) -> torch.Tensor:
        """Repeated hex-neighbour averaging over valid cells (z: [B, S*S], valid: [S*S] bool)."""
        S, vf = self.S, valid.float()
        z = z * vf
        cnt = vf.clone()
        for dq, dr in DIRS:
            cnt = cnt + torch.roll(vf, -(dq * S + dr))
        for _ in range(passes):
            acc = z.clone()
            for dq, dr in DIRS:
                acc += torch.roll(z, -(dq * S + dr), dims=1)
            z = acc / cnt.clamp(min=1.0) * vf
        return z

    def generate(self, seed: int, B: int | None = None):
        """Random maps, deterministic in seed (generated on CPU).

        Fertility: white noise, blurred (fert_blur passes), standardised per map. A per-map
        barren share q ~ U[barren_min, barren_max] sets the threshold t = quantile(z, q);
        K = kmax * clip((z - t) / (quantile(z, fert_top) - t), 0, 1), and K < k_min -> 0.
        So capacity rises smoothly from the edge of barren ground to kmax in the richest spots,
        and maps differ in layout and in how much of them is fertile.
        Base: a hex at most R-2 from the centre whose surroundings (capacity within 4 hexes)
        rank between the 40th and 90th percentile of such hexes on that map: next to
        fertile ground, not stranded in a desert, not always on the richest spot. Its own
        hex is made barren. Every hex starts full."""
        cfg, S = self.cfg, self.S
        B = B or self.B
        g = torch.Generator().manual_seed(seed)
        cq, cr, valid = self.cq.cpu(), self.cr.cpu(), self.valid.cpu()
        n = S * S
        vi = torch.nonzero(valid).squeeze(1)
        # blur over the whole padded square (a torus), not only the map: the same smoothing
        # everywhere, so the rim is no richer or poorer than the middle
        z = self.blur(torch.randn(B, n, generator=g), torch.ones(n, dtype=torch.bool), cfg.fert_blur)
        zv = z[:, vi]
        zv = (zv - zv.mean(1, keepdim=True)) / zv.std(1, keepdim=True).clamp(min=1e-9)
        q = cfg.barren_min + (cfg.barren_max - cfg.barren_min) * torch.rand(B, 1, generator=g)
        srt = zv.sort(1).values
        nv = zv.shape[1]
        thr = srt.gather(1, (q * (nv - 1)).round().long())
        top = srt[:, [round(cfg.fert_top * (nv - 1))]]
        kv = cfg.kmax * ((zv - thr) / (top - thr).clamp(min=1e-6)).clamp(0.0, 1.0)
        kv = torch.where(kv < cfg.k_min, torch.zeros_like(kv), kv)
        fert = torch.zeros(B, n)
        fert[:, vi] = kv
        # base: surroundings between the 40th and 90th percentile of candidate hexes
        dd = hex_dist(cq[vi][:, None] - cq[vi][None], cr[vi][:, None] - cr[vi][None])  # [nv, nv]
        near = (dd <= 4).float()
        local = kv @ near  # [B, nv] capacity within 4 hexes
        cand = (hex_dist(cq[vi], cr[vi]) <= cfg.R - 2)
        lc = torch.where(cand[None], local, torch.full_like(local, float("nan")))
        lo = torch.nanquantile(lc, 0.4, dim=1, keepdim=True)
        hi = torch.nanquantile(lc, 0.9, dim=1, keepdim=True)
        w = (cand[None] & (local >= lo) & (local <= hi)).float()
        base = vi[torch.multinomial(w, 1, generator=g).squeeze(1)]
        fert[torch.arange(B), base] = 0.0
        return dict(base=base, res=fert.clone(), fert=fert)

    def load(self, maps: dict):
        dev, cfg = self.device, self.cfg
        B = maps["res"].shape[0]
        self.B = B
        self.res = maps["res"].to(dev).float().clone()
        self.fert = maps["fert"].to(dev).float().clone()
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
        self.dials = torch.zeros(B, cfg.n_dials, device=dev)  # B: current dial values (DIAL_LEVELS), 0 until the base sets them
        self.stock0 = self.res.sum(1).clone()
        self.cap_total = self.fert.sum(1)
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

    def regrowth_frac(self):
        """Logistic regrowth right now as a share of its maximum (every fertile hex at K/2)."""
        K = self.fert
        r = torch.where(K > 0, self.res * (1.0 - self.res / K.clamp(min=1e-9)), torch.zeros_like(K))
        return r.sum(1) / (0.25 * self.cap_total).clamp(min=1e-6)

    def posted(self):
        """A: what the base posts to its workers, [B, N_POSTED], the same for every worker of an env.
        Mirrored by Game.posted() in docs/gather-sim.js."""
        cost = max(self.cfg.worker_cost, 1e-6)
        return torch.stack([
            (self.bank / cost).clamp(max=8.0) / 4.0,          # bank, in units of a worker's cost (capped at 8)
            self.alive.float().sum(1) / 8.0,                   # workers alive / 8
            self.res.sum(1) / self.cap_total.clamp(min=1e-6),  # minerals on the map, share of total capacity
            self.stripped_frac(),                              # share of fertile hexes stripped
            self.regrowth_frac(),                              # regrowth now, share of its maximum
        ], -1)

    def _ablate(self, x: torch.Tensor, mode: str):
        if mode == "real":
            return x
        if mode == "zero":
            return torch.zeros_like(x)
        if mode == "shuffle":
            return x[self.perm]
        raise ValueError(mode)

    def signals(self):
        """[B, n_posted + n_dials]: the extra inputs every worker of an env reads (A then B)."""
        parts = []
        if self.cfg.post_state:
            parts.append(self._ablate(self.posted(), self.post_mode))
        if self.cfg.n_dials:
            parts.append(self._ablate(self.dials, self.dial_mode))
        return torch.cat(parts, -1) if parts else torch.zeros(self.B, 0, device=self.device)

    # ------------------------------------------------------------------ step
    @property
    def bank(self):
        return self.delivered[:, 0] - self.spent

    def can_buy(self):
        c = self.cfg
        return (c.worker_cost > 0) & (self.bank + 1e-3 >= c.worker_cost) & ~self.alive.all(1)

    def step(self, a: torch.Tensor, buy: torch.Tensor | None = None, dials: torch.Tensor | None = None):
        """a: [B, W] long; buy: [B] bool (rung 3); dials: [B, n_dials] long setting index into
        DIAL_LEVELS, passed on the base's decision turns only (held otherwise; workers read the
        new values from the next observation on). Returns obs, reward [B, W], done (bool).
        The base's own reward (bank change) is in self.base_reward [B]."""
        cfg, B, W = self.cfg, self.B, self.cfg.n_workers
        if dials is not None and cfg.n_dials:
            self.dials = torch.tensor(DIAL_LEVELS, device=self.device)[dials]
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
        """dr = (growth * r + seed_rate * nb) * (1 - r/K): logistic growth from what the hex holds,
        plus spread from the neighbour mean nb, both slowing softly to zero as r approaches K.
        No clamps needed: for 0 <= r <= K, K - r' = (K - r) * (1 - (growth*r + seed_rate*nb)/K), and
        growth*r + seed_rate*nb <= (growth + seed_rate*kmax/k_min) * K < K, so 0 <= r' <= K."""
        cfg, S = self.cfg, self.S
        r = self.res
        nb = torch.zeros_like(r)
        for dq, dr in DIRS:
            nb += torch.roll(r, -(dq * S + dr), dims=1)
        nb = nb / 6.0
        K = self.fert
        room = torch.where(K > 0, 1.0 - r / K.clamp(min=1e-9), torch.zeros_like(r))
        self.res = r + (cfg.growth * r + cfg.seed_rate * nb) * room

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
        out = [patch, scal, dist_feat]
        if self.n_posted or cfg.n_dials:
            out.append(self.signals()[:, None, :].expand(B, W, -1))
        return torch.cat(out, -1)

    def base_obs(self):
        """What the base sees (rung 3): a few map-wide numbers, no map and no clusters (ADR 0008)."""
        cfg = self.cfg
        n = self.alive.float().sum(1)
        W = cfg.n_workers
        cost = max(cfg.worker_cost, 1e-6)
        return torch.stack([
            torch.full_like(n, self.t / cfg.T),
            torch.full_like(n, 1.0 - self.t / cfg.T) * cfg.T / 1024.0,  # turns left, absolute scale
            (self.bank / cost).clamp(max=8.0) / 4.0,
            n / W,
            n / 8.0,
            self.can_buy().float(),
            self.res.sum(1) / self.cap_total.clamp(min=1e-6),  # minerals on the map, share of total capacity
            self.stripped_frac(),                              # share of fertile hexes stripped
            self.regrowth_frac(),                              # regrowth now, share of its maximum
            self.carry.sum(1) / (cfg.carry_cap * 8.0),
            self.cap_total / 1000.0,       # how rich this map is (total capacity)
            self.res.sum(1) / 1000.0,      # minerals on the map now
            *self.dials.unbind(-1),        # B: the dials it has set (none when n_dials = 0)
        ], -1)

    BASE_OBS_DIM = 12  # without dials; an instance's base_obs_dim adds n_dials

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
