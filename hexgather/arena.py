"""Arena: a minimal two-team combat env on a hex map (experiments/2026-12-18-text-units).

The barracks' training ground and the skirmish field. Kept as small as a clean RL env can be:

  map     a hexagon of radius R (same axial grid as HexGather), a few random rocks (impassable),
          team 0 spawns at random in the west strip, team 1 in the east (sides swap at random)
  units   hp 10, all alike; what differs between unit types is only the policy (= its reward)
  actions 0 wait, 1..6 move along DIRS, 7 melee: 3 damage to the weakest adjacent enemy,
          8 shoot: 1 damage to the nearest enemy within SHOOT_RANGE hexes (ties: weakest)
  order   1. moves, simultaneous; a unit may not enter a rock, the rim, or a hex another unit
             ends in (both movers bounce; a few passes resolve chains)
          2. attacks, simultaneous, from the positions after moves  3. deaths  4. t += 1
  end     a team is wiped out (the other wins), or t == T (the team with more hp left, as a share
          of its starting hp, wins; equal = draw). A finished fight is frozen until t == T, so all
          envs reset together (synchronised episodes, like HexGather).

step() returns per-unit menu counts in FIGHT_MENU order (hexgather/menu.py), the mask of units
that acted this turn, and per-unit done flags (died, or the fight ended).

Observation per unit (egocentric, team-relative, any team sizes):
  patch of radius obs_k: [passable, ally hp, enemy hp] per cell, then own hp, time, allies /
  enemies alive (share), nearest enemy (unit vector, log distance, adjacent?, in range?),
  nearest ally (unit vector, log distance), enemy and ally hp radar in 6 direction sectors.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch

import numpy as np

from .env import DIRS, hex_dist, sector_of
from .menu import FIGHT_MENU

N_ACTIONS = 9
A_NOOP, A_MELEE, A_SHOOT = 0, 7, 8
FIGHT_COUNTS = list(FIGHT_MENU)


@dataclass
class ArenaConfig:
    R: int = 6
    obs_k: int = 3
    T: int = 48
    n_a: int = 3            # units in team 0 (the learner's side in the barracks)
    n_b: int = 3
    hp: float = 10.0
    melee_dmg: float = 3.0
    shoot_dmg: float = 1.0
    shoot_range: int = 4
    rock_frac: float = 0.06
    spawn_depth: int = 3    # spawn strip: x = q + r/2 within spawn_depth of the west / east rim

    def to_dict(self):
        return asdict(self)


class Arena:
    def __init__(self, cfg: ArenaConfig, B: int, device="cuda"):
        self.cfg, self.B, self.device = cfg, B, torch.device(device)
        R, P = cfg.R, cfg.obs_k
        self.P = P
        self.S = S = 2 * R + 1 + 2 * P
        dev = self.device
        idx = torch.arange(S * S)
        self.cq = (idx // S - (R + P)).to(dev)
        self.cr = (idx % S - (R + P)).to(dev)
        self.valid = hex_dist(self.cq, self.cr) <= R
        self.x = self.cq.float() + self.cr.float() / 2.0
        self.dir_off = torch.tensor([0] + [dq * S + dr for dq, dr in DIRS] + [0, 0], device=dev)
        self.nbr_off = torch.tensor([dq * S + dr for dq, dr in DIRS], device=dev)
        offs = [(dq, dr) for dq in range(-P, P + 1) for dr in range(-P, P + 1)
                if (abs(dq) + abs(dr) + abs(dq + dr)) // 2 <= P]
        self.patch_off = torch.tensor([dq * S + dr for dq, dr in offs], device=dev)
        self.centre = offs.index((0, 0))
        rng = np.arange(-2 * R, 2 * R + 1)
        DQ, DR = np.meshgrid(rng, rng, indexing="ij")
        self.sec_table = torch.tensor(sector_of(DQ, DR), device=dev).reshape(-1)
        self.U = U = cfg.n_a + cfg.n_b
        self.team = torch.tensor([0] * cfg.n_a + [1] * cfg.n_b, device=dev)
        self.same = self.team[:, None] == self.team[None]
        self.eye = torch.eye(U, dtype=torch.bool, device=dev)
        self.n_cells = len(offs)
        self.obs_dim = self.n_cells * 3 + 24
        self.west = self.valid & (self.x <= -(R - cfg.spawn_depth))
        self.east = self.valid & (self.x >= R - cfg.spawn_depth)
        assert int(self.west.sum()) >= max(cfg.n_a, cfg.n_b), "spawn strip too small for this many units"
        self.t = 0

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int):
        cfg, B, n = self.cfg, self.B, self.S * self.S
        g = torch.Generator().manual_seed(seed)
        valid, west, east = self.valid.cpu(), self.west.cpu(), self.east.cpu()
        rock = (torch.rand(B, n, generator=g) < cfg.rock_frac) & valid & ~west & ~east
        swap = torch.rand(B, generator=g) < 0.5
        sc = torch.rand(B, n, generator=g)
        side0 = torch.where(swap[:, None], east[None], west[None])
        side1 = torch.where(swap[:, None], west[None], east[None])
        s0 = torch.where(side0, sc, torch.full_like(sc, -1.0)).topk(cfg.n_a, 1).indices
        s1 = torch.where(side1, sc, torch.full_like(sc, -1.0)).topk(cfg.n_b, 1).indices
        dev = self.device
        self.rock = rock.to(dev)
        self.free = self.valid[None] & ~self.rock
        self.swap = swap.to(dev)
        self.pos = torch.cat([s0, s1], 1).to(dev)
        self.hp = torch.full((B, self.U), cfg.hp, device=dev)
        self.alive = torch.ones(B, self.U, dtype=torch.bool, device=dev)
        self.over = torch.zeros(B, dtype=torch.bool, device=dev)
        self.winner = torch.full((B,), -2, dtype=torch.long, device=dev)  # -2 running, -1 draw, 0 / 1 team
        self.end_t = torch.full((B,), cfg.T, dtype=torch.long, device=dev)
        self.t = 0
        self.last_hits = torch.zeros(B, self.U, self.U, device=dev)
        return self.obs()

    # ------------------------------------------------------------------ geometry
    def dists(self):
        q, r = self.cq[self.pos], self.cr[self.pos]
        dq = q[:, None, :] - q[:, :, None]  # [B, i, j] = q_j - q_i
        dr = r[:, None, :] - r[:, :, None]
        return dq, dr, hex_dist(dq, dr)

    def enemy_mask(self):
        al = self.alive
        return (~self.same)[None] & al[:, None, :] & al[:, :, None]

    def ally_mask(self):
        al = self.alive
        return (self.same & ~self.eye)[None] & al[:, None, :] & al[:, :, None]

    # ------------------------------------------------------------------ step
    def step(self, a: torch.Tensor):
        cfg, B, U = self.cfg, self.B, self.U
        active = self.alive & ~self.over[:, None]
        act = torch.where(active, a, torch.zeros_like(a))
        # 1. moves
        pos = self.pos
        mv = (act >= 1) & (act <= 6)
        want = pos + self.dir_off[act]
        want = torch.where(mv & self.free.gather(1, want), want, pos)
        n = self.S * self.S
        for _ in range(4):
            occ = torch.zeros(B, n, device=self.device).scatter_add_(1, want, self.alive.float())
            clash = (occ.gather(1, want) > 1.5) & (want != pos)
            want = torch.where(clash, pos, want)
        moved = (want != pos) & active
        self.pos = want
        # 2. attacks
        dq, dr, d = self.dists()
        enemy = self.enemy_mask()
        jidx = torch.arange(U, device=self.device).float()
        inf = torch.full_like(d, 1e9, dtype=torch.float)
        mc = enemy & (d == 1)
        tm = torch.where(mc, self.hp[:, None, :] + jidx * 1e-3, inf).argmin(-1)
        dm = (act == A_MELEE) & mc.any(-1)
        scand = enemy & (d <= cfg.shoot_range)
        ts = torch.where(scand, d.float() + self.hp[:, None, :] / 100.0 + jidx * 1e-4, inf).argmin(-1)
        ds = (act == A_SHOOT) & scand.any(-1)
        oh = torch.nn.functional.one_hot
        dmg = (oh(tm, U).float() * (dm.float() * cfg.melee_dmg)[..., None]
               + oh(ts, U).float() * (ds.float() * cfg.shoot_dmg)[..., None])  # [B, attacker, target]
        self.last_hits = dmg
        taken = dmg.sum(1)
        dealt = dmg.sum(2)
        # 3. deaths
        self.hp = self.hp - taken
        died = self.alive & (self.hp <= 0)
        kills = ((dmg > 0) & died[:, None, :]).float().sum(-1)
        self.alive = self.alive & ~died
        self.t += 1
        # 4. end of the fight
        t0, t1 = self.team == 0, self.team == 1
        a0, a1 = self.alive[:, t0].any(1), self.alive[:, t1].any(1)
        hp = self.hp.clamp(min=0) * self.alive
        f0 = hp[:, t0].sum(1) / (t0.sum() * cfg.hp)
        f1 = hp[:, t1].sum(1) / (t1.sum() * cfg.hp)
        ending = ~self.over & (~a0 | ~a1 | torch.tensor(self.t >= cfg.T, device=self.device))
        w = torch.where(f0 > f1 + 1e-6, 0, torch.where(f1 > f0 + 1e-6, 1, -1))
        w = torch.where(~a1 & a0, 0, torch.where(~a0 & a1, 1, w))
        self.winner = torch.where(ending, w, self.winner)
        self.end_t = torch.where(ending, torch.full_like(self.end_t, self.t), self.end_t)
        win = (ending[:, None] & (self.team[None] == self.winner[:, None]) & self.alive).float()
        self.over = self.over | ending
        # menu counts (FIGHT_COUNTS order), after this turn's moves and deaths
        ally = self.ally_mask()
        near = (ally & (d <= 2)).float().sum(-1)
        en2 = self.enemy_mask()
        edist = torch.where(en2, d, torch.full_like(d, 2 * cfg.R)).min(-1).values.float()
        edist = torch.where(en2.any(-1), edist, torch.zeros_like(edist))
        idle = active & ~moved & ~dm & ~ds
        survived = active & ~died
        counts = torch.stack([dealt, taken, kills, survived.float(), near, edist,
                              moved.float(), idle.float(), win], -1) * active[..., None].float()
        done = active & (died | self.over[:, None])
        self._dm, self._ds, self._moved = dm, ds, moved
        return self.obs(), counts, active, done

    # ------------------------------------------------------------------ obs
    def obs(self):
        cfg, B, U = self.cfg, self.B, self.U
        n = self.S * self.S
        idx = self.pos[..., None] + self.patch_off  # [B, U, C]
        flat = idx.view(B, -1)
        free = self.free.gather(1, flat).view(B, U, -1).float()
        hpa = self.hp.clamp(min=0) * self.alive / cfg.hp
        grid = torch.zeros(B, 2, n, device=self.device)
        for k in (0, 1):
            grid[:, k].scatter_add_(1, self.pos, hpa * (self.team == k).float()[None])
        own = grid[:, self.team]          # [B, U, n]
        oth = grid[:, 1 - self.team]
        ally = own.gather(2, idx)
        ally[:, :, self.centre] -= hpa     # not yourself
        enemy = oth.gather(2, idx)
        patch = torch.stack([free, ally.clamp(min=0), enemy], -1).view(B, U, -1)
        dq, dr, d = self.dists()
        enemy_m, ally_m = self.enemy_mask(), self.ally_mask()
        x = math.sqrt(3.0) * (dq + dr / 2.0)
        y = 1.5 * dr
        nrm = torch.sqrt(x * x + y * y).clamp(min=1e-6)
        df = d.float()

        def nearest(m):
            j = torch.where(m, df, torch.full_like(df, 1e9)).argmin(-1, keepdim=True)
            has = m.any(-1).float()
            dd = df.gather(2, j).squeeze(-1)
            ux = (x / nrm).gather(2, j).squeeze(-1) * has
            uy = (y / nrm).gather(2, j).squeeze(-1) * has
            return ux, uy, torch.log1p(dd * has) / 3.0, dd, has

        eux, euy, eld, ed, eh = nearest(enemy_m)
        aux, auy, ald, _, _ = nearest(ally_m)
        R = cfg.R
        sec = self.sec_table[(dq + 2 * R) * (4 * R + 1) + (dr + 2 * R)]  # [B, i, j]
        wj = hpa[:, None, :] / df.clamp(min=1.0)
        er = torch.zeros(B, U, 6, device=self.device).scatter_add_(2, sec, torch.where(enemy_m, wj, 0.0))
        ar = torch.zeros(B, U, 6, device=self.device).scatter_add_(2, sec, torch.where(ally_m, wj, 0.0))
        t0 = (self.team == 0).float()
        al = self.alive.float()
        n0, n1 = (al * t0).sum(1) / t0.sum(), (al * (1 - t0)).sum(1) / (1 - t0).sum()
        mine = torch.where(self.team[None] == 0, n0[:, None], n1[:, None])
        theirs = torch.where(self.team[None] == 0, n1[:, None], n0[:, None])
        scal = torch.stack([
            hpa, torch.full_like(hpa, self.t / cfg.T), mine, theirs,
            eux, euy, eld, ((ed == 1) & (eh > 0)).float(), ((ed <= cfg.shoot_range) & (eh > 0)).float(),
            aux, auy, ald,
        ], -1)
        scal = torch.cat([scal, torch.log1p(er), torch.log1p(ar)], -1)
        return torch.cat([patch, scal], -1)

    # ------------------------------------------------------------------ scripted bots
    def scripted(self, kind: str, gen: torch.Generator | None = None, eps: float = 0.05):
        """Actions [B, U] of a scripted bot for every unit (take the slots you need).
        dummy   stands still (a punching bag)
        rusher  walks to the nearest enemy and melees it
        kiter   keeps 3-4 hexes from the nearest enemy and shoots; backs off when it gets close
        turret  never moves; melees an adjacent enemy, else shoots the nearest one in range
        eps: share of random actions, so a counter cannot learn one exact script."""
        B, U = self.B, self.U
        if kind == "dummy":
            return torch.zeros(B, U, dtype=torch.long, device=self.device)
        dq, dr, d = self.dists()
        em = self.enemy_mask()
        df = torch.where(em, d.float(), torch.full_like(d, 10 ** 6, dtype=torch.float))
        de, j = df.min(-1)
        has = em.any(-1)
        tgt = self.pos.gather(1, j)
        tq, tr = self.cq[tgt], self.cr[tgt]
        n = self.S * self.S
        occ = torch.zeros(B, n, device=self.device).scatter_add_(1, self.pos, self.alive.float())
        cand = self.pos[..., None] + self.nbr_off  # [B, U, 6]
        ok = self.free.gather(1, cand.view(B, -1)).view(B, U, 6) & (occ.gather(1, cand.view(B, -1)).view(B, U, 6) < 0.5)
        nd = hex_dist(tq[..., None] - self.cq[cand], tr[..., None] - self.cr[cand]).float()
        closer = torch.where(ok, nd, torch.full_like(nd, 1e9)).min(-1)
        farther = torch.where(ok, nd, torch.full_like(nd, -1e9)).max(-1)
        a = torch.zeros(B, U, dtype=torch.long, device=self.device)
        approach = torch.where(closer.values < de, closer.indices + 1, torch.zeros_like(a))
        if kind == "rusher":
            a = torch.where(de <= 1, torch.full_like(a, A_MELEE), approach)
            a = torch.where((a == 0) & (de <= self.cfg.shoot_range), torch.full_like(a, A_SHOOT), a)
        elif kind == "turret":
            a = torch.where(de <= 1, torch.full_like(a, A_MELEE),
                            torch.where(de <= self.cfg.shoot_range, torch.full_like(a, A_SHOOT), a))
        elif kind == "kiter":
            back = torch.where(farther.values > de, farther.indices + 1, torch.full_like(a, A_SHOOT))
            a = torch.where(de <= 2, back, torch.where(de <= self.cfg.shoot_range, torch.full_like(a, A_SHOOT), approach))
            a = torch.where((de <= 1) & (a == A_SHOOT), torch.full_like(a, A_MELEE), a)
        else:
            raise ValueError(f"unknown scripted bot {kind!r}")
        a = torch.where(has, a, torch.zeros_like(a))
        if eps > 0:
            rnd = torch.randint(0, N_ACTIONS, (B, U), device=self.device, generator=gen)
            flip = torch.rand(B, U, device=self.device, generator=gen) < eps
            a = torch.where(flip, rnd, a)
        return a


SCRIPTED = ("dummy", "rusher", "kiter", "turret")
