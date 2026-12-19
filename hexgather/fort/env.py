"""Fort env: units, buildings, trees and walls on a hex map. Vectorized over B worlds (torch).

The same code runs the drills (B = hundreds, GPU) and the live game (B = 1, CPU), so what a unit
sees when the player orders it is exactly what it saw in training.

Map: hexagon of radius R on a padded square (axial q, r; pointy-top), terrain per cell:
  GROUND (walkable), ROCK, TREE (holds up to 20 wood, regrows 0.05 a turn; workers chop it from a
  neighbouring hex once it holds a full log), WALL. Buildings stand on one hex each and block it while standing.
Buildings (BKIND): hall (value 3, hp 30, workers drop wood here), granary (5, 20), hut (1, 10),
  tent (2, 15). A building's value is what its side loses when it burns (partly, as hp goes).
Units: warriors (hp 10; 7 = melee 3 on the weakest adjacent enemy unit, else on the most valuable
  adjacent enemy building; 8 = shoot 1 at the nearest enemy unit within 3 hexes) and workers
  (hp 6; 7 = chop 1 wood from the richest neighbouring tree, carry up to 5; 8 = drop at a
  neighbouring own hall). Moves 1..6 along DIRS, simultaneous. Stacking rule: at most one warrior
  per hex (friend or foe); workers share hexes and pass through their own side's units freely; any
  enemy unit blocks. A mover bounces off rock, tree, wall, standing buildings, and any hex where the
  rule would break at the end of the turn; of several warriors wanting the same free hex the lowest
  slot gets it, and two warriors may swap hexes.
Orders: verb (0 none, 1 guard, 2 attack, 3 gather) + area (centre hex, radius). Part of the
  observation: a policy reads its order exactly as the player gives it.

step(a) -> per-unit counts in COUNTS order and per-building damage this turn (share of max hp).
obs() -> [B, U, OBS_DIM] egocentric, team-relative observation for every unit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ..env import DIRS, hex_dist, sector_of

GROUND, ROCK, TREE, WALL = 0, 1, 2, 3
WARRIOR, WORKER = 0, 1
NONE, GUARD, ATTACK, GATHER, MOVE = 0, 1, 2, 3, 4
VERBS = {"none": NONE, "guard": GUARD, "attack": ATTACK, "gather": GATHER, "move": MOVE}  # move: workers only
A_WAIT, A_HIT, A_SHOOT = 0, 7, 8
N_ACTIONS = 9
# kind: (name, value, max hp)
BKIND = {1: ("hall", 3.0, 30.0), 2: ("granary", 5.0, 20.0), 3: ("hut", 1.0, 10.0), 4: ("tent", 2.0, 15.0)}
BNAME = {v[0]: k for k, v in BKIND.items()}
UNIT_HP = {WARRIOR: 10.0, WORKER: 6.0}
MELEE, SHOT, SHOT_RANGE = 3.0, 1.0, 3
CARRY = 5.0
WOOD_MAX, WOOD_REGROW = 20.0, 0.05  # a tree holds up to 20 wood and regrows 0.05 a turn (never disappears)
COUNTS = ["damage_dealt", "damage_taken", "kills", "alive", "in_area", "near_allies", "walked", "idle"]


@dataclass
class FortConfig:
    R: int = 16           # map radius (was 8 before play-testing: everything jammed)
    obs_k: int = 3
    n_units: int = 8      # unit slots
    n_bld: int = 8        # building slots


class Fort:
    def __init__(self, cfg: FortConfig, B: int, device="cpu"):
        self.cfg, self.B, self.device = cfg, B, torch.device(device)
        R, P = cfg.R, cfg.obs_k
        self.P, self.S = P, 2 * R + 1 + 2 * P
        S, dev = self.S, self.device
        self.n = S * S
        idx = torch.arange(self.n)
        self.cq = (idx // S - (R + P)).to(dev)
        self.cr = (idx % S - (R + P)).to(dev)
        self.valid = hex_dist(self.cq, self.cr) <= R
        self.dir_off = torch.tensor([0] + [dq * S + dr for dq, dr in DIRS] + [0, 0], device=dev)
        self.nbr_off = torch.tensor([dq * S + dr for dq, dr in DIRS], device=dev)
        offs = [(dq, dr) for dq in range(-P, P + 1) for dr in range(-P, P + 1)
                if (abs(dq) + abs(dr) + abs(dq + dr)) // 2 <= P]
        self.patch_off = torch.tensor([dq * S + dr for dq, dr in offs], device=dev)
        self.patch_dq = torch.tensor([o[0] for o in offs], device=dev)
        self.patch_dr = torch.tensor([o[1] for o in offs], device=dev)
        self.centre = offs.index((0, 0))
        rng = np.arange(-2 * R - 2, 2 * R + 3)
        DQ, DR = np.meshgrid(rng, rng, indexing="ij")
        self.sec_w = 4 * R + 5
        self.sec_table = torch.tensor(sector_of(DQ, DR), device=dev).reshape(-1)
        self.n_cells = len(offs)
        self.U, self.NB = cfg.n_units, cfg.n_bld
        self.obs_dim = self.n_cells * 6 + 53
        self.kval = torch.tensor([0.0] + [BKIND[k][1] for k in sorted(BKIND)], device=dev)
        self.kmax = torch.tensor([1.0] + [BKIND[k][2] for k in sorted(BKIND)], device=dev)
        self.t = 0

    def cell(self, q, r):
        R, P, S = self.cfg.R, self.P, self.S
        return (q + R + P) * S + (r + R + P)

    # ------------------------------------------------------------------ state
    def load(self, st: dict):
        """st: terrain [B,n] long, wood [B,n], bpos/bkind/bteam [B,NB] long, upos/uteam/ukind [B,U] long,
        ualive [B,U] bool, optional overb/ocell/orad [B,U], bhp [B,NB], uhp [B,U], ucarry [B,U]."""
        dev, B, U, NB = self.device, self.B, self.U, self.NB
        g = lambda k: st[k].to(dev)
        self.terrain, self.wood = g("terrain").long(), g("wood").float()
        self.bpos, self.bkind, self.bteam = g("bpos").long(), g("bkind").long(), g("bteam").long()
        self.bmax = self.kmax[self.bkind]
        self.bval = self.kval[self.bkind]
        self.bhp = g("bhp").float() if "bhp" in st else self.bmax.clone() * (self.bkind > 0)
        self.upos, self.uteam, self.ukind = g("upos").long(), g("uteam").long(), g("ukind").long()
        self.ualive = g("ualive").bool()
        hp0 = torch.where(self.ukind == WORKER, UNIT_HP[WORKER], UNIT_HP[WARRIOR])
        self.uhp = g("uhp").float() if "uhp" in st else hp0 * self.ualive
        self.ucarry = g("ucarry").float() if "ucarry" in st else torch.zeros(B, U, device=dev)
        z = torch.zeros(B, U, dtype=torch.long, device=dev)
        self.overb = g("overb").long() if "overb" in st else z.clone()
        self.ocell = g("ocell").long() if "ocell" in st else self.upos.clone()
        self.orad = g("orad").long() if "orad" in st else z.clone()
        self.frozen = torch.zeros(B, dtype=torch.bool, device=dev)
        self.last_hits = torch.zeros(B, U, U + NB, device=dev)
        zb = torch.zeros(B, U, dtype=torch.bool, device=dev)
        self.moved, self.hit, self.shot = zb, zb.clone(), zb.clone()
        self.chopped = torch.zeros(B, U, device=dev)
        self.wclaim = torch.full((B, U), -1, dtype=torch.long, device=dev)  # tree a worker has claimed (bots.plan_worker)
        self.dropped = torch.zeros(B, U, device=dev)
        self.t = 0

    def balive(self):
        return (self.bkind > 0) & (self.bhp > 0)

    def blocked_by_bld(self):
        m = torch.zeros(self.B, self.n, device=self.device)
        m.scatter_add_(1, self.bpos, self.balive().float())
        return m > 0

    def passable(self):
        return self.valid[None] & (self.terrain == GROUND) & ~self.blocked_by_bld()

    def uhp0(self):
        return torch.where(self.ukind == WORKER, UNIT_HP[WORKER], UNIT_HP[WARRIOR])

    # ------------------------------------------------------------------ distance fields (for scripted units)
    def field(self, target: torch.Tensor, iters: int | None = None, block: torch.Tensor | None = None):
        """target [B, K, n] bool -> [B, K, n] walking distance to the nearest target cell over terrain
        (units don't count; targets 0, a neighbour of a blocked target is 1). Not reached within
        `iters` (default 2R + 6, enough for any route on the map): 1e4."""
        iters = iters or 2 * self.cfg.R + 6
        B, K, S = target.shape[0], target.shape[1], self.S
        big = 1e4
        pas = self.passable().view(B, 1, S, S)
        if block is not None:  # per-row extra blocked hexes [B, K, n] (e.g. warriors holding their spot)
            pas = pas & ~block.view(B, K, S, S)
        tg = target.view(B, K, S, S)
        d = torch.where(tg, 0.0, big)
        buf = torch.full((B, K, S + 2, S + 2), big, device=self.device)
        offs = [(1 + dq, 1 + dr) for dq, dr in DIRS]
        for _ in range(iters):
            buf[:, :, 1:-1, 1:-1] = d
            m = d
            for i, j in offs:
                m = torch.minimum(m, buf[:, :, i:i + S, j:j + S] + 1.0)
            d = torch.where(tg, 0.0, torch.where(pas, m, d))
        return d.view(B, K, self.n)

    def team_occ(self, cells=None):
        """[B, 2, n]: live units of team 0 / 1 on each cell (at `cells` [B, U], default their positions)."""
        cells = self.upos if cells is None else cells
        occ = torch.zeros(self.B, 2, self.n, device=self.device)
        for k in (0, 1):
            occ[:, k].scatter_add_(1, cells, (self.ualive & (self.uteam == k)).float())
        return occ

    def other_team_index(self, cells, sl=slice(None)):
        """Flat index into team_occ().view(B, 2n) of the *other* team's count at cells [B, k, ...]."""
        t = (1 - self.uteam[:, sl].clamp(0, 1))
        while t.dim() < cells.dim():
            t = t[..., None]
        return (t * self.n + cells).reshape(cells.shape[0], -1)

    def walk_to(self, tmask: torch.Tensor, sl: slice, no_side: torch.Tensor | None = None,
                block: torch.Tensor | None = None):
        """Step the units in slots sl down the walking-distance field to the nearest cell of tmask [B, k, n].
        Blocked hexes for a mover: any enemy unit's, and for a warrior any other warrior's (the stacking
        rule). When units block every closer hex, sidestep to a free hex no farther away (random tie
        break), so a unit goes around a friendly warrior instead of waiting behind it.
        Returns (action [B, k], improved [B, k], reachable [B, k])."""
        B = self.B
        f = self.field(tmask, block=block)
        pos = self.upos[:, sl]
        k = pos.shape[1]
        cand = pos[..., None] + self.nbr_off  # [B,k,6]
        enemy_on = self.team_occ().view(B, -1).gather(1, self.other_team_index(cand, sl)).view(B, k, 6) > 0.5
        war = (self.ukind == WARRIOR) & self.ualive
        wocc = torch.zeros(B, self.n, device=self.device).scatter_add_(1, self.upos, war.float()) > 0.5
        war_on = wocc.gather(1, cand.view(B, -1)).view(B, k, 6) & war[:, sl, None]
        terrain_ok = self.passable().gather(1, cand.view(B, -1)).view(B, k, 6)
        ok = terrain_ok & ~enemy_on & ~war_on
        fall = f.gather(2, cand)
        here = f.gather(2, pos[..., None]).squeeze(-1)
        fv = torch.where(ok, fall, torch.full(cand.shape, 1e9, device=self.device))
        best, j = fv.min(-1)
        better = best < here - 1e-6
        # blocked by units only: sidestep (no farther from the target), random among the options
        unit_blocked = ~better & (torch.where(terrain_ok, fall, torch.full_like(fall, 1e9)).min(-1).values < here - 1e-6)
        side = ok & (fall <= here[..., None] + 1e-6)
        js = torch.where(side, torch.rand(cand.shape, device=self.device), torch.full(cand.shape, -1.0, device=self.device)).argmax(-1)
        can_side = unit_blocked & side.any(-1)
        if no_side is not None:
            can_side = can_side & ~no_side
        a = torch.where(better, j + 1, torch.where(can_side, js + 1, torch.zeros_like(j)))
        return a, better | can_side, here < 1e3

    def walk(self, tcell: torch.Tensor, sl: slice):
        """walk_to a single target cell per unit (tcell [B, U]); returns (action, improved)."""
        tc = tcell[:, sl]
        tmask = torch.zeros(self.B, tc.shape[1], self.n, dtype=torch.bool, device=self.device).scatter_(2, tc[..., None], True)
        a, better, _ = self.walk_to(tmask, sl)
        return a, better

    # ------------------------------------------------------------------ geometry helpers
    def pair(self, pa: torch.Tensor, pb: torch.Tensor):
        """pa [B, I], pb [B, J] flat cells -> dq, dr, d [B, I, J] (from a to b)."""
        dq = self.cq[pb][:, None, :] - self.cq[pa][:, :, None]
        dr = self.cr[pb][:, None, :] - self.cr[pa][:, :, None]
        return dq, dr, hex_dist(dq, dr)

    @staticmethod
    def unit_vec(dq, dr):
        x = math.sqrt(3.0) * (dq + dr / 2.0)
        y = 1.5 * dr
        n = torch.sqrt(x * x + y * y).clamp(min=1e-6)
        return x / n, y / n

    def in_area(self):
        dq = self.cq[self.upos] - self.cq[self.ocell]
        dr = self.cr[self.upos] - self.cr[self.ocell]
        return (self.overb > 0) & (hex_dist(dq, dr) <= self.orad)

    # ------------------------------------------------------------------ step
    def step(self, a: torch.Tensor):
        B, U, NB, dev = self.B, self.U, self.NB, self.device
        active = self.ualive & ~self.frozen[:, None]
        act = torch.where(active, a, torch.zeros_like(a))
        # 1. moves
        pos = self.upos
        mv = (act >= 1) & (act <= 6)
        want = pos + self.dir_off[act]
        want = torch.where(mv & self.passable().gather(1, want), want, pos)
        # stacking rule: at most one warrior per hex (friend or foe, so power can't be stacked); workers
        # share hexes and pass through their own side freely; any enemy unit blocks. A mover bounces off
        # a hex where that rule would break at the end of the turn.
        # Two warriors wanting the same empty hex: the lower slot gets it (no bounce-bounce livelock);
        # two warriors may swap hexes (still one per hex).
        war = (self.ukind == WARRIOR) & self.ualive
        idx = torch.arange(U, device=dev).expand(B, U)
        for _ in range(4):
            enemy_there = self.team_occ(want).view(B, 2 * self.n).gather(1, self.other_team_index(want)) > 0.5
            mover = want != pos
            stay = torch.zeros(B, self.n, device=dev).scatter_add_(1, want, (war & ~mover).float())
            first = torch.full((B, self.n), U, device=dev, dtype=torch.long).scatter_reduce(
                1, want, torch.where(war & mover, idx, torch.full_like(idx, U)), reduce="amin")
            war_block = war & ((stay.gather(1, want) > 0.5) | (first.gather(1, want) != idx))
            clash = (enemy_there | war_block) & mover
            want = torch.where(clash, pos, want)
        moved = (want != pos) & active
        self.upos = want
        self.moved = moved
        # 2. actions after moves
        _, _, d = self.pair(self.upos, self.upos)
        al = self.ualive
        enemy = (self.uteam[:, :, None] != self.uteam[:, None, :]) & al[:, :, None] & al[:, None, :]
        war = self.ukind == WARRIOR
        jidx = torch.arange(U, device=dev).float()
        inf = torch.full(d.shape, 1e9, device=dev)
        mc = enemy & (d == 1)
        tm = torch.where(mc, self.uhp[:, None, :] + jidx * 1e-3, inf).argmin(-1)
        hit_u = (act == A_HIT) & war & mc.any(-1)
        # buildings next to the unit (when no enemy unit is)
        _, _, db = self.pair(self.upos, self.bpos)
        eb = (self.bteam[:, None, :] != self.uteam[:, :, None]) & self.balive()[:, None, :] & (db == 1)
        tb = torch.where(eb, -self.bval[:, None, :], torch.full(db.shape, 1e9, device=dev)).argmin(-1)
        hit_b = (act == A_HIT) & war & ~mc.any(-1) & eb.any(-1)
        sc = enemy & (d <= SHOT_RANGE)
        ts = torch.where(sc, d.float() + self.uhp[:, None, :] / 100.0 + jidx * 1e-4, inf).argmin(-1)
        shoot = (act == A_SHOOT) & war & sc.any(-1)
        oh = torch.nn.functional.one_hot
        dmg_u = oh(tm, U).float() * (hit_u.float() * MELEE)[..., None] + oh(ts, U).float() * (shoot.float() * SHOT)[..., None]
        dmg_b = oh(tb, NB).float() * (hit_b.float() * MELEE)[..., None]
        self.last_hits = torch.cat([dmg_u, dmg_b], -1)
        # workers: chop / drop
        wk = (self.ukind == WORKER) & active
        nb = self.upos[..., None] + self.nbr_off  # [B,U,6]
        tw = self.wood.gather(1, nb.view(B, -1)).view(B, U, 6) * (self.terrain.gather(1, nb.view(B, -1)).view(B, U, 6) == TREE)
        best_w, bk = tw.max(-1)
        chop = (act == A_HIT) & wk & (best_w >= 1.0) & (self.ucarry < CARRY)
        amt = torch.where(chop, torch.minimum(best_w, CARRY - self.ucarry).clamp(max=1.0), torch.zeros_like(best_w))
        tcell = nb.gather(2, bk[..., None]).squeeze(-1)
        self.wood = self.wood.scatter_add(1, tcell, -amt)
        self.ucarry = self.ucarry + amt
        # trees are never used up: a chopped tree regrows slowly (renewable wood, a stable map)
        self.wood = torch.where(self.terrain == TREE, (self.wood + WOOD_REGROW).clamp(max=WOOD_MAX), self.wood)
        own_hall = (self.bkind[:, None, :] == BNAME["hall"]) & self.balive()[:, None, :] & (self.bteam[:, None, :] == self.uteam[:, :, None])
        drop = (act == A_SHOOT) & wk & (own_hall & (db == 1)).any(-1) & (self.ucarry > 0)
        dropped = torch.where(drop, self.ucarry, torch.zeros_like(self.ucarry))
        self.ucarry = self.ucarry - dropped
        self.dropped = dropped
        self.chopped = amt
        self.hit = hit_u | hit_b
        self.shot = shoot
        # 3. damage, deaths
        taken = dmg_u.sum(1)
        self.uhp = self.uhp - taken
        died = self.ualive & (self.uhp <= 0)
        kills = ((dmg_u > 0) & died[:, None, :]).float().sum(-1)
        self.ualive = self.ualive & ~died
        bt = dmg_b.sum(1)
        hp_before = self.bhp
        self.bhp = (self.bhp - bt).clamp(min=0)
        bdmg = (hp_before - self.bhp) / self.bmax.clamp(min=1.0)
        self.t += 1
        # counts
        _, _, d2 = self.pair(self.upos, self.upos)
        al2 = self.ualive
        ally = (self.uteam[:, :, None] == self.uteam[:, None, :]) & al2[:, :, None] & al2[:, None, :] & ~torch.eye(U, dtype=torch.bool, device=dev)
        near = (ally & (d2 <= 2)).float().sum(-1)
        acted = moved | hit_u | hit_b | shoot | chop | drop
        dealt = dmg_u.sum(2) + dmg_b.sum(2)
        counts = torch.stack([dealt, taken, kills, (active & ~died).float(), (self.in_area() & active).float(),
                              near, moved.float(), (active & ~acted).float()], -1) * active[..., None].float()
        self.died = died
        return counts, bdmg, active

    # ------------------------------------------------------------------ observation
    def obs(self):
        B, U, NB, dev, R = self.B, self.U, self.NB, self.device, self.cfg.R
        n = self.n
        idx = self.upos[..., None] + self.patch_off  # [B,U,C]
        flat = idx.view(B, -1)
        obst = (~(self.valid[None] & (self.terrain == GROUND))).float()
        obst = obst.gather(1, flat).view(B, U, -1)
        hpa = self.uhp.clamp(min=0) * self.ualive / 10.0
        ug = torch.zeros(B, 2, n, device=dev)
        bg = torch.zeros(B, 2, n, device=dev)
        bal = self.balive().float()
        for k in (0, 1):
            ug[:, k].scatter_add_(1, self.upos, hpa * (self.uteam == k).float())
            bg[:, k].scatter_add_(1, self.bpos, bal * self.bval / 5.0 * (self.bteam == k).float())
        me = self.uteam.clamp(0, 1)
        sel = lambda g, tm: g.gather(1, tm[:, :, None].expand(B, U, n))  # [B,U,n] grid of team tm per unit
        own_u, oth_u = sel(ug, me), sel(ug, 1 - me)
        own_b, oth_b = sel(bg, me), sel(bg, 1 - me)
        ally = own_u.gather(2, idx)
        ally[:, :, self.centre] -= hpa
        enemy = oth_u.gather(2, idx)
        ob, eb = own_b.gather(2, idx), oth_b.gather(2, idx)
        # area mask on the patch
        aq = self.cq[self.upos][..., None] + self.patch_dq - self.cq[self.ocell][..., None]
        ar = self.cr[self.upos][..., None] + self.patch_dr - self.cr[self.ocell][..., None]
        area = ((hex_dist(aq, ar) <= self.orad[..., None]) & (self.overb[..., None] > 0)).float()
        patch = torch.stack([obst, ally.clamp(min=0), enemy, ob, eb, area], -1).view(B, U, -1)
        # order
        oq = self.cq[self.ocell] - self.cq[self.upos]
        orr = self.cr[self.ocell] - self.cr[self.upos]
        od = hex_dist(oq, orr).float()
        oux, ouy = self.unit_vec(oq, orr)
        has = (self.overb > 0).float()
        order = torch.stack([(self.overb == GUARD).float(), (self.overb == ATTACK).float(),
                             oux * has, ouy * has, torch.log1p(od) / 3 * has, self.in_area().float(),
                             self.orad.float() / 16 * has, ((od - self.orad.float()).clamp(-8, 16) / 16) * has], -1)
        # units
        dq, dr, d = self.pair(self.upos, self.upos)
        df = d.float()
        al = self.ualive
        en = (self.uteam[:, :, None] != self.uteam[:, None, :]) & al[:, :, None] & al[:, None, :]
        alm = (self.uteam[:, :, None] == self.uteam[:, None, :]) & al[:, :, None] & al[:, None, :] & ~torch.eye(U, dtype=torch.bool, device=dev)
        ux, uy = self.unit_vec(dq, dr)

        def nearest(m, dd, uxx, uyy):
            j = torch.where(m, dd, torch.full_like(dd, 1e9)).argmin(-1, keepdim=True)
            h = m.any(-1).float()
            dist = dd.gather(2, j).squeeze(-1)
            return uxx.gather(2, j).squeeze(-1) * h, uyy.gather(2, j).squeeze(-1) * h, torch.log1p(dist * h) / 3, dist, h

        e1 = nearest(en, df, ux, uy)
        # nearest enemy inside my area
        cq_, cr_ = self.cq[self.upos], self.cr[self.upos]
        eq = cq_[:, None, :] - self.cq[self.ocell][:, :, None]
        er = cr_[:, None, :] - self.cr[self.ocell][:, :, None]
        ein = en & (hex_dist(eq, er) <= self.orad[..., None]) & (self.overb[..., None] > 0)
        e2 = nearest(ein, df, ux, uy)
        a1 = nearest(alm, df, ux, uy)
        # buildings
        bq, br, db = self.pair(self.upos, self.bpos)
        dbf = db.float()
        bux, buy = self.unit_vec(bq, br)
        bal_b = self.balive()[:, None, :].expand(B, U, NB)
        ownb = bal_b & (self.bteam[:, None, :] == self.uteam[:, :, None])
        othb = bal_b & ~(self.bteam[:, None, :] == self.uteam[:, :, None])
        # threat on own buildings: enemy hp within 2 hexes of each building
        _, _, dbu = self.pair(self.bpos, self.upos)  # [B, NB, U]
        thr_team = torch.zeros(B, 2, NB, device=dev)
        for k in (0, 1):
            thr_team[:, k] = ((dbu <= 2).float() * (hpa * (self.uteam != k).float())[:, None, :]).sum(-1)
        thr = thr_team.gather(1, me[:, :, None].expand(B, U, NB))  # [B,U,NB] threat to the unit's team's buildings
        score = torch.where(ownb, self.bval[:, None, :] * (thr + 1e-3), torch.full_like(thr, -1.0))
        j = score.argmax(-1, keepdim=True)
        hb = ownb.any(-1).float()
        tb = torch.stack([bux.gather(2, j).squeeze(-1) * hb, buy.gather(2, j).squeeze(-1) * hb,
                          torch.log1p(dbf.gather(2, j).squeeze(-1) * hb) / 3,
                          self.bval.gather(1, j.squeeze(-1)) / 5 * hb, (thr.gather(2, j).squeeze(-1) / 3).clamp(max=2),
                          (self.bhp / self.bmax.clamp(min=1)).gather(1, j.squeeze(-1)) * hb], -1)
        nb_ = nearest(othb, dbf, bux, buy)
        jb = torch.where(othb, dbf, torch.full_like(dbf, 1e9)).argmin(-1)
        nbv = self.bval.gather(1, jb) / 5 * nb_[4]
        # radars
        sec = self.sec_table[(dq + 2 * R + 2) * self.sec_w + (dr + 2 * R + 2)]
        w = hpa[:, None, :] / df.clamp(min=1.0)
        rad_e = torch.zeros(B, U, 6, device=dev).scatter_add_(2, sec, torch.where(en, w, 0.0))
        rad_a = torch.zeros(B, U, 6, device=dev).scatter_add_(2, sec, torch.where(alm, w, 0.0))
        secb = self.sec_table[(bq + 2 * R + 2) * self.sec_w + (br + 2 * R + 2)]
        wb = self.bval[:, None, :] / 5 / dbf.clamp(min=1.0)
        rad_b = torch.zeros(B, U, 6, device=dev).scatter_add_(2, secb, torch.where(ownb, wb, 0.0))
        same_b = (self.bteam[:, None, :] == self.uteam[:, :, None]).float() * (self.bkind > 0)[:, None, :]
        own_hp = (self.bhp[:, None, :] * same_b).sum(-1) / (self.bmax[:, None, :] * same_b).sum(-1).clamp(min=1)
        scal = torch.stack([
            hpa, (self.ukind == WORKER).float(),
            e1[0], e1[1], e1[2], ((e1[3] == 1) & (e1[4] > 0)).float(), ((e1[3] <= SHOT_RANGE) & (e1[4] > 0)).float(),
            e2[0], e2[1], e2[2], e2[4],
            a1[0], a1[1], a1[2],
            nb_[0], nb_[1], nb_[2], nbv,
            en.float().sum(-1) / 8, alm.float().sum(-1) / 8, own_hp,
        ], -1)
        out = torch.cat([patch, order, scal, tb, torch.log1p(rad_e), torch.log1p(rad_a), torch.log1p(rad_b)], -1)
        return out
