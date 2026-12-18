"""Drills: the training games of the barracks. The objective decides the drill.

GUARD drill   the player's base (or a variant of it), 3 learners with a guard order on a random
              area (centre on a building or near the hall, radius 0-4), 2-4 attackers coming from
              the far side with an attack order on the hall (half of them wait 0-30 turns first),
              and up to 2 enemy sentries far away that hold their spot and never come (so chasing
              every enemy on the map is not free: the late raiders hit an empty base). Ends when the attackers are dead, the
              base is gone, or after T turns. Held = no building destroyed.
              Objective (per learner, shared): -sum(priority * value * share of hp lost) over own
              buildings each turn, +0.1 per turn x share of the base standing (the remaining turns'
              worth paid at the end, so dying forfeits it), +2 at the end if held.
              For guards, the menu's damage_dealt and kills count only near home (within 3 hexes of
              the area or of an own building): chasing enemies across the map pays nothing.
ATTACK drill  a defended target in the east: the enemy camp, or the player's own base turned into
              a target (so attackers know bases too), or variants of them. 3 learners with an attack
              order on an area around a target building (radius 4-8), 2-4 defenders with a guard
              order on it. Ends on capture (no enemy building or unit left in the area and a
              learner standing in it), when the learners are dead, or after T turns.
              Objective: +sum(priority * value * share of hp lost) over enemy buildings, +5 on capture
              plus 0.05 per turn left (the sooner the better).
Layouts: a pool mixing exact copies of the given world (1/3), tweaked copies (1/3: a building
missing or moved, walls moved, trees thinned, rocks added) and fully random layouts (1/3); each
reflected at random so units learn both directions.
Opponents: a list of actors (scripted bots or saved units), one drawn per drill.
"""
from __future__ import annotations

import random

import torch

from ..env import hex_dist
from .bots import PLANS, finish, scripted
from .env import ATTACK, BNAME, BKIND, COUNTS, GROUND, GUARD, WARRIOR, Fort, FortConfig
from .world import as_target, random_base, reflect, split, tensorize, tweak

VARIANTS = ("exact", "tweaked", "random")
N_SENTRY = 2
STAND_WAGE = 0.1
CAPTURE_HASTE = 0.05  # attack: + this per turn left when the area is taken
HOME = 6  # guard drills: damage / kills count within this many hexes of the area or an own building (R = 16)


class Scripted:
    def __init__(self, kind):
        self.kind, self.name = kind, kind

    def act(self, env, obs, sl):
        return scripted(env, self.kind, sl)


class NetActor:
    def __init__(self, net, name="net", greedy=False):
        self.net, self.name, self.greedy = net, name, greedy

    @torch.no_grad()
    def act(self, env, obs, sl):
        logits, _ = self.net(obs[:, sl])
        if self.greedy:
            return logits.argmax(-1)
        return torch.distributions.Categorical(logits=logits).sample()


def layout_pool(objective, world, n, seed):
    rng = random.Random(seed)
    lays, var = [], []
    T, H, G, U = BNAME["tent"], BNAME["hall"], BNAME["granary"], BNAME["hut"]
    base = split(world, 0)
    camp = split(world, 1)
    for i in range(n):
        v = i % 3
        if objective == "guard":
            lay = base if v == 0 else tweak(base, rng, 0) if v == 1 else random_base(rng, 0)
        else:
            src = camp if (rng.random() < 0.5 and camp["buildings"]) else as_target(base)
            if v == 0:
                lay = src
            elif v == 1:
                lay = tweak(src, rng, 1)
            else:
                kinds = [T, T, T] if rng.random() < 0.5 else [H, G, U, U]
                lay = reflect(random_base(rng, 1, kinds))
        if rng.random() < 0.5:
            lay = reflect(lay)
        lays.append(lay)
        var.append(v)
    return lays, var


def _pick(score, mask, k):
    s = torch.where(mask, score, torch.full_like(score, -1e9))
    v, i = s.topk(k, -1)
    return i, v > -1e8


class Drill:
    kind = "fighter"

    def __init__(self, objective, B, dev, world, opponents, prio=None, n_learn=3, n_opp=4, T=112,
                 pool=768, seed=0):
        assert objective in ("guard", "attack")
        self.objective, self.B, self.L, self.T, self.dev = objective, B, n_learn, T, torch.device(dev)
        self.n_opp = n_opp
        self.n_sentry = N_SENTRY if objective == "guard" else 0
        self.osl = slice(n_learn, n_learn + n_opp)               # raiders / defenders
        self.ssl = slice(n_learn + n_opp, n_learn + n_opp + self.n_sentry)  # far sentries (guard drills)
        self.env = Fort(FortConfig(n_units=n_learn + n_opp + self.n_sentry), B, dev)
        self.obs_dim = self.env.obs_dim
        lays, var = layout_pool(objective, world, pool, seed)
        self.pool = {k: v.to(self.dev) for k, v in tensorize(lays, self.env).items()}
        self.variant_pool = torch.tensor(var, device=self.dev)
        self.opps = opponents
        pk = torch.ones(1 + len(BKIND), device=self.dev)
        for name, p in (prio or {}).items():
            pk[BNAME[name]] = float(p)
        self.pk = pk

    @property
    def t(self):
        return self.env.t

    def reset(self, seed):
        env, B, L, dev = self.env, self.B, self.L, self.dev
        g = torch.Generator(device="cpu").manual_seed(seed)
        rnd = lambda *s: torch.rand(*s, generator=g).to(dev)
        P = self.variant_pool.shape[0]
        idx = torch.randint(P, (B,), generator=g).to(dev)
        st = {k: v[idx] for k, v in self.pool.items()}
        self.variant = self.variant_pool[idx]
        n, U = env.n, env.U
        bcell = torch.zeros(B, n, dtype=torch.bool, device=dev).scatter_(1, st["bpos"], st["bkind"] > 0)
        pas = env.valid[None] & (st["terrain"] == GROUND) & ~bcell
        cq, cr = env.cq, env.cr
        dist_to = lambda c: hex_dist(cq[None] - cq[c][:, None], cr[None] - cr[c][:, None])  # c [B] -> [B, n]
        upos = torch.zeros(B, U, dtype=torch.long, device=dev)
        ualive = torch.zeros(B, U, dtype=torch.bool, device=dev)
        overb = torch.zeros(B, U, dtype=torch.long, device=dev)
        ocell = torch.zeros(B, U, dtype=torch.long, device=dev)
        orad = torch.zeros(B, U, dtype=torch.long, device=dev)
        bk = st["bkind"]
        self.delay = None
        if self.objective == "guard":
            hall = st["bpos"].gather(1, ((bk == BNAME["hall"]) & (st["bteam"] == 0)).float().argmax(1, keepdim=True)).squeeze(1)
            onb = st["bpos"].gather(1, torch.where((bk > 0) & (st["bteam"] == 0), rnd(B, bk.shape[1]), -1.0).argmax(1, keepdim=True)).squeeze(1)
            near = env.valid[None] & (dist_to(hall) <= 6)
            rc = _pick(rnd(B, n), near, 1)[0].squeeze(1)
            centre = torch.where(rnd(B) < 0.6, onb, rc)
            rad = torch.randint(0, 9, (B,), generator=g).to(dev)
            dc = dist_to(centre)
            li, lok = _pick(rnd(B, n) + 2.0 * (dc <= 4) + 1.0 * (dc <= 10), pas, L)
            dh = dist_to(hall)
            no, ns = self.n_opp, self.n_sentry
            oi, ook = _pick(rnd(B, n) + 2.0 * (dh >= 16) + dh / 40.0, pas, no + ns)
            k_opp = torch.randint(2, no + 1, (B,), generator=g).to(dev)
            upos[:, :L], upos[:, L:] = li, oi
            ualive[:, :L] = lok
            ualive[:, self.osl] = ook[:, :no] & (torch.arange(no, device=dev)[None] < k_opp[:, None])
            ualive[:, self.ssl] = ook[:, no:] & (rnd(B, ns) < 0.7)
            overb[:, :L], ocell[:, :L], orad[:, :L] = GUARD, centre[:, None], rad[:, None]
            overb[:, self.osl], ocell[:, self.osl], orad[:, self.osl] = ATTACK, hall[:, None], 6
            # sentries hold their own spot far away and never come; half the raiders wait 0-30 turns first,
            # so a guard can't tell which far enemy will come and must not leave the base for any of them
            overb[:, self.ssl], ocell[:, self.ssl], orad[:, self.ssl] = GUARD, oi[:, no:], 2
            self.delay = torch.where(rnd(B, no) < 0.5, (rnd(B, no) * 41).long(), torch.zeros(B, no, dtype=torch.long, device=dev))
        else:
            tb = st["bpos"].gather(1, torch.where((bk > 0) & (st["bteam"] == 1), rnd(B, bk.shape[1]), -1.0).argmax(1, keepdim=True)).squeeze(1)
            jit = _pick(rnd(B, n), env.valid[None] & (dist_to(tb) <= 2), 1)[0].squeeze(1)
            centre = torch.where(rnd(B) < 0.5, tb, jit)
            rad = torch.randint(4, 9, (B,), generator=g).to(dev)
            dc = dist_to(centre)
            li, lok = _pick(rnd(B, n) + 2.0 * (dc >= 18) + dc / 40.0, pas, L)
            oi, ook = _pick(rnd(B, n) + 2.0 * (dc <= 4), pas, self.n_opp)
            k_opp = torch.randint(2, self.n_opp + 1, (B,), generator=g).to(dev)  # 2-4 defenders (the game's camp has 4)
            upos[:, :L], upos[:, L:] = li, oi
            ualive[:, :L] = lok
            ualive[:, L:] = ook & (torch.arange(self.n_opp, device=dev)[None] < k_opp[:, None])
            overb[:, :L], ocell[:, :L], orad[:, :L] = ATTACK, centre[:, None], rad[:, None]
            drad = torch.randint(4, 7, (B,), generator=g).to(dev)
            overb[:, L:], ocell[:, L:], orad[:, L:] = GUARD, centre[:, None], drad[:, None]
        uteam = torch.zeros(B, U, dtype=torch.long, device=dev)
        uteam[:, L:] = 1
        st.update(upos=upos, ualive=ualive, uteam=uteam, ukind=torch.full((B, U), WARRIOR, device=dev),
                  overb=overb, ocell=ocell, orad=orad)
        env.load(st)
        self.over = torch.zeros(B, dtype=torch.bool, device=dev)
        self.success = torch.zeros(B, dtype=torch.bool, device=dev)
        self.end_t = torch.full((B,), self.T, dtype=torch.long, device=dev)
        self.pick = torch.randint(len(self.opps), (B,), generator=g).to(dev)
        self.b0 = (env.bkind > 0)
        self.u0 = env.ualive.clone()
        self.first_kind = torch.zeros(B, dtype=torch.long, device=dev)
        self._obs = env.obs()
        return self._obs[:, :L].contiguous()

    def _opp_actions(self, sl):
        """One drawn opponent per drill. Scripted opponents share one plan (selected per drill) and one
        walking field; saved units act from their policy."""
        B = self.B
        scr = [(i, o) for i, o in enumerate(self.opps) if isinstance(o, Scripted)]
        out = torch.zeros(B, sl.stop - sl.start, dtype=torch.long, device=self.dev)
        if scr:
            plans = [PLANS[o.kind](self.env) for _, o in scr]
            p = plans[0]
            for (i, _), q in zip(scr[1:], plans[1:]):
                p = {k: torch.where((self.pick == i).view(-1, *([1] * (p[k].dim() - 1))), q[k], p[k]) for k in p if k in q}
            out = finish(self.env, p, sl)
        for i, o in enumerate(self.opps):
            if not isinstance(o, Scripted):
                out = torch.where((self.pick == i)[:, None], o.act(self.env, self._obs, sl), out)
        return out

    def captured(self):
        env, L = self.env, self.L
        c, r = env.ocell[:, 0], env.orad[:, 0]
        db = hex_dist(env.cq[env.bpos] - env.cq[c][:, None], env.cr[env.bpos] - env.cr[c][:, None]) <= r[:, None]
        du = hex_dist(env.cq[env.upos] - env.cq[c][:, None], env.cr[env.upos] - env.cr[c][:, None]) <= r[:, None]
        b_left = (env.balive() & (env.bteam == 1) & db).any(1)
        u_left = (env.ualive[:, self.osl] & du[:, self.osl]).any(1)
        mine = (env.ualive[:, :L] & du[:, :L]).any(1)
        return ~b_left & ~u_left & mine

    def step(self, a, opp_actions=None):
        env, B, L = self.env, self.B, self.L
        full = torch.zeros(B, env.U, dtype=torch.long, device=self.dev)
        full[:, :L] = a
        oa = self._opp_actions(self.osl) if opp_actions is None else opp_actions
        if self.delay is not None:
            oa = torch.where(self.delay > env.t, torch.zeros_like(oa), oa)
        full[:, self.osl] = oa
        if self.n_sentry:
            full[:, self.ssl] = finish(env, PLANS["dummy"](env), self.ssl)
        counts, bdmg, active = env.step(full)
        pk = self.pk[env.bkind]
        own0 = self.b0 & (env.bteam == 0)
        own1 = self.b0 & (env.bteam == 1)
        destroyed0 = (own0 & (env.bhp <= 0)).any(1)
        newly = self.b0 & (env.bhp <= 0) & (bdmg > 0)
        fk = torch.where(newly, env.bkind, torch.zeros_like(env.bkind)).max(1).values
        self.first_kind = torch.where((self.first_kind == 0) & ~self.over, fk, self.first_kind)
        tlim = torch.tensor(env.t >= self.T, device=self.dev)
        if self.objective == "guard":
            obj = -(pk * env.bval * bdmg * own0).sum(1)
            # + a small wage for every turn the base stands (priority- and hp-weighted share), the rest of
            # the wage paid at the end: so dying (or running off to die) forfeits reward instead of
            # escaping the penalties still to come
            wv = pk * env.bval * own0
            standing = (wv * env.bhp / env.bmax.clamp(min=1)).sum(1) / wv.sum(1).clamp(min=1e-6)
            opp_dead = ~env.ualive[:, self.osl].any(1)
            gone = ~(own0 & env.balive()).any(1)
            ending = ~self.over & (opp_dead | gone | tlim)
            succ = ~destroyed0
            rest = (self.T - env.t) * ending.float()
            obj = obj + STAND_WAGE * standing * (1.0 + rest) + ending.float() * succ.float() * 2.0
        else:
            obj = (pk * env.bval * bdmg * own1).sum(1)
            cap = self.captured()
            ending = ~self.over & (cap | ~env.ualive[:, :L].any(1) | tlim)
            succ = cap
            # taking the area pays more the sooner it happens: per-turn menu income ends with the drill,
            # so without this an attacker earns more by milling about than by taking the ground
            obj = obj + ending.float() * cap.float() * (5.0 + CAPTURE_HASTE * (self.T - env.t))
        self.success = torch.where(ending, succ, self.success)
        self.end_t = torch.where(ending, torch.full_like(self.end_t, env.t), self.end_t)
        self.over = self.over | ending
        env.frozen = self.over
        self._obs = env.obs()
        if self.objective == "guard":
            counts = counts.clone()
            counts[:, :L, 0], counts[:, :L, 2] = self.home_credit()
        c = torch.cat([counts[:, :L], obj[:, None, None].expand(B, L, 1)], -1) * active[:, :L, None].float()
        done = active[:, :L] & (env.died[:, :L] | self.over[:, None])
        return self._obs[:, :L].contiguous(), c, active[:, :L].contiguous(), done

    def home_credit(self):
        """Guards: damage dealt and kills count only on enemies near home: within (area radius + HOME)
        of the guard's order centre, or within HOME of an own standing building. Hunting far enemies
        pays nothing (and risks the guard's wage)."""
        env, L = self.env, self.L
        hits = env.last_hits[:, :L, :env.U]                       # [B, L, U] damage by learner i on unit j
        tq, tr = env.cq[env.upos], env.cr[env.upos]
        dc = hex_dist(tq[:, None, :] - env.cq[env.ocell[:, :L]][:, :, None], tr[:, None, :] - env.cr[env.ocell[:, :L]][:, :, None])
        near_area = dc <= (env.orad[:, :L] + HOME)[..., None]
        _, _, db = env.pair(env.upos, env.bpos)                    # [B, U, NB]
        ownb = (env.bteam == 0) & (env.bhp > 0) & (env.bkind > 0)
        near_b = ((db <= HOME) & ownb[:, None, :]).any(-1)        # [B, U]
        zone = near_area | near_b[:, None, :]
        dealt = (hits * zone).sum(-1)
        kills = ((hits > 0) & zone & env.died[:, None, :]).float().sum(-1)
        return dealt, kills

    def outcome(self):
        env, L = self.env, self.L
        own0 = self.b0 & (env.bteam == 0)
        own1 = self.b0 & (env.bteam == 1)
        return dict(
            success=self.success.float(),
            value_lost=(env.bval * own0 * (env.bhp <= 0)).sum(1),
            value_razed=(env.bval * own1 * (env.bhp <= 0)).sum(1),
            end_t=self.end_t.float(),
            learners_lost=(self.u0 & ~env.ualive)[:, :L].float().sum(1),
            opp_killed=(self.u0 & ~env.ualive)[:, self.osl].float().sum(1),
            variant=self.variant,
            first_kind=self.first_kind,
            has_granary=((self.b0 & (env.bkind == BNAME["granary"])).any(1)),
            granary_lost=((self.b0 & (env.bkind == BNAME["granary"]) & (env.bhp <= 0)).any(1)),
        )


DRILL_COUNTS = COUNTS + ["objective"]
