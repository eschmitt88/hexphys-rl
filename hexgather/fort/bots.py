"""Scripted brains for Fort units: dumb and predictable, no training.

  dummy   (a fresh warrior) walk at the nearest enemy unit and hit it. With an order it only
          looks inside its area: guard -> enemy units in the area, else back to the centre;
          attack -> enemy units in the area, then enemy buildings in the area, else the centre.
          It shoots only when it can't step closer. This is what a new warrior does, the first
          sparring partner, and the bar a trained unit must beat.
  raider  (the enemy's raiding bot) walk to the enemy building with the best value / distance
          and hit it; hits back at any enemy unit next to it.
  worker  (a fresh worker) chop the nearest tree (inside its area if ordered to gather), carry 5
          wood home to the hall, drop it, repeat.

Each brain makes a plan for every unit (target hex, hit now, shoot if it can't step closer, drop
now); finish() turns plans into actions for the slots asked for, with one walking-distance field
for just those units (hexgather/fort/env.py Fort.walk).
"""
from __future__ import annotations

import torch

from ..env import hex_dist
from .env import A_HIT, A_SHOOT, ATTACK, BNAME, CARRY, GATHER, GUARD, NONE, SHOT_RANGE, TREE, Fort


def _plan(tcell, go, hit, shoot, drop=None):
    z = torch.zeros_like(go)
    return dict(tcell=tcell, go=go, hit=hit, shoot=shoot, drop=z if drop is None else drop)


def plan_dummy(env: Fort):
    pos = env.upos
    _, _, d = env.pair(pos, pos)
    al = env.ualive
    en = (env.uteam[:, :, None] != env.uteam[:, None, :]) & al[:, :, None] & al[:, None, :]
    verb = torch.where(env.overb == GATHER, torch.full_like(env.overb, NONE), env.overb)
    cq, cr = env.cq, env.cr
    inarea = hex_dist(cq[pos][:, None, :] - cq[env.ocell][:, :, None],
                      cr[pos][:, None, :] - cr[env.ocell][:, :, None]) <= env.orad[..., None]
    cand = en & ((verb == NONE)[..., None] | inarea)
    dmin, j = torch.where(cand, d, torch.full_like(d, 10 ** 6)).min(-1)
    has_u = cand.any(-1)
    _, _, db = env.pair(pos, env.bpos)
    binarea = hex_dist(cq[env.bpos][:, None, :] - cq[env.ocell][:, :, None],
                       cr[env.bpos][:, None, :] - cr[env.ocell][:, :, None]) <= env.orad[..., None]
    eb = (env.bteam[:, None, :] != env.uteam[:, :, None]) & env.balive()[:, None, :]
    candb = eb & ((verb == NONE)[..., None] | ((verb == ATTACK)[..., None] & binarea))
    dbmin, jb = torch.where(candb, db, torch.full_like(db, 10 ** 6)).min(-1)
    has_b = candb.any(-1) & ~has_u
    tcell = torch.where(has_u, pos.gather(1, j), torch.where(has_b, env.bpos.gather(1, jb), env.ocell))
    go = has_u | has_b | (verb != NONE)
    hit = (has_u & (dmin == 1)) | (has_b & (dbmin == 1))
    shoot = has_u & (dmin <= SHOT_RANGE) & (dmin > 1)
    return _plan(tcell, go, hit, shoot)


def plan_raider(env: Fort):
    pos = env.upos
    _, _, d = env.pair(pos, pos)
    al = env.ualive
    en = (env.uteam[:, :, None] != env.uteam[:, None, :]) & al[:, :, None] & al[:, None, :]
    _, _, db = env.pair(pos, env.bpos)
    eb = (env.bteam[:, None, :] != env.uteam[:, :, None]) & env.balive()[:, None, :]
    score = torch.where(eb, env.bval[:, None, :] / (db.float() + 2.0), torch.full(db.shape, -1.0, device=env.device))
    jb = score.argmax(-1)
    has_b = eb.any(-1)
    dmin = torch.where(en, d, torch.full_like(d, 10 ** 6)).min(-1).values
    hit = (dmin == 1) | (eb & (db == 1)).any(-1)
    p = _plan(env.bpos.gather(1, jb), has_b, hit, (dmin <= SHOT_RANGE))
    dp = plan_dummy(env)  # no buildings left: fight like a dummy
    return {k: torch.where(has_b, p[k], dp[k]) for k in p}


def plan_worker(env: Fort):
    B, U, dev = env.B, env.U, env.device
    pos = env.upos
    tree = (env.terrain == TREE) & (env.wood > 0)
    cq, cr = env.cq, env.cr
    ordered = env.overb == GATHER
    # nearest tree (inside the gather area if ordered)
    vi = torch.nonzero(env.valid).squeeze(1)
    dt = hex_dist(cq[vi][None, None] - cq[pos][..., None], cr[vi][None, None] - cr[pos][..., None])
    dc = hex_dist(cq[vi][None, None] - cq[env.ocell][..., None], cr[vi][None, None] - cr[env.ocell][..., None])
    ok = tree[:, vi][:, None, :] & (~ordered[..., None] | (dc <= env.orad[..., None]))
    dtm, jt = torch.where(ok, dt, torch.full_like(dt, 10 ** 6)).min(-1)
    any_tree = ok.any(-1)
    own_hall = (env.bkind[:, None, :] == BNAME["hall"]) & env.balive()[:, None, :] & (env.bteam[:, None, :] == env.uteam[:, :, None])
    _, _, db = env.pair(pos, env.bpos)
    jh = torch.where(own_hall, db, torch.full_like(db, 10 ** 6)).argmin(-1)
    home = (env.ucarry >= CARRY - 1e-6) | ((env.ucarry > 0) & ~any_tree)
    tcell = torch.where(home, env.bpos.gather(1, jh), vi[jt])
    go = home | any_tree
    hit = ~home & any_tree & (dtm == 1)
    drop = home & (own_hall & (db == 1)).any(-1)
    return _plan(tcell, go, hit, torch.zeros_like(go), drop)


PLANS = {"dummy": plan_dummy, "raider": plan_raider, "worker": plan_worker}


def finish(env: Fort, p: dict, sl: slice):
    step, better = env.walk(p["tcell"], sl)
    go, hit, shoot, drop = p["go"][:, sl], p["hit"][:, sl], p["shoot"][:, sl], p["drop"][:, sl]
    a = torch.where(go, step, torch.zeros_like(step))
    a = torch.where(shoot & ~better, torch.full_like(a, A_SHOOT), a)
    a = torch.where(hit, torch.full_like(a, A_HIT), a)
    a = torch.where(drop, torch.full_like(a, A_SHOOT), a)
    return a


def scripted(env: Fort, kind: str, sl: slice | None = None):
    return finish(env, PLANS[kind](env), sl or slice(0, env.U))
