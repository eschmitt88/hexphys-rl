"""Scripted brains for Fort units: dumb and predictable, no training.

  dummy   (a fresh warrior) walk at the nearest enemy unit and hit it. With an order it only
          looks inside its area: guard -> enemy units in the area, else back to the centre;
          attack -> enemy units in the area, then enemy buildings in the area, else the centre.
          It shoots only when it can't step closer. This is what a new warrior does, the first
          sparring partner, and the bar a trained unit must beat. With nothing to fight it holds any
          hex inside its area, stepping inward while a closer hex is free (walking to the nearest free
          hex of the area if outside).
  raider  (the enemy's raiding bot) walk to the enemy building with the best value / distance
          and hit it; hits back at any enemy unit next to it.
  worker  (every worker, with no orders) walk by path to the nearest reachable tree (inside its area
          if ordered to gather, any tree once the area is empty), chop until carrying 5, carry it to
          the nearest own hall, drop it, repeat.

Each brain makes a plan for every unit (target hex, hit now, shoot if it can't step closer, drop
now); finish() turns plans into actions for the slots asked for, with one walking-distance field
for just those units (hexgather/fort/env.py Fort.walk).
"""
from __future__ import annotations

import torch

from ..env import hex_dist
from .env import A_HIT, A_SHOOT, ATTACK, BNAME, CARRY, GATHER, GUARD, NONE, SHOT_RANGE, TREE, WARRIOR, WORKER, MOVE, Fort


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
    # nothing to fight: outside the area, walk to the nearest free hex of the area (not its exact centre,
    # so a group spreads over the circle instead of queueing for the middle)
    inside = env.in_area()
    idle_order = ~has_u & ~has_b & (verb != NONE)
    # inside: keep stepping toward the centre while a closer hex is free, else hold (fills the circle from
    # the middle, so the first arrivals don't plug its edge or a gate next to it)
    go = has_u | has_b | idle_order
    hit = (has_u & (dmin == 1)) | (has_b & (dbmin == 1))
    shoot = has_u & (dmin <= SHOT_RANGE) & (dmin > 1)
    p = _plan(tcell, go, hit, shoot)
    B, U, n = env.B, env.U, env.n
    area = hex_dist(cq[None, None, :] - cq[env.ocell][..., None], cr[None, None, :] - cr[env.ocell][..., None]) <= env.orad[..., None]
    war = (env.ukind == WARRIOR) & env.ualive
    taken = torch.zeros(B, n, device=env.device).scatter_add_(1, env.upos, war.float()) > 0.5
    free_area = area & (env.passable() & ~taken)[:, None, :]
    free_area = torch.where(free_area.any(-1, keepdim=True), free_area, area)  # all taken: aim at the area anyway
    one = torch.zeros(B, U, n, dtype=torch.bool, device=env.device).scatter_(2, tcell[..., None], True)
    # a warrior holding inside its area makes room when a friendly warrior is waiting next to it to get in:
    # it moves on to the nearest free hex of the area (so the edge and any gate beside it never stay plugged)
    waiting = war & idle_order & ~inside
    wmap = torch.zeros(B, 2, n, device=env.device)
    for k in (0, 1):
        wmap[:, k].scatter_add_(1, env.upos, (waiting & (env.uteam == k)).float())
    own_wait = wmap.view(B, 2 * n).gather(1, (env.uteam.clamp(0, 1)[..., None] * n + pos[..., None] + env.nbr_off).view(B, -1)).view(B, U, 6)
    yields = war & idle_order & inside & (own_wait > 0.5).any(-1)
    seek = idle_order & (~inside | yields)
    p["tmask"] = torch.where(seek[..., None], free_area, one)
    p["no_side"] = idle_order & inside & ~yields
    # route newcomers around warriors already holding inside the area, to the free hexes beyond them
    hold = war & idle_order & inside & ~yields
    holding = torch.zeros(B, n, device=env.device).scatter_add_(1, env.upos, hold.float()) > 0.5
    own = torch.zeros(B, U, n, dtype=torch.bool, device=env.device).scatter_(2, pos[..., None], True)
    p["block"] = seek[..., None] & holding[:, None, :] & ~own
    return p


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
    """Gathering is a worker's default job: no order needed. Claim a tree (nearest, with a penalty for
    trees other workers have claimed, so they fan out), walk to it by path, chop until carrying 5, walk
    to the nearest own hall, drop, repeat. A gather
    order narrows the trees to its area; when the area has no trees left it falls back to any tree."""
    B, U, n, dev = env.B, env.U, env.n, env.device
    pos = env.upos
    # a move order (right-click on the ground): walk there, then go back to gathering on arrival
    moving = env.overb == MOVE
    arrived = moving & (hex_dist(env.cq[pos] - env.cq[env.ocell], env.cr[pos] - env.cr[env.ocell]) <= 1)
    env.overb = torch.where(arrived, torch.zeros_like(env.overb), env.overb)
    moving = moving & ~arrived
    tree = (env.terrain == TREE) & (env.wood >= 1.0)  # a tree with a full log ready
    cq, cr = env.cq, env.cr
    dc = hex_dist(cq[None, None, :] - cq[env.ocell][..., None], cr[None, None, :] - cr[env.ocell][..., None])
    area_trees = tree[:, None, :] & (dc <= env.orad[..., None])
    use_area = (env.overb == GATHER) & area_trees.any(-1)
    tmask_tree = torch.where(use_area[..., None], area_trees, tree[:, None, :].expand(B, U, n))
    any_tree = tmask_tree.any(-1)
    own_hall = (env.bkind[:, None, :] == BNAME["hall"]) & env.balive()[:, None, :] & (env.bteam[:, None, :] == env.uteam[:, :, None])
    hmask = torch.zeros(B, U, n, dtype=torch.bool, device=dev)
    hcells = env.bpos[:, None, :].expand(B, U, env.NB)
    hmask.scatter_(2, torch.where(own_hall, hcells, torch.zeros_like(hcells)), own_hall)
    home = (env.ucarry >= CARRY - 1e-6) | ((env.ucarry > 0) & ~any_tree)
    # spread out: each worker claims one tree and goes for it; a tree already claimed by others costs
    # CLAIM_PENALTY hexes per claimant, so a group fans out over the wood instead of chasing one tree
    claim = _claim_trees(env, tmask_tree)
    has_claim = claim >= 0
    cmask = torch.zeros(B, U, n, dtype=torch.bool, device=dev).scatter_(2, claim.clamp(min=0)[..., None], True) & has_claim[..., None]
    gather_mask = torch.where(has_claim[..., None], cmask, tmask_tree)
    tmask = torch.where(home[..., None], hmask, gather_mask)
    mmask = torch.zeros(B, U, n, dtype=torch.bool, device=dev).scatter_(2, env.ocell[..., None], True)
    tmask = torch.where(moving[..., None], mmask, tmask)
    nb = pos[..., None] + env.nbr_off
    adj_tree = gather_mask.gather(2, nb).any(-1)
    adj_hall = hmask.gather(2, nb).any(-1)
    go = home | any_tree | moving
    hit = ~home & adj_tree & ~moving
    drop = home & adj_hall & ~moving
    p = _plan(pos, go, hit, torch.zeros_like(go), drop)
    p["tmask"] = tmask
    p["why_idle"] = torch.where(~go, torch.where(env.ucarry > 0, 2, 1), 0)  # 1 no tree ready, 2 no hall to drop at
    return p


CLAIM_PENALTY = 3.0


def _claim_trees(env: Fort, ok: torch.Tensor):
    """Keep each worker's claimed tree while it is still choppable (ok [B, U, n]: trees it may use);
    give workers without a valid claim the tree minimising hex distance + CLAIM_PENALTY x (workers
    already claiming it). Claims persist in env.wclaim (also while hauling, so others leave the tree)."""
    from ..env import hex_dist as hd
    wk = (env.ukind == WORKER) & env.ualive
    claim = env.wclaim
    if not bool(wk.any()):
        return claim
    claim = torch.where(wk, claim, torch.full_like(claim, -1))
    valid = (claim >= 0) & ok.gather(2, claim.clamp(min=0)[..., None]).squeeze(-1)
    claim = torch.where(valid, claim, torch.full_like(claim, -1))
    for b in range(env.B):
        need = (wk[b] & (claim[b] < 0)).nonzero().squeeze(1).tolist()
        if not need:
            continue
        cells = ok[b].any(0).nonzero().squeeze(1)
        if len(cells) == 0:
            continue
        count = torch.zeros(len(cells), device=env.device)
        held = claim[b][claim[b] >= 0]
        if len(held):
            count += (cells[:, None] == held[None]).float().sum(1)
        for i in need:
            okc = ok[b, i, cells]
            if not bool(okc.any()):
                continue
            p = env.upos[b, i]
            d = hd(env.cq[cells] - env.cq[p], env.cr[cells] - env.cr[p]).float()
            score = torch.where(okc, d + CLAIM_PENALTY * count, torch.full_like(d, 1e9))
            j = int(score.argmin())
            claim[b, i] = cells[j]
            count[j] += 1
    env.wclaim = claim
    return claim


PLANS = {"dummy": plan_dummy, "raider": plan_raider, "worker": plan_worker}


def finish(env: Fort, p: dict, sl: slice):
    if "tmask" in p:
        step, better, reach = env.walk_to(p["tmask"][:, sl], sl, no_side=p["no_side"][:, sl] if "no_side" in p else None,
                                          block=p["block"][:, sl] if "block" in p else None)
        p["reachable"] = reach
    else:
        step, better = env.walk(p["tcell"], sl)
    go, hit, shoot, drop = p["go"][:, sl], p["hit"][:, sl], p["shoot"][:, sl], p["drop"][:, sl]
    a = torch.where(go, step, torch.zeros_like(step))
    a = torch.where(shoot & ~better, torch.full_like(a, A_SHOOT), a)
    a = torch.where(hit, torch.full_like(a, A_HIT), a)
    a = torch.where(drop, torch.full_like(a, A_SHOOT), a)
    return a


def scripted(env: Fort, kind: str, sl: slice | None = None):
    return finish(env, PLANS[kind](env), sl or slice(0, env.U))
