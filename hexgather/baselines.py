"""Reference players: uniform random, and two scripted greedy workers.

The greedy workers see the whole map (stronger information than the
policy's local view + radar). Both go to the nearest worthwhile cell,
gather until full, walk home and drop off, and head home early when the
clock is about to run out.
  strip    gathers a cell down to nothing (over-harvests)
  careful  only gathers a hex holding at least half its capacity + one pick (2),
           so it never takes a hex below K/2, where logistic regrowth is fastest
           (ADR 0008; on the old deposit maps, K = 10, this was "holds >= 6")
"""
from __future__ import annotations

import torch

from .env import A_DROP, A_GATHER, A_NOOP, DIRS, HexGather, hex_dist

GREEDY = {
    "strip": dict(gather_min=0.5, target_min=2.0),
    "careful": dict(keep=0.5),  # relative: gather / target a hex only if it holds >= keep * K + gather_rate
}


def random_actions(env: HexGather, gen: torch.Generator | None = None):
    return torch.randint(0, 9, (env.B, env.cfg.n_workers), device=env.device, generator=gen)


def _step_toward(env: HexGather, pos, target):
    """Best of the 6 moves (action 1..6) that reduces hex distance to target."""
    tq, tr = env.cq[target], env.cr[target]
    best_d, best_a = None, None
    for k, (dq, dr) in enumerate(DIRS):
        nq, nr = env.cq[pos] + dq, env.cr[pos] + dr
        d = hex_dist(tq - nq, tr - nr)
        if best_d is None:
            best_d, best_a = d, torch.full_like(d, k + 1)
        else:
            better = d < best_d
            best_d = torch.where(better, d, best_d)
            best_a = torch.where(better, torch.full_like(best_a, k + 1), best_a)
    return best_a


def greedy_actions(env: HexGather, mode: str = "strip"):
    p = GREEDY[mode]
    cfg = env.cfg
    pos = env.pos
    base = env.base.gather(1, env.team)
    q, r = env.cq[pos], env.cr[pos]
    dhome = hex_dist(env.cq[base] - q, env.cr[base] - r)
    left = cfg.T - env.t
    here = env.res.gather(1, pos)
    # nearest worthwhile cell
    vi = env.valid_idx
    d = hex_dist(env.cq[vi][None, None] - q[..., None], env.cr[vi][None, None] - r[..., None]).float()
    if "keep" in p:
        need = p["keep"] * env.fert + cfg.gather_rate  # [B, S*S]
        worth = (env.fert[:, vi] > 0) & (env.res[:, vi] >= need[:, vi] - 1e-6)
        here_ok = (env.fert.gather(1, pos) > 0) & (here >= need.gather(1, pos) - 1e-6)
    else:
        worth = env.res[:, vi] >= p["target_min"]
        here_ok = here >= p["gather_min"]
    worth = worth[:, None, :]
    d = torch.where(worth, d, torch.full_like(d, 1e9))
    dmin, j = d.min(-1)
    has_target = dmin < 1e8
    target = vi[j]
    full = env.carry >= cfg.carry_cap - 1e-6
    hurry = left <= dhome + 2
    go_home = (env.carry > 0) & (full | hurry | ~has_target)
    a = torch.full_like(pos, A_NOOP)
    to_target = _step_toward(env, pos, target)
    a = torch.where(has_target, to_target, a)
    can_gather = here_ok & ~full & ~(left <= dhome + 1)
    a = torch.where(can_gather, torch.full_like(a, A_GATHER), a)
    a = torch.where(go_home, _step_toward(env, pos, base), a)
    a = torch.where((dhome == 0) & (env.carry > 0), torch.full_like(a, A_DROP), a)
    return a
