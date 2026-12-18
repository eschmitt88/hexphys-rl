"""Barracks research for Fort warriors: text -> menu weights (+ objective weight, building priorities)
-> a few minutes of PPO in drills built from the player's base -> a saved unit, compared with the dummy.

  python -m hexgather.fort instructor --objective guard|attack [--minutes 6]
  python -m hexgather.fort research "<text>" --objective guard|attack [--vs raider,dummy|<unit>]
                                    [--world layout.json] [--minutes 2.5] [--weights k=v,...] [--name N]
  python -m hexgather.fort eval <unit|dummy|instructor> --objective guard|attack [--vs ...]
  python -m hexgather.fort units
  python -m hexgather.fort serve [--host 0.0.0.0] [--port 8765]

A unit = its objective (guard or attack: decides the drill and a fixed reward term it can only
strengthen) + weights on SQUAD_MENU + building priorities. Research fine-tunes the drill instructor
of that objective (a policy trained once on the objective alone) for the time budget.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

from ..ppo import ActorCritic, gae, masked_ppo_loss
from ..units import find_claude
from .drills import DRILL_COUNTS, VARIANTS, Drill, NetActor, Scripted
from .env import BKIND
from .world import default_world

torch.distributions.Distribution.set_default_validate_args(False)

ROOT = Path(__file__).resolve().parents[2]
STORE = Path(os.environ.get("FORT_STORE", ROOT / "experiments/2026-12-18-fort-play/units"))
HELD_OUT = 777_000
DEFAULT_MINUTES = 2.5

# name: (what is counted per unit per turn, scale)
SQUAD_MENU = {
    "damage_dealt": ("hp of damage dealt to enemy units and buildings (melee 3, shot 1)", 0.3),
    "damage_taken": ("hp of damage taken", 0.3),
    "kills": ("enemy units killed", 1.0),
    "alive": ("turns survived", 0.03),
    "in_area": ("turns spent inside its ordered area", 0.03),
    "near_allies": ("allies within 2 hexes, every turn", 0.02),
    "walked": ("hexes walked", 0.05),
    "idle": ("turns doing nothing (no move, no hit)", 0.03),
}
OBJ_DESC = {
    "guard": "GUARD: lose points as own buildings take damage (priority x value x share of hp lost; "
             "hall 3, granary 5, hut 1), earn 0.1 per turn alive while the base stands, +2 if the drill "
             "ends with no building destroyed",
    "attack": "ATTACK: gain points as enemy buildings take damage (priority x value x share of hp lost; "
              "tent 2, hall 3, granary 5, hut 1), +5 for taking the area (no enemy building or unit left "
              "in it and one of ours standing in it) plus 0.05 per turn left when it is taken",
}
BASE_WEIGHTS = {"guard": {"damage_dealt": 0.5}, "attack": {"damage_dealt": 0.5}}
DEFAULT_VS = {"guard": "raider,dummy", "attack": "dummy"}
W_MAX, OBJ_MAX, PRIO_MIN, PRIO_MAX = 3.0, 3.0, 0.25, 4.0

HP = dict(n_envs=512, hidden=128, n_steps=64, lr=3e-4, gamma=0.98, lam=0.95, clip=0.2, n_epochs=4,
          n_minibatches=4, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5, vf_warmup=3)


class MenuError(ValueError):
    pass


def validate(raw: dict, objective: str):
    """-> (weights incl. 'objective', priority, notes). Unknown terms dropped, weights clamped to
    [-3, 3], the objective weight to [1, 3] (it can be strengthened, never removed), priorities to [0.25, 4]."""
    notes, w = [], {}
    for k, v in (raw.get("weights") or {}).items():
        k2 = str(k).strip().lower()
        if k2 not in SQUAD_MENU:
            notes.append(f"dropped unknown term {k!r}")
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            notes.append(f"dropped {k2}: not a number")
            continue
        if not math.isfinite(x):
            continue
        if abs(x) > W_MAX:
            notes.append(f"clamped {k2} {x:+g} -> {math.copysign(W_MAX, x):+g}")
            x = math.copysign(W_MAX, x)
        if x:
            w[k2] = round(x, 3)
    try:
        ow = float(raw.get("objective", 1.0))
    except (TypeError, ValueError):
        ow = 1.0
    if not math.isfinite(ow):
        ow = 1.0
    ow2 = min(max(ow, 1.0), OBJ_MAX)
    if ow2 != ow:
        notes.append(f"objective weight {ow:g} -> {ow2:g} (kept in [1, {OBJ_MAX:g}])")
    w["objective"] = round(ow2, 3)
    prio = {}
    names = {v[0] for v in BKIND.values()}
    for k, v in (raw.get("priority") or {}).items():
        k2 = str(k).strip().lower()
        if k2 not in names:
            notes.append(f"dropped priority for unknown building {k!r}")
            continue
        try:
            p = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(p):
            continue
        p2 = min(max(p, PRIO_MIN), PRIO_MAX)
        if p2 != p:
            notes.append(f"priority {k2} {p:g} -> {p2:g}")
        if p2 != 1.0:
            prio[k2] = round(p2, 3)
    return w, prio, notes


def wvec(w: dict, dev):
    return torch.tensor([w.get(k, 0.0) * sc for k, (_, sc) in SQUAD_MENU.items()] + [w.get("objective", 1.0)], device=dev)


def fmt(w, prio=None):
    s = ", ".join(f"{k} {v:+g}" for k, v in w.items())
    if prio:
        s += " | priority " + ", ".join(f"{k} x{v:g}" for k, v in prio.items())
    return s


PROMPT = """You turn a player's order into the reward of a warrior in a small hex RTS.
The warrior's objective is {obj}. It trains in drills: {drill}
Its reward = objective term (always on) + a weighted sum of these counts (the whole menu):
{menu}
Objective term: {objdesc}. You may strengthen it with "objective" in [1, 3] (default 1).
{homenote}Building priorities multiply a building's value in the objective term: hall, granary, hut, tent; range
[0.25, 4], default 1 ("protect the granary first" -> granary 3).
Each menu term is scaled so weight 1 is worth about one point per drill for an ordinary unit.

The player typed: "{text}"

Choose weights in [-3, 3] for the menu terms the text implies (leave the rest out), the objective weight,
and priorities only if the text names buildings. Follow the text literally, even if it is odd.
Reply with only a JSON object:
{{"name": "<short snake_case name, 1-2 words>", "weights": {{"<term>": <number>, ...}}, "objective": <number>,
 "priority": {{"<building>": <number>}}, "explanation": "<one line: how this expresses the text>"}}"""

DRILL_DESC = {
    "guard": "a copy of the player's base (sometimes changed or a random base), 3 guards with a guard order "
             "on an area (a centre hex and a radius), 2-4 raiders coming from the far side for the buildings.",
    "attack": "a defended enemy camp or base, 3 attackers with an attack order on an area around it, "
              "2-3 defenders guarding it.",
}


def llm_weights(text, objective, model="opus"):
    menu = "\n".join(f"  {k:<13} {d}" for k, (d, _) in SQUAD_MENU.items())
    prompt = PROMPT.format(obj=objective.upper(), drill=DRILL_DESC[objective], menu=menu,
                           objdesc=OBJ_DESC[objective], text=text.replace('"', "'"),
                           homenote=("For a guard, damage_dealt and kills count only near home (within 3 hexes of its "
                                     "area or of its own buildings).\n") if objective == "guard" else "")
    exe = find_claude()
    if exe is None:
        raise SystemExit("no `claude` CLI found: pass --weights instead")
    cmd = [exe, "-p", "--model", model, "--output-format", "json", "--no-session-persistence",
           "--max-turns", "1", "--tools", ""]
    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=300, cwd=tempfile.gettempdir())
    if r.returncode != 0:
        raise SystemExit(f"`claude -p` failed (exit {r.returncode}): {r.stderr.strip()[:300]}")
    raw = json.loads(r.stdout).get("result", "")
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise SystemExit(f"LLM reply had no JSON object: {raw[:300]!r}")
    obj = json.loads(m.group(0))
    obj["via"] = f"claude -p --model {model}"
    return obj


# ---------------------------------------------------------------------------- store
def unit_dir(name):
    return STORE / name


def instructor_path(objective):
    return STORE / "_instructor" / objective / "policy.pt"


def load_net(path, dev):
    ck = torch.load(path, map_location=dev)
    net = ActorCritic(ck["obs_dim"], ck["hidden"]).to(dev)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net


def save_net(net, path, obs_dim, hidden):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "obs_dim": obs_dim, "hidden": hidden}, path)


def all_units():
    if not STORE.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(STORE.glob("*/unit.json")) if not p.parent.name.startswith("_")]


def load_unit(name):
    p = unit_dir(name) / "unit.json"
    if not p.exists():
        raise SystemExit(f"no unit {name!r} in {STORE}")
    return json.loads(p.read_text())


def make_actor(spec, dev, objective=None):
    if spec in ("dummy", "raider"):
        return Scripted(spec)
    if spec == "instructor":
        return NetActor(load_net(instructor_path(objective), dev), "instructor")
    return NetActor(load_net(unit_dir(spec) / "policy.pt", dev), spec)


def opponents(vs, dev):
    return [make_actor(s.strip(), dev) for s in vs.split(",") if s.strip()]


# ---------------------------------------------------------------------------- PPO with a time budget
def train(house: Drill, net, w: dict, minutes: float, seed: int, log=print, progress=None, hp=HP):
    dev = next(net.parameters()).device
    B, L, D = house.B, house.L, house.obs_dim
    N = B * L
    MM = len(DRILL_COUNTS)
    wv = wvec(w, dev)
    nT = hp["n_steps"]
    opt = torch.optim.Adam(net.parameters(), lr=hp["lr"], eps=1e-5)
    buf_o = torch.zeros(nT, N, D, device=dev)
    buf_a = torch.zeros(nT, N, dtype=torch.long, device=dev)
    buf_lp, buf_r, buf_v, buf_d = (torch.zeros(nT, N, device=dev) for _ in range(4))
    buf_m = torch.zeros(nT, N, dtype=torch.bool, device=dev)
    seed_ctr = 1_000_000 * seed
    obs = house.reset(seed_ctr).reshape(N, D)
    ep_acc = torch.zeros(N, MM, device=dev)
    last_ep, last_succ = None, None
    curve = []
    budget = minutes * 60.0
    t0 = time.time()
    upd = steps = 0
    last_print = -1e9
    net.train()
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
                c = c.reshape(N, MM)
                buf_o[t], buf_a[t], buf_lp[t], buf_v[t] = obs, a, dist.log_prob(a), v
                buf_r[t] = c @ wv
                buf_m[t] = m.reshape(N)
                buf_d[t] = d.reshape(N).float()
                ep_acc += c
                if house.t >= house.T:
                    last_ep = ep_acc.mean(0)
                    last_succ = float(house.outcome()["success"].mean())
                    ep_acc.zero_()
                    seed_ctr += 1
                    o2 = house.reset(seed_ctr)
                obs = o2.reshape(N, D)
            _, last_v = net(obs)
            adv = gae(buf_r, buf_v, last_v, buf_d, hp["gamma"], hp["lam"])
            ret = adv + buf_v
        steps += nT * N
        bo, ba, blp = buf_o.view(-1, D), buf_a.view(-1), buf_lp.view(-1)
        badv, bret, bm = adv.view(-1), ret.view(-1), buf_m.view(-1)
        mb = bo.shape[0] // hp["n_minibatches"]
        pol_on = float(upd >= hp["vf_warmup"])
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
            row = dict(update=upd, seconds=round(el, 1), agent_steps=steps, reward=round(float(last_ep @ wv), 3),
                       success=round(last_succ, 3), **{k: round(float(x), 3) for k, x in zip(DRILL_COUNTS, last_ep)})
            curve.append(row)
            if progress:
                progress(dict(stage="training", seconds=row["seconds"], budget=budget, steps=steps,
                              reward=row["reward"], success=row["success"]))
            if el - last_print > 15:
                last_print = el
                log(f"  [{el:5.0f}s / {budget:.0f}s] {steps / 1e6:5.1f}M steps  reward/drill {row['reward']:6.2f}  "
                    f"success {row['success']:.0%}  (dealt {row['damage_dealt']:.1f}, walked {row['walked']:.1f}, "
                    f"idle {row['idle']:.1f}, in_area {row['in_area']:.1f})")
    net.eval()
    return curve


# ---------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(objective, actor, opps, dev, world=None, n=1024, seed=HELD_OUT):
    """Held-out drills (layout pool seeded differently from training). actor: a NetActor or Scripted('dummy')."""
    h = Drill(objective, n, dev, world or default_world(), opps, pool=384, seed=seed)
    h.reset(seed)
    acc = torch.zeros(n, h.L, len(DRILL_COUNTS), device=dev)
    while h.t < h.T:
        a = actor.act(h.env, h._obs, slice(0, h.L))
        _, c, _, _ = h.step(a)
        acc += c
    out = h.outcome()
    opp_left = (h.u0 & h.env.ualive)[:, h.osl].any(1)
    timeout = (out["end_t"] >= h.T) & (~out["success"].bool() if objective == "attack" else opp_left)
    res = dict(success=round(float(out["success"].mean()), 3), timeout=round(float(timeout.float().mean()), 3),
               value_lost=round(float(out["value_lost"].mean()), 2), value_razed=round(float(out["value_razed"].mean()), 2),
               turns=round(float(out["end_t"].mean()), 1), units_lost=round(float(out["learners_lost"].mean()), 2),
               enemies_killed=round(float(out["opp_killed"].mean()), 2),
               counts={k: round(float(acc[..., j].mean()), 2) for j, k in enumerate(DRILL_COUNTS)},
               granary_lost=round(float(out["granary_lost"][out["has_granary"]].float().mean()), 3) if out["has_granary"].any() else None,
               granary_first=round(float((out["first_kind"][out["has_granary"]] == 2).float().mean()), 3) if out["has_granary"].any() else None,
               by_layout={VARIANTS[v]: round(float(out["success"][out["variant"] == v].mean()), 3) for v in range(3)})
    return res


def eval_table(rows):
    keys = ["success", "timeout", "value_lost", "value_razed", "turns", "units_lost", "enemies_killed"]
    w = max(12, *(len(r[0]) for r in rows))
    lines = ["  " + "".ljust(16) + "".join(lbl.rjust(w + 2) for lbl, _ in rows)]
    for k in keys:
        lines.append("  " + k.ljust(16) + "".join((f"{ev[k]:.0%}" if k in ("success", "timeout") else f"{ev[k]:.2f}").rjust(w + 2) for _, ev in rows))
    for k in DRILL_COUNTS:
        lines.append("  " + ("  " + k).ljust(16) + "".join(f"{ev['counts'][k]:.2f}".rjust(w + 2) for _, ev in rows))
    for k in ("granary_lost", "granary_first"):
        if all(ev.get(k) is not None for _, ev in rows):
            lines.append("  " + k.ljust(16) + "".join(f"{ev[k]:.0%}".rjust(w + 2) for _, ev in rows))
    for v in VARIANTS:
        lines.append("  " + f"success {v}".ljust(16) + "".join(f"{ev['by_layout'][v]:.0%}".rjust(w + 2) for _, ev in rows))
    return "\n".join(lines)


# ---------------------------------------------------------------------------- commands
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_world(path):
    return json.loads(Path(path).read_text()) if path else default_world()


def cmd_instructor(a):
    dev = device()
    world = load_world(a.world)
    vs = a.vs or DEFAULT_VS[a.objective]
    house = Drill(a.objective, HP["n_envs"], dev, world, opponents(vs, dev), seed=a.seed)
    net = ActorCritic(house.obs_dim, HP["hidden"]).to(dev)
    w = dict(BASE_WEIGHTS[a.objective], objective=1.0)
    print(f"drill instructor for {a.objective}: {fmt(w)}, vs {vs}, {a.minutes:g} min from scratch")
    curve = train(house, net, w, a.minutes, seed=a.seed)
    p = instructor_path(a.objective)
    save_net(net, p, house.obs_dim, HP["hidden"])
    (p.parent / "curve.json").write_text(json.dumps(curve))
    opps = opponents(vs, dev)
    ev = evaluate(a.objective, NetActor(net), opps, dev, world)
    dv = evaluate(a.objective, Scripted("dummy"), opps, dev, world)
    (p.parent / "unit.json").write_text(json.dumps(dict(name="instructor", objective=a.objective, weights=w, vs=vs,
                                                        minutes=a.minutes, eval=ev, dummy_eval=dv), indent=1))
    print(eval_table([("instructor", ev), ("dummy", dv)]))


def cmd_research(a):
    dev = device()
    world = load_world(a.world)
    prog_path = Path(a.progress) if a.progress else None

    def progress(d):
        if prog_path:
            with prog_path.open("a") as f:
                f.write(json.dumps(d) + "\n")

    if not instructor_path(a.objective).exists():
        raise SystemExit(f"no {a.objective} instructor yet: run `python -m hexgather.fort instructor --objective {a.objective}`")
    progress(dict(stage="llm"))
    if a.weights:
        raw = {"weights": {}, "objective": 1.0, "priority": {}, "explanation": "weights given by hand", "via": "manual"}
        for part in a.weights.split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                k = k.strip()
                if k == "objective":
                    raw["objective"] = v
                elif k.startswith("priority."):
                    raw["priority"][k[9:]] = v
                else:
                    raw["weights"][k] = v
    else:
        print(f'asking the LLM to turn "{a.text}" into {a.objective} weights ...')
        raw = llm_weights(a.text, a.objective, a.model)
    w, prio, notes = validate(raw, a.objective)
    name = re.sub(r"[^a-z0-9_]+", "_", (a.name or raw.get("name") or a.objective).lower()).strip("_")[:24] or a.objective
    base, k = name, 2
    while unit_dir(name).exists():
        name, k = f"{base}_{k}", k + 1
    vs = a.vs or DEFAULT_VS[a.objective]
    print(f"unit {name!r} ({a.objective}): {fmt(w, prio)}")
    print(f"  why: {raw.get('explanation', '')}")
    for n_ in notes:
        print(f"  note: {n_}")
    progress(dict(stage="weights", name=name, weights=w, priority=prio, explanation=raw.get("explanation", ""), notes=notes))
    opps = opponents(vs, dev)
    house = Drill(a.objective, HP["n_envs"], dev, world, opps, prio=prio, seed=a.seed)
    net = load_net(instructor_path(a.objective), dev)
    print(f"  drills: {a.objective} on the given base (exact / tweaked / random layouts), sparring vs {vs}")
    print(f"researching for {a.minutes:g} min (fine-tune of the {a.objective} drill instructor) ...")
    t0 = time.time()
    curve = train(house, net, w, a.minutes, seed=a.seed, progress=progress)
    secs = time.time() - t0
    d = unit_dir(name)
    save_net(net, d / "policy.pt", house.obs_dim, HP["hidden"])
    (d / "curve.json").write_text(json.dumps(curve))
    progress(dict(stage="eval"))
    ev = evaluate(a.objective, NetActor(net), opps, dev, world)
    dv = evaluate(a.objective, Scripted("dummy"), opps, dev, world)
    iv = evaluate(a.objective, NetActor(load_net(instructor_path(a.objective), dev)), opps, dev, world)
    unit = dict(name=name, objective=a.objective, text=a.text, weights=w, priority=prio,
                explanation=raw.get("explanation", ""), notes=notes, llm=raw.get("via"), vs=vs, side=a.side,
                minutes=a.minutes, trained_seconds=round(secs), agent_steps=curve[-1]["agent_steps"] if curve else 0,
                created=datetime.now().isoformat(timespec="seconds"), eval=ev, dummy_eval=dv, instructor_eval=iv)
    (d / "unit.json").write_text(json.dumps(unit, indent=1))
    print(f"\ndone: {name} trained {secs:.0f}s, {unit['agent_steps'] / 1e6:.1f}M agent-steps")
    print(f"held-out {a.objective} drills vs {vs}:")
    print(eval_table([(name, ev), ("dummy", dv), ("instructor", iv)]))
    progress(dict(stage="done", unit=unit))


def cmd_eval(a):
    dev = device()
    world = load_world(a.world)
    vs = a.vs or DEFAULT_VS[a.objective]
    opps = opponents(vs, dev)
    rows = []
    for nm in a.names:
        act = Scripted("dummy") if nm == "dummy" else make_actor(nm, dev, a.objective)
        rows.append((nm, evaluate(a.objective, act, opps, dev, world, n=a.n)))
    print(f"held-out {a.objective} drills vs {vs}:")
    print(eval_table(rows))
    if a.json:
        Path(a.json).write_text(json.dumps(dict(rows), indent=1))


def cmd_units(a):
    for u in all_units():
        ev, dv = u["eval"], u["dummy_eval"]
        print(f"{u['name']:<16} {u['objective']:<7} {u.get('side', 'player'):<7} \"{u.get('text') or ''}\"")
        print(f"{'':16} {fmt(u['weights'], u.get('priority'))}")
        print(f"{'':16} vs {u['vs']}: success {ev['success']:.0%} (dummy {dv['success']:.0%}), "
              f"value lost {ev['value_lost']} (dummy {dv['value_lost']}), razed {ev['value_razed']} (dummy {dv['value_razed']})")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m hexgather.fort")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("instructor")
    p.add_argument("--objective", choices=["guard", "attack"], required=True)
    p.add_argument("--minutes", type=float, default=6.0)
    p.add_argument("--vs", default=None)
    p.add_argument("--world", default=None)
    p.add_argument("--seed", type=int, default=1)
    p = sub.add_parser("research")
    p.add_argument("text", nargs="?", default="")
    p.add_argument("--objective", choices=["guard", "attack"], required=True)
    p.add_argument("--vs", default=None, help="sparring partners, comma-separated: raider, dummy, or saved units")
    p.add_argument("--world", default=None, help="layout JSON (the game's current map); default map otherwise")
    p.add_argument("--weights", default=None, help="skip the LLM: term=v,...,objective=v,priority.granary=v")
    p.add_argument("--name", default=None)
    p.add_argument("--minutes", type=float, default=DEFAULT_MINUTES)
    p.add_argument("--model", default="opus")
    p.add_argument("--side", default="player", help="player | enemy (enemy units are the AI's)")
    p.add_argument("--progress", default=None, help="append JSON progress lines here (used by the game server)")
    p.add_argument("--seed", type=int, default=2)
    p = sub.add_parser("eval")
    p.add_argument("names", nargs="+")
    p.add_argument("--objective", choices=["guard", "attack"], required=True)
    p.add_argument("--vs", default=None)
    p.add_argument("--world", default=None)
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--json", default=None)
    sub.add_parser("units")
    p = sub.add_parser("serve")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        from .server import serve
        return serve(a.host, a.port)
    {"instructor": cmd_instructor, "research": cmd_research, "eval": cmd_eval, "units": cmd_units}[a.cmd](a)
