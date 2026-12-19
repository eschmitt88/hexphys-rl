"""The live game: one Fort world (B = 1, CPU), the player's base in the west, the enemy camp in the east.

Every unit has a brain: 'worker' / 'dummy' (scripted, what a freshly built unit does), 'raider'
(enemy bot), or the name of a trained unit (its policy). Orders are a verb + an area (centre hex,
radius), stored in the env exactly as drills set them, so a trained unit reads the player's order
the way it read its drill orders.

New warriors rally: they start with a guard order around the hall (radius RALLY_R = 6).
Workers need no orders: gathering is their default (bots.plan_worker).
Economy: workers chop wood and drop it at the hall; a worker costs 10 wood, a warrior 15.
Raids: the enemy sends a raid every RAID_EVERY ticks (the first at FIRST_RAID; wave n has 2 + n units, up to 12): raiders and dummy
warriors with an attack order on the player's hall, and from wave MARAUDERS_FROM (4) its trained attacker(s) if any
(side "enemy" in the unit store). Meeting an enemy unit adds it to `met`, so it can be a sparring
partner in the barracks. Win: every enemy building destroyed. Lose: the hall is destroyed.
"""
from __future__ import annotations

import copy
import random
from collections import deque

import torch

from ..env import hex_dist
from .bots import PLANS, finish
from .env import ATTACK, BKIND, BNAME, CARRY, GATHER, GUARD, MOVE, NONE, TREE, VERBS, WARRIOR, WORKER, Fort, FortConfig, UNIT_HP
from .train import all_units, load_net, unit_dir
from .world import default_world, tensorize

COST = {"worker": 10, "warrior": 15}
FIRST_RAID, RAID_EVERY, RAID_MAX_TICKS = 160, 160, 170  # R = 16: raiders walk ~25 hexes
U_SLOTS, B_SLOTS = 40, 10
RALLY_R, RAID_R, CAMP_R, RAID_SPAWN_DIST = 6, 6, 5, 20  # order radii and raid spawn distance (R = 16)
# default radii for one-click orders (inside the ranges the trained warriors saw in drills: guard 0-8,
# attack 4-8): right-click ground = guard there with GUARD_R, right-click an enemy = attack around it with
# ATTACK_R; new warriors guard the rally point with GUARD_R
GUARD_R, ATTACK_R, GATHER_R = 3, 4, 3
CAMP_GUARDS = 4
STUCK_TICKS = 8  # a unit that wants to move but makes no progress this long shows as stuck
MARAUDERS_FROM = 4  # the enemy sends its trained attackers from this wave on


class Game:
    def __init__(self, world=None, seed=0):
        torch.set_num_threads(1)
        self.rng = random.Random(seed)
        self.world0 = copy.deepcopy(world or default_world())
        self.env = Fort(FortConfig(n_units=U_SLOTS, n_bld=B_SLOTS), 1, "cpu")
        e = self.env
        st = tensorize([self.world0], e)
        U = U_SLOTS
        st.update(upos=torch.full((1, U), e.cell(0, 0)), uteam=torch.zeros(1, U, dtype=torch.long),
                  ukind=torch.zeros(1, U, dtype=torch.long), ualive=torch.zeros(1, U, dtype=torch.bool))
        e.load(st)
        self.brain = ["dummy"] * U
        self.uid = [0] * U
        self.next_id = 1
        self.raid_of = [0] * U
        self.rally = None             # rally point for new warriors (None: the hall)
        self.default_brain = "dummy"  # brain new warriors get
        self.ustatus = [""] * U  # what each unit is doing (self.status is the game's playing/won/lost)
        self.still = [0] * U
        self.bank = [25.0, 0.0]
        self.tick = 0
        self.wave = 0
        self.next_raid = FIRST_RAID
        self.raids = {}  # wave -> dict(start, value0, units)
        self.status = "playing"
        self.log = deque(maxlen=400)
        self.met = []
        self.nets = {}
        self.hits = []
        hall = self.hall(0)
        for _ in range(2):
            self.spawn(0, WORKER, hall, "worker")
        for _ in range(2):
            self.spawn(0, WARRIOR, hall, "dummy", ("guard", hall, GUARD_R))
        self.camp = self.camp_centre()
        for _ in range(CAMP_GUARDS):
            self.spawn(1, WARRIOR, self.camp, "dummy", ("guard", self.camp, CAMP_R))
        self.say("Your base is in the west. The enemy camp is in the east and will raid you.")

    # ------------------------------------------------------------------ helpers
    def say(self, msg):
        self.log.append(f"[{self.tick}] {msg}")

    def hall(self, team):
        e = self.env
        for k in range(e.NB):
            if int(e.bkind[0, k]) == BNAME["hall"] and int(e.bteam[0, k]) == team and float(e.bhp[0, k]) > 0:
                return int(e.bpos[0, k])
        return None

    def camp_centre(self):
        e = self.env
        cs = [int(e.bpos[0, k]) for k in range(e.NB) if int(e.bteam[0, k]) == 1 and float(e.bhp[0, k]) > 0]
        if not cs:
            return e.cell(13, -4)
        q = round(sum(int(e.cq[c]) for c in cs) / len(cs))
        r = round(sum(int(e.cr[c]) for c in cs) / len(cs))
        return e.cell(q, r)

    def qr(self, c):
        return int(self.env.cq[c]), int(self.env.cr[c])

    def free_near(self, cell, rmax=8):
        """A walkable hex 1..rmax from cell, nearest first (ties at random), preferring hexes no unit stands on."""
        e = self.env
        pas = e.passable()[0].clone()
        d = hex_dist(e.cq - e.cq[cell], e.cr - e.cr[cell])
        empty = torch.ones_like(pas)
        empty[e.upos[0][e.ualive[0]]] = False
        ok = pas & (d >= 1) & (d <= rmax)
        if not bool(ok.any()):
            return None
        g = torch.Generator().manual_seed(self.rng.randrange(1 << 30))
        score = d.float() + torch.rand(d.shape, generator=g) * 0.9 + (~empty).float() * 100.0
        return int(torch.where(ok, score, torch.full_like(score, 1e9)).argmin())

    def spawn(self, team, kind, near, brain, order=None):
        e = self.env
        free = [i for i in range(e.U) if not bool(e.ualive[0, i])]
        if not free or near is None:
            return None
        c = self.free_near(near)
        if c is None:
            return None
        i = free[0]
        e.upos[0, i], e.uteam[0, i], e.ukind[0, i] = c, team, kind
        e.ualive[0, i] = True
        e.uhp[0, i] = UNIT_HP[kind]
        e.ucarry[0, i] = 0.0
        e.overb[0, i], e.ocell[0, i], e.orad[0, i] = NONE, c, 0
        if order:
            self.set_order([i], *order)
        self.brain[i] = brain
        self.uid[i] = self.next_id
        self.next_id += 1
        self.raid_of[i] = 0
        return i

    def set_order(self, slots, verb, cell, rad):
        e = self.env
        for i in slots:
            e.overb[0, i] = VERBS[verb]
            e.ocell[0, i] = cell
            e.orad[0, i] = int(rad)

    def net(self, name):
        if name not in self.nets:
            self.nets[name] = load_net(unit_dir(name) / "policy.pt", "cpu")
        return self.nets[name]

    # ------------------------------------------------------------------ commands
    def slots_of(self, ids):
        ids = set(int(x) for x in ids)
        e = self.env
        return [i for i in range(e.U) if bool(e.ualive[0, i]) and self.uid[i] in ids and int(e.uteam[0, i]) == 0]

    def cmd(self, c: dict):
        t = c.get("type")
        e = self.env
        if t == "build":
            kind = c["kind"]
            if self.bank[0] < COST[kind]:
                return f"not enough wood for a {kind} ({COST[kind]})"
            hall = self.hall(0)
            rally = self.rally if self.rally is not None else hall
            i = (self.spawn(0, WORKER, hall, "worker") if kind == "worker"   # workers gather on their own
                 else self.spawn(0, WARRIOR, hall, self.default_brain, ("guard", rally, GUARD_R)))  # warriors: rally point
            if i is None:
                return "no room to build"
            self.bank[0] -= COST[kind]
            self.say(f"built a {kind}")
            return "ok"
        if t == "order":
            sl = self.slots_of(c["ids"])
            verb = c["verb"]
            if verb == "stop":
                for i in sl:
                    e.overb[0, i] = NONE
                return "ok"
            cell = e.cell(int(c["q"]), int(c["r"]))
            if not bool(e.valid[cell]):
                return "outside the map"
            ok = [i for i in sl if (verb == "gather") == (int(e.ukind[0, i]) == WORKER)]
            self.set_order(ok, verb, cell, max(0, min(e.cfg.R, int(c["rad"]))))
            return "ok" if ok else f"no selected unit can {verb}"
        if t == "rally":  # set the rally point new warriors walk to and guard (right-click with the hall selected)
            cell = e.cell(int(c["q"]), int(c["r"]))
            if not bool(e.valid[cell]):
                return "outside the map"
            self.rally = cell
            return "ok"
        if t == "default_brain":  # which brain newly built warriors get
            name = c["brain"]
            if name != "dummy":
                self.net(name)
            self.default_brain = name
            return "ok"
        if t == "context":  # right-click: the natural order for what's under the cursor
            return self.context_order(c)
        if t == "hold":  # warriors guard the hex they stand on (radius 1)
            for i in self.slots_of(c["ids"]):
                if int(e.ukind[0, i]) == WARRIOR:
                    self.set_order([i], "guard", int(e.upos[0, i]), 1)
            return "ok"
        if t == "stop":  # warriors: stand your ground (guard where you are, default radius); workers: back to gathering
            for i in self.slots_of(c["ids"]):
                if int(e.ukind[0, i]) == WARRIOR:
                    self.set_order([i], "guard", int(e.upos[0, i]), GUARD_R)
                else:
                    e.overb[0, i] = NONE
            return "ok"
        if t == "brain":
            sl = [i for i in self.slots_of(c["ids"]) if int(e.ukind[0, i]) == WARRIOR]
            name = c["brain"]
            if name != "dummy":
                self.net(name)
            for i in sl:
                self.brain[i] = name
            return "ok"
        if t == "raid":
            self.next_raid = self.tick
            return "ok"
        if t == "defend":  # one click: every warrior guards the hall
            hall = self.hall(0)
            ws = [i for i in range(e.U) if bool(e.ualive[0, i]) and int(e.uteam[0, i]) == 0 and int(e.ukind[0, i]) == WARRIOR]
            if hall is None or not ws:
                return "no warriors (or no hall) to defend with"
            self.set_order(ws, "guard", hall, RALLY_R)
            return "ok"
        if t == "assault":  # one click: the selected warriors (all if none selected) attack the enemy camp
            ws = [i for i in self.slots_of(c.get("ids", [])) if int(e.ukind[0, i]) == WARRIOR] or \
                 [i for i in range(e.U) if bool(e.ualive[0, i]) and int(e.uteam[0, i]) == 0 and int(e.ukind[0, i]) == WARRIOR]
            if not ws:
                return "no warriors to attack with"
            self.set_order(ws, "attack", self.camp_centre(), CAMP_R)
            return "ok"
        return f"unknown command {t}"

    def context_order(self, c):
        """Right-click on (q, r) with units selected. Warriors: an enemy unit or building there -> attack an
        area around it (radius ATTACK_R); anything else -> go there and guard it (radius GUARD_R). Workers:
        a tree -> gather there; an own building -> back to normal gathering (drop off first); ground ->
        walk there, then gather again. A dragged radius (c["rad"]) replaces the default."""
        e = self.env
        cell = e.cell(int(c["q"]), int(c["r"]))
        if not bool(e.valid[cell]):
            return "outside the map"
        sl = self.slots_of(c.get("ids", []))
        if not sl:
            return "select your units first"
        q, r = int(c["q"]), int(c["r"])
        near = lambda p: int(hex_dist(e.cq[p] - q, e.cr[p] - r)) <= 1
        enemy_u = any(bool(e.ualive[0, j]) and int(e.uteam[0, j]) == 1 and near(int(e.upos[0, j])) for j in range(e.U))
        enemy_b = any(int(e.bkind[0, k]) > 0 and float(e.bhp[0, k]) > 0 and int(e.bteam[0, k]) == 1 and int(e.bpos[0, k]) == cell for k in range(e.NB))
        own_b = any(int(e.bkind[0, k]) > 0 and float(e.bhp[0, k]) > 0 and int(e.bteam[0, k]) == 0 and int(e.bpos[0, k]) == cell for k in range(e.NB))
        tree = int(e.terrain[0, cell]) == TREE
        rad = c.get("rad")
        ws = [i for i in sl if int(e.ukind[0, i]) == WARRIOR]
        wk = [i for i in sl if int(e.ukind[0, i]) == WORKER]
        if ws:
            if enemy_u or enemy_b:
                self.set_order(ws, "attack", cell, max(ATTACK_R, int(rad)) if rad is not None else ATTACK_R)
            else:
                self.set_order(ws, "guard", cell, int(rad) if rad is not None else GUARD_R)
        if wk:
            if tree:
                self.set_order(wk, "gather", cell, int(rad) if rad is not None else GATHER_R)
            elif own_b:
                for i in wk:
                    e.overb[0, i] = NONE
            elif rad:  # a dragged circle: gather in that area
                self.set_order(wk, "gather", cell, int(rad))
            else:
                self.set_order(wk, "move", cell, 0)
        return "ok"

    def export_layout(self):
        """The current map as a drill layout (standing buildings only)."""
        e = self.env
        lay = {"rock": [], "wall": [], "tree": [], "buildings": []}
        ter = e.terrain[0]
        for c in torch.nonzero(e.valid & (ter > 0)).squeeze(1).tolist():
            q, r = self.qr(c)
            k = int(ter[c])
            if k == TREE:
                lay["tree"].append([q, r, round(float(e.wood[0, c]), 1)])
            else:
                lay["rock" if k == 1 else "wall"].append([q, r])
        for k in range(e.NB):
            if int(e.bkind[0, k]) > 0 and float(e.bhp[0, k]) > 0:
                q, r = self.qr(int(e.bpos[0, k]))
                lay["buildings"].append([q, r, int(e.bkind[0, k]), int(e.bteam[0, k])])
        return lay

    # ------------------------------------------------------------------ the enemy
    def enemy_units(self):
        return [u for u in all_units() if u.get("side") == "enemy" and u["objective"] == "attack"]

    def send_raid(self):
        self.wave += 1
        hall = self.hall(0)
        if hall is None:
            return
        n = min(2 + self.wave, 12)  # R = 16 with a working economy: raids must grow to stay a threat
        trained = [u["name"] for u in self.enemy_units()] if self.wave >= MARAUDERS_FROM else []
        e = self.env
        spawned = []
        side = [c for c in torch.nonzero(e.valid).squeeze(1).tolist()
                if hex_dist(torch.tensor(int(e.cq[c]) - int(e.cq[hall])), torch.tensor(int(e.cr[c]) - int(e.cr[hall]))).item() >= RAID_SPAWN_DIST]
        for k in range(n):
            brain = "raider" if k % 2 == 0 else "dummy"
            if trained and k < 2:
                brain = trained[k % len(trained)]
            i = self.spawn(1, WARRIOR, self.rng.choice(side), brain, ("attack", hall, RAID_R))
            if i is not None:
                self.raid_of[i] = self.wave
                spawned.append(brain)
                if brain not in ("raider", "dummy") and brain not in self.met:
                    self.met.append(brain)
                    self.say(f"New enemy unit met: {brain}. You can now spar against it in the barracks.")
        self.raids[self.wave] = dict(start=self.tick, value0=self.value(0), killed=0, n=len(spawned))
        self.say(f"Raid {self.wave}: {len(spawned)} enemies ({', '.join(spawned)}) coming for your hall!")
        # the camp tops up its guards
        alive_guards = sum(1 for i in range(e.U) if bool(e.ualive[0, i]) and int(e.uteam[0, i]) == 1 and self.raid_of[i] == 0)
        for _ in range(max(0, CAMP_GUARDS - alive_guards)):
            self.spawn(1, WARRIOR, self.camp_centre(), "dummy", ("guard", self.camp_centre(), CAMP_R))

    def value(self, team):
        e = self.env
        return float((e.bval[0] * ((e.bteam[0] == team) & e.balive()[0])).sum())

    def defenders(self):
        e = self.env
        out = {}
        for i in range(e.U):
            if bool(e.ualive[0, i]) and int(e.uteam[0, i]) == 0 and int(e.ukind[0, i]) == WARRIOR:
                out[self.brain[i]] = out.get(self.brain[i], 0) + 1
        return ", ".join(f"{n} {b}" for b, n in out.items()) or "none"

    # ------------------------------------------------------------------ tick
    @torch.no_grad()
    def step(self):
        if self.status != "playing":
            return
        e = self.env
        U = e.U
        a = torch.zeros(1, U, dtype=torch.long)
        groups = {}
        for i in range(U):
            if bool(e.ualive[0, i]):
                groups.setdefault(self.brain[i], []).append(i)
        need_obs = any(b not in PLANS for b in groups)
        obs = e.obs() if need_obs else None
        plans = {}
        for b, sl in groups.items():
            if b in PLANS:
                p = plans[b] = PLANS[b](e)
                acts = finish(e, p, slice(0, U))
                a[0, sl] = acts[0, sl]
            else:
                logits, _ = self.net(b)(obs[0, sl])
                a[0, sl] = torch.distributions.Categorical(logits=logits).sample()
        prev_alive = e.ualive[0].clone()
        prev_b = e.balive()[0].clone()
        before = (e.upos[0].clone(), e.ucarry[0].clone())
        counts, bdmg, active = e.step(a)
        self.update_status(plans, a[0], before)
        for team in (0, 1):
            self.bank[team] += float((e.dropped[0] * (e.uteam[0] == team)).sum())
        # what the client draws for this tick: hits
        self.hits = []
        lh = e.last_hits[0]
        for i, j in torch.nonzero(lh > 0).tolist():
            src = self.qr(int(e.upos[0, i]))
            dst = self.qr(int(e.upos[0, j])) if j < U else self.qr(int(e.bpos[0, j - U]))
            self.hits.append([*src, *dst, float(lh[i, j])])
        for i in torch.nonzero(prev_alive & ~e.ualive[0]).squeeze(1).tolist():
            who = "your" if int(e.uteam[0, i]) == 0 else "enemy"
            kind = "worker" if int(e.ukind[0, i]) == WORKER else "warrior"
            if int(e.uteam[0, i]) == 1 and self.raid_of[i] in self.raids:
                self.raids[self.raid_of[i]]["killed"] += 1
            self.say(f"{who} {kind} ({self.brain[i]}) died")
        for k in torch.nonzero(prev_b & ~e.balive()[0]).squeeze(1).tolist():
            nm, val, _ = BKIND[int(e.bkind[0, k])]
            self.say(f"{'Your' if int(e.bteam[0, k]) == 0 else 'Enemy'} {nm} (value {val:g}) was destroyed!")
        self.tick += 1
        # raids
        if self.tick >= self.next_raid:
            self.send_raid()
            self.next_raid = self.tick + RAID_EVERY
        for w, r in list(self.raids.items()):
            left = [i for i in range(U) if bool(e.ualive[0, i]) and self.raid_of[i] == w]
            if not left or self.tick - r["start"] > RAID_MAX_TICKS:
                lost = r["value0"] - self.value(0)
                self.say(f"Raid {w} over: {r['killed']}/{r['n']} raiders killed, building value lost {lost:g}. Defenders: {self.defenders()}")
                for i in left:  # stragglers go home (vanish)
                    e.ualive[0, i] = False
                del self.raids[w]
        if self.hall(0) is None:
            self.status = "lost"
            self.say("Your hall burned. You lost. Press New game to try again.")
        elif not any(int(e.bteam[0, k]) == 1 and float(e.bhp[0, k]) > 0 for k in range(e.NB) if int(e.bkind[0, k]) > 0):
            self.status = "won"
            self.say("Every enemy building is down. You won!")

    # ------------------------------------------------------------------ what each unit is doing
    def update_status(self, plans, act, before):
        """A short status per unit for the page, from its plan and what it did this tick; `still` counts
        ticks a unit wanted to move or work but made no progress (shown as stuck after STUCK_TICKS)."""
        e = self.env
        for i in range(e.U):
            if not bool(e.ualive[0, i]):
                self.ustatus[i], self.still[i] = "", 0
                continue
            b = self.brain[i]
            moved = bool(e.moved[0, i])
            verb = int(e.overb[0, i])
            inside = bool(e.in_area()[0, i])
            if int(e.ukind[0, i]) == WORKER:
                p = plans.get(b)
                home = float(before[1][i]) >= CARRY - 1e-6 or float(e.ucarry[0, i]) >= CARRY - 1e-6
                if float(e.chopped[0, i]) > 0:
                    st, prog = "chopping", True
                elif float(e.dropped[0, i]) > 0:
                    st, prog = "dropped off wood", True
                elif p is not None and not bool(p["go"][0, i]):
                    st, prog = ("waiting: trees regrowing" if int(p["why_idle"][0, i]) == 1 else "idle: no hall to drop at"), True
                elif p is not None and not bool(p["reachable"][0, i]):
                    st, prog = "stuck: no path to " + ("the hall" if float(e.ucarry[0, i]) > 0 else "trees"), False
                elif moved and verb == MOVE:
                    st, prog = "walking where you sent it", True
                elif moved:
                    st, prog = ("hauling wood home" if float(e.ucarry[0, i]) > 0 and (home or bool(p["drop"][0, i]) or
                                not bool(p["hit"][0, i])) and float(e.ucarry[0, i]) >= CARRY - 1e-6 else
                                "going to gather area" if verb == GATHER and not inside else "going to trees"), True
                else:
                    st, prog = "blocked", False
            else:
                fought = bool(e.hit[0, i]) or bool(e.shot[0, i])
                vname = {GUARD: "guard", ATTACK: "attack"}.get(verb)
                if fought:
                    st, prog = "fighting", True
                elif vname and inside:
                    st, prog = ("patrolling" if moved else ("guarding" if verb == GUARD else "holding the area")), True
                elif vname:
                    dcen = int(hex_dist(e.cq[e.upos[0, i]] - e.cq[e.ocell[0, i]], e.cr[e.upos[0, i]] - e.cr[e.ocell[0, i]]))
                    st = ("moving to " + vname + " area") if moved else (
                        "waiting: area full" if dcen <= int(e.orad[0, i]) + 2 else "stuck: can't reach area")
                    prog = moved or st.startswith("waiting")
                else:
                    st, prog = ("hunting nearest enemy" if moved else "idle: no order"), True
            self.still[i] = 0 if prog else self.still[i] + 1
            if not prog and self.still[i] < STUCK_TICKS:
                st = "waiting for a gap" if int(e.ukind[0, i]) == WARRIOR else "waiting for a gap"
            self.ustatus[i] = st

    def status_of(self, i):
        return self.ustatus[i]

    # ------------------------------------------------------------------ state for the page
    def state(self):
        e = self.env
        units = []
        for i in range(e.U):
            if not bool(e.ualive[0, i]):
                continue
            q, r = self.qr(int(e.upos[0, i]))
            oq, orr = self.qr(int(e.ocell[0, i]))
            verb = int(e.overb[0, i])
            units.append(dict(id=self.uid[i], q=q, r=r, team=int(e.uteam[0, i]),
                              kind="worker" if int(e.ukind[0, i]) == WORKER else "warrior",
                              hp=round(float(e.uhp[0, i]), 1), maxhp=UNIT_HP[int(e.ukind[0, i])], brain=self.brain[i],
                              verb=["none", "guard", "attack", "gather", "move"][verb], oq=oq, orr=orr, orad=int(e.orad[0, i]),
                              carry=round(float(e.ucarry[0, i]), 1), status=self.ustatus[i]))
        hall = self.hall(0)
        rally = self.rally if self.rally is not None else hall
        idle = [u["id"] for u in units if u["team"] == 0 and u["kind"] == "worker"
                and (u["status"].startswith(("waiting", "idle", "stuck", "blocked")))]
        blds = []
        for k in range(e.NB):
            kind = int(e.bkind[0, k])
            if kind == 0:
                continue
            q, r = self.qr(int(e.bpos[0, k]))
            nm, val, mx = BKIND[kind]
            blds.append(dict(q=q, r=r, kind=nm, team=int(e.bteam[0, k]), hp=round(float(e.bhp[0, k]), 1), max=mx, value=val))
        ter = e.terrain[0]
        terrain = {"rock": [], "wall": [], "tree": []}
        for c in torch.nonzero(e.valid & (ter > 0)).squeeze(1).tolist():
            q, r = self.qr(c)
            k = int(ter[c])
            if k == TREE:
                terrain["tree"].append([q, r, round(float(e.wood[0, c]), 1)])
            else:
                terrain["rock" if k == 1 else "wall"].append([q, r])
        return dict(tick=self.tick, R=e.cfg.R, bank=round(self.bank[0], 1), wave=self.wave,
                    next_raid=max(0, self.next_raid - self.tick), status=self.status, units=units,
                    buildings=blds, terrain=terrain, hits=self.hits, log=list(self.log)[-14:], met=self.met,
                    value=[self.value(0), self.value(1)], cost=COST,
                    rally=list(self.qr(rally)) if rally is not None else None, hall=list(self.qr(hall)) if hall is not None else None,
                    default_brain=self.default_brain, idle_workers=idle, radii=dict(guard=GUARD_R, attack=ATTACK_R))
