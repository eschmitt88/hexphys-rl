// HexGather rules in plain JS: a line-by-line mirror of hexgather/env.py step().
// Used by docs/gather.html (replay + play) and by tests/viewer_check.mjs, which
// re-simulates the recorded action streams and checks the score against Python.
(function (root) {
  "use strict";
  // axial (dq, dr), pointy-top, screen y down: E, NE, NW, W, SW, SE  (actions 1..6)
  const DIRS = [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]];
  const A_NOOP = 0, A_GATHER = 7, A_DROP = 8;
  const STRIP_FRAC = 0.05;  // as env.py: a hex holding under 5% of its capacity holds "essentially none"
  const hexDist = (dq, dr) => (Math.abs(dq) + Math.abs(dr) + Math.abs(dq + dr)) / 2;

  function makeGrid(R) {
    // valid cells in the same order as Python's valid_idx: q-major, then r
    const cells = [], index = new Map();
    for (let q = -R; q <= R; q++) for (let r = -R; r <= R; r++)
      if (hexDist(q, r) <= R) { index.set(q + "," + r, cells.length); cells.push([q, r]); }
    const nbr = cells.map(([q, r]) => DIRS.map(([dq, dr]) => {
      const j = index.get((q + dq) + "," + (r + dr)); return j === undefined ? -1 : j;
    }));
    return { R, cells, index, nbr };
  }

  class Game {
    constructor(cfg, map, nWorkers) {
      this.cfg = cfg;
      this.grid = makeGrid(cfg.R);
      this.res = Float64Array.from(map.res0);
      this.fert = Float64Array.from(map.fert);
      this.base = this.grid.index.get(map.base[0] + "," + map.base[1]);
      this.W = nWorkers || cfg.n_workers;           // worker slots (rung 3: the cap)
      this.pos = new Int32Array(this.W).fill(this.base);
      const n0 = Math.min(cfg.n_start || this.W, this.W);
      this.alive = Array.from({ length: this.W }, (_, w) => w < n0);
      this.cost = cfg.worker_cost || 0;            // rung 3: price of a worker (0 = no buying)
      this.spent = 0; this.bought = 0;
      this.stock0 = this.stock();
      this.capTotal = 0; for (const K of this.fert) this.capTotal += K;
      // hexes that have held minerals so far (a hex is "stripped" once it has held some and holds ~none)
      this.held = new Uint8Array(this.res.length); this.markHeld();
      this.carry = new Float64Array(this.W);
      this.delivered = 0;
      this.deliveredW = new Float64Array(this.W);
      this.t = 0;
      this.last = { took: new Float64Array(this.W), dropped: new Float64Array(this.W), bought: -1 };
    }
    done() { return this.t >= this.cfg.T; }
    get bank() { return this.delivered - this.spent; }
    nAlive() { let n = 0; for (const a of this.alive) n += a; return n; }
    canBuy() { return this.cost > 0 && this.bank + 1e-3 >= this.cost && this.nAlive() < this.W; }
    // per-hex state, a mirror of env.py holding() / stripped()
    holding(i) { return this.fert[i] > 0 && this.res[i] >= STRIP_FRAC * this.fert[i]; }
    markHeld() { for (let i = 0; i < this.res.length; i++) if (this.holding(i)) this.held[i] = 1; }
    isStripped(i) { return this.held[i] === 1 && !this.holding(i); }
    // map-level measures, as env.py stock_frac() / stripped_frac()
    stockFrac() { return this.stock() / Math.max(this.stock0, 1e-6); }
    strippedFrac() {
      let h = 0, s = 0;
      for (let i = 0; i < this.res.length; i++) if (this.held[i]) { h++; if (!this.holding(i)) s++; }
      return s / Math.max(h, 1);
    }
    // logistic regrowth right now as a share of its maximum (every fertile hex at K/2), as env.py regrowth_frac()
    regrowthFrac() {
      let g = 0;
      for (let i = 0; i < this.res.length; i++) { const K = this.fert[i]; if (K > 0) g += this.res[i] * (1 - this.res[i] / K); }
      return g / Math.max(0.25 * this.capTotal, 1e-6);
    }
    // A: what the base posts to every worker (env.py posted()), in the same units the workers read:
    //   [bank / worker cost (capped at 8) / 4, workers / 8, minerals / capacity, stripped share, regrowth share]
    posted() {
      const cost = Math.max(this.cost, 1e-6);
      return [Math.min(this.bank / cost, 8) / 4, this.nAlive() / 8, this.stock() / Math.max(this.capTotal, 1e-6),
        this.strippedFrac(), this.regrowthFrac()];
    }
    step(actions, buy) {
      const c = this.cfg, W = this.W, n = this.res.length;
      if (this.done()) return;
      // 1. moves
      for (let w = 0; w < W; w++) {
        const a = actions[w];
        if (a >= 1 && a <= 6) { const j = this.grid.nbr[this.pos[w]][a - 1]; if (j >= 0) this.pos[w] = j; }
      }
      // 2. gathers, split proportionally on shared cells
      actions = Array.from(actions, (a, w) => (this.alive[w] ? a : 0));
      const want = new Float64Array(W), demand = new Map();
      for (let w = 0; w < W; w++) if (actions[w] === A_GATHER) {
        want[w] = Math.min(Math.max(c.carry_cap - this.carry[w], 0), c.gather_rate);
        demand.set(this.pos[w], (demand.get(this.pos[w]) || 0) + want[w]);
      }
      const taken = new Map();
      for (let w = 0; w < W; w++) {
        this.last.took[w] = 0;
        if (want[w] <= 0) continue;
        const p = this.pos[w], d = demand.get(p);
        const frac = d > 0 ? Math.min(this.res[p] / Math.max(d, 1e-9), 1) : 0;
        const take = want[w] * frac;
        this.carry[w] += take; this.last.took[w] = take;
        taken.set(p, (taken.get(p) || 0) + take);
      }
      for (const [p, v] of taken) this.res[p] -= v;
      // as env.py: every hex under 1e-4 is zeroed (not only the ones just gathered from)
      for (let i = 0; i < n; i++) if (this.res[i] < 1e-4) this.res[i] = 0;
      // 3. drop-offs at the base
      for (let w = 0; w < W; w++) {
        this.last.dropped[w] = 0;
        if (actions[w] === A_DROP && this.pos[w] === this.base) {
          const d = this.carry[w];
          this.carry[w] = 0; this.delivered += d; this.deliveredW[w] += d; this.last.dropped[w] = d;
        }
      }
      // 4. buy: the first dead slot comes alive on the base, empty-handed
      this.last.bought = -1;
      if (buy && this.canBuy()) {
        const w = this.alive.indexOf(false);
        this.alive[w] = true; this.pos[w] = this.base; this.carry[w] = 0;
        this.spent += this.cost; this.bought += 1; this.last.bought = w;
      }
      // 5. growth, as env.py regrow(): logistic from what the hex holds + spread from the neighbour
      //    mean, both slowing softly to zero at the hex's capacity K. No clamps (it stays in [0, K]).
      const r = this.res, nr = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        let nb = 0; const ns = this.grid.nbr[i];
        for (let k = 0; k < 6; k++) if (ns[k] >= 0) nb += r[ns[k]];
        nb /= 6;
        const K = this.fert[i];
        const room = K > 0 ? 1 - r[i] / K : 0;
        nr[i] = r[i] + (c.growth * r[i] + c.seed_rate * nb) * room;
      }
      this.res = nr;
      this.markHeld();
      this.t += 1;
    }
    stock() { let s = 0; for (const v of this.res) s += v; return s; }
  }

  // Scripted gatherers, a mirror of hexgather/baselines.py greedy_actions (full-map view).
  // careful: only a hex holding >= half its capacity + one pick, so it never goes below K/2
  const GREEDY = { strip: { gather_min: 0.5, target_min: 2.0 }, careful: { keep: 0.5 } };
  const worth = (g, p, i, min) => p.keep !== undefined
    ? g.fert[i] > 0 && g.res[i] >= p.keep * g.fert[i] + g.cfg.gather_rate - 1e-6 : g.res[i] >= min;
  function stepToward(g, from, to) {
    const [fq, fr] = g.grid.cells[from], [tq, tr] = g.grid.cells[to];
    let bestD = null, bestA = 0;
    DIRS.forEach(([dq, dr], k) => {
      const d = hexDist(tq - fq - dq, tr - fr - dr);
      if (bestD === null || d < bestD) { bestD = d; bestA = k + 1; }
    });
    return bestA;
  }
  function greedyActions(g, mode) {
    const p = GREEDY[mode], c = g.cfg, cells = g.grid.cells, left = c.T - g.t, out = [];
    const [bq, br] = cells[g.base];
    for (let w = 0; w < g.W; w++) {
      const pos = g.pos[w], [q, r] = cells[pos];
      const dhome = hexDist(bq - q, br - r), here = g.res[pos];
      let best = 1e9, target = -1;
      for (let i = 0; i < cells.length; i++) if (worth(g, p, i, p.target_min)) {
        const d = hexDist(cells[i][0] - q, cells[i][1] - r); if (d < best) { best = d; target = i; }
      }
      const has = target >= 0, full = g.carry[w] >= c.carry_cap - 1e-6;
      const goHome = g.carry[w] > 0 && (full || left <= dhome + 2 || !has);
      let a = A_NOOP;
      if (has) a = stepToward(g, pos, target);
      if (worth(g, p, pos, p.gather_min) && !full && !(left <= dhome + 1)) a = A_GATHER;
      if (goHome) a = stepToward(g, pos, g.base);
      if (dhome === 0 && g.carry[w] > 0) a = A_DROP;
      out.push(g.alive[w] ? a : 0);
    }
    return out;
  }
  // Scripted base rules, a mirror of hexgather/economy.py base_rule: never | asap | rule:N:L
  function baseRule(g, rule) {
    if (rule === "never") return false;
    if (rule === "asap") return true;
    const [, N, L] = rule.split(":");
    return g.nAlive() < +N && g.cfg.T - g.t > +L;
  }

  const api = { DIRS, A_NOOP, A_GATHER, A_DROP, hexDist, makeGrid, Game, greedyActions, baseRule };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.HexGatherSim = api;
})(typeof window !== "undefined" ? window : globalThis);
