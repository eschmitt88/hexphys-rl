// HexGather rules in plain JS: a line-by-line mirror of hexgather/env.py step().
// Used by docs/gather.html (replay + play) and by tests/viewer_check.mjs, which
// re-simulates the recorded action streams and checks the score against Python.
(function (root) {
  "use strict";
  // axial (dq, dr), pointy-top, screen y down: E, NE, NW, W, SW, SE  (actions 1..6)
  const DIRS = [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]];
  const A_NOOP = 0, A_GATHER = 7, A_DROP = 8;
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
      // patches: per-cell patch id (-1 none) and each patch's starting stock
      this.pid = map.pid || null;
      this.nPatch = cfg.n_patches;
      this.patchStock0 = this.patchStock(Float64Array.from(map.res0));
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
    patchStock(res) {
      const out = new Float64Array(this.nPatch);
      if (!this.pid) return out;
      const r = res || this.res;
      for (let i = 0; i < r.length; i++) if (this.pid[i] >= 0) out[this.pid[i]] += r[i];
      return out;
    }
    // a patch is dead when it holds under 10% of its starting minerals (as env.end_stats)
    patchAlive() { const s = this.patchStock(); return Array.from(s, (v, k) => v >= 0.1 * this.patchStock0[k]); }
    patchesAlive() { return this.patchAlive().filter(Boolean).length; }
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
      for (const [p, v] of taken) { this.res[p] -= v; if (this.res[p] < 1e-4) this.res[p] = 0; }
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
      // 5. regrowth (logistic) + spread (seeding from the neighbour mean) into fertile ground
      const r = this.res, nr = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        let nb = 0; const ns = this.grid.nbr[i];
        for (let k = 0; k < 6; k++) if (ns[k] >= 0) nb += r[ns[k]];
        nb /= 6;
        const K = this.fert[i];
        const room = K > 0 ? 1 - r[i] / K : 0;
        nr[i] = Math.min(Math.max(r[i] + (c.growth * r[i] + c.seed_rate * nb) * room, 0), K);
      }
      this.res = nr;
      this.t += 1;
    }
    stock() { let s = 0; for (const v of this.res) s += v; return s; }
  }

  // Scripted gatherers, a mirror of hexgather/baselines.py greedy_actions (full-map view).
  const GREEDY = { strip: { gather_min: 0.5, target_min: 2.0 }, careful: { gather_min: 6.0, target_min: 6.0 } };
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
      for (let i = 0; i < cells.length; i++) if (g.res[i] >= p.target_min) {
        const d = hexDist(cells[i][0] - q, cells[i][1] - r); if (d < best) { best = d; target = i; }
      }
      const has = target >= 0, full = g.carry[w] >= c.carry_cap - 1e-6;
      const goHome = g.carry[w] > 0 && (full || left <= dhome + 2 || !has);
      let a = A_NOOP;
      if (has) a = stepToward(g, pos, target);
      if (here >= p.gather_min && !full && !(left <= dhome + 1)) a = A_GATHER;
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
