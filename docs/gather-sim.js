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
      this.W = nWorkers || cfg.n_workers;
      this.pos = new Int32Array(this.W).fill(this.base);
      this.carry = new Float64Array(this.W);
      this.delivered = 0;
      this.deliveredW = new Float64Array(this.W);
      this.t = 0;
      this.last = { took: new Float64Array(this.W), dropped: new Float64Array(this.W) };
    }
    done() { return this.t >= this.cfg.T; }
    step(actions) {
      const c = this.cfg, W = this.W, n = this.res.length;
      if (this.done()) return;
      // 1. moves
      for (let w = 0; w < W; w++) {
        const a = actions[w];
        if (a >= 1 && a <= 6) { const j = this.grid.nbr[this.pos[w]][a - 1]; if (j >= 0) this.pos[w] = j; }
      }
      // 2. gathers, split proportionally on shared cells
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
      // 4. regrowth (logistic) + spread (seeding from the neighbour mean) into fertile ground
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

  const api = { DIRS, A_NOOP, A_GATHER, A_DROP, hexDist, makeGrid, Game };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.HexGatherSim = api;
})(typeof window !== "undefined" ? window : globalThis);
