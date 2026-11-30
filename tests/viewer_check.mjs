// Re-simulate every recorded episode in docs/gather-data/*.js with the JS rules
// (docs/gather-sim.js) and check it matches Python's record:
//   1. the score trajectory (delivered; and for rung 3 the bank and every buy);
//   2. the JS port of the scripted players (greedyActions + baseRule), driven
//      live instead of from the record, reproduces the recorded episode.
//   node tests/viewer_check.mjs
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const ctx = { window: {}, globalThis: {} };
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(root, "docs/gather-sim.js"), "utf8"), ctx);
const dataDir = path.join(root, "docs/gather-data");
for (const f of fs.readdirSync(dataDir).filter(f => f.endsWith(".js")))
  vm.runInContext(fs.readFileSync(path.join(dataDir, f), "utf8"), ctx);
const { Game, greedyActions, baseRule } = ctx.window.HexGatherSim;

let worst = 0, n = 0, bad = 0, nPort = 0, badPort = 0, noPid = 0;
for (const [name, ds] of Object.entries(ctx.window.GATHER_DATA)) {
  const T = ds.cfg.T, W = ds.cfg.n_workers, econ = ds.cfg.worker_cost > 0;
  ds.maps.forEach((m, mi) => {
    if (!m.pid) noPid++;
    for (const [ag, run] of Object.entries(m.runs)) {
      // 1. replay the recorded actions
      const g = new Game(ds.cfg, m);
      let maxErr = 0, buyErr = 0;
      for (let t = 0; t < T; t++) {
        const acts = []; for (let w = 0; w < W; w++) acts.push(+(run.actions[w * T + t] || 0));
        g.step(acts, econ && run.buys[t] === "1");
        maxErr = Math.max(maxErr, Math.abs(g.delivered - run.delivered[t]));
        if (econ) {
          maxErr = Math.max(maxErr, Math.abs(g.bank - run.bank[t]));
          if ((g.last.bought >= 0) !== (run.buys[t] === "1")) buyErr++;
        }
      }
      const final = econ ? run.bank[T - 1] : run.delivered[T - 1];
      const rel = maxErr / Math.max(1, Math.abs(final), run.delivered[T - 1]);
      worst = Math.max(worst, rel); n++;
      if (rel > 2e-3 || buyErr) {
        bad++;
        console.log(`MISMATCH ${name} map${mi} ${ag}: js=${(econ ? g.bank : g.delivered).toFixed(3)} py=${final} maxErr=${maxErr.toFixed(4)} buyErr=${buyErr}`);
      }
      // 2. the JS scripted players, live
      const [gath, rule] = ag.includes("/") ? ag.split("/") : [ag, null];
      if (!(gath === "careful" || gath === "strip") || (rule && rule === "ppo")) continue;
      const h = new Game(ds.cfg, m);
      while (!h.done()) h.step(greedyActions(h, gath), econ && rule ? baseRule(h, rule) : false);
      const got = econ ? h.bank : h.delivered;
      nPort++;
      if (Math.abs(got - final) > 2e-3 * Math.max(1, Math.abs(final))) {
        badPort++; console.log(`PORT MISMATCH ${name} map${mi} ${ag}: js-live=${got.toFixed(3)} py=${final}`);
      }
    }
  });
}
console.log(`${n} episodes re-simulated, worst relative score error ${worst.toExponential(2)}, ${bad} mismatches`);
console.log(`${nPort} scripted episodes re-played live by the JS bots, ${badPort} mismatches`);
if (noPid) console.log(`${noPid} maps without patch ids (dead-patch display needs them)`);
process.exit(bad || badPort || noPid ? 1 : 0);
