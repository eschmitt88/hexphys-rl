// Re-simulate every recorded episode in docs/gather-data/*.js with the JS rules
// (docs/gather-sim.js) and check the score trajectory matches Python's record.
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
const { Game } = ctx.window.HexGatherSim;
let worst = 0, n = 0, bad = 0;
for (const [name, ds] of Object.entries(ctx.window.GATHER_DATA)) {
  const T = ds.cfg.T, W = ds.cfg.n_workers;
  ds.maps.forEach((m, mi) => {
    for (const [ag, run] of Object.entries(m.runs)) {
      const g = new Game(ds.cfg, m, W);
      let maxErr = 0;
      for (let t = 0; t < T; t++) {
        const acts = []; for (let w = 0; w < W; w++) acts.push(+run.actions[w * T + t]);
        g.step(acts);
        maxErr = Math.max(maxErr, Math.abs(g.delivered - run.delivered[t]));
      }
      const rel = maxErr / Math.max(1, run.delivered[T - 1]);
      worst = Math.max(worst, rel); n++;
      if (rel > 2e-3) { bad++; console.log(`MISMATCH ${name} map${mi} ${ag}: js=${g.delivered.toFixed(3)} py=${run.delivered[T-1]} maxErr=${maxErr.toFixed(4)}`); }
    }
  });
}
console.log(`${n} episodes re-simulated, worst relative score error ${worst.toExponential(2)}, ${bad} mismatches`);
process.exit(bad ? 1 : 0);
