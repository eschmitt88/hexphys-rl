// Re-simulate every recorded episode in docs/gather-data/*.js with the JS rules
// (docs/gather-sim.js) and check it matches Python's record:
//   1. the score trajectory (delivered; and for rung 3 the bank and every buy), and the
//      map-level hex measures at the end (minerals on the map as a share of the start,
//      share of mineral hexes stripped) against Python's replay (viewer_data.py hex-stats);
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

let worstPost = 0, worst = 0, n = 0, bad = 0, nPort = 0, badPort = 0, noEnd = 0, badHex = 0, worstHex = 0;
for (const [name, ds] of Object.entries(ctx.window.GATHER_DATA)) {
  const T = ds.cfg.T, W = ds.cfg.n_workers, econ = ds.cfg.worker_cost > 0;
  ds.maps.forEach((m, mi) => {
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
      if (!run.end) noEnd++;
      else {
        // both sides float64 (Python replays in double): any hex flipping at the 5% line (~1/100) fails
        const eS = Math.abs(g.stockFrac() - run.end.stock), eX = Math.abs(g.strippedFrac() - run.end.stripped);
        worstHex = Math.max(worstHex, eS, eX);
        // A: the numbers the base posts to its workers (bank, workforce, minerals, stripped, regrowth)
        let eP = 0;
        if (econ && run.end.posted) { const jp = g.posted(); run.end.posted.forEach((v, k) => { eP = Math.max(eP, Math.abs(jp[k] - v)); }); }
        else if (econ) noEnd++;
        worstPost = Math.max(worstPost, eP);
        if (eP > 2e-3) { badHex++; console.log(`POSTED MISMATCH ${name} map${mi} ${ag}: js=${g.posted().map(v => v.toFixed(4))} py=${run.end.posted}`); }
        if (eS > 2e-3 || eX > 2e-3) { badHex++; console.log(`HEX MISMATCH ${name} map${mi} ${ag}: stock js=${g.stockFrac().toFixed(4)} py=${run.end.stock} stripped js=${g.strippedFrac().toFixed(4)} py=${run.end.stripped}`); }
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
console.log(`end-of-game hex measures (stock share, stripped share) vs Python: worst abs error ${worstHex.toExponential(2)}, ${badHex} mismatches`);
console.log(`end-of-game numbers the base posts (buying game) vs Python: worst abs error ${worstPost.toExponential(2)}`);
if (noEnd) console.log(`${noEnd} runs without Python end stats: run python -m hexgather.viewer_data hex-stats`);
process.exit(bad || badPort || noEnd || badHex ? 1 : 0);
