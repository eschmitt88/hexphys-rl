// Load docs/gather.html in headless Chromium, fail on any page error, run the
// page's self-test (every agent on every map: score and the end-of-game hex measures
// against Python, + a short human-play sequence),
// and save a screenshot.   node tests/viewer_headless.mjs [out.png]
// Needs a playwright install: PLAYWRIGHT_DIR (default /mnt/projects/tmp/ladder-test).
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const require = createRequire(path.join(process.env.PLAYWRIGHT_DIR || "/mnt/projects/tmp/ladder-test", "x.js"));
const { chromium } = require("playwright");
const exe = process.env.CHROME_BIN || "/home/eschmitt/.cache/ms-playwright/chromium-1234/chrome-linux64/chrome";
const browser = await chromium.launch({ executablePath: exe });
const page = await browser.newPage({ viewport: { width: 1300, height: 900 } });
const errors = [];
page.on("pageerror", e => errors.push("pageerror: " + e.message));
page.on("console", m => { if (m.type() === "error") errors.push("console: " + m.text()); });
const t0 = Date.now();
await page.goto("file://" + path.join(root, "docs/gather.html"), { waitUntil: "load", timeout: 15000 });
await page.waitForFunction(() => typeof window.__gatherSelfTest === "function", null, { timeout: 5000 });
console.log("loaded in", Date.now() - t0, "ms");
const res = await page.evaluate(() => window.__gatherSelfTest());
let bad = 0;
for (const r of res) {
  if (r[0] === "play") { console.log("human-play sequence: turn", r[1], "delivered", r[2]); if (r[1] !== 11) bad++; continue; }
  if (r[0] === "buyplay") { console.log("run-the-base play: turn", r[1], "bank", r[2], "bought", r[3]); if (r[1] < 256 || r[3] !== r[4]) bad++; continue; }
  // same tolerance as viewer_check.mjs: relative to the larger of the score and minerals delivered
  // (a buy-ASAP bank ends near 0 after ~1000 delivered, so float32 drift in Python is ~1 absolute)
  if (Math.abs(r[3] - r[4]) > 2e-3 * Math.max(1, Math.abs(r[4]), r[5] || 0)) { bad++; console.log("MISMATCH", r); }
  // the page's hex measures at the end (minerals left, stripped share) vs Python's replay (viewer_data.py hex-stats)
  if (r[7] == null || Math.abs(r[6] - r[7]) > 2e-3 || Math.abs(r[8] - r[9]) > 2e-3) { bad++; console.log("HEX MISMATCH", r); }
}
console.log(res.filter(r => r[0] !== "play" && r[0] !== "buyplay").length, "replays run in page,", bad, "problems");
// real interaction: start a replay, let it run, then play a few keys
await page.click("#bPlay"); await page.waitForTimeout(1500);
const t = await page.$eval("#sT", e => e.textContent); console.log("after 1.5 s of playback:", t);
await page.screenshot({ path: process.argv[2] || "/tmp/gather.png" });
await browser.close();
if (errors.length) console.log(errors.join("\n"));
process.exit(errors.length || bad || t.startsWith("0 ") ? 1 : 0);
