// Headless check of the Fort page controls (RTS conventions). Needs a running server and playwright:
//   FORT_STORE=$PWD/experiments/2026-12-18-fort-play/units .venv/bin/python -m hexgather.fort serve --host 127.0.0.1 --port 8799 &
//   node tests/fort_controls.mjs http://127.0.0.1:8799/   (then POST {"type":"new"} to /api/cmd between runs)
import { createRequire } from "node:module";
const require = createRequire("/mnt/projects/tmp/ladder-test/");
const { chromium } = require("playwright");
const browser = await chromium.launch({ executablePath: "/home/eschmitt/.cache/ms-playwright/chromium-1234/chrome-linux64/chrome" });
const page = await browser.newPage({ viewport: { width: 1500, height: 950 } });
const errs = [], out = [];
const ok = (name, cond, info = "") => out.push(`${cond ? "PASS" : "FAIL"} ${name} ${info}`);
page.on("pageerror", e => errs.push(e.message));
page.on("console", m => { if (m.type() === "error" && !m.text().includes("404")) errs.push(m.text()); });
const U = process.argv[2];
await page.goto(U); await page.waitForTimeout(1500);
const box = await page.locator("#cv").boundingBox();
const dpr = await page.evaluate(() => window.devicePixelRatio || 1);
const st = () => page.evaluate(async () => (await fetch("/api/state")).json());
const sel = () => page.evaluate(() => [...sel]);
// screen position of a unit / hex (CSS px)
const upos = id => page.evaluate(([id, dpr]) => { const u = S.units.find(v => v.id === id); const [x, y] = unitPos(u, performance.now()); return [x / dpr, y / dpr]; }, [id, dpr]);
const hpos = (q, r) => page.evaluate(([q, r, dpr]) => { layout(); const [x, y] = px(q, r); return [x / dpr, y / dpr]; }, [q, r, dpr]);
await page.keyboard.press("Space"); await page.waitForTimeout(400);  // jump to base (zoom in)
let s = await st();
const mine = k => s.units.filter(u => u.team === 0 && u.kind === k);
// 1. click a worker
let w = mine("worker")[0]; let [x, y] = await upos(w.id);
await page.mouse.click(box.x + x, box.y + y + 2); await page.waitForTimeout(300);
let sl = await sel(); ok("click selects one worker", sl.length === 1 && sl[0] === w.id, JSON.stringify(sl));
// 2. double-click a warrior -> all warriors on screen
let war = mine("warrior")[0]; [x, y] = await upos(war.id);
await page.mouse.dblclick(box.x + x, box.y + y + 2); await page.waitForTimeout(300);
sl = await sel(); ok("double-click selects all warriors on screen", sl.length === mine("warrior").length && sl.every(id => mine("warrior").some(u => u.id === id)), JSON.stringify(sl));
// 3. right-click ground -> guard there r=3
let [gx, gy] = await hpos(-8, 5);
await page.mouse.click(box.x + gx, box.y + gy, { button: "right" }); await page.waitForTimeout(500);
s = await st(); let ws = s.units.filter(u => sl.includes(u.id));
ok("right-click ground: warriors guard there r=3", ws.every(u => u.verb === "guard" && u.oq === -8 && u.orr === 5 && u.orad === 3), JSON.stringify(ws.map(u => [u.verb, u.oq, u.orr, u.orad])));
// 4. right-drag ground -> custom radius
[gx, gy] = await hpos(-9, 2); let [hx2, hy2] = await hpos(-9 + 5, 2);
await page.mouse.move(box.x + gx, box.y + gy); await page.mouse.down({ button: "right" }); await page.mouse.move(box.x + hx2, box.y + hy2, { steps: 6 }); await page.mouse.up({ button: "right" }); await page.waitForTimeout(500);
s = await st(); ws = s.units.filter(u => sl.includes(u.id)); ok("right-drag: custom radius", ws.every(u => u.verb === "guard" && u.orad >= 4), JSON.stringify(ws.map(u => [u.verb, u.orad])));
// 5. right-click an enemy tent (zoom out first) -> attack r=4
await page.keyboard.press("f"); await page.waitForTimeout(300);
[gx, gy] = await hpos(12, -4); await page.mouse.click(box.x + gx, box.y + gy, { button: "right" }); await page.waitForTimeout(500);
s = await st(); ws = s.units.filter(u => sl.includes(u.id)); ok("right-click enemy building: attack r=4", ws.every(u => u.verb === "attack" && u.orad === 4), JSON.stringify(ws.map(u => [u.verb, u.oq, u.orr, u.orad])));
// 6. S stop -> guard where they stand
await page.keyboard.press("s"); await page.waitForTimeout(400); s = await st(); ws = s.units.filter(u => sl.includes(u.id));
ok("S stops warriors (guard where they are)", ws.every(u => u.verb === "guard" && u.orad === 3), JSON.stringify(ws.map(u => [u.verb, u.orad])));
// 7. control group: shift+1, esc, 1
await page.keyboard.press("Shift+Digit1"); await page.keyboard.press("Escape"); await page.waitForTimeout(100);
ok("Esc clears selection", (await sel()).length === 0);
await page.keyboard.press("Digit1"); await page.waitForTimeout(100); ok("1 recalls group", (await sel()).length === sl.length);
// 8. workers: select all workers, right-click a tree -> gather there
await page.click("#selwork"); [gx, gy] = await hpos(0, -10); await page.mouse.click(box.x + gx, box.y + gy, { button: "right" }); await page.waitForTimeout(500);
s = await st(); let wk = s.units.filter(u => u.team === 0 && u.kind === "worker"); ok("right-click tree: workers gather there", wk.every(u => u.verb === "gather" && u.oq === 0 && u.orr === -10), JSON.stringify(wk.map(u => [u.verb, u.oq, u.orr])));
[gx, gy] = await hpos(-3, 6); await page.mouse.click(box.x + gx, box.y + gy, { button: "right" }); await page.waitForTimeout(400);
s = await st(); wk = s.units.filter(u => u.team === 0 && u.kind === "worker"); ok("right-click ground: workers walk there", wk.every(u => u.verb === "move"), JSON.stringify(wk.map(u => [u.verb, u.status])));
// 9. default brain + E builds a warrior that goes to the rally point; hall select + right-click moves the rally
await page.selectOption("#defbrain", "warden"); await page.waitForTimeout(300);
[gx, gy] = await hpos(-12, 4); await page.keyboard.press("Escape"); await page.mouse.click(box.x + gx, box.y + gy); await page.waitForTimeout(200);
[hx2, hy2] = await hpos(-7, 5); await page.mouse.click(box.x + hx2, box.y + hy2, { button: "right" }); await page.waitForTimeout(400);
s = await st(); ok("hall selected + right-click sets rally", s.rally[0] === -7 && s.rally[1] === 5, JSON.stringify(s.rally));
const before = new Set(s.units.map(u => u.id)); await page.keyboard.press("e"); await page.waitForTimeout(600);
s = await st(); const nw = s.units.filter(u => !before.has(u.id) && u.team === 0);
ok("E builds a warrior: default brain, guards the rally r=3", nw.length === 1 && nw[0].brain === "warden" && nw[0].verb === "guard" && nw[0].oq === -7 && nw[0].orr === 5 && nw[0].orad === 3, JSON.stringify(nw));
// 10. help overlay, minimap, idle count element
await page.keyboard.press("Shift+Slash"); await page.waitForTimeout(150); ok("? opens help", await page.evaluate(() => $("#help").style.display === "block"));
await page.screenshot({ path: "/tmp/fort_ctl_help.png" });
await page.keyboard.press("Escape");
const mmb = await page.locator("#mm").boundingBox(); await page.mouse.click(mmb.x + mmb.width * 0.8, mmb.y + mmb.height * 0.4); await page.waitForTimeout(200);
ok("minimap click pans the view", await page.evaluate(() => zoom > 1 && panX < 0));
await page.keyboard.press("w"); await page.waitForTimeout(200); await page.screenshot({ path: "/tmp/fort_ctl_map.png" });
await page.keyboard.press("Space"); await page.waitForTimeout(400); await page.keyboard.press("w"); await page.waitForTimeout(300);
await page.screenshot({ path: "/tmp/fort_ctl_base.png" });
await browser.close();
console.log(out.join("\n")); console.log(errs.length ? "PAGE ERRORS:\n" + errs.join("\n") : "no page errors");
