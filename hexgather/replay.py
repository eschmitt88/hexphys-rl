"""Self-contained HTML replays for text-prompted units (gather games and arena fights).

write_replay(path, rep, title, legend, curve, summary): one HTML file, no dependencies, the recorded
frames embedded as JSON. Gather: hexes shaded by minerals (barren ground grey, the base dark), workers
coloured by unit type with what they carry. Fight: rocks dark, units coloured by type with a team ring
(A blue, B red) and an hp bar, melee hits as thick lines, shots as thin dashed lines.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

TEMPLATE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
 body{font:14px system-ui,sans-serif;margin:16px;background:#fafaf7;color:#222}
 #wrap{display:flex;gap:24px;flex-wrap:wrap} canvas{background:#fff;border:1px solid #ddd}
 .leg span{display:inline-block;width:12px;height:12px;border-radius:6px;margin:0 4px 0 12px;vertical-align:-1px}
 pre{font-size:12px;white-space:pre-wrap;max-width:420px} button,select{font-size:14px}
</style></head><body>
<h3>__TITLE__</h3>
<div class="leg" id="leg"></div>
<div style="margin:8px 0"><button id="play">pause</button>
 <input id="sl" type="range" min="0" value="0" style="width:420px"> <span id="tt"></span>
 speed <select id="sp"><option value="250">slow</option><option value="100" selected>normal</option><option value="30">fast</option></select></div>
<div id="wrap"><canvas id="cv" width="700" height="630"></canvas>
<div><pre id="sum"></pre><div id="curve"></div></div></div>
<script>
const REP = __DATA__;
const COLORS = ["#1f77b4","#ff7f0e","#2ca02c","#9467bd","#8c564b","#e377c2","#17becf","#bcbd22"];
const cv = document.getElementById("cv"), cx = cv.getContext("2d");
const R = REP.R, size = Math.min(cv.width / (Math.sqrt(3) * (2 * R + 1.5)), cv.height / (3 * R + 2.5));
const ox = cv.width / 2, oy = cv.height / 2;
function px(q, r) { return [ox + size * Math.sqrt(3) * (q + r / 2), oy + size * 1.5 * r]; }
function hex(x, y, s) { cx.beginPath(); for (let k = 0; k < 6; k++) { const a = Math.PI / 180 * (60 * k - 30);
  const X = x + s * Math.cos(a), Y = y + s * Math.sin(a); k ? cx.lineTo(X, Y) : cx.moveTo(X, Y); } cx.closePath(); }
function lerp(a, b, t) { return a.map((v, i) => Math.round(v + (b[i] - v) * t)); }
const leg = document.getElementById("leg");
REP.legend.forEach((n, i) => { leg.innerHTML += `<span style="background:${COLORS[i % 8]}"></span>${n}`; });
if (REP.kind === "fight") leg.innerHTML += ` &nbsp; ring: <b style="color:#2457c5">team A</b> / <b style="color:#c52424">team B</b>`;
document.getElementById("sum").textContent = REP.summary.join("\n");
if (REP.curve && REP.curve.length > 1) {
  const W = 420, H = 120, lo = Math.min(...REP.curve), hi = Math.max(...REP.curve), n = REP.curve.length;
  const pts = REP.curve.map((v, i) => `${(i / (n - 1) * W).toFixed(1)},${(H - (v - lo) / (hi - lo + 1e-9) * H).toFixed(1)}`).join(" ");
  document.getElementById("curve").innerHTML = `<div>research curve: reward per game (${lo.toFixed(2)} to ${hi.toFixed(2)})</div>
   <svg width="${W}" height="${H + 4}" style="background:#fff;border:1px solid #ddd"><polyline fill="none" stroke="#1f77b4" stroke-width="1.5" points="${pts}"/></svg>`;
}
const F = REP.frames, sl = document.getElementById("sl"); sl.max = F.length - 1;
let k = 0, playing = true;
function draw() {
  const f = F[k]; cx.clearRect(0, 0, cv.width, cv.height);
  REP.cells.forEach(([q, r], i) => {
    const [x, y] = px(q, r); hex(x, y, size * 0.97);
    if (REP.kind === "gather") {
      const cap = REP.cap[i];
      if (cap <= 0) cx.fillStyle = "#e4e1da";
      else { const c = lerp([236, 228, 205], [212, 160, 23], f.res[i] / REP.kmax); cx.fillStyle = `rgb(${c})`; }
      if (q === REP.base[0] && r === REP.base[1]) cx.fillStyle = "#333";
    } else cx.fillStyle = REP.rock[i] ? "#666" : "#eef0e8";
    cx.fill(); cx.strokeStyle = "#fff"; cx.lineWidth = 1; cx.stroke();
  });
  if (REP.kind === "fight" && k > 0) {
    F[k - 1].hit.forEach(([i, j, d]) => {
      const [x1, y1] = px(f.u[i][0], f.u[i][1]), [x2, y2] = px(f.u[j][0], f.u[j][1]);
      cx.beginPath(); cx.moveTo(x1, y1); cx.lineTo(x2, y2); cx.setLineDash(d >= 2 ? [] : [4, 3]);
      cx.strokeStyle = d >= 2 ? "#d62728" : "#ff9f1c"; cx.lineWidth = d >= 2 ? 4 : 2; cx.stroke(); cx.setLineDash([]);
    });
  }
  const seen = {};
  f.u.forEach((u, i) => {
    let [x, y] = px(u[0], u[1]); const key = u[0] + "," + u[1]; const nth = seen[key] = (seen[key] || 0) + 1;
    if (nth > 1) { x += (nth - 1) * size * 0.25; y -= (nth - 1) * size * 0.2; }
    const col = COLORS[REP.slot_group[i] % 8];
    if (REP.kind === "gather") {
      cx.beginPath(); cx.arc(x, y, size * 0.45, 0, 7); cx.fillStyle = col; cx.fill();
      cx.strokeStyle = "#000"; cx.lineWidth = 1; cx.stroke();
      if (u[2] > 0) { cx.beginPath(); cx.arc(x, y, size * 0.45 * Math.sqrt(u[2] / 6), 0, 7); cx.fillStyle = "#ffd700"; cx.fill(); }
    } else {
      const alive = u[3];
      cx.globalAlpha = alive ? 1 : 0.25;
      cx.beginPath(); cx.arc(x, y, size * 0.48, 0, 7); cx.fillStyle = col; cx.fill();
      cx.lineWidth = 3; cx.strokeStyle = REP.team[i] === 0 ? "#2457c5" : "#c52424"; cx.stroke();
      if (alive) { cx.fillStyle = "#222"; cx.fillRect(x - size * 0.5, y - size * 0.8, size, 4);
        cx.fillStyle = "#3c3"; cx.fillRect(x - size * 0.5, y - size * 0.8, size * Math.max(0, u[2]) / 10, 4); }
      cx.globalAlpha = 1;
    }
  });
  sl.value = k;
  let t = `turn ${k + 1} / ${F.length}`;
  if (REP.kind === "fight" && k === F.length - 1) t += REP.winner === 0 ? " - team A wins" : REP.winner === 1 ? " - team B wins" : REP.winner === -1 ? " - draw" : "";
  document.getElementById("tt").textContent = t;
}
function tick() { if (playing) { k = (k + 1) % F.length; draw(); } setTimeout(tick, +document.getElementById("sp").value); }
document.getElementById("play").onclick = e => { playing = !playing; e.target.textContent = playing ? "pause" : "play"; };
sl.oninput = () => { k = +sl.value; draw(); };
draw(); tick();
</script></body></html>
"""


def write_replay(path: Path, rep: dict, title: str, legend: list[str], curve: list[float] | None = None,
                 summary: list[str] | None = None):
    rep = dict(rep, legend=legend, curve=curve or [], summary=summary or [])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(rep, separators=(",", ":")).replace("</", "<\\/")
    path.write_text(TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__DATA__", data))
