"""Tiny HTTP server for the Fort game: the page, the live game loop and barracks research.

  python -m hexgather.fort serve [--host 0.0.0.0] [--port 8765]

Stdlib only. One game, one loop thread (CPU, 1 torch thread). The loop pauses by itself when no page
has polled for 20 s, so an idle server costs nothing. Research runs as a subprocess
(`python -m hexgather.fort research ... --progress file`) on the GPU while the game goes on.

API (JSON): GET /api/state, POST /api/cmd {type: build|order|brain|raid|pause|speed|new},
GET /api/brains, POST /api/research {objective, text, minutes, vs}, GET /api/research.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .game import Game
from .train import DEFAULT_VS, ROOT, STORE, all_units

STATIC = Path(__file__).parent / "static"
LOGDIR = STORE.parent / "results" / "server"


class Research:
    def __init__(self):
        self.proc, self.prog, self.meta, self.log = None, None, None, None

    def start(self, game: Game, objective, text, minutes, vs):
        if self.proc and self.proc.poll() is None:
            return "a research is already running"
        LOGDIR.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d-%H%M%S")
        world = LOGDIR / f"world-{ts}.json"
        world.write_text(json.dumps(game.export_layout()))
        self.prog = LOGDIR / f"research-{ts}.jsonl"
        self.log = LOGDIR / f"research-{ts}.log"
        cmd = [sys.executable, "-u", "-m", "hexgather.fort", "research", text, "--objective", objective,
               "--minutes", str(minutes), "--world", str(world), "--progress", str(self.prog),
               "--vs", vs or DEFAULT_VS[objective]]
        self.meta = dict(objective=objective, text=text, minutes=minutes, vs=vs or DEFAULT_VS[objective], started=time.time())
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=open(self.log, "w"), stderr=subprocess.STDOUT)
        return "ok"

    def status(self):
        if not self.meta:
            return dict(state="idle")
        lines = []
        if self.prog and self.prog.exists():
            for ln in self.prog.read_text().splitlines():
                try:
                    lines.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass
        st = dict(self.meta, elapsed=round(time.time() - self.meta["started"]))
        running = self.proc is not None and self.proc.poll() is None
        st["state"] = "running" if running else ("done" if any(l.get("stage") == "done" for l in lines) else "failed")
        w = [l for l in lines if l.get("stage") == "weights"]
        if w:
            st.update(name=w[-1]["name"], weights=w[-1]["weights"], priority=w[-1]["priority"],
                      explanation=w[-1]["explanation"], notes=w[-1]["notes"])
        tr = [l for l in lines if l.get("stage") == "training"]
        if tr:
            st["train"] = tr[-1]
            st["curve"] = [l["reward"] for l in tr][-200:]
        st["stage"] = lines[-1]["stage"] if lines else "starting"
        d = [l for l in lines if l.get("stage") == "done"]
        if d:
            st["unit"] = d[-1]["unit"]
        if st["state"] == "failed" and self.log and self.log.exists():
            st["error"] = self.log.read_text()[-600:]
        return st


class App:
    def __init__(self):
        self.lock = threading.Lock()
        self.game = Game()
        self.paused, self.tps = False, 4.0
        self.last_poll = time.time()
        self.research = Research()
        self.announced = set(u["name"] for u in all_units())
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            t0 = time.time()
            if not self.paused and time.time() - self.last_poll < 20:
                with self.lock:
                    try:
                        self.game.step()
                    except Exception as ex:  # keep the server alive; show it on the page
                        self.game.say(f"error: {ex!r}")
                        self.paused = True
            time.sleep(max(0.0, 1.0 / self.tps - (time.time() - t0)))

    def brains(self):
        out = []
        for u in all_units():
            out.append({k: u.get(k) for k in ("name", "objective", "text", "weights", "priority", "explanation",
                                                "vs", "side", "trained_seconds", "eval", "dummy_eval", "instructor_eval")})
        return out


APP: App | None = None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        app = APP
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            return self.send(200, (STATIC / "fort.html").read_bytes(), "text/html; charset=utf-8")
        if p == "/api/state":
            app.last_poll = time.time()
            with app.lock:
                st = app.game.state()
            st.update(paused=app.paused, tps=app.tps)
            rs = app.research.status()
            st["research"] = rs
            if rs.get("state") == "done" and rs.get("name") not in app.announced:
                app.announced.add(rs["name"])
                with app.lock:
                    app.game.say(f"Research done: {rs['name']} is ready. Select warriors and pick it as their brain.")
            return self.send(200, st)
        if p == "/api/brains":
            return self.send(200, app.brains())
        if p == "/api/research":
            return self.send(200, app.research.status())
        return self.send(404, {"error": "not found"})

    def do_POST(self):
        app = APP
        p = self.path.split("?")[0]
        try:
            c = self.body()
        except json.JSONDecodeError:
            return self.send(400, {"error": "bad json"})
        if p == "/api/cmd":
            t = c.get("type")
            if t == "pause":
                app.paused = bool(c.get("on", not app.paused))
                return self.send(200, {"ok": True})
            if t == "speed":
                app.tps = float(min(12, max(1, c.get("tps", 4))))
                return self.send(200, {"ok": True})
            if t == "new":
                with app.lock:
                    app.game = Game(seed=int(time.time()))
                app.paused = False
                return self.send(200, {"ok": True})
            with app.lock:
                msg = app.game.cmd(c)
            return self.send(200, {"ok": msg == "ok", "msg": msg})
        if p == "/api/research":
            obj = c.get("objective")
            text = (c.get("text") or "").strip()
            if obj not in ("guard", "attack") or not text:
                return self.send(400, {"error": "need objective guard|attack and some text"})
            minutes = float(min(10, max(0.5, c.get("minutes", 2.5))))
            with app.lock:
                msg = app.research.start(app.game, obj, text[:300], minutes, c.get("vs") or None)
            return self.send(200, {"ok": msg == "ok", "msg": msg})
        return self.send(404, {"error": "not found"})


def serve(host="0.0.0.0", port=8765):
    global APP
    APP = App()
    srv = ThreadingHTTPServer((host, port), H)
    print(f"Fort game on http://{host}:{port}/  (Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
