"""The Thought Machine, live: a frozen Qwen thinking in steps in your browser.

    python serve.py              loads Qwen3-1.7B, then open http://localhost:8765
    python serve.py --tiny       random tiny model, plumbing only

Think: give a start word and a program (next next next, female then young, ...), pick how each step hands its
result to the next, and watch every step arrive: the top answers, p1, the logit lens over all blocks, the commit
block, and the hand-off the machine chose and why. Compare: the same program, the same examples, every way at once.
Duel: the latest duel.py report.
"""
import argparse
import glob
import json
import os
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import data as Dt
import lm as L
import page
from creature import Creature
from machine import OPS, ROUTES, Machine, clean, cue_of

HERE = os.path.dirname(os.path.abspath(__file__))
PRESETS = [("March", ["season", "next", "next"]), ("two", ["next", "rank", "next"]), ("Monday", ["next"] * 4), ("summer", ["next"] * 3), ("Mars", ["next"] * 2), ("bull", ["female", "young"]),
           ("buy", ["opposite", "past"]), ("France", ["capital", "kind"]), ("hot", ["opposite", "opposite"]),
           ("go", ["past", "opposite"])]


class State:
    m = None
    lock = threading.Lock()
    tiny = False
    model = ""
    creature = None


def creature_file():
    return os.path.join(HERE, "runs", "creature_live" + ("_tiny" if State.tiny else "") + ".json")


def save_creature():
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    with open(creature_file(), "w", encoding="utf-8") as f:
        json.dump(clean(State.creature.state()), f, ensure_ascii=False)


def new_creature(load=True):
    c = Creature(State.m, seed=int(time.time()) % 100000)
    if load and os.path.exists(creature_file()):
        with open(creature_file(), encoding="utf-8") as f:
            st = json.load(f)
        c.load(st)
        c.seed = st.get("seed", c.seed)
    State.creature = c


def latest_duel():
    runs = sorted(glob.glob(os.path.join(HERE, "runs", "*", "duel.json")))
    if not State.tiny:
        runs = [r for r in runs if "_tiny" not in r]
    if not runs:
        return None, None
    with open(runs[-1], encoding="utf-8") as f:
        return json.load(f), os.path.basename(os.path.dirname(runs[-1]))


def defaults():
    d, _ = latest_duel()
    c = (d or {}).get("calibration", {}).get("check")
    if c:
        return dict(hi=c["hi"], lo=c["lo"], floor=c["floor"], source="chosen by the latest duel")
    return dict(hi=0.7, lo=0.2, floor=0.3, source="untuned defaults (run duel.py to choose them)")


def policy_from(q):
    route = q.get("route", "adaptive + check")
    if route in ROUTES:
        return dict(route=route)
    if route.startswith("aware"):
        return dict(route="aware", hi=float(q.get("hi", 0.7)), floor=float(q.get("floor", 0.3)) if "check" in route else None)
    pol = dict(route="adaptive", hi=float(q.get("hi", 0.7)), lo=float(q.get("lo", 0.2)), floor=None)
    if route == "adaptive + check":
        pol["floor"] = float(q.get("floor", 0.3))
    return pol


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, ctype):
        b = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def file(self, name, ctype):
        with open(os.path.join(HERE, "web", name), encoding="utf-8") as f:
            self.send(200, f.read(), ctype)

    def sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def sse(self, event, data):
        self.wfile.write(f"event: {event}\ndata: {json.dumps(clean(data), ensure_ascii=False)}\n\n".encode("utf-8"))
        self.wfile.flush()

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = {k: v[-1] for k, v in urllib.parse.parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self.file("index.html", "text/html; charset=utf-8")
            if u.path in ("/style.css", "/duel.js", "/creature_report.js"):
                return self.file(u.path[1:], "text/css" if u.path.endswith("css") else "text/javascript")
            if u.path == "/creature":
                return self.file("creature.html", "text/html; charset=utf-8")
            if u.path == "/api/creature/state":
                return self.send(200, json.dumps(clean(State.creature.state())), "application/json")
            if u.path == "/api/creature/reset":
                with State.lock:
                    new_creature(load=False)
                    save_creature()
                return self.send(200, json.dumps(clean(State.creature.state())), "application/json")
            if u.path == "/api/creature/day":
                return self.creature_day(q)
            if u.path == "/api/creature/sleep":
                return self.creature_sleep()
            if u.path == "/api/info":
                d, folder = latest_duel()
                words = sorted({w for f in Dt.SEQUENCES.values() for w in f[0]} | {a for p in Dt.R.values() for a, _, _ in p})
                return self.send(200, json.dumps(dict(
                    model=State.model, tiny=State.tiny, n_blocks=State.m.lm.n, read_block=State.m.read,
                    ops={o: cue_of(o) for o in OPS}, presets=PRESETS, words=words, defaults=defaults(),
                    duel=folder)), "application/json")
            if u.path == "/api/duel":
                d, folder = latest_duel()
                return self.send(200 if d else 404, json.dumps(dict(folder=folder, duel=d)), "application/json")
            if u.path == "/duel":
                d, _ = latest_duel()
                return self.send(200, page.html(d) if d else "No duel yet: run python duel.py", "text/html; charset=utf-8")
            if u.path == "/api/think":
                return self.think(q)
            if u.path == "/api/compare":
                return self.compare(q)
            self.send(404, "not found", "text/plain")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def program(self, q):
        start = q.get("start", "").strip()
        ops = [o for o in q.get("ops", "").split(",") if o]
        bad = [o for o in ops if o not in OPS]
        if not start or not ops or bad:
            raise ValueError(f"need a start word and ops from {OPS}" + (f"; unknown: {bad}" if bad else ""))
        return start, ops[:12]

    def think(self, q):
        self.sse_start()
        try:
            start, ops = self.program(q)
            pol = policy_from(q)
            with State.lock:
                m = State.m
                lex0 = m.lexicon_passes
                task = m.task(start, ops)
                self.sse("task", dict(start=start, policy=pol, steps=[dict(op=s["op"], cue=s["cue"], demos=s["demos"],
                                                                         answers=s["answers"]) for s in task["steps"]]))
                t0 = time.time()
                recs = m.chain([task], pol, lens=True, on_step=lambda i, s, rec: self.sse("step", rec))
                last = recs[0][-1]
                self.sse("done", dict(passes=last["passes"], lexicon=m.lexicon_passes - lex0, right=last["right"],
                                      answer=last["top"][0][0], seconds=round(time.time() - t0, 2)))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            traceback.print_exc()
            self.sse("fail", dict(error=str(e)))

    def creature_day(self, q):
        self.sse_start()
        try:
            n = max(1, min(int(q.get("n", 10)), 24))
            with State.lock:
                c = State.creature
                if c.memory:                          # a day not slept on: its stones are forgotten
                    c.memory = []
                tasks = c.stones_for_next(n)
                self.sse("stones", dict(stones=[dict(start=t["start"], ops=[s["op"] for s in t["steps"]],
                                                     cues=[s["cue"] for s in t["steps"]]) for t in tasks]))
                started = set()

                def on_step(i, s, rec):
                    if i not in started:
                        started.add(i)
                        self.sse("begin", dict(i=i))
                    self.sse("step", dict(i=i, rec=rec))
                recs = c.wake(tasks, on_step=on_step, on_stone=lambda i, d: self.sse("stone", dict(i=i, **d)),
                              one_by_one=True)
                g = c.ghosts(tasks) if q.get("ghosts", "1") == "1" else {}
                if g:
                    self.sse("ghosts", g)
                c.close_day(tasks, recs, g)
                save_creature()
                self.sse("state", c.state())
            self.sse("end", {})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            traceback.print_exc()
            self.sse("fail", dict(error=str(e)))

    def creature_sleep(self):
        self.sse_start()
        try:
            with State.lock:
                c = State.creature
                if not c.memory:
                    raise ValueError("nothing to dream about: live a day first")
                c.sleep(on_dream=lambda d: self.sse("dream", d))
                save_creature()
                self.sse("habits", dict(state=c.state(), changed=c.changed))
            self.sse("end", {})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            traceback.print_exc()
            self.sse("fail", dict(error=str(e)))

    def compare(self, q):
        self.sse_start()
        try:
            start, ops = self.program(q)
            hi, lo, floor = float(q.get("hi", 0.7)), float(q.get("lo", 0.2)), float(q.get("floor", 0.3))
            ways = {"verbal": dict(route="verbal"), "snap": dict(route="snap"), "soft": dict(route="soft"),
                    "adaptive": dict(route="adaptive", hi=hi, lo=lo, floor=None),
                    "adaptive + check": dict(route="adaptive", hi=hi, lo=lo, floor=floor),
                    "aware": dict(route="aware", hi=hi, floor=None),
                    "aware + check": dict(route="aware", hi=hi, floor=floor)}
            with State.lock:
                m = State.m
                task = m.task(start, ops)
                for way, pol in ways.items():
                    rr = m.chain([task], pol)[0]
                    self.sse("way", dict(way=way, answer=rr[-1]["top"][0][0], p1=rr[-1]["p1"], right=rr[-1]["right"],
                                         passes=rr[-1]["passes"], path=[r["top"][0][0] for r in rr],
                                         routes=[r["route"] for r in rr[1:]]))
                for label, restate in (("think aloud (list)", False), ("think aloud (restated)", True)):
                    rr = m.aloud([task], restate=restate)[0]
                    self.sse("way", dict(way=label, answer=rr[-1]["word"], p1=rr[-1]["p1"], right=rr[-1]["right"],
                                         passes=rr[-1]["passes"], path=[r["word"] for r in rr], routes=[]))
                for label, k, restate in (("latent list (snap)", 1, False), ("latent list (soft)", m.soft_k, False),
                                          ("latent restated (soft)", m.soft_k, True)):
                    rr = m.latent_list([task], k=k, restate=restate)[0]
                    self.sse("way", dict(way=label, answer=rr[-1]["word"], p1=rr[-1]["p1"], right=rr[-1]["right"],
                                         passes=rr[-1]["passes"], path=[r["word"] for r in rr], routes=[]))
            self.sse("done", {})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            traceback.print_exc()
            self.sse("fail", dict(error=str(e)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=L.MODEL)
    ap.add_argument("--revision", default=L.REVISION)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args(argv)
    State.tiny = a.tiny
    if a.tiny:
        lm, State.model = L.tiny(), "tiny random Qwen3 (plumbing only)"
    else:
        print(f"loading {a.model} ...", flush=True)
        lm, State.model = L.load(a.model, a.revision), a.model
    State.m = Machine(lm, seed=int(time.time()) % 100000)
    new_creature()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"Thought Machine at http://localhost:{a.port}  and the creature at http://localhost:{a.port}/creature"
          f"  ({lm.n} blocks; Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
