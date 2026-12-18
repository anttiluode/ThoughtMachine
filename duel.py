"""The duel: the same tasks, every way of thinking them through, every forward pass counted.

    python duel.py            writes runs/<time>/duel.json and duel.html (open it in a browser)
    python duel.py --tiny     random tiny model, plumbing only

Tasks
    sequences      next applied k = 1..6 times (Monday -> plunk x3 -> Thursday). Fit families (days, months,
                   numbers, ordinals) are only used to choose the adaptive thresholds; the verdict is on held-out
                   families (seasons, letters, planets, notes).
    compositions   two ops in a row: opposite twice, young of female, past of opposite, opposite of past, kind of
                   capital. Never used for choosing anything.

Ways (same tasks, same examples)
    verbal, snap, soft              one route for every hand-off
    adaptive                        route chosen per hand-off from p1 (thresholds chosen on fit sequences)
    adaptive + check                the same, and a written hand-off that leaves the step unsure is redone from
                                    the spoken word (floor chosen on fit sequences)
    think aloud                     one context, each answer written out: "Word: Monday\\nplunk: Tuesday\\nplunk:"
    one pass                        one prompt, one forward pass: "Start: Monday\\nSteps: 3\\nAnswer:" with four
                                    worked examples, either from the same sequence (generous) or from other ones
                                    (the same knowledge the chains get). For compositions: four other items of the
                                    same composition under a new made-up word.

Also: does the commit block (the first block from which the logit lens never changes its answer) tell more about
whether a step is right, or whether the next one will be, than p1 does?
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import data as Dt
import lm as L
from machine import Machine, clean, random_program

HERE = os.path.dirname(os.path.abspath(__file__))
COMPS = ["opposite twice", "young of female", "past of opposite", "opposite of past", "kind of capital"]
COMP_CUE = "quazz"


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def auc(score, label):
    """P(score of a positive > score of a negative); ties share their average rank. None if a class is empty."""
    score, label = np.asarray(score, np.float64), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


class Duel:
    def __init__(self, m, a):
        self.m, self.a = m, a
        self.rng = np.random.default_rng(a.seed)
        self.res = dict(n_blocks=m.lm.n, read_block=m.read)

    # ------------------------------------------------------------------ tasks
    def seq_tasks(self, fams):
        out = []
        for fam in fams:
            items = Dt.SEQUENCES[fam][0]
            for k in range(1, self.a.kmax + 1):
                starts = [s for s in items if Dt.step(fam, s, k)]
                for s in self.rng.permutation(starts)[:self.a.per_k]:
                    s = str(s)
                    t = self.m.task(s, ["next"] * k, answers=[[Dt.step(fam, s, j)] for j in range(1, k + 1)], family=fam)
                    t.update(kind="sequence", k=k, final=[Dt.step(fam, s, k)],
                             one_same=self.one_pass_seq(fam, s, k, same=True),
                             one_other=self.one_pass_seq(fam, s, k, same=False))
                    out.append(t)
        return out

    def one_pass_seq(self, fam, s, k, same):
        fams = [fam] if same else [f for f in Dt.SEQUENCES if f != fam]
        demos = []
        while len(demos) < 4:
            f = str(self.rng.choice(fams))
            items = Dt.SEQUENCES[f][0]
            s2, k2 = str(self.rng.choice(items)), int(self.rng.integers(1, self.a.kmax + 1))
            a2 = Dt.step(f, s2, k2)
            if a2 and (s2, k2) != (s, k):
                demos.append(f"Start: {s2}\nSteps: {k2}\nAnswer: {a2}\n\n")
        return "".join(demos) + f"Start: {s}\nSteps: {k}\nAnswer:"

    def programs(self):
        out = []
        for _ in range(self.a.programs):
            start, ops = random_program(self.rng)
            t = self.m.task(start, ops)
            ans = t["steps"][-1]["answers"]
            t.update(kind="program", k=len(ops), final=ans)
            out.append(t)
        return out

    def comp_tasks(self):
        out = {}
        for name in COMPS:
            spec = Dt.COMPOSITES[name]
            items, ops = spec["items"], spec["ops"]
            ts = []
            for i, (x, acc) in enumerate(items):
                t = self.m.task(x, ops, answers=[None] * (len(ops) - 1) + [acc])
                others = [items[j] for j in self.rng.permutation(len(items)) if j != i][:4]
                t.update(kind=name, k=len(ops), final=acc,
                         one_other="".join(f"Word: {a}\n{COMP_CUE}: {b[0]}\n\n" for a, b in others)
                         + f"Word: {x}\n{COMP_CUE}:")
                ts.append(t)
            out[name] = ts
        return out

    # ------------------------------------------------------------------ scoring
    def score(self, tasks, recs):
        final = [bool(rr[-1]["right"]) for rr in recs]
        passes = [rr[-1]["passes"] for rr in recs]
        ks = sorted({t["k"] for t in tasks})
        by_k = {str(k): float(np.mean([f for t, f in zip(tasks, final) if t["k"] == k])) for k in ks}
        use = {}
        for rr in recs:
            for r in rr[1:]:
                use[r.get("route", "text")] = use.get(r.get("route", "text"), 0) + 1
        tot = max(sum(use.values()), 1)
        checks = [r for rr in recs for r in rr if r.get("checked")]
        return dict(final=float(np.mean(final)), by_k=by_k, passes=float(np.mean(passes)),
                    route_use={k: round(v / tot, 3) for k, v in use.items()},
                    checks=len(checks), checks_kept=sum("kept" in r["checked"] and "not better" not in r["checked"]
                                                        for r in checks))

    def ways(self, tasks, policies, lens):
        """Every way on these tasks. -> {way: (score, recs)}"""
        out = {}
        for name, pol in policies.items():
            recs = self.m.chain(tasks, pol, lens=lens)
            out[name] = (self.score(tasks, recs), recs)
        for label, restate in (("think aloud (list)", False), ("think aloud (restated)", True)):
            recs = self.m.aloud(tasks, restate=restate)
            out[label] = (self.score(tasks, recs), recs)
        for label, k, restate in (("latent list (snap)", 1, False), ("latent list (soft)", self.m.soft_k, False),
                                  ("latent restated (soft)", self.m.soft_k, True)):
            recs = self.m.latent_list(tasks, k=k, restate=restate)
            out[label] = (self.score(tasks, recs), recs)
        for key, label in (("one_same", "one pass, same-sequence examples"), ("one_other", "one pass, other examples")):
            if key in tasks[0]:
                hits = self.m.one_pass([t[key] for t in tasks], [t["final"] for t in tasks])
                recs = [[dict(right=h, passes=1)] for h in hits]
                out[label] = (self.score(tasks, recs), recs)
        return out

    # ------------------------------------------------------------------ 1. choose the adaptive thresholds
    def calibrate(self, tasks):
        a = self.a
        grid = []
        for hi in a.his:
            for lo in a.los:
                if (hi > 0 and lo >= hi) or (hi == 0 and lo > 0):     # hi 0 = always snap, once
                    continue
                for floor in [None] + a.floors:
                    pol = dict(route="adaptive", hi=hi, lo=lo, floor=floor)
                    sc = self.score(tasks, self.m.chain(tasks, pol))
                    grid.append(dict(hi=hi, lo=lo, floor=floor, final=sc["final"], passes=sc["passes"],
                                     route_use=sc["route_use"]))
                    say(f"  hi {hi:.2f} lo {lo:.2f} floor {floor}: final {sc['final']:.3f}, passes {sc['passes']:.2f}")
        best = lambda rows: max(rows, key=lambda g: (round(g["final"], 6), -g["passes"]))
        plain = best([g for g in grid if g["floor"] is None])
        check = best([g for g in grid if g["floor"] is not None])
        aw = []
        for hi in a.his:
            for floor in [None] + a.floors:
                sc = self.score(tasks, self.m.chain(tasks, dict(route="aware", hi=hi, floor=floor)))
                aw.append(dict(hi=hi, floor=floor, final=sc["final"], passes=sc["passes"], route_use=sc["route_use"]))
        aware = best([g for g in aw if g["floor"] is None])
        aware_c = best([g for g in aw if g["floor"] is not None])
        self.res["calibration"] = dict(grid=grid, adaptive=plain, check=check, aware_grid=aw, aware=aware,
                                       aware_check=aware_c, tasks=len(tasks))
        say(f"chosen: adaptive hi {plain['hi']} lo {plain['lo']} ({plain['final']:.3f}); "
            f"check hi {check['hi']} lo {check['lo']} floor {check['floor']} ({check['final']:.3f})")
        return {"verbal": dict(route="verbal"), "snap": dict(route="snap"), "soft": dict(route="soft"),
                "adaptive": dict(route="adaptive", hi=plain["hi"], lo=plain["lo"], floor=None),
                "adaptive + check": dict(route="adaptive", hi=check["hi"], lo=check["lo"], floor=check["floor"]),
                "aware": dict(route="aware", hi=aware["hi"], floor=None),
                "aware + check": dict(route="aware", hi=aware_c["hi"], floor=aware_c["floor"])}

    # ------------------------------------------------------------------ 2. the signals
    def signals(self, recs_by_way):
        """For each chained way: AUC of p1 and of an early commit block (-commit) for this step's own correctness
        and for the next step's. Only steps with a known answer."""
        out = {}
        for way, recs in recs_by_way.items():
            now = {"p1": [], "early commit": [], "y": []}
            nxt = {"p1": [], "early commit": [], "y": []}
            cr, cw = [], []
            for rr in recs:
                for s, r in enumerate(rr):
                    if "commit" not in r or r["right"] is None:
                        continue
                    now["p1"].append(r["p1"]); now["early commit"].append(-r["commit"]); now["y"].append(r["right"])
                    (cr if r["right"] else cw).append(r["commit"])
                    if s + 1 < len(rr) and rr[s + 1]["right"] is not None:
                        nxt["p1"].append(r["p1"]); nxt["early commit"].append(-r["commit"]); nxt["y"].append(rr[s + 1]["right"])
            out[way] = dict(this_step={k: auc(now[k], now["y"]) for k in ("p1", "early commit")},
                            next_step={k: auc(nxt[k], nxt["y"]) for k in ("p1", "early commit")},
                            steps=len(now["y"]), pairs=len(nxt["y"]),
                            commit_when_right=float(np.mean(cr)) if cr else None,
                            commit_when_wrong=float(np.mean(cw)) if cw else None)
        return out

    @staticmethod
    def trace(task, rr, way):
        """A compact copy of one task's steps for the page."""
        steps = []
        for r in rr:
            steps.append({k: r[k] for k in ("step", "op", "cue", "route", "reason", "input", "top", "p1", "right",
                                            "passes", "commit", "checked", "lens", "answers") if k in r})
        return dict(way=way, start=task["start"], ops=[s["op"] for s in task["steps"]], final=task["final"], steps=steps)

    # ------------------------------------------------------------------ the whole duel
    def go(self, dump):
        a = self.a
        fit, held = self.seq_tasks(Dt.SEQ_FIT), self.seq_tasks(Dt.SEQ_VAL + Dt.SEQ_TEST)
        comps = self.comp_tasks()
        say(f"tasks: {len(fit)} fit sequences, {len(held)} held-out sequences, "
            + ", ".join(f"{len(v)} {k}" for k, v in comps.items()))
        say("1. choosing the adaptive thresholds on fit sequences")
        pols = self.calibrate(fit)
        dump()
        self.res["splits"], self.res["compositions"], sig_recs, traces = {}, {}, {}, []
        for split, tasks in (("fit sequences (thresholds chosen here)", fit), ("held-out sequences", held)):
            say(f"2. {split}")
            got = self.ways(tasks, pols, lens=True)
            self.res["splits"][split] = {w: sc for w, (sc, _) in got.items()}
            for w, (sc, _) in got.items():
                say(f"  {w:34s} final {sc['final']:.2f}  passes {sc['passes']:5.2f}  by k "
                    + " ".join(f"{v:.2f}" for v in sc["by_k"].values()))
            if split == "held-out sequences":
                for w in pols:
                    sig_recs.setdefault(w, []).extend(got[w][1])
                pick = [i for i, t in enumerate(tasks) if t["k"] >= 3][:: max(1, len(tasks) // 6)][:4]
                traces += [self.trace(tasks[i], got[w][1][i], w) for i in pick for w in ("adaptive + check", "verbal")]
            dump()
        say("3. compositions")
        for name, tasks in comps.items():
            got = self.ways(tasks, pols, lens=True)
            self.res["compositions"][name] = {w: dict(final=sc["final"], passes=sc["passes"], route_use=sc["route_use"])
                                              for w, (sc, _) in got.items()}
            for w in pols:
                sig_recs.setdefault(w, []).extend(got[w][1])
            traces += [self.trace(tasks[0], got[w][1][0], w) for w in ("adaptive + check", "soft")]
            say(f"  {name:18s} " + "  ".join(f"{w}:{sc['final']:.2f}" for w, (sc, _) in got.items()))
        say("4. mixed programs (random start, 2-4 mixed ops; never used for choosing anything)")
        progs = self.programs()
        got = self.ways(progs, pols, lens=False)
        self.res["programs"] = {w: sc for w, (sc, _) in got.items()}
        self.res["programs_examples"] = [f"{t['start']} -> " + " -> ".join(s["op"] for s in t["steps"]) for t in progs[:12]]
        for w, (sc, _) in got.items():
            say(f"  {w:34s} final {sc['final']:.2f}  passes {sc['passes']:5.2f}")
        dump()
        self.res["signals"] = self.signals(sig_recs)
        for w, v in self.res["signals"].items():
            say(f"  signals {w:18s} this step p1 {v['this_step']['p1']}, commit {v['this_step']['early commit']}; "
                f"next step p1 {v['next_step']['p1']}, commit {v['next_step']['early commit']}")
        self.res["traces"] = traces
        self.res["lexicon_passes"] = self.m.lexicon_passes
        dump()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=L.MODEL)
    ap.add_argument("--revision", default=L.REVISION)
    ap.add_argument("--kmax", type=int, default=6)
    ap.add_argument("--per-k", type=int, default=6)
    ap.add_argument("--his", default="0,0.5,0.7,0.9,1.01", help="snap thresholds to try (0 = always snap, 1.01 = never snap)")
    ap.add_argument("--los", default="0,0.15,0.3,0.5", help="verbal thresholds to try (0 = never verbal)")
    ap.add_argument("--floors", default="0.2,0.4", help="check floors to try")
    ap.add_argument("--programs", type=int, default=150, help="mixed programs to score")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    a = ap.parse_args(argv)
    a.his = [float(x) for x in a.his.split(",")]
    a.los = [float(x) for x in a.los.split(",")]
    a.floors = [float(x) for x in a.floors.split(",") if x.strip()]
    began = time.time()
    if a.tiny:
        lm = L.tiny()
        a.programs = 6
        a.kmax, a.per_k, a.his, a.los, a.floors = 3, 1, [0.0, 0.5, 1.01], [0.0, 0.3], [0.2]
    else:
        say(f"loading {a.model} ...")
        lm = L.load(a.model, a.revision)
    import torch as _t
    if not a.tiny:
        say(f"device: {lm.dev}" + (f" ({_t.cuda.get_device_name(0)})" if str(lm.dev).startswith("cuda") else
                                "  <- NO GPU: torch cannot see CUDA, so everything runs on the CPU and is many times slower"))
    folder = os.path.join(a.out, time.strftime("%Y%m%d-%H%M%S") + ("_tiny" if a.tiny else ""))
    os.makedirs(folder, exist_ok=True)
    d = Duel(Machine(lm, seed=a.seed), a)
    d.res["settings"] = dict(vars(a))

    def dump():
        d.res["minutes"] = round((time.time() - began) / 60, 1)
        with open(os.path.join(folder, "duel.json"), "w", encoding="utf-8") as f:
            json.dump(clean(d.res), f, indent=1, ensure_ascii=False)
    say(f"{lm.n} blocks; writing to {folder}")
    d.go(dump)
    dump()
    import page
    page.write(clean(d.res), os.path.join(folder, "duel.html"))
    say(f"done in {d.res['minutes']} min. Open {os.path.join(folder, 'duel.html')}")
    return folder


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
