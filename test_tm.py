"""Plumbing tests on a random tiny Qwen (numbers mean nothing; shapes, counting and bookkeeping must be right).
    python -m unittest test_tm -v"""
import unittest

import numpy as np

import lm as L
from duel import auc
from machine import Machine, answers_for, random_program


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Machine(L.tiny(), seed=0)

    def test_answers(self):
        self.assertEqual(answers_for("Monday", ["next", "next"]), [["Tuesday"], ["Wednesday"]])
        self.assertEqual(answers_for("bull", ["female", "young"]), [["cow"], ["calf"]])
        self.assertEqual(answers_for("zzz", ["next"]), [None])

    def test_decide(self):
        p = dict(route="adaptive", hi=0.7, lo=0.2)
        self.assertEqual(Machine.decide(p, 0.9)[0], "snap")
        self.assertEqual(Machine.decide(p, 0.5)[0], "soft")
        self.assertEqual(Machine.decide(p, 0.1)[0], "verbal")
        self.assertEqual(Machine.decide(dict(route="soft"), 0.99)[0], "soft")

    def test_commit_block_is_where_the_lens_stops_changing(self):
        r = self.m.run([self.m.frame("plunk", [("one", "two")], "three")], lens=True)
        top, c = r["ids"][0, 0], r["commit"][0]
        self.assertEqual(r["lens_top"][0, -1], top)                 # the last block's lens IS the output
        self.assertTrue((r["lens_top"][0, c:] == top).all())
        if c > 0:
            self.assertNotEqual(r["lens_top"][0, c - 1], top)

    def test_write_changes_the_answer_distribution(self):
        row = self.m.frame("plunk", [("one", "two")], None)
        a = self.m.run([row])
        b = self.m.run([row], writes=[np.ones(self.m.lm.d, np.float32) * 3])
        self.assertFalse(np.allclose(a["lp"], b["lp"]))

    def test_pass_counting(self):
        t = [self.m.task("Monday", ["next"] * 3)]
        for route, want in (("snap", 3), ("soft", 3)):
            self.assertEqual(self.m.chain(t, dict(route=route))[0][-1]["passes"], want)
        rr = self.m.chain(t, dict(route="verbal"))[0]
        self.assertGreaterEqual(rr[-1]["passes"], 5)               # each spoken word costs at least one more pass
        rr = self.m.chain(t, dict(route="adaptive", hi=2, lo=-1, floor=1.1))[0]   # always soft, always checked
        self.assertTrue(all("checked" in r for r in rr[1:]))
        self.assertGreaterEqual(rr[-1]["passes"], 3 + 2 * 2)

    def test_same_task_same_examples(self):
        t = self.m.task("bull", ["female", "young"])
        a = self.m.chain([t], dict(route="snap"))[0][0]
        b = self.m.chain([t], dict(route="verbal"))[0][0]
        self.assertEqual(a["top_id"], b["top_id"])                  # step 1 does not depend on the route

    def test_aloud_and_one_pass(self):
        t = [self.m.task("Monday", ["next", "next"]), self.m.task("hot", ["opposite"])]
        rr = self.m.aloud(t)
        self.assertEqual([len(r) for r in rr], [2, 1])
        self.assertEqual(len(self.m.one_pass(["Start: one\nSteps: 2\nAnswer:"], [["three"]])), 1)

    def test_latent_list_writes_into_neutral_slots(self):
        seen = []
        orig = self.m.run

        def spy(rows, writes=None, **kw):
            seen.append((rows, writes))
            return orig(rows, writes=writes, **kw)
        self.m.run = spy
        try:
            rr = self.m.latent_list([self.m.task("Monday", ["next"] * 3)], k=4, restate=True)
        finally:
            self.m.run = orig
        self.assertEqual([r["passes"] for r in rr[0]], [1, 2, 3])
        steps = [s for s in seen if s[0] and isinstance(s[0][0][1], list)]
        ids, slots = steps[-1][0][0]
        self.assertEqual(len(slots), 4)                              # two answers, each written twice
        self.assertTrue(all(ids[p] == self.m.neutral_id for p in slots))
        self.assertEqual(len(steps[-1][1][0]), 4)

    def test_aware_and_table_routing(self):
        self.assertEqual(Machine.decide(dict(route="aware", hi=0.5), 0.9, "capital", "kind")[0], "verbal")
        self.assertEqual(Machine.decide(dict(route="aware", hi=0.5), 0.9, "next", "next")[0], "snap")
        self.assertEqual(Machine.decide(dict(route="aware", hi=0.5), 0.1, "next", "next")[0], "soft")
        t = dict(route="table", table={"change|kind|sure": "soft"}, hi=0.7, lo=0.2)
        self.assertEqual(Machine.decide(t, 0.9, "capital", "kind")[0], "soft")
        self.assertEqual(Machine.decide(t, 0.9, "next", "next")[0], "snap")         # unseen key: falls back

    def test_programs_have_answers(self):
        rng = np.random.default_rng(1)
        for _ in range(30):
            start, ops = random_program(rng)
            self.assertTrue(all(answers_for(start, ops)))

    def test_creature_day_and_night(self):
        from creature import Creature
        c = Creature(self.m, seed=3, min_n=1)
        tasks = c.stones(4)
        recs = c.wake(tasks)
        c.close_day(tasks, recs, c.ghosts(tasks))
        handoffs = sum(len(t["steps"]) - 1 for t in tasks)
        self.assertEqual(c.sleep(), 3 * handoffs)                    # every hand-off dreamt with each route
        self.assertTrue(c.table)                                     # min_n = 1: one night makes habits
        self.assertEqual(c.memory, [])
        st = c.state()
        c2 = Creature(self.m)
        c2.load(st)
        self.assertEqual(c2.table, c.table)
        self.assertEqual(c2.day, 1)

    def test_right_padding_changes_nothing(self):
        t1, t2 = self.m.task("Monday", ["next"]), self.m.task("bull", ["female", "young"])
        rows = [self.m.frame("plunk", t1["steps"][0]["demos"], "Monday"), self.m.frame("vurn", t2["steps"][0]["demos"], None),
                self.m.frame("vurn", t2["steps"][0]["demos"][:2], "bull")]
        self.assertGreater(len({len(r[0]) for r in rows}), 1)
        w = [None, np.ones(self.m.lm.d, np.float32), None]
        together = self.m.run(rows, writes=w, read=[3], lens=True)
        for i in range(3):
            alone = self.m.run([rows[i]], writes=[w[i]], read=[3], lens=True)
            self.assertTrue(np.allclose(together["lp"][i], alone["lp"][0], atol=1e-4))
            self.assertTrue(np.array_equal(together["ids"][i], alone["ids"][0]))
            self.assertTrue(np.allclose(together["states"][3][i], alone["states"][3][0], atol=1e-4))
            self.assertEqual(together["commit"][i], alone["commit"][0])

    def test_auc_ties(self):
        self.assertEqual(auc([0.5] * 4, [1, 0, 1, 0]), 0.5)
        self.assertEqual(auc([1, 2, 3, 4], [0, 0, 1, 1]), 1.0)


if __name__ == "__main__":
    unittest.main()
