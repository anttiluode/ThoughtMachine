"""Plumbing tests on a random tiny Qwen (numbers mean nothing; shapes, counting and bookkeeping must be right).
    python -m unittest test_tm -v"""
import unittest

import numpy as np

import lm as L
from duel import auc
from machine import Machine, answers_for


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

    def test_auc_ties(self):
        self.assertEqual(auc([0.5] * 4, [1, 0, 1, 0]), 0.5)
        self.assertEqual(auc([1, 2, 3, 4], [0, 0, 1, 1]), 1.0)


if __name__ == "__main__":
    unittest.main()
