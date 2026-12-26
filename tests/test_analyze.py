import unittest
from collections import Counter

import numpy as np

from tierbench.analyze import arg_similarity, behaviour, by_block, calls_change, diffs, distribution, holm, pooled, report, seq_similarity
from tierbench.main_run import WINDOWS, plan, plan_hash


def fake(seed, hurt=None, loss=0.0, control=0.0, extra_tool=0.0, fail_flex=0.0):
    """Made-up rows on the real plan. `hurt` loses `loss` of its success on Flex."""
    rng, rows = np.random.default_rng(seed), []
    base = {}
    for w in range(WINDOWS):
        for b in plan(w):
            p0 = base.setdefault((b["model"], b["task"]), rng.beta(1.6, .7))
            for s in b["sides"]:
                p = p0 - (loss if s == "F" and b["model"] == hurt else 0) - (control if s == "C" else 0)
                n = 1 + rng.binomial(3, .5) + (rng.random() < extra_tool if s == "C" else 0)
                fail = s == "F" and rng.random() < fail_flex
                rows.append({"block": f"{b['model']}|{b['temperature']}|{b['task']}|{b['repeat']}", "side": s, "window": w, "cost": .01,
                             **{k: b[k] for k in ("model", "temperature", "task", "repeat")}, "success": None if fail else bool(rng.random() < p),
                             "tools": [{"name": "abc"[rng.integers(3)], "args": {"q": int(rng.integers(3))}, "error": None} for _ in range(n)], "final": "", "end": "end_turn",
                             "calls": [{"in": 1, "out": 1, "ms": 5, "served": "flex" if s == "F" else "default"}]})
    return rows


class T(unittest.TestCase):
    def test_plan_is_fixed_and_complete(self):
        self.assertEqual(plan_hash(), plan_hash())
        keys = [(b["model"], b["temperature"], b["task"], b["repeat"]) for w in range(WINDOWS) for b in plan(w)]
        self.assertEqual(len(keys), 1200); self.assertEqual(len(set(keys)), 1200)
        for w in range(WINDOWS):
            self.assertEqual(len({(b["model"], b["task"]) for b in plan(w)}), 150)
        extras = Counter((b["model"], b["task"]) for w in range(WINDOWS) for b in plan(w) if "C" in b["sides"])
        self.assertEqual(set(extras.values()), {2}); self.assertEqual(len(extras), 150)

    def test_identical_tiers_usually_pass_and_a_real_loss_never_does(self):
        same = [pooled(diffs(by_block(fake(s)), "S", "F", "any"), .05)["equivalent"] for s in range(12)]
        lost = [pooled(diffs(by_block(fake(s, "zai.glm-5", .25)), "S", "F", "any", model="zai.glm-5"), .10)["equivalent"] for s in range(12)]
        self.assertGreaterEqual(sum(same), 9); self.assertLessEqual(sum(lost), 1)

    def test_failures_count_only_in_the_worst_case_view(self):
        b = by_block(fake(1, fail_flex=.3))
        self.assertLess(pooled(diffs(b, "S", "F", "worst"), .05)["diff"], -.1)
        self.assertGreater(pooled(diffs(b, "S", "F", "any"), .05)["diff"], -.06)

    def test_similarities(self):
        r = lambda *n: {"tools": [{"name": x, "args": {"v": i}} for i, x in enumerate(n)]}
        self.assertEqual(seq_similarity(r("a", "b"), r("a", "b")), 1); self.assertEqual(seq_similarity(r("a", "b"), r("a", "c")), .5)
        self.assertEqual(seq_similarity(r(), r()), 1); self.assertAlmostEqual(arg_similarity(r("a", "b"), r("a", "c")), 1 / 3)

    def test_behaviour_flags_a_change_and_not_noise(self):
        rows = fake(3)
        same = behaviour(by_block(rows), "F", seq_similarity, 99, model="zai.glm-5")
        self.assertLess(abs(same["gap"]), .03); self.assertGreater(same["p"], .01)
        for r in rows:
            if r["side"] == "F":
                r["tools"] = [{"name": "z", "args": {}, "error": None}] + r["tools"]
        self.assertLess(behaviour(by_block(rows), "F", seq_similarity, 99, model="zai.glm-5")["p"], .02)

    def test_holm_and_full_report(self):
        self.assertEqual(holm({"a": .01, "b": .04}), {"a": .02, "b": .04})
        rng = np.random.default_rng(0)
        dist = [{"served": "flex" if g == "F" else "default", "model": "zai.glm-5", "group": g, "prompt": p, "window": w, "text": "".join(rng.choice(list("ab" if g != "C" else "aab"), 60))}
                for g in ("S", "F", "S2", "C") for p in range(6) for w in range(4) for _ in range(5)]
        r = report([x for x in fake(5) if x["model"] in ("zai.glm-5", "deepseek.v3.2") and x["task"] < "h-07"], dist)
        self.assertLess(r["distribution"]["control"]["zai.glm-5"]["p"], .05); self.assertGreater(r["distribution"]["aa"]["zai.glm-5"]["p"], .01)
        self.assertEqual(set(r["windows"]), set(range(WINDOWS))); self.assertLess(*r["complete"]["runs"])
        self.assertTrue(r["control_seen"]["distribution"]["zai.glm-5"])

    def test_calls_change(self):
        b = by_block(fake(4, extra_tool=1.0))
        self.assertLess(calls_change(b, "C")["p"], .001); self.assertGreater(calls_change(b, "C")["change"], .7)
        self.assertGreater(calls_change(b, "S2")["p"], .01)


if __name__ == "__main__":
    unittest.main()
