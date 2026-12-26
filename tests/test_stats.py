import unittest

import numpy as np

from tierbench.stats import equivalence, mmd_test

W = ["red ", "blue ", "green ", "gold "]


def texts(rng, n, p):
    return ["".join(rng.choice(W, 8, p=p)) for _ in range(n)]


class T(unittest.TestCase):
    def test_false_alarm_rate_and_detection(self):
        same, diff = [], []
        for s in range(120):
            rng = np.random.default_rng(s)
            even, shifted = [.25] * 4, [.40, .20, .20, .20]
            same.append(mmd_test([(texts(rng, 20, even), texts(rng, 20, even)) for _ in range(5)], 40, 99, s)[1])
            if s < 40:
                diff.append(mmd_test([(texts(rng, 50, even), texts(rng, 50, shifted)) for _ in range(5)], 40, 99, s)[1])
        self.assertLessEqual(np.mean(np.array(same) <= .05), .11)
        self.assertGreaterEqual(np.mean(np.array(diff) <= .05), .80)

    def test_identical_texts_are_never_flagged(self):
        self.assertEqual(mmd_test([(["x"] * 10, ["x"] * 10)], 20, 99)[1], 1.0)

    def test_equivalence(self):
        self.assertTrue(equivalence([[0, 0, 0]] * 40, .05)["equivalent"])
        self.assertFalse(equivalence([[-.15] * 3] * 40, .05)["equivalent"])
        wide = equivalence([[1.0], [-1.0]] * 10, .05)
        self.assertFalse(wide["equivalent"]); self.assertGreater(wide["smallest_margin"], .1)


if __name__ == "__main__":
    unittest.main()
