import unittest

import numpy as np

from tierbench.power import pass_rate


class PowerTest(unittest.TestCase):
    def test_pass_rate_falls_with_the_loss(self):
        p = np.full((5, 30), .8)
        same, big = pass_rate(p, 0.0, studies=200), pass_rate(p, 0.10, studies=200)
        self.assertGreater(same, 0.6)
        self.assertLess(big, 0.02)

    def test_no_variance_always_passes(self):
        self.assertEqual(pass_rate(np.ones((5, 30)), 0.0, studies=20), 1.0)


if __name__ == "__main__":
    unittest.main()
