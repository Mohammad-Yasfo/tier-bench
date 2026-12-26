import json
import random
import tempfile
import threading
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import tierbench.main_run as mr


class Net(Exception):
    pass


Net.__name__ = "EndpointConnectionError"


class Fake:
    """Answers at once. Drops the connection for good while `down` is set."""

    def __init__(self):
        self.calls, self.down, self.lock, self.rng = 0, False, threading.Lock(), random.Random(1)

    def converse(self, **kw):
        with self.lock:
            self.calls += 1
            if self.down and self.rng.random() < .5:
                raise Net()
        tier = kw["serviceTier"]["type"]
        return {"usage": {"inputTokens": 900, "outputTokens": 50}, "stopReason": "end_turn", "serviceTier": {"type": tier},
                "metrics": {"latencyMs": 1}, "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}}}


class T(unittest.TestCase):
    def go(self, fake, folder, window=0, cap=1e6):
        small = lambda w, real=mr.plan: [b for b in real(w) if b["task"] < "h-03"]
        with mock.patch.object(mr, "DATA", Path(folder)), mock.patch.object(mr, "CAP", cap), mock.patch.object(mr, "plan", small), \
                mock.patch.object(mr, "PROMPTS", mr.PROMPTS[:2]), mock.patch.object(mr, "Pace", lambda rpm: mock.Mock()), \
                mock.patch("boto3.client", lambda *a, **k: fake), mock.patch("time.sleep", lambda s: None), mock.patch("builtins.print"):
            return mr.main(["--window", str(window)])

    def read(self, folder, name):
        return [json.loads(x) for x in (Path(folder) / name).read_text().splitlines()]

    def test_lost_connection_then_rerun(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fake(); f.down = True
            self.go(f, d); f.down = False
            self.assertEqual(self.go(f, d), 0)
            rows, want = self.read(d, "runs-0.jsonl"), [b for b in mr.plan(0) if b["task"] < "h-03"]
            got = Counter((r["block"], r["side"]) for r in rows)
            self.assertEqual(max(got.values()), 1); self.assertEqual(len(got), sum(len(b["sides"]) for b in want))
            self.assertTrue(all(r["calls"][-1]["served"] == mr.SIDES[r["side"]][0] for r in rows))
            texts = Counter((r["model"], r["group"], r["prompt"]) for r in self.read(d, "dist-0.jsonl") if r["text"])
            self.assertEqual(set(texts.values()), {mr.SAMPLES}); self.assertEqual(len(texts), 5 * 4 * 2)
            n = f.calls; self.go(f, d); self.assertEqual(f.calls, n)

    def test_cap_grows_by_window(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.go(Fake(), d, 0, cap=.04), 1)
            spent = sum(map(float, (Path(d) / "spend.ledger").read_text().split()))
            self.assertGreaterEqual(spent, .005); self.assertLess(spent, .10)


if __name__ == "__main__":
    unittest.main()
