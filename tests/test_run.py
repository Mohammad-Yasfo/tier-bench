import tempfile
import unittest
from pathlib import Path

from tierbench.run import MAX_STEPS, Budget, CapReached, Pace, episode
from tierbench.tasks import TASKS

TASK = next(t for t in TASKS if t[0] == "look-06")
M = "zai.glm-5"


class Err(Exception):
    def __init__(self, code):
        self.response = {"Error": {"Code": code}}


def msg(*blocks, stop="tool_use"):
    return {"usage": {"inputTokens": 1000, "outputTokens": 100}, "stopReason": stop, "serviceTier": {"type": "flex"},
            "metrics": {"latencyMs": 5}, "output": {"message": {"role": "assistant", "content": list(blocks)}}}


def use(name, args, i="t1"):
    return {"toolUse": {"toolUseId": i, "name": name, "input": args}}


class Fake:
    def __init__(self, *script):
        self.script, self.seen = list(script), []

    def converse(self, **kw):
        self.seen.append(kw)
        x = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(x, Exception):
            raise x
        return x


def go(fake, cap=1.0, tier="flex", **kw):
    b = Budget(cap)
    return episode(fake, M, tier, 0.0, TASK, b, Pace(1e9), sleep=lambda s: None, **kw), b


class T(unittest.TestCase):
    def test_success_and_cost(self):
        f = Fake(msg(use("search_products", {"query": "desk"})), msg(use("submit_answer", {"answer": "10"})), msg({"text": "Done"}, stop="end_turn"))
        r, b = go(f)
        self.assertTrue(r["success"]); self.assertEqual(r["end"], "end_turn"); self.assertEqual(len(r["tools"]), 2)
        self.assertAlmostEqual(b.spent, 3 * (1000 * 1.0 + 100 * 3.2) / 1e6 / 2)
        self.assertEqual(f.seen[0]["serviceTier"], {"type": "flex"}); self.assertEqual(f.seen[0]["inferenceConfig"]["temperature"], 0.0)

    def test_throttle_is_retried_and_counted(self):
        r, _ = go(Fake(Err("ThrottlingException"), msg(use("submit_answer", {"answer": "10"})), msg({"text": "ok"}, stop="end_turn")))
        self.assertTrue(r["success"]); self.assertEqual(r["calls"][0]["failed"], "ThrottlingException")

    def test_lasting_failure_is_not_scored(self):
        r, _ = go(Fake(Err("ThrottlingException")), retries=2)
        self.assertIsNone(r["success"]); self.assertEqual(len(r["calls"]), 3); self.assertEqual(r["end"], "service_error")
        r, _ = go(Fake(Err("ValidationException")))
        self.assertEqual(len(r["calls"]), 1)

    def test_timeouts_and_closed_connections_are_recorded(self):
        from botocore.exceptions import ConnectionClosedError, ReadTimeoutError
        for err in (ReadTimeoutError(endpoint_url="u"), ConnectionClosedError(endpoint_url="u")):
            self.assertIsNone(err.response)  # what the first version tripped on
            r, _ = go(Fake(err, msg(use("submit_answer", {"answer": "10"})), msg({"text": "ok"}, stop="end_turn")))
            self.assertTrue(r["success"]); self.assertEqual(r["calls"][0]["failed"], type(err).__name__)

    def test_step_limit_and_bad_arguments(self):
        r, _ = go(Fake(msg(use("search_products", "not an object"))))
        self.assertEqual(r["end"], "step_limit"); self.assertEqual(len(r["tools"]), MAX_STEPS); self.assertFalse(r["success"])

    def test_ledger_survives_a_restart(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x.ledger"
            Budget(1.0, f).add(M, "default", 1000, 100)
            b = Budget(1.0, f)
            self.assertAlmostEqual(b.spent, 0.00132); b.add(M, "flex", 1000, 100)
            self.assertAlmostEqual(Budget(1.0, f).spent, 0.00198)

    def test_cap_stops_calls(self):
        with self.assertRaises(CapReached):
            go(Fake(msg(use("search_products", {"query": ""}))), cap=0.001)


if __name__ == "__main__":
    unittest.main()
