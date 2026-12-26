import unittest

from tierbench.hard import HARD, _free, overdue, paid, pick, short, total
from tierbench.world import ORDERS, World


class T(unittest.TestCase):
    def test_shape(self):
        self.assertEqual(len({t[0] for t in HARD}), 30)
        for t in HARD:
            self.assertFalse(t[3](World()), t[0])

    def test_no_task_is_empty(self):
        self.assertGreater(len(overdue), 2); self.assertGreater(len(short), 0)
        for c in ("Northwind", "Globex", "Fabrikam", "Acme"):
            rows = pick(customer=c, status="paid"); self.assertGreater(len(rows), 1); self.assertNotAlmostEqual(total(rows), total(rows, True))
        self.assertGreater(len(pick(customer="Globex", status="returned")), 0)

    def test_winners_are_unique(self):
        q, v = (lambda o: o["quantity"]), (lambda o: o["quantity"] * o["unit_price"])
        for rows, key, val in ((paid, "customer", v), (pick(status="pending"), "product", q), (paid, "product", q), (ORDERS, "id", v)):
            sums = {}
            for o in rows:
                sums[o[key]] = sums.get(o[key], 0) + val(o)
            a, b = sorted(sums.values())[-2:][::-1]
            self.assertGreater(a, b, key)

    def test_pages_cover_every_order_once(self):
        w = World(); n = w.execute("search_orders", {"query": ""})["pages"]
        got = [o["id"] for p in range(1, n + 1) for o in w.execute("search_orders", {"query": "", "page": p})["orders"]]
        self.assertEqual(got, [o["id"] for o in ORDERS])
        self.assertEqual(w.execute("search_orders", {"query": "", "page": 0})["orders"], [])

    def test_search_words_do_not_leak_between_customers(self):
        w = World(); self.assertTrue(all(o["customer"] == "Acme" for o in w.execute("search_orders", {"query": "acme"})["orders"]))

    def test_slots(self):
        self.assertEqual(_free(["alice", "bob", "grace"], 1), ("2026-03-02", "09:30", "10:30"))
        self.assertEqual(_free(["henry", "iris", "carol"], 1.5, dates=("2026-03-05", "2026-03-06")), ("2026-03-05", "10:30", "12:00"))

    def test_policy_tasks_pass_when_done_right(self):
        by = {t[0]: t[3] for t in HARD}; w = World()
        for o in overdue:
            w.execute("set_order_status", {"order_id": o["id"], "status": "cancelled"})
        self.assertTrue(by["h-14"](w))
        w.execute("set_order_status", {"order_id": paid[0]["id"], "status": "cancelled"}); self.assertFalse(by["h-14"](w))
        w = World(); w.execute("submit_answer", {"answer": f"{total(paid):.2f}"}); self.assertTrue(by["h-01"](w))


if __name__ == "__main__":
    unittest.main()
