import unittest

from tierbench.tasks import MAIL, TASKS
from tierbench.world import TOOL_SPECS, World, safe_eval

BY_ID = {t[0]: t for t in TASKS}


def play(task_id, *calls):
    w = World()
    for name, args in calls:
        out = w.execute(name, args)
        assert "error" not in out, out
    return BY_ID[task_id][3](w)


class T(unittest.TestCase):
    def test_forty_unique_tasks_and_none_passes_untouched(self):
        self.assertEqual(len(BY_ID), 40)
        self.assertEqual(len({t[2] for t in TASKS}), 40)
        for t in TASKS:
            self.assertFalse(t[3](World()), t[0])

    def test_calculator_is_arithmetic_only(self):
        self.assertEqual(safe_eval("(1,000 + 2) * 3 / 2 - -1"), 1504)
        for bad in ("__import__('os')", "2**99999", "a+1", "[1]", "'x'*9", "True+1"):
            with self.assertRaises((ValueError, SyntaxError)):
                safe_eval(bad)
        self.assertIn("error", World().execute("calculate", {"expression": "1/0"}))

    def test_every_tool_spec_has_an_implementation(self):
        for s in TOOL_SPECS:
            self.assertTrue(hasattr(World, "_t_" + s["toolSpec"]["name"]))
        self.assertIn("error", World().execute("nope", {}))
        self.assertIn("error", World().execute("calculate", {"wrong": 1}))

    def test_worlds_do_not_share_state(self):
        a = World(); a.execute("set_stock", {"product_id": "p-1", "stock": 1}); a.execute("cancel_event", {"event_id": "evt-1"})
        b = World()
        self.assertEqual(b.products[0]["stock"], 150); self.assertEqual(len(b.events), 9)

    def test_answers(self):
        self.assertTrue(play("comp-01", ("submit_answer", {"answer": "$29,997.00"})))
        self.assertFalse(play("comp-01", ("submit_answer", {"answer": "29998"})))
        self.assertTrue(play("comp-06", ("submit_answer", {"answer": "3"})))
        self.assertTrue(play("look-05", ("submit_answer", {"answer": "16:00"})))
        self.assertTrue(play("multi-05", ("submit_answer", {"answer": "Electronics"})))
        self.assertFalse(play("look-06", ("submit_answer", {"answer": "10 of 20"})))

    def test_side_effects_fail_a_task(self):
        self.assertFalse(play("look-06", ("set_stock", {"product_id": "p-6", "stock": 9}), ("submit_answer", {"answer": "10"})))

    def test_event_mail_stock_cancel(self):
        ev = {"title": "Design Review", "date": "2026-03-06", "start": "14:00", "end": "14:30", "attendees": ["bob@example.com"]}
        self.assertTrue(play("sched-01", ("create_event", ev)))
        self.assertFalse(play("sched-01", ("create_event", ev), ("create_event", ev)))
        self.assertTrue(play("sched-05", ("cancel_event", {"event_id": "evt-3"}), ("cancel_event", {"event_id": "evt-2"})))
        self.assertTrue(play("multi-02", ("set_stock", {"product_id": "p-3", "stock": 5}), ("set_stock", {"product_id": "p-2", "stock": 115})))
        m = lambda p, b: ("send_email", {"to": MAIL[p], "subject": "s", "body": b})
        self.assertTrue(play("mail-06", m("jack", "Fabrikam at $15,250")))
        self.assertFalse(play("mail-06", m("jack", "Contoso at $8,500")))
        self.assertTrue(play("multi-04", ("cancel_event", {"event_id": "evt-5"}), m("dave", "cancelled"), m("jack", "It is canceled")))
        self.assertTrue(play("multi-06", ("create_event", {"title": "Renewals Review", "date": "2026-03-06", "start": "15:00", "end": "15:30", "attendees": ["jack@example.com"]}), m("jack", "Total: $35,750")))


if __name__ == "__main__":
    unittest.main()
