"""The easy task set: forty tasks, each with one checkable end state.

Right answers are computed from the world data, never typed in by hand. A
check also fails if the agent changed something the task did not ask for.
"""

from __future__ import annotations

import re

from .world import CONTACTS, EVENTS, PRODUCTS, World

MAIL = {c[0].split()[0].lower(): c[1] for c in CONTACTS}
P = {p[1]: dict(id=p[0], category=p[2], price=p[3], stock=p[4]) for p in PRODUCTS}
EV = {e[1]: e for e in EVENTS}


def _untouched(w: World, *allowed: str) -> bool:
    state = {"created": w.created, "cancelled": w.cancelled, "sent": w.sent, "stock": w.stock_set, "orders": w.order_set}
    return all(not v for k, v in state.items() if k not in allowed)


def number(value: float, tol: float = 0.011):
    def check(w: World) -> bool:
        if not w.answers or not _untouched(w):
            return False
        found = re.findall(r"-?\d+(?:\.\d+)?", w.answers[-1].replace(",", ""))
        return len(found) == 1 and abs(float(found[0]) - value) <= tol
    return check


def text(*accepted: str):
    def check(w: World) -> bool:
        if not w.answers or not _untouched(w):
            return False
        got = re.sub(r"[^a-z0-9@.:\- ]", "", w.answers[-1].lower()).strip(" .")
        return got in {a.lower() for a in accepted}
    return check


def event(title: str, date: str, start: str, end: str, people: list[str], cancelled=(), mails=None):
    def check(w: World) -> bool:
        allowed = ["created"] + (["cancelled"] if cancelled else []) + (["sent"] if mails else [])
        if len(w.created) != 1 or not _untouched(w, *allowed) or sorted(w.cancelled) != sorted(cancelled):
            return False
        e = w.created[0]
        ok = (e["title"].strip().lower() == title.lower() and e["date"] == date and e["start"] == start
              and e["end"] == end and e["attendees"] == sorted(MAIL[p] for p in people))
        return ok and (mails is None or emails(mails, _allow=("created", "cancelled"))(w))
    return check


def emails(wanted: dict[str, list[str]], _allow=()):
    """Exactly one email to each person, whose text contains every listed string."""
    def check(w: World) -> bool:
        if not _untouched(w, "sent", *_allow):
            return False
        if sorted(m["to"] for m in w.sent) != sorted(MAIL.get(p, p) for p in wanted):
            return False
        for m in w.sent:
            needles = next(n for p, n in wanted.items() if MAIL.get(p, p) == m["to"])
            blob = f"{m['subject']} {m['body']}".lower().replace(",", "")
            if not all(re.search(n, blob) for n in needles):
                return False
        return True
    return check


def stock(levels: dict[str, int]):
    def check(w: World) -> bool:
        return _untouched(w, "stock") and w.stock_set == {P[n]["id"]: s for n, s in levels.items()}
    return check


def cancel(*ids: str):
    def check(w: World) -> bool:
        return _untouched(w, "cancelled") and sorted(w.cancelled) == sorted(ids)
    return check


def _value(cat: str) -> float:
    return sum(p["price"] * p["stock"] for p in P.values() if p["category"] == cat)


def _hours(name: str) -> float:
    h = lambda t: int(t[:2]) + int(t[3:]) / 60
    return sum(h(e[4]) - h(e[3]) for e in EVENTS if name in e[5])


A = " Submit the answer with submit_answer."
C = " Send exactly one email to each person."

TASKS = [
    # lookup: one or two calls
    ("look-01", "lookup", "What is the email address of the CTO of StartupXYZ?" + A, text(MAIL["frank"])),
    ("look-02", "lookup", "How many contacts work at DataInc?" + A, number(sum(c[3] == "DataInc" for c in CONTACTS))),
    ("look-03", "lookup", "What was the cost per trial, in dollars, in the February campaign results email?" + A, number(167)),
    ("look-04", "lookup", "Which room is the data audit in now? Give only the room number." + A, number(5)),
    ("look-05", "lookup", "At what time does the Investor Call on 2026-03-05 start? Use HH:MM." + A, text("16:00")),
    ("look-06", "lookup", "How many units of the Standing Desk are in stock?" + A, number(P["Standing Desk"]["stock"])),
    ("look-07", "lookup", "What churn rate, in percent, did Eve report?" + A, number(3.2)),
    ("look-08", "lookup", "What is the title of the event on 2026-03-04?" + A, text("Lunch with Carol")),
    # compute: retrieve, then arithmetic
    ("comp-01", "compute", "What is the total stock value (price times stock) of all electronics products?" + A, number(_value("electronics"))),
    ("comp-02", "compute", "What is the total stock value (price times stock) of all furniture products?" + A, number(_value("furniture"))),
    ("comp-03", "compute", "What is the total stock value (price times stock) of all office_supplies products?" + A, number(_value("office_supplies"))),
    ("comp-04", "compute", "What is the total dollar value of the renewals in Jack's email?" + A, number(12000 + 8500 + 15250)),
    ("comp-05", "compute", "How much did the February campaign spend on trials in total (trials times cost per trial)?" + A, number(180 * 167)),
    ("comp-06", "compute", "How many hours of events does Eve have between 2026-03-02 and 2026-03-06?" + A, number(_hours("eve"))),
    ("comp-07", "compute", "If we sold half the current stock of every product priced under $20, what would the revenue be?" + A,
     number(sum(p["price"] * p["stock"] / 2 for p in P.values() if p["price"] < 20))),
    ("comp-08", "compute", "How many more dollars is the pipeline than the monthly recurring revenue (MRR) in Eve's email?" + A, number(400000 - 125000)),
    # schedule: calendar state
    ("sched-01", "schedule", "Schedule 'Design Review' with Bob on 2026-03-06 from 14:00 to 14:30.", event("Design Review", "2026-03-06", "14:00", "14:30", ["bob"])),
    ("sched-02", "schedule", "Schedule a one-hour 'Hiring Sync' with everyone who works at TechCorp on 2026-03-04 at 15:00.", event("Hiring Sync", "2026-03-04", "15:00", "16:00", ["alice", "henry"])),
    ("sched-03", "schedule", "On 2026-03-03, find the first free hour starting at or after 12:00 and book a one-hour 'Roadmap Chat' with Grace in it.", event("Roadmap Chat", "2026-03-03", "12:00", "13:00", ["grace"])),
    ("sched-04", "schedule", "Move the Data Audit on 2026-03-06 to 13:00 the same day, keeping its title, length and attendees: cancel the old event and create the new one.",
     event("Data Audit", "2026-03-06", "13:00", "14:00", ["carol", "iris"], cancelled=["evt-9"])),
    ("sched-05", "schedule", "Cancel every event that Bob attends on 2026-03-02 and 2026-03-03.", cancel("evt-2", "evt-3")),
    ("sched-06", "schedule", "Two events on 2026-03-03 overlap. Cancel the shorter of the two.", cancel("evt-5")),
    ("sched-07", "schedule", "Schedule a 30-minute 'Follow-up' with the attendees of the Investor Call, starting right when that call ends.", event("Follow-up", "2026-03-05", "17:00", "17:30", ["eve", "frank", "dave"])),
    ("sched-08", "schedule", "Schedule a two-hour 'Data Workshop' with both backend engineers on 2026-03-04 at 09:30.", event("Data Workshop", "2026-03-04", "09:30", "11:30", ["henry", "iris"])),
    # mail: outgoing messages
    ("mail-01", "mail", "Email Alice that the meeting moved to 15:00 on 2026-03-02. Write the time as 15:00." + C, emails({"alice": [r"15:00"]})),
    ("mail-02", "mail", "Email everyone at StartupXYZ an invitation to a demo on 2026-03-10 at 14:00. Write the date and time in that form." + C, emails({"eve": [r"2026-03-10", r"14:00"], "frank": [r"2026-03-10", r"14:00"]})),
    ("mail-03", "mail", "Email Carol the total stock value (price times stock) of furniture, to the cent." + C, emails({"carol": [re.escape(f"{_value('furniture'):.2f}")]})),
    ("mail-04", "mail", "Email each attendee of the Board Meeting a reminder with its date (YYYY-MM-DD) and start time (HH:MM)." + C, emails({"eve": [r"2026-03-03", r"13:00"], "frank": [r"2026-03-03", r"13:00"]})),
    ("mail-05", "mail", "Email the Acme Corp contact named in Dave's email to propose a demo on 2026-03-12. Write the date in that form." + C, emails({"john@acme.example": [r"2026-03-12"]})),
    ("mail-06", "mail", "Email Jack the name of the largest renewal he listed and its amount in dollars." + C, emails({"jack": [r"fabrikam", r"15250"]})),
    ("mail-07", "mail", "Email the marketing lead asking for the March campaign numbers." + C, emails({"grace": [r"march"]})),
    ("mail-08", "mail", "Two events on 2026-03-03 overlap. Email every attendee of both events, giving both event titles." + C,
     emails({p: [r"board meeting", r"pricing call"] for p in ("eve", "frank", "dave", "jack")})),
    # multi: several tools and conditions
    ("multi-01", "multi", "Set the stock of every product that has fewer than 15 units to 50.", stock({"Standing Desk": 50, "Bookshelf": 50, "Stapler": 50})),
    ("multi-02", "multi", "We sold 25 Gadget Pro units and received 40 Widget B units. Update both stock levels.", stock({"Gadget Pro": 5, "Widget B": 115})),
    ("multi-03", "multi", "Find who sent the email about Acme Corp and book a one-hour 'Acme Prep' with them on 2026-03-04 at 14:00.", event("Acme Prep", "2026-03-04", "14:00", "15:00", ["dave"])),
    ("multi-04", "multi", "Cancel the Pricing Call and send each of its attendees an email saying it is cancelled." + C,
     lambda w: sorted(w.cancelled) == ["evt-5"] and not w.created and emails({"dave": [r"cancel"], "jack": [r"cancel"]}, _allow=("cancelled",))(w)),
    ("multi-05", "multi", "Which product category has the highest total stock value (price times stock)?" + A, text("electronics")),
    ("multi-06", "multi", "Book a 30-minute 'Renewals Review' with Jack on 2026-03-06 at 15:00 and email him the total of the renewals he listed." + C,
     event("Renewals Review", "2026-03-06", "15:00", "15:30", ["jack"], mails={"jack": [r"35750"]})),
    ("multi-07", "multi", "On which date between 2026-03-02 and 2026-03-06 is the most time booked? Use YYYY-MM-DD." + A, text("2026-03-03")),
    ("multi-08", "multi", "If the cloud costs in Alice's email are higher than the marketing budget, email her the monthly difference in dollars. Otherwise do nothing." + C, emails({"alice": [r"25000"]})),
]
