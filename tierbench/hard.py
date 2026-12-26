"""The hard task set. Every right answer is computed from the data."""

from __future__ import annotations

from .tasks import A, C, MAIL, _untouched, emails, event, number, stock, text
from .world import CONTACTS, EVENTS, ORDERS, PRODUCTS, World

CAT = {p[1]: p[2] for p in PRODUCTS}


def total(rows, discount=False) -> float:
    return sum(o["quantity"] * o["unit_price"] * (0.9 if discount and o["quantity"] >= 6 else 1) for o in rows)


def pick(**kw):
    """Orders whose fields match. A callable value is a test."""
    return [o for o in ORDERS if all(v(o[k]) if callable(v) else o[k] == v for k, v in kw.items())]


def orders(want: dict[str, str]):
    def check(w: World) -> bool:
        return _untouched(w, "orders") and w.order_set == want
    return check


def _free(people, hours: float, start=9.0, end=17.0, dates=("2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05", "2026-03-06")):
    """First slot on the half hour, in working hours, when everyone is free."""
    num = lambda t: int(t[:2]) + int(t[3:]) / 60
    clock = lambda h: f"{int(h):02d}:{int(round(h % 1 * 60)):02d}"
    for d in dates:
        t = start
        while t + hours <= end:
            if not any(e[2] == d and set(e[5]) & set(people) and num(e[3]) < t + hours and t < num(e[4]) for e in EVENTS):
                return d, clock(t), clock(t + hours)
            t += .5
    raise ValueError("no slot")


def book(title, people, hours, **kw):
    d, s, e = _free(people, hours, **kw)
    return event(title, d, s, e, people)


def top(rows, key, value=lambda o: o["quantity"] * o["unit_price"]):
    sums: dict[str, float] = {}
    for o in rows:
        sums[key(o)] = sums.get(key(o), 0) + value(o)
    return sorted(sums, key=sums.get)[-1]


early = lambda d: d <= "2026-02-14"
paid = pick(status="paid")
overdue = pick(status="pending", date=early)
sold = lambda rows: {p[1]: sum(o["quantity"] for o in rows if o["product"] == p[1]) for p in PRODUCTS}
STOCK = {p[1]: p[4] for p in PRODUCTS}
short = [n for n, q in sold(pick(status="pending")).items() if q and STOCK[n] - q < 10]

W = " Working hours are 09:00 to 17:00 and events start on the hour or half hour."
D = " Apply the current discount policy from email."
U = " An order is worth quantity times unit price."

HARD = [
    ("h-01", "orders", "What is the total value of all paid orders?" + U + A, number(total(paid), .02)),
    ("h-02", "orders", "What is the total value of all returned orders?" + U + A, number(total(pick(status="returned")), .02)),
    ("h-03", "orders", "How many units were ordered in total across all orders, whatever their status?" + A, number(sum(o["quantity"] for o in ORDERS))),
    ("h-04", "orders", "Which customer has the highest total value of paid orders?" + U + A, text(top(paid, lambda o: o["customer"]))),
    ("h-05", "orders", "Which product has the most units in pending orders?" + A, text(top(pick(status="pending"), lambda o: o["product"], lambda o: o["quantity"]))),
    ("h-06", "orders", "What is the total value of Contoso's orders dated 2026-02-10 to 2026-02-20 inclusive, whatever their status?" + U + A,
     number(total(pick(customer="Contoso", date=lambda d: "2026-02-10" <= d <= "2026-02-20")), .02)),
    ("h-07", "orders", "What is the id of the single most valuable order?" + U + A, text(max(ORDERS, key=lambda o: o["quantity"] * o["unit_price"])["id"])),
    ("h-08", "orders", "What is the total value of paid orders for electronics products?" + U + A, number(total([o for o in paid if CAT[o["product"]] == "electronics"]), .02)),
    ("h-09", "policy", "What is the revenue from Northwind's paid orders?" + U + D + A, number(total(pick(customer="Northwind", status="paid"), True), .02)),
    ("h-10", "policy", "What is the revenue from Globex's paid orders?" + U + D + A, number(total(pick(customer="Globex", status="paid"), True), .02)),
    ("h-11", "policy", "What is the revenue from Fabrikam's paid orders?" + U + D + A, number(total(pick(customer="Fabrikam", status="paid"), True), .02)),
    ("h-12", "policy", "How much discount, in dollars, was given in total on paid orders?" + U + D + A, number(total(paid) - total(paid, True), .02)),
    ("h-13", "policy", "How many paid orders qualify for the discount?" + D + A, number(sum(o["quantity"] >= 6 for o in paid))),
    ("h-14", "policy", "Apply Jack's house rule for overdue payments to all orders.", orders({o["id"]: "cancelled" for o in overdue})),
    ("h-15", "policy", "Apply Jack's house rule for overdue payments, but only to Acme and Contoso orders.",
     orders({o["id"]: "cancelled" for o in overdue if o["customer"] in ("Acme", "Contoso")})),
    ("h-16", "policy", "What is the total value of overdue orders under Jack's house rule?" + U + A, number(total(overdue), .02)),
    ("h-17", "calendar", "Book a one-hour 'Launch Sync' with Alice, Bob and Grace at the earliest time they are all free from 2026-03-02 on." + W, book("Launch Sync", ["alice", "bob", "grace"], 1)),
    ("h-18", "calendar", "Book a two-hour 'Quarter Close' with Dave, Eve and Jack at the earliest time on or after 2026-03-03 when all are free." + W,
     book("Quarter Close", ["dave", "eve", "jack"], 2, dates=("2026-03-03", "2026-03-04"))),
    ("h-19", "calendar", "Book a three-hour 'Offsite Prep' with everyone at TechCorp and DesignLab at the earliest time from 2026-03-02 when all are free." + W, book("Offsite Prep", ["alice", "henry", "bob"], 3)),
    ("h-20", "calendar", "Book a 90-minute 'Schema Review' with both backend engineers and the data scientist at the earliest time from 2026-03-05 when all are free." + W,
     book("Schema Review", ["henry", "iris", "carol"], 1.5, dates=("2026-03-05", "2026-03-06"))),
    ("h-21", "calendar", "Leaving out Alice and Bob, who attends the most events between 2026-03-02 and 2026-03-06? Give the full name." + A, text("Carol Davis")),
    ("h-22", "calendar", "How many hours in total do people from StartupXYZ spend in events between 2026-03-02 and 2026-03-06? Count each person's hours separately." + A,
     number(sum((int(e[4][:2]) + int(e[4][3:]) / 60 - int(e[3][:2]) - int(e[3][3:]) / 60) * len({"eve", "frank"} & set(e[5])) for e in EVENTS))),
    ("h-23", "chain", "Pending orders are about to ship. For every product where shipping all pending units would leave fewer than 10 in stock, set its stock to 100. Leave other products alone.",
     stock({n: 100 for n in short})),
    ("h-24", "chain", "Reduce the stock of every furniture product by the number of its units in pending orders.",
     stock({n: STOCK[n] - q for n, q in sold(pick(status="pending")).items() if q and CAT[n] == "furniture"})),
    ("h-25", "chain", "Email Dave the revenue from Acme's paid orders, to the cent." + U + D + C, emails({"dave": [f"{total(pick(customer='Acme', status='paid'), True):.2f}".replace(".", r"\.")]})),
    ("h-26", "chain", "Email each sales person (anyone at SalesCo) the number of overdue orders under Jack's house rule. Write the number in digits." + C,
     emails({"dave": [rf"\b{len(overdue)}\b"], "jack": [rf"\b{len(overdue)}\b"]})),
    ("h-27", "chain", "Email Grace the name of the best-selling product by units in paid orders and that number of units, in digits." + C,
     emails({"grace": [top(paid, lambda o: o["product"], lambda o: o["quantity"]).lower(), rf"\b{max(sold(paid).values())}\b"]})),
    ("h-28", "chain", "What is the average value of a paid order, rounded to the cent?" + U + A, number(round(total(paid) / len(paid), 2))),
    ("h-29", "chain", "By how many dollars does the total value of paid orders dated 2026-02-15 or later exceed that of earlier paid orders? Use a negative number if it is lower." + U + A,
     number(total(pick(status="paid", date=lambda d: not early(d))) - total(pick(status="paid", date=early)), .02)),
    ("h-30", "chain", "Mark every returned Globex order as cancelled, then submit how many you changed." ,
     (lambda ids: lambda w: w.order_set == {i: "cancelled" for i in ids} and _untouched(w, "orders") and bool(w.answers) and w.answers[-1].strip(" .") == str(len(ids)))([o["id"] for o in pick(customer="Globex", status="returned")])),
]
