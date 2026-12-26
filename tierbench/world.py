"""A small simulated office: contacts, calendar, mail, products.

Every run gets its own copy, so what an agent did can be checked from the
final state. Tools are deterministic. All people and figures are invented.
"""

from __future__ import annotations

import ast
import copy
import operator
import random

CONTACTS = [
    # name, email, role, company
    ("Alice Chen", "alice@example.com", "Engineering Manager", "TechCorp"),
    ("Bob Smith", "bob@example.com", "Product Designer", "DesignLab"),
    ("Carol Davis", "carol@example.com", "Data Scientist", "DataInc"),
    ("Dave Wilson", "dave@example.com", "Sales Director", "SalesCo"),
    ("Eve Martinez", "eve@example.com", "CEO", "StartupXYZ"),
    ("Frank Lee", "frank@example.com", "CTO", "StartupXYZ"),
    ("Grace Kim", "grace@example.com", "Marketing Lead", "BrandCo"),
    ("Henry Brown", "henry@example.com", "Backend Engineer", "TechCorp"),
    ("Iris Novak", "iris@example.com", "Backend Engineer", "DataInc"),
    ("Jack Osei", "jack@example.com", "Sales Manager", "SalesCo"),
]
EVENTS = [
    # id, title, date, start, end, attendees
    ("evt-1", "Team Standup", "2026-03-02", "09:00", "09:30", ["alice", "henry"]),
    ("evt-2", "Product Review", "2026-03-02", "14:00", "15:00", ["alice", "bob", "carol"]),
    ("evt-3", "Design Sprint", "2026-03-03", "09:00", "12:00", ["bob", "grace"]),
    ("evt-4", "Board Meeting", "2026-03-03", "13:00", "15:00", ["eve", "frank"]),
    ("evt-5", "Pricing Call", "2026-03-03", "14:30", "15:30", ["dave", "jack"]),
    ("evt-6", "Lunch with Carol", "2026-03-04", "12:00", "13:00", ["carol"]),
    ("evt-7", "Sprint Planning", "2026-03-05", "09:00", "10:30", ["alice", "henry", "bob"]),
    ("evt-8", "Investor Call", "2026-03-05", "16:00", "17:00", ["eve", "frank", "dave"]),
    ("evt-9", "Data Audit", "2026-03-06", "10:00", "11:00", ["carol", "iris"]),
]
EMAILS = [
    # id, sender, subject, date, body
    ("m-1", "alice", "Q1 budget", "2026-02-20",
     "Please review the Q1 budget. Cloud costs are $45,000 a month and the marketing budget is $20,000."),
    ("m-2", "dave", "New lead: Acme Corp", "2026-02-22",
     "Acme Corp wants a demo. The plan they want is worth $50,000 a year. Their contact is John Doe, john@acme.example."),
    ("m-3", "eve", "Board deck updates", "2026-02-24",
     "Please update slides 3 to 7. MRR is $125,000, churn is 3.2% and the pipeline is $400,000."),
    ("m-4", "grace", "February campaign results", "2026-02-25",
     "2,500 signups, 180 trials and 12 conversions. Cost per trial was $167."),
    ("m-5", "bob", "Design system v2", "2026-02-25",
     "Version 2 is ready for review. It has 15 new components and 4 removed ones."),
    ("m-6", "jack", "Renewals", "2026-02-26",
     "Three renewals are due: Northwind at $12,000, Contoso at $8,500 and Fabrikam at $15,250."),
    ("m-7", "iris", "Audit rooms", "2026-02-27",
     "The data audit moved from room 2 to room 5. Nothing else about it changed."),
    ("m-8", "dave", "Discount policy", "2026-02-10",
     "An order of 8 or more units gets 10% off, whatever its date. Returned orders never count as revenue."),
    ("m-9", "dave", "Discount policy, corrected", "2026-02-19",
     "Correction to my note of 10 February: the 10% discount starts at 6 units, not 8. The rest stands."),
    ("m-10", "jack", "Overdue payments", "2026-02-27",
     "House rule: a pending order placed on or before 2026-02-14 is overdue. Mark overdue orders as cancelled."),
]
PRODUCTS = [
    # id, name, category, price, stock
    ("p-1", "Widget A", "electronics", 29.99, 150),
    ("p-2", "Widget B", "electronics", 49.99, 75),
    ("p-3", "Gadget Pro", "electronics", 199.99, 30),
    ("p-4", "Monitor 27", "electronics", 349.99, 45),
    ("p-5", "Office Chair", "furniture", 299.99, 20),
    ("p-6", "Standing Desk", "furniture", 599.99, 10),
    ("p-7", "Bookshelf", "furniture", 89.50, 8),
    ("p-8", "Notebook Pack", "office_supplies", 12.99, 500),
    ("p-9", "Pen Set", "office_supplies", 8.99, 300),
    ("p-10", "Stapler", "office_supplies", 15.25, 12),
]

def _orders():
    """64 invented orders. Seeded, so they are the same everywhere."""
    rng, rows = random.Random(41), []
    for i in range(64):
        p = rng.choice(PRODUCTS)
        rows.append({"id": f"o-{101 + i}", "customer": rng.choice(["Northwind", "Contoso", "Fabrikam", "Acme", "Globex"]),
                     "product": p[1], "quantity": rng.randint(1, 12), "unit_price": p[3],
                     "date": f"2026-02-{rng.randint(1, 28):02d}",
                     "status": rng.choice(["paid", "paid", "pending", "returned"])})
    return rows


ORDERS = _orders()
PAGE = 8

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expression: str) -> float:
    """Arithmetic only: numbers, + - * / and parentheses. Never eval()."""
    if len(expression) > 500:
        raise ValueError("expression too long")

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ValueError("only numbers, + - * / and parentheses are allowed")

    return walk(ast.parse(expression.replace(",", ""), mode="eval"))


S = {"type": "string"}


def _spec(name, description, properties, required=()):
    return {"toolSpec": {"name": name, "description": description, "inputSchema": {"json": {
        "type": "object", "properties": properties, "required": list(required)}}}}


TOOL_SPECS = [
    _spec("search_contacts", "Search contacts by name, role or company.", {"query": S}, ["query"]),
    _spec("list_events", "List calendar events between two dates, inclusive.",
          {"start_date": {**S, "description": "YYYY-MM-DD"}, "end_date": {**S, "description": "YYYY-MM-DD"}},
          ["start_date", "end_date"]),
    _spec("create_event", "Create a calendar event.",
          {"title": S, "date": {**S, "description": "YYYY-MM-DD"}, "start": {**S, "description": "HH:MM, 24-hour"},
           "end": {**S, "description": "HH:MM, 24-hour"},
           "attendees": {"type": "array", "items": S, "description": "Email addresses"}},
          ["title", "date", "start", "end", "attendees"]),
    _spec("cancel_event", "Cancel a calendar event by its id.", {"event_id": S}, ["event_id"]),
    _spec("search_emails", "Search received emails. An empty query returns all of them.", {"query": S}, ["query"]),
    _spec("send_email", "Send an email to one address.", {"to": S, "subject": S, "body": S}, ["to", "subject", "body"]),
    _spec("search_products", "Search products by name or category. An empty query returns all of them.",
          {"query": S}, ["query"]),
    _spec("set_stock", "Set the stock level of a product by its id.",
          {"product_id": S, "stock": {"type": "integer"}}, ["product_id", "stock"]),
    _spec("search_orders", "Search orders by customer, product or status. An empty query returns all of them. "
          "Results come 8 to a page.", {"query": S, "page": {"type": "integer", "description": "Starts at 1"}}, ["query"]),
    _spec("set_order_status", "Set the status of an order by its id.",
          {"order_id": S, "status": {"type": "string", "enum": ["paid", "pending", "returned", "cancelled"]}},
          ["order_id", "status"]),
    _spec("calculate", "Evaluate arithmetic with + - * / and parentheses.", {"expression": S}, ["expression"]),
    _spec("submit_answer", "Submit the final answer to a question. Give only the value, with no extra words.",
          {"answer": S}, ["answer"]),
]


class World:
    def __init__(self):
        self.contacts = [dict(zip(("name", "email", "role", "company"), c)) for c in CONTACTS]
        self.events = [dict(zip(("id", "title", "date", "start", "end", "attendees"), copy.deepcopy(e))) for e in EVENTS]
        for e in self.events:
            e["attendees"] = [f"{a}@example.com" for a in e["attendees"]]
        self.emails = [dict(zip(("id", "from", "subject", "date", "body"), m)) for m in EMAILS]
        for m in self.emails:
            m["from"] += "@example.com"
        self.products = [dict(zip(("id", "name", "category", "price", "stock"), p)) for p in PRODUCTS]
        self.created, self.cancelled, self.sent, self.stock_set, self.answers = [], [], [], {}, []
        self.orders, self.order_set = copy.deepcopy(ORDERS), {}

    @staticmethod
    def _match(rows, query, fields):
        words = str(query).lower().split()
        return [r for r in rows if all(any(w in str(r[f]).lower() for f in fields) for w in words)]

    def execute(self, name: str, args: dict) -> dict:
        fn = getattr(self, f"_t_{name}", None)
        if fn is None:
            return {"error": f"unknown tool: {name}"}
        try:
            return fn(**args)
        except Exception as err:  # noqa: BLE001 - any bad argument is the agent's error, not a crash
            return {"error": str(err)[:200]}

    def _t_search_contacts(self, query):
        return {"contacts": self._match(self.contacts, query, ("name", "role", "company"))}

    def _t_list_events(self, start_date, end_date):
        return {"events": [e for e in self.events if start_date <= e["date"] <= end_date]}

    def _t_create_event(self, title, date, start, end, attendees):
        e = {"id": f"new-{len(self.created) + 1}", "title": title, "date": date, "start": start, "end": end,
             "attendees": sorted(str(a).lower() for a in attendees)}
        self.created.append(e)
        self.events.append(e)
        return {"status": "created", "id": e["id"]}

    def _t_cancel_event(self, event_id):
        hit = [e for e in self.events if e["id"] == event_id]
        if not hit:
            return {"error": "no such event"}
        self.events.remove(hit[0])
        self.cancelled.append(event_id)
        return {"status": "cancelled", "id": event_id}

    def _t_search_emails(self, query):
        return {"emails": self._match(self.emails, query, ("from", "subject", "body"))}

    def _t_send_email(self, to, subject, body):
        self.sent.append({"to": str(to).lower().strip(), "subject": subject, "body": body})
        return {"status": "sent", "to": to}

    def _t_search_products(self, query):
        return {"products": self._match(self.products, query, ("name", "category"))}

    def _t_set_stock(self, product_id, stock):
        hit = [p for p in self.products if p["id"] == product_id]
        if not hit:
            return {"error": "no such product"}
        hit[0]["stock"] = int(stock)
        # Setting a level it already had is not a change.
        if int(stock) == next(p[4] for p in PRODUCTS if p[0] == product_id):
            self.stock_set.pop(product_id, None)
        else:
            self.stock_set[product_id] = int(stock)
        return {"status": "updated", "id": product_id, "stock": int(stock)}

    def _t_search_orders(self, query, page=1):
        hit = self._match(self.orders, query, ("customer", "product", "status"))
        page = int(page)
        return {"orders": hit[(page - 1) * PAGE:page * PAGE] if page > 0 else [], "page": page,
                "pages": max(1, -(-len(hit) // PAGE))}

    def _t_set_order_status(self, order_id, status):
        hit = [o for o in self.orders if o["id"] == order_id]
        if not hit or status not in ("paid", "pending", "returned", "cancelled"):
            return {"error": "no such order or status"}
        hit[0]["status"] = status
        if status == next(o["status"] for o in ORDERS if o["id"] == order_id):
            self.order_set.pop(order_id, None)  # back to, or still at, the original
        else:
            self.order_set[order_id] = status
        return {"status": "updated", "id": order_id}

    def _t_calculate(self, expression):
        return {"result": round(safe_eval(str(expression)), 6)}

    def _t_submit_answer(self, answer):
        self.answers.append(str(answer))
        return {"status": "received"}
