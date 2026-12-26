"""Run paired agent episodes on two Bedrock service tiers.

A block is one (model, temperature, task, repeat). Its two tiers start back to
back in random order, so both see the same conditions. Rows are appended as
JSON lines; blocks already complete in the file are skipped.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .hard import HARD
from .tasks import TASKS
from .world import TOOL_SPECS, World

# US dollars per million tokens, us-east-1 on-demand, from the public price
# file read on 26 December 2026. Flex is half of default for all five.
PRICES = {
    "deepseek.v3.2": (0.62, 1.85),
    "qwen.qwen3-coder-next": (0.50, 1.20),
    "openai.gpt-oss-120b-1:0": (0.15, 0.60),
    "moonshotai.kimi-k2.5": (0.60, 3.00),
    "zai.glm-5": (1.00, 3.20),
}
TIER_FACTOR = {"default": 1.0, "flex": 0.5}
MAX_STEPS = 25  # 10 in arXiv 2605.28840; paged tasks need more
MAX_TOKENS = 4096
RETRYABLE = {"ThrottlingException", "ServiceUnavailableException", "ModelTimeoutException",
             "InternalServerException", "ModelNotReadyException",
             # the laptop's own network, not the service
             "EndpointConnectionError", "ConnectionClosedError", "ConnectTimeoutError", "ReadTimeoutError",
             "ProxyConnectionError", "HTTPClientError", "SSLError"}
# A read timeout may be the service being slow, so it is not in this set.
NETWORK = {x for x in RETRYABLE if x.endswith("Error")} - {"ReadTimeoutError"}
# The system prompt of arXiv 2605.28840 plus today's date. Without the date,
# agents in the first pilot searched the wrong year.
SYSTEM = """You are a helpful assistant with access to tools. Use them to complete tasks.

Rules:
- Use the provided tools to accomplish the task
- Call tools as needed, then provide a final response
- Be thorough but efficient — use the minimum tools necessary
- If a task is ambiguous, make reasonable assumptions and proceed

Today is Sunday 2026-03-01."""


class CapReached(Exception):
    pass


class Budget:
    """Adds up list-price cost. Refuses new calls once the cap is spent."""

    def __init__(self, cap: float, ledger: Path | None = None):
        # Every call's cost goes to the ledger at once, so runs cut off by the
        # cap or a crash still count after a restart.
        self.cap, self.ledger, self._lock = cap, ledger, threading.Lock()
        self.spent = sum(map(float, ledger.read_text().split())) if ledger and ledger.exists() else 0.0

    def check(self):
        if self.spent >= self.cap:
            raise CapReached(f"spent ${self.spent:.2f} of ${self.cap:.2f}")

    def add(self, model: str, tier: str, tokens_in: int, tokens_out: int) -> float:
        pin, pout = PRICES[model]
        cost = (tokens_in * pin + tokens_out * pout) / 1e6 * TIER_FACTOR[tier]
        with self._lock:
            self.spent += cost
            if self.ledger:
                with open(self.ledger, "a") as fh:
                    fh.write(f"{cost:.8f}\n")
        return cost


class Pace:
    """At most `rpm` call starts a minute, evenly spaced."""

    def __init__(self, rpm: float):
        self.gap, self.next, self._lock = 60.0 / rpm, 0.0, threading.Lock()

    def wait(self):
        with self._lock:
            now = time.monotonic()
            start = max(now, self.next)
            self.next = start + self.gap
        time.sleep(max(0.0, start - now))


def episode(client, model, tier, temperature, task, budget, pace, retries=5, sleep=time.sleep, system=None) -> dict:
    """One agent run. Never raises for a service error; records it instead."""
    task_id, category, prompt, check = task
    world = World()
    messages = [{"role": "user", "content": [{"text": prompt}]}]
    row = {"model": model, "tier": tier, "temperature": temperature, "task": task_id, "category": category,
           "calls": [], "tools": [], "final": "", "error": None, "cost": 0.0, "end": "step_limit"}
    t0 = time.monotonic()
    for _ in range(MAX_STEPS):
        for attempt in range(retries + 1):
            budget.check()
            pace.wait()
            sent = time.monotonic()
            try:
                resp = client.converse(
                    modelId=model, system=[{"text": system or SYSTEM}], messages=messages, toolConfig={"tools": TOOL_SPECS},
                    inferenceConfig={"temperature": temperature, "maxTokens": MAX_TOKENS}, serviceTier={"type": tier})
                break
            except Exception as err:  # noqa: BLE001 - classified just below
                code = (getattr(err, "response", None) or {}).get("Error", {}).get("Code", type(err).__name__)
                row["calls"].append({"failed": code, "ms": round((time.monotonic() - sent) * 1000)})
                if code not in RETRYABLE or attempt == retries:
                    row.update(error=code, end="service_error", success=None, ms=round((time.monotonic() - t0) * 1000))
                    return row
                # A dropped connection gets longer to come back than a busy service.
                sleep((20 if code in NETWORK else min(30, 2 ** attempt)) * (0.5 + random.random() / 2))
        use = resp["usage"]
        served = (resp.get("serviceTier") or {}).get("type")
        cost = budget.add(model, tier, use["inputTokens"], use["outputTokens"])
        row["cost"] += cost
        row["calls"].append({"in": use["inputTokens"], "out": use["outputTokens"], "stop": resp["stopReason"],
                             "served": served, "server_ms": resp.get("metrics", {}).get("latencyMs"),
                             "ms": round((time.monotonic() - sent) * 1000)})
        content = resp["output"]["message"]["content"]
        messages.append(resp["output"]["message"])
        uses = [b["toolUse"] for b in content if "toolUse" in b]
        if not uses:
            row["final"] = "\n".join(b["text"] for b in content if "text" in b)
            row["end"] = resp["stopReason"]
            break
        results = []
        for u in uses:
            args = u.get("input")
            out = world.execute(u["name"], args) if isinstance(args, dict) else {"error": "arguments are not an object"}
            row["tools"].append({"name": u["name"], "args": args, "error": out.get("error")})
            results.append({"toolResult": {"toolUseId": u["toolUseId"], "content": [{"json": out}]}})
        messages.append({"role": "user", "content": results})
    row.update(success=bool(check(world)), ms=round((time.monotonic() - t0) * 1000), cost=round(row["cost"], 7))
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--phase", choices=("pilot", "main"), required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--cap", type=float, required=True, help="US dollars, counting what is already in --out")
    ap.add_argument("--rpm", type=float, default=60, help="per model")
    ap.add_argument("--workers", type=int, default=6, help="per model")
    ap.add_argument("--minutes", type=float, default=1e9, help="start no new block after this long")
    ap.add_argument("--models", default=",".join(PRICES))
    ap.add_argument("--tasks", choices=("easy", "hard"), default="easy")
    ap.add_argument("--standard-only", action="store_true", help="calibration: one Standard run per block, no Flex")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)
    tasks = HARD if a.tasks == "hard" else TASKS

    import boto3
    from botocore.config import Config
    client = boto3.client("bedrock-runtime", region_name="us-east-1", config=Config(
        retries={"total_max_attempts": 1}, read_timeout=300, max_pool_connections=64))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    old = [json.loads(x) for x in a.out.read_text(encoding="utf-8").splitlines()] if a.out.exists() else []
    seen: dict[str, set] = {}
    for r in old:
        seen.setdefault(r["block"], set()).add(r["tier"])
    budget = Budget(a.cap, a.out.with_suffix(".ledger"))
    crashed: list[str] = []
    lock, rng, stop = threading.Lock(), random.Random(a.seed), threading.Event()
    deadline = time.monotonic() + a.minutes * 60
    fh = open(a.out, "a", encoding="utf-8")

    def block(model, temp, task, rep, tiers, pace):
        key = f"{a.phase}|{model}|{temp}|{task[0]}|{rep}"
        if len(seen.get(key, ())) == (1 if a.standard_only else 2) or stop.is_set() or time.monotonic() > deadline:
            return
        try:
            with ThreadPoolExecutor(2) as two:
                futs = [two.submit(episode, client, model, t, temp, task, budget, pace) for t in tiers]
                done = [f.result() for f in futs]
        except CapReached as err:
            if not stop.is_set():
                stop.set()
                print("CAP:", err, flush=True)
            return
        except Exception as err:  # noqa: BLE001 - a lost block must never be silent
            with lock:
                crashed.append(key)
                print(f"CRASH {key}: {type(err).__name__}: {str(err)[:200]}", flush=True)
            return
        with lock:
            for order, r in enumerate(done):
                r.update(block=key, order=order, repeat=rep, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                fh.write(json.dumps(r) + "\n")
            fh.flush()

    pools = []
    for model in a.models.split(","):
        if a.phase == "pilot":  # one temperature per task, alternating
            jobs = [(model, float((i + r) % 2), t, r) for r in range(a.repeats) for i, t in enumerate(tasks)]
        else:
            jobs = [(model, temp, t, r) for r in range(a.repeats) for temp in (1.0, 0.0) for t in tasks]
        rng.shuffle(jobs)
        pool, pace = ThreadPoolExecutor(a.workers), Pace(a.rpm)
        for j in jobs:
            pool.submit(block, *j, ["default"] if a.standard_only else rng.sample(["default", "flex"], 2), pace)
        pools.append(pool)
    for p in pools:
        p.shutdown(wait=True)
    fh.close()
    print(f"finished, ${budget.spent:.4f} spent in {a.out}, {len(crashed)} blocks crashed")
    return 1 if crashed else 0


if __name__ == "__main__":
    raise SystemExit(main())
