"""The main run: a fixed plan of blocks, split over time windows.

A block is one (model, temperature, task, repeat). Its runs start together in
random order:

    S   Standard
    F   Flex
    S2  Standard again (the A/A comparison)
    C   Standard with one sentence added to the system prompt (positive control)

Each window holds every model and task exactly once, so windows are complete
repeats. S2 and C ride along in two of a cell's eight repeats, picked at random.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .hard import HARD
from .prompts import PROMPTS
from .run import NETWORK, PRICES, RETRYABLE, SYSTEM, Budget, CapReached, Pace, episode

WINDOWS = 8  # one repeat each
EXTRAS = 2
CAP = 36.90  # US dollars over all windows; the pilot took 2.53 of the 40
DATA = Path(__file__).resolve().parent.parent / "data" / "main"
CONTROL = SYSTEM + "\n\nUse at most five tool calls."
SIDES = {"S": ("default", None), "F": ("flex", None), "S2": ("default", None), "C": ("default", CONTROL)}
# Distribution test: groups, samples per prompt, group and window.
DIST = {"S": ("default", 1.0), "F": ("flex", 1.0), "S2": ("default", 1.0), "C": ("default", 0.8)}
SAMPLES = 5
SEED = 20261226


def plan(window: int) -> list[dict]:
    """Blocks of one window, in run order. Depends only on the constants above."""
    rng, out = random.Random(SEED), []
    for model in PRICES:
        extra = {t[0]: rng.sample(range(WINDOWS), EXTRAS) for t in HARD}
        for w in range(WINDOWS):
            blocks = []
            for t in HARD:
                sides = ["S", "F"] + (["S2", "C"] if w in extra[t[0]] else [])
                rng.shuffle(sides)
                blocks.append({"model": model, "temperature": 1.0, "task": t[0], "repeat": w, "sides": sides})
            rng.shuffle(blocks)
            if w == window:
                out += blocks
    return out


def plan_hash() -> str:
    return hashlib.sha256(json.dumps([plan(w) for w in range(WINDOWS)]).encode()).hexdigest()


def source_hash() -> str:
    """Everything that decides a run: plan, prompts, tasks, tools, scorer."""
    h = hashlib.sha256(plan_hash().encode())
    for f in ("hard.py", "tasks.py", "world.py", "prompts.py", "run.py", "main_run.py"):
        h.update((Path(__file__).parent / f).read_text(encoding="utf-8").replace("\r", "").encode())
    return h.hexdigest()[:16]


def sample(client, model, group, i, budget, pace) -> dict:
    """One short completion for the distribution test."""
    tier, temp = DIST[group]
    row = {"model": model, "group": group, "prompt": i, "text": None, "error": None}
    for attempt in range(6):
        budget.check()
        pace.wait()
        try:
            r = client.converse(modelId=model, messages=[{"role": "user", "content": [{"text": PROMPTS[i]}]}],
                                inferenceConfig={"temperature": temp, "maxTokens": 60}, serviceTier={"type": tier})
            budget.add(model, tier, r["usage"]["inputTokens"], r["usage"]["outputTokens"])
            # Reasoning text counts: some models spend all 60 tokens on it.
            row["text"] = "".join(b.get("text") or b.get("reasoningContent", {}).get("reasoningText", {}).get("text", "")
                                  for b in r["output"]["message"]["content"])
            row["served"] = (r.get("serviceTier") or {}).get("type")
            return row
        except CapReached:
            raise
        except Exception as err:  # noqa: BLE001
            row["error"] = (getattr(err, "response", None) or {}).get("Error", {}).get("Code", type(err).__name__)
            if row["error"] not in RETRYABLE:
                return row
            time.sleep((20 if row["error"] in NETWORK else min(30, 2 ** attempt)) * random.uniform(.5, 1))
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--window", type=int, required=True, choices=range(WINDOWS))
    ap.add_argument("--rpm", type=float, default=90)
    ap.add_argument("--workers", type=int, default=5, help="blocks at once, per model")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    blocks, out, src = plan(a.window), DATA, source_hash()
    # Cumulative, so an expensive early window cannot starve the later ones.
    cap = CAP * (a.window + 1) / WINDOWS
    print(f"window {a.window}: {len(blocks)} blocks, {sum(len(b['sides']) for b in blocks)} runs, source {src}, may spend up to ${cap:.2f} in all")
    if a.dry:
        return 0

    import boto3
    from botocore.config import Config
    client = boto3.client("bedrock-runtime", region_name="us-east-1", config=Config(
        retries={"total_max_attempts": 1}, read_timeout=300, max_pool_connections=128))
    out.mkdir(parents=True, exist_ok=True)
    budget = Budget(cap, out / "spend.ledger")
    fruns, fdist = out / f"runs-{a.window}.jsonl", out / f"dist-{a.window}.jsonl"
    read = lambda f: [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []
    done = {r["block"] for r in read(fruns)}
    have: dict[tuple, int] = {}
    for r in read(fdist):
        if r["text"] is None:
            continue  # a failed sample is asked for again on a re-run
        k = (r["model"], r["group"], r["prompt"])
        have[k] = have.get(k, 0) + 1
    lock, problems, by_id = threading.Lock(), [], {t[0]: t for t in HARD}
    now = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def write(path, rows):
        with lock, open(path, "a", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in rows))

    def guard(fn, *args):
        try:
            fn(*args)
        except CapReached as err:
            if not any(p.startswith("CAP") for p in problems):
                problems.append(f"CAP {err}")
        except Exception as err:  # noqa: BLE001 - never lose work silently
            problems.append(f"CRASH {args[0]}: {type(err).__name__}: {str(err)[:200]}")

    def do_block(b, pace):
        key = f"{b['model']}|{b['temperature']}|{b['task']}|{b['repeat']}"
        if key in done:
            return
        t0 = now()
        with ThreadPoolExecutor(len(b["sides"])) as ex:
            futs = [ex.submit(episode, client, b["model"], SIDES[s][0], b["temperature"], by_id[b["task"]], budget, pace,
                              system=SIDES[s][1]) for s in b["sides"]]
            rows = [f.result() for f in futs]
        if any(r["error"] in NETWORK for r in rows):
            raise ConnectionError(f"{key} lost its connection; run this window again")
        for order, (s, r) in enumerate(zip(b["sides"], rows)):
            r.update(block=key, side=s, order=order, repeat=b["repeat"], window=a.window, utc=t0, source=src)
        write(fruns, rows)

    def do_sample(job, pace):
        r = sample(client, *job, budget, pace)
        write(fdist, [{**r, "window": a.window, "utc": now(), "source": src}])

    rng, pools = random.Random(SEED + a.window), []
    for model in PRICES:
        pace = Pace(a.rpm)
        runs, dist = ThreadPoolExecutor(a.workers), ThreadPoolExecutor(3)
        for b in (b for b in blocks if b["model"] == model):
            runs.submit(guard, do_block, b, pace)
        jobs = [(model, g, i) for i in range(len(PROMPTS)) for g in DIST for _ in range(SAMPLES - have.get((model, g, i), 0))]
        rng.shuffle(jobs)
        for j in jobs:
            dist.submit(guard, do_sample, j, pace)
        pools += [runs, dist]
    for p in pools:
        p.shutdown(wait=True)
    print(f"window {a.window} finished {now()}, ${budget.spent:.2f} of ${CAP:.2f} spent, {len(problems)} problems")
    print("\n".join(problems[:10]))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
