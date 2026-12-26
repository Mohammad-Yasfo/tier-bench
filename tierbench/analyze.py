"""The planned analysis. Written before the main run."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .main_run import DATA, DIST, PROMPTS, SAMPLES, SIDES, WINDOWS, plan
from .run import PRICES
from .stats import equivalence, mmd_test

MARGIN, ALPHA = 0.05, 0.05


def load(folder: Path, kind: str) -> list[dict]:
    return [json.loads(x) for f in sorted(folder.glob(f"{kind}-*.jsonl")) for x in f.read_text(encoding="utf-8").splitlines()]


def by_block(rows) -> dict[str, dict[str, dict]]:
    out = defaultdict(dict)
    for r in rows:
        out[r["block"]][r["side"]] = r
    return out


def on_tier(r) -> bool:
    want = "flex" if r["side"] == "F" else "default"
    return all(c.get("served") == want for c in r["calls"] if "in" in c)


def diffs(blocks, a: str, b: str, mode: str, temp=1.0, model=None, window=None) -> dict[tuple, list[float]]:
    """Success of side b minus side a, grouped by task (and model)."""
    out = defaultdict(list)
    for sides in blocks.values():
        if a not in sides or b not in sides:
            continue
        x, y = sides[a], sides[b]
        if x["temperature"] != temp or (model and x["model"] != model) or (window is not None and x["window"] != window):
            continue
        if mode == "worst":  # a service failure is a failed task
            sx, sy = bool(x["success"]), bool(y["success"])
        elif x["success"] is None or y["success"] is None or (mode == "strict" and not (on_tier(x) and on_tier(y))):
            continue
        else:
            sx, sy = x["success"], y["success"]
        out[(x["model"], x["task"])].append(float(sy) - float(sx))
    return out


def pooled(d: dict[tuple, list[float]], margin: float) -> dict:
    """Mean over models, resampling tasks (a task keeps all its models)."""
    tasks = defaultdict(list)
    for (_, task), v in d.items():
        tasks[task].append(float(np.mean(v)))
    return equivalence(list(tasks.values()), margin) if tasks else {}


# --- behaviour -----------------------------------------------------------

def seq_similarity(a: dict, b: dict) -> float:
    x, y = [t["name"] for t in a["tools"]], [t["name"] for t in b["tools"]]
    if not x and not y:
        return 1.0
    prev = list(range(len(y) + 1))
    for i, p in enumerate(x, 1):
        cur = [i]
        for j, q in enumerate(y, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (p != q)))
        prev = cur
    return 1 - prev[-1] / max(len(x), len(y))


def arg_similarity(a: dict, b: dict) -> float:
    """Jaccard overlap of the calls made, each as name plus exact arguments."""
    f = lambda r: {t["name"] + json.dumps(t["args"], sort_keys=True) for t in r["tools"]}
    x, y = f(a), f(b)
    return len(x & y) / len(x | y) if x | y else 1.0


def behaviour(blocks, treated: str, sim, permutations=499, seed=0, model=None) -> dict:
    """How much less alike are S and `treated` runs than runs within a side?

    Uses blocks holding both sides, at temperature 1.0. Labels are swapped
    inside blocks to get the p-value.
    """
    cells = defaultdict(list)
    for sides in blocks.values():
        if "S" in sides and treated in sides:
            x, y = sides["S"], sides[treated]
            if x["temperature"] == 1.0 and x["success"] is not None and y["success"] is not None and model in (None, x["model"]):
                cells[(x["model"], x["task"])].append((x, y))
    rng, stat, used = np.random.default_rng(seed), np.zeros(permutations + 1), 0
    for pairs in cells.values():
        n = len(pairs)
        if n < 2:
            continue
        used += 1
        runs = [p[0] for p in pairs] + [p[1] for p in pairs]
        k = np.array([[sim(p, q) for q in runs] for p in runs])
        off = ~np.eye(n, dtype=bool)
        for r in range(permutations + 1):
            flip = rng.random(n) < .5 if r else np.zeros(n, bool)
            i = np.where(flip, np.arange(n) + n, np.arange(n))
            j = np.where(flip, np.arange(n), np.arange(n) + n)
            within = (k[np.ix_(i, i)][off].mean() + k[np.ix_(j, j)][off].mean()) / 2
            # Same-block pairs are left out, so both means use pairs from different blocks.
            stat[r] += within - k[np.ix_(i, j)][off].mean()
    if not used:
        return {}
    stat /= used
    return {"gap": float(stat[0]), "p": float((1 + (stat[1:] >= stat[0] - 1e-12).sum()) / (permutations + 1)), "cells": used}


def calls_change(blocks, treated: str, permutations=4999, seed=0, model=None) -> dict:
    """Tool calls per run, treated minus S, paired in blocks. Sign-flip test."""
    d = np.array([len(s[treated]["tools"]) - len(s["S"]["tools"]) for s in blocks.values()
                  if "S" in s and treated in s and s["S"]["success"] is not None and s[treated]["success"] is not None
                  and model in (None, s["S"]["model"])], float)
    if not len(d):
        return {}
    flips = np.random.default_rng(seed).choice([-1.0, 1.0], (permutations, len(d))) @ d / len(d)
    return {"change": float(d.mean()), "p": float((1 + (abs(flips) >= abs(d.mean()) - 1e-12).sum()) / (permutations + 1)), "blocks": len(d)}


def leaked(r) -> bool:
    """The agent wrote a tool call as text instead of making it."""
    return not any(t["name"] == "submit_answer" for t in r["tools"]) and "submit_answer" in r["final"]


def holm(ps: dict) -> dict:
    out, worst, items = {}, 0.0, sorted(ps.items(), key=lambda x: x[1])
    for i, (k, p) in enumerate(items):
        worst = max(worst, min(1.0, p * (len(items) - i)))
        out[k] = worst
    return out


def distribution(dist, other: str, permutations=999) -> dict:
    g = defaultdict(lambda: defaultdict(list))
    for r in dist:
        if r["text"] is not None and r.get("served") == DIST[r["group"]][0]:
            g[r["model"]][(r["prompt"], r["group"])].append((r["text"], r["window"]))
    raw, stat = {}, {}
    for m, cells in g.items():
        prompts = sorted({p for p, _ in cells if len(cells.get((p, "S"), [])) > 1 and len(cells.get((p, other), [])) > 1})
        pair = [([t for t, _ in cells[(p, "S")]], [t for t, _ in cells[(p, other)]]) for p in prompts]
        lab = [([w for _, w in cells[(p, "S")]], [w for _, w in cells[(p, other)]]) for p in prompts]
        if pair:
            stat[m], raw[m] = mmd_test(pair, permutations=permutations, strata=lab)
    adj = holm(raw)
    return {m: {"mmd2": stat[m], "p": raw[m], "p_holm": adj[m]} for m in raw}


# --- report --------------------------------------------------------------

def report(rows, dist) -> dict:
    blocks, models = by_block(rows), sorted({r["model"] for r in rows})
    res: dict = {"runs": len(rows), "blocks": len(blocks), "success": {}, "arms": {}, "behaviour": {}, "distribution": {}, "ops": {}}
    for name, side in (("tier", "F"), ("aa", "S2"), ("control", "C")):
        res["arms"][name] = {mode: {
            "pooled": pooled(diffs(blocks, "S", side, mode), MARGIN),
            # Descriptive: read the interval and smallest margin, not "equivalent".
            "models": {m: pooled(diffs(blocks, "S", side, mode, model=m), MARGIN) for m in models}} for mode in ("strict", "any", "worst")}
        res["behaviour"][name] = {n: {"all": behaviour(blocks, side, f), **{m: behaviour(blocks, side, f, model=m) for m in models}}
                                  for n, f in (("sequence", seq_similarity), ("arguments", arg_similarity))}
        res["behaviour"][name]["calls"] = {"all": calls_change(blocks, side), **{m: calls_change(blocks, side, model=m) for m in models}}
        res["distribution"][name] = distribution(dist, side)
    t = res["arms"]["tier"]
    res["claim_equivalent"] = all(t[m]["pooled"].get("equivalent") for m in t)
    ctl, beh, dst = res["arms"]["control"]["any"]["pooled"], res["behaviour"], res["distribution"]
    res["control_seen"] = {"success": bool(ctl) and (ctl["hi"] < 0 or ctl["lo"] > 0),
                           "calls": beh["control"]["calls"]["all"].get("p", 1) <= ALPHA,
                           "distribution": {m: v["p_holm"] <= ALPHA for m, v in dst["control"].items()}}
    res["false_alarm"] = {"calls": beh["aa"]["calls"]["all"].get("p", 1) <= ALPHA,
                          "distribution": {m: v["p_holm"] <= ALPHA for m, v in dst["aa"].items()}}
    res["windows"] = {}
    for w in sorted({r["window"] for r in rows}):
        ms = {s: [c["ms"] for r in rows if r["window"] == w and r["side"] == s for c in r["calls"] if "in" in c] for s in ("S", "F")}
        res["windows"][w] = {**pooled(diffs(blocks, "S", "F", "any", window=w), MARGIN),
                             "latency_ratio": float(np.median(ms["F"]) / np.median(ms["S"])) if ms["F"] and ms["S"] else None}
    want = sum(len(b["sides"]) for w in range(WINDOWS) for b in plan(w))
    texts = sum(r["text"] is not None for r in dist)
    res["complete"] = {"runs": [len(rows), want], "samples": [texts, len(PRICES) * len(DIST) * len(PROMPTS) * SAMPLES * WINDOWS],
                       "windows": [len(res["windows"]), WINDOWS], "sources": sorted({r.get("source", "?") for r in rows + dist})}
    for m in models:
        for side in SIDES:
            rs = [r for r in rows if r["model"] == m and r["side"] == side and r["temperature"] == 1.0]
            calls = [c for r in rs for c in r["calls"]]
            good = [c for c in calls if "in" in c]
            if not good:
                continue
            ok = sum(bool(r["success"]) for r in rs)
            res["success"][f"{m}|{side}"] = [ok, len(rs)]
            res["ops"][f"{m}|{side}"] = {
                "median_ms": float(np.median([c["ms"] for c in good])), "p95_ms": float(np.quantile([c["ms"] for c in good], .95)),
                "failed_calls": len(calls) - len(good), "calls_per_run": len(good) / len(rs),
                "step_limit": sum(r["end"] == "step_limit" for r in rs), "leaked_calls": sum(map(leaked, rs)),
                "failed_runs": sum(r["success"] is None for r in rs),
                "tool_error_rate": sum(bool(x["error"]) for r in rs for x in r["tools"]) / max(1, sum(len(r["tools"]) for r in rs)),
                "cost_per_success": sum(r["cost"] for r in rs) / ok if ok else None}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=Path("data/results.json"))
    a = ap.parse_args()
    r = report(load(a.data, "runs"), load(a.data, "dist"))
    if any(x < y for x, y in (r["complete"][k] for k in ("runs", "samples", "windows"))):
        print("INCOMPLETE:", r["complete"])
    a.out.write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps({k: r[k] for k in ("complete", "claim_equivalent", "control_seen", "false_alarm", "success")}, indent=1))
