"""How likely the planned success test is to pass, by simulation.

    python -m tierbench.power

Uses the hard pilot only: `data/calib_hard.jsonl`, Standard tier, about half of
it at temperature 0. The pilot has no repeats, so the chance of success in each
model and task cell comes from a logistic model with a model effect and a
shrunken task effect. A loss on Flex is spread over all cells in proportion to
their success. This file was added after the lock to make the power figures
repeatable. It is not part of the analysis.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .hard import HARD
from .main_run import WINDOWS
from .stats import equivalence
from .world import World

PILOT = Path(__file__).resolve().parent.parent / "data" / "calib_hard.jsonl"
RIDGES = (0.3, 1.0, 3.0)  # how strongly task effects are pulled to zero
LOSSES = (0.0, 0.02, 0.05)


def rescore(rows: list[dict]) -> list[dict]:
    """Replay the recorded tool calls and score them with the final rules."""
    checks = {t[0]: t[3] for t in HARD}
    for r in rows:
        world = World()
        for t in r["tools"]:
            if isinstance(t["args"], dict):
                world.execute(t["name"], t["args"])
        r["success"] = bool(checks[r["task"]](world))
    return rows


def cells(rows: list[dict], ridge: float) -> np.ndarray:
    """Fitted success probability, models by tasks."""
    models, tasks = sorted({r["model"] for r in rows}), sorted({r["task"] for r in rows})
    m = np.array([models.index(r["model"]) for r in rows])
    t = np.array([tasks.index(r["task"]) for r in rows])
    y = np.array([bool(r["success"]) for r in rows], float)
    a, b = np.zeros(len(models)), np.zeros(len(tasks))
    for _ in range(4000):
        gap = y - 1 / (1 + np.exp(-(a[m] + b[t])))
        a += .05 * np.bincount(m, gap, len(a))
        b += .05 * (np.bincount(t, gap, len(b)) - ridge * b)
    return 1 / (1 + np.exp(-(a[:, None] + b[None, :])))


def pass_rate(p: np.ndarray, loss: float, margin: float = .05, repeats: int = WINDOWS, studies: int = 2000, seed: int = 0) -> float:
    """Share of simulated studies that would be called equivalent."""
    rng, flex = np.random.default_rng(seed), p * (1 - loss / p.mean())
    hits = 0
    for _ in range(studies):
        d = (rng.binomial(repeats, flex) - rng.binomial(repeats, p)) / repeats
        hits += equivalence([[x] for x in d.mean(0)], margin, draws=1000, seed=int(rng.integers(2**31)))["equivalent"]
    return hits / studies


def show(rows: list[dict], label: str) -> None:
    print(f"{label}: {len(rows)} pilot runs, {sum(r['success'] for r in rows)} solved")
    for ridge in RIDGES:
        p = cells(rows, ridge)
        if p.shape[1] == len(HARD) // 2:
            # Half of the tasks were piloted at each temperature. The study has
            # 30, so the other half is assumed to behave like these.
            p = np.hstack([p, p])
        rates = ", ".join(f"true loss {100 * x:.0f}: {pass_rate(p, x):.2f}" for x in LOSSES)
        print(f"  ridge {ridge}: mean within-cell variance {(p * (1 - p)).mean():.3f}; passes at {rates}")


def main() -> None:
    rows = [json.loads(x) for x in PILOT.read_text(encoding="utf-8").splitlines()]
    first = [dict(r) for r in rows if r["success"] is not None]
    print(f"{WINDOWS} repeats, {len(HARD)} tasks, margin 5 points")
    show(first, "scores as first recorded")
    rows = rescore(rows)
    show(rows, "final scores")
    show([r for r in rows if r["temperature"] == 1.0], "final scores, temperature 1.0 only")


if __name__ == "__main__":
    main()
