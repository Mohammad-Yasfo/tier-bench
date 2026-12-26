"""Check a pilot file: harness health, token use, projected cost.

Deliberately prints no success rate per tier. The pilot must not hint at the
answer before the protocol is frozen.
"""

import json
import sys
from collections import Counter, defaultdict


def report(rows: list[dict], full_runs: int) -> str:
    out, by = [], defaultdict(list)
    for r in rows:
        by[r["model"]].append(r)
    out.append(f"{'model':26}{'runs':>5}{'ok%':>5}{'calls':>7}{'in/run':>8}{'out/run':>8}{'$/run':>9}{'full $':>8}  ends")
    total = 0.0
    for m, rs in sorted(by.items()):
        n, good = len(rs), [c for r in rs for c in r["calls"] if "in" in c]
        cost = sum(r["cost"] for r in rs) / n
        full = cost * full_runs / len(by)
        total += full
        out.append(f"{m:26}{n:5}{100 * sum(bool(r['success']) for r in rs) / n:5.0f}{len(good) / n:7.1f}"
                   f"{sum(c['in'] for c in good) / n:8.0f}{sum(c['out'] for c in good) / n:8.0f}{cost:9.5f}{full:8.2f}  "
                   + ", ".join(f"{k} {v}" for k, v in Counter(r["end"] for r in rs).most_common()))
    out.append(f"spent ${sum(r['cost'] for r in rows):.3f}; projected for {full_runs} runs: ${total:.2f}")
    out.append("failed calls: " + str(dict(Counter((r["tier"], c["failed"]) for r in rows for c in r["calls"] if "failed" in c))))
    out.append("asked/served: " + str(dict(Counter((r["tier"], c["served"]) for r in rows for c in r["calls"] if "in" in c))))
    out.append("tool errors: " + str(Counter(t["error"][:60] for r in rows for t in r["tools"] if t["error"]).most_common(6)))
    tasks = defaultdict(list)
    for r in rows:
        tasks[r["task"]].append(bool(r["success"]))
    rate = {t: sum(v) / len(v) for t, v in tasks.items()}
    out.append("tasks nobody solved: " + (", ".join(t for t in sorted(rate) if rate[t] == 0) or "none"))
    out.append(f"tasks everybody solved: {sum(v == 1 for v in rate.values())} of {len(rate)}")
    out.append("other low tasks: " + ", ".join(f"{t} {v:.0%}" for t, v in sorted(rate.items(), key=lambda x: x[1]) if 0 < v < .6))
    return "\n".join(out)


if __name__ == "__main__":
    print(report([json.loads(x) for x in open(sys.argv[1], encoding="utf-8")], int(sys.argv[2])))
