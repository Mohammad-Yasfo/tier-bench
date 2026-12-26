"""Tests used in the study: distribution (MMD) and equivalence (TOST)."""

from __future__ import annotations

import numpy as np


def _codes(texts: list[str], length: int) -> np.ndarray:
    """Characters as integers, cut or padded to `length`. -1 marks padding."""
    out = np.full((len(texts), length), -1, dtype=np.int32)
    for i, t in enumerate(texts):
        c = [ord(x) for x in t[:length]]
        out[i, :len(c)] = c
    return out


def _gram(texts: list[str], length: int) -> np.ndarray:
    """Hamming kernel: the share of positions where two texts agree."""
    c = _codes(texts, length)
    k = np.zeros((len(c), len(c)))
    for j in range(length):
        k += c[:, j, None] == c[None, :, j]
    return k / length


def mmd_test(groups: list[tuple[list[str], list[str]]], length: int = 200, permutations: int = 999, seed: int = 0,
             strata=None):
    """Two-sample test over several prompts.

    `groups` has one (texts from A, texts from B) pair per prompt. The
    statistic is the mean over prompts of the unbiased squared MMD. Labels are
    permuted inside each prompt, and inside each stratum (time window) when
    `strata` gives one (labels for A, labels for B) pair per prompt. Returns
    (statistic, p-value).
    """
    rng = np.random.default_rng(seed)
    total = np.zeros(permutations + 1)
    for g, (a, b) in enumerate(groups):
        n, m = len(a), len(b)
        k = _gram(a + b, length)
        np.fill_diagonal(k, 0.0)
        # one row per labelling; row 0 is the real one
        z = np.zeros((permutations + 1, n + m))
        z[0, :n] = 1
        lab = np.zeros(n + m, int) if strata is None else np.array(list(strata[g][0]) + list(strata[g][1]))
        for w in np.unique(lab):
            idx = np.flatnonzero(lab == w)
            take = int((idx < n).sum())
            for r in range(1, permutations + 1):
                z[r, rng.permutation(idx)[:take]] = 1
        zk = z @ k
        aa = (zk * z).sum(1)
        ab = (zk * (1 - z)).sum(1)
        bb = k.sum() - aa - 2 * ab
        total += aa / (n * (n - 1)) + bb / (m * (m - 1)) - 2 * ab / (n * m)
    total /= len(groups)
    return float(total[0]), float((1 + (total[1:] >= total[0] - 1e-12).sum()) / (permutations + 1))


def equivalence(diffs_by_task: list[list[float]], margin: float, draws: int = 4000, seed: int = 0) -> dict:
    """Equivalence of a mean paired difference, resampling tasks.

    `diffs_by_task` holds each task's block differences (B minus A). The two
    one-sided tests at 5% pass when the 90% interval lies inside the margin.
    """
    rng = np.random.default_rng(seed)
    d = np.array([np.mean(x) for x in diffs_by_task])
    boot = d[rng.integers(0, len(d), (draws, len(d)))].mean(1)
    lo, hi = np.quantile(boot, [0.05, 0.95])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "equivalent": bool(-margin < lo and hi < margin),
            "smallest_margin": float(max(abs(lo), abs(hi)))}
