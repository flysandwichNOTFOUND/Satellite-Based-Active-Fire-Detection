"""Event-level bootstrap 95% CI for F1 (resample fire events, not images)."""
import numpy as np

from firedetect.evaluate import prf1


def bootstrap_f1(per_event_counts, n: int = 10_000, seed: int = 42):
    """per_event_counts: array of shape (events, 3) with (tp, fp, fn) per event."""
    counts = np.asarray(per_event_counts)
    rng = np.random.default_rng(seed)
    f1s = []
    for _ in range(n):
        tp, fp, fn = counts[rng.integers(0, len(counts), len(counts))].sum(axis=0)
        f1s.append(prf1(tp, fp, fn)[2])
    return np.percentile(f1s, [2.5, 97.5])
