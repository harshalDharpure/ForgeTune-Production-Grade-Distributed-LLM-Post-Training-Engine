"""Paired bootstrap for measured per-example metrics."""
import math
import random


def paired_bootstrap(baseline, candidate, *, samples=10000, confidence=0.95, seed=42):
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("paired inputs must be nonempty and have equal length")
    if samples < 2 or not 0 < confidence < 1:
        raise ValueError("invalid bootstrap configuration")
    differences = [float(b) - float(a) for a, b in zip(baseline, candidate)]
    if not all(math.isfinite(x) for x in differences):
        raise ValueError("scores must be finite")
    rng = random.Random(seed)
    n = len(differences)
    estimates = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    alpha = (1 - confidence) / 2
    lower = estimates[int(alpha * (samples - 1))]
    upper = estimates[int((1 - alpha) * (samples - 1))]
    return {"mean_difference": sum(differences) / n, "lower": lower, "upper": upper,
            "confidence": confidence, "samples": samples, "seed": seed, "n": n}
