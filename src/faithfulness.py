"""Pure attribution faithfulness arithmetic and reproducible sampling."""

import math

import numpy as np


def _nonnegative_integer(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def count_positive(values: list[float]) -> int:
    """Return the number of strictly positive attributions."""
    return sum(value > 0 for value in values)


def mask_top_k_indices(values: list[float], k: int, mode: str = "signed") -> list[int]:
    """Return top-k indices, breaking ties by ascending index.

    signed selects the largest strictly positive supports for the prediction.
    abs selects the largest absolute attributions (legacy behavior).
    """
    if mode not in ("signed", "abs"):
        raise ValueError("mode must be 'signed' or 'abs'")
    _nonnegative_integer(k, "k")
    if k > len(values):
        raise ValueError("k must not exceed the number of values")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Attributions must be finite")
    if mode == "signed":
        if count_positive(values) < k:
            raise ValueError("insufficient positive attributions for signed top-k")
        positive = [index for index, value in enumerate(values) if value > 0]
        return sorted(positive, key=lambda index: (-values[index], index))[:k]
    return sorted(range(len(values)), key=lambda index: (-abs(values[index]), index))[:k]


def comprehensiveness(prob_original: float, prob_masked_top_k: float) -> float:
    """Original predicted-class probability minus probability with top-k masked."""
    return prob_original - prob_masked_top_k


def sufficiency(prob_original: float, prob_only_top_k: float) -> float:
    """Original predicted-class probability minus probability with only top-k kept."""
    return prob_original - prob_only_top_k


def random_baseline_masks(
    n_tokens: int, k: int, repeats: int = 10, seed: int = 42,
) -> list[list[int]]:
    """Return repeated random index sets of size k without replacement per set."""
    _nonnegative_integer(n_tokens, "n_tokens")
    _nonnegative_integer(k, "k")
    if k > n_tokens:
        raise ValueError("k must not exceed n_tokens")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    rng = np.random.default_rng(seed)
    return [sorted(rng.choice(n_tokens, size=k, replace=False).tolist()) for _ in range(repeats)]


def bootstrap_ci(
    values: list[float], repeats: int = 1000, seed: int = 42,
) -> list[float | None]:
    """Return a percentile 95% interval for the example-level mean, or nulls."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or not np.isfinite(data).all():
        raise ValueError("Bootstrap values must be a finite one-dimensional sequence")
    if not data.size:
        return [None, None]
    rng = np.random.default_rng(seed)
    # Draw one bootstrap sample at a time to bound memory for large input sets.
    means = [float(rng.choice(data, size=data.size, replace=True).mean()) for _ in range(repeats)]
    return np.quantile(means, [0.025, 0.975]).tolist()
