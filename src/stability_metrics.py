"""Compare absolute token attributions without model or application imports."""

import math

from scipy.stats import spearmanr


def _absolute_pairs(values_a: list[float], values_b: list[float]):
    if len(values_a) != len(values_b):
        raise ValueError("Attribution vectors must have equal lengths")
    a = [abs(float(value)) for value in values_a]
    b = [abs(float(value)) for value in values_b]
    if not all(math.isfinite(value) for value in a + b):
        raise ValueError("Attribution values must be finite")
    return a, b


def spearman_abs(values_a: list[float], values_b: list[float]) -> float:
    """Spearman rank correlation of |values_a| vs |values_b|."""
    a, b = _absolute_pairs(values_a, values_b)
    # Empty, singleton, and constant ranks have no defined correlation.
    if len(set(a)) < 2 or len(set(b)) < 2:
        return 0.0
    correlation = float(spearmanr(a, b).statistic)
    return correlation if math.isfinite(correlation) else 0.0


def jaccard_top_k(values_a: list[float], values_b: list[float], k: int = 3) -> float:
    """Jaccard overlap of the top-k |value| index sets."""
    a, b = _absolute_pairs(values_a, values_b)
    if type(k) is not int or k < 0:
        raise ValueError("k must be a nonnegative integer")
    top_a, top_b = (
        set(sorted(range(len(values)), key=lambda index: (-values[index], index))[:k])
        for values in (a, b)
    )
    union = top_a | top_b
    return len(top_a & top_b) / len(union) if union else 0.0


def top1_same(values_a: list[float], values_b: list[float]) -> bool:
    """Compare argmax absolute values, breaking index ties by position."""
    a, b = _absolute_pairs(values_a, values_b)
    if not a:
        return False
    return max(range(len(a)), key=a.__getitem__) == max(range(len(b)), key=b.__getitem__)
