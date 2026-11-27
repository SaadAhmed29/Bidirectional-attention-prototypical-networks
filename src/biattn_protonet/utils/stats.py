"""Confidence intervals and paired comparisons over evaluation episodes."""

import math

import numpy as np


def mean_ci95(values) -> tuple[float, float]:
    """Mean and 95% CI half-width, 1.96 * std / sqrt(n), with the sample std (ddof=1)."""
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        raise ValueError("mean_ci95 needs at least one value")
    if x.size == 1:
        return float(x.mean()), float("nan")
    return float(x.mean()), float(1.96 * x.std(ddof=1) / math.sqrt(x.size))


def paired_difference(model_values, baseline_values) -> dict:
    """Paired difference (model - baseline) over the same episodes, with its 95% CI."""
    a = np.asarray(model_values, dtype=np.float64)
    b = np.asarray(baseline_values, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired comparison needs equal shapes, got {a.shape} and {b.shape}")
    diff = a - b
    mean, ci = mean_ci95(diff)
    return {
        "mean_diff": mean,
        "ci95": ci,
        "n": int(diff.size),
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()),
    }


def format_pct(mean: float, ci: float, signed: bool = False) -> str:
    """Format fractions as ``xx.xx ± y.yy%``."""
    sign = "+" if signed and mean >= 0 else ""
    ci_txt = "n/a" if (ci is None or math.isnan(ci)) else f"{100 * ci:.2f}"
    return f"{sign}{100 * mean:.2f} ± {ci_txt}%"
