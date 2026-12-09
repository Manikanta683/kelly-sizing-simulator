"""Risk and performance metrics for simulated bankroll paths.

Paths are arrays of shape (n_paths, n_steps + 1) with column 0 equal to
the starting bankroll.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "terminal_wealth_stats",
    "risk_of_ruin",
    "max_drawdown",
    "drawdown_stats",
    "probability_of_profit",
    "median_log_growth_rate",
    "growth_rate_stats",
]


def _validate_paths(paths: np.ndarray) -> np.ndarray:
    paths = np.asarray(paths, dtype=float)
    if paths.ndim != 2 or paths.shape[0] == 0 or paths.shape[1] < 2:
        raise ValueError("paths must be a 2-D array with >= 2 columns")
    if not np.all(np.isfinite(paths)) or np.any(paths < 0):
        raise ValueError("paths must be finite and non-negative")
    return paths


def terminal_wealth_stats(paths: np.ndarray) -> dict:
    """Median / mean / quantile terminal wealth and growth multiple."""
    paths = _validate_paths(paths)
    terminal = paths[:, -1]
    initial = paths[:, 0]
    multiple = terminal / initial
    return {
        "initial": float(initial[0]),
        "median_terminal": float(np.median(terminal)),
        "mean_terminal": float(np.mean(terminal)),
        "p10_terminal": float(np.quantile(terminal, 0.10)),
        "p90_terminal": float(np.quantile(terminal, 0.90)),
        "median_multiple": float(np.median(multiple)),
        "mean_multiple": float(np.mean(multiple)),
        "min_terminal": float(np.min(terminal)),
        "max_terminal": float(np.max(terminal)),
    }


def risk_of_ruin(paths: np.ndarray, ruin_threshold: float) -> float:
    """Fraction of paths whose bankroll ever falls to/below the threshold.

    ``ruin_threshold`` is an absolute bankroll level (e.g. 10% of the
    starting bankroll). A path counts as ruined if its minimum over the
    whole path is <= the threshold.
    """
    paths = _validate_paths(paths)
    if not np.isfinite(ruin_threshold) or ruin_threshold < 0:
        raise ValueError(f"ruin_threshold must be >= 0, got {ruin_threshold!r}")
    return float(np.mean(np.min(paths, axis=1) <= ruin_threshold))


def max_drawdown(paths: np.ndarray) -> np.ndarray:
    """Per-path maximum drawdown, as a fraction of the running peak.

    Drawdown at step t is ``1 - W_t / max_{s<=t} W_s``. Returns an array
    of shape (n_paths,) with values in [0, 1].
    """
    paths = _validate_paths(paths)
    running_peak = np.maximum.accumulate(paths, axis=1)
    drawdowns = 1.0 - paths / running_peak
    return np.max(drawdowns, axis=1)


def drawdown_stats(paths: np.ndarray) -> dict:
    """Median / mean / worst maximum drawdown across paths."""
    dd = max_drawdown(paths)
    return {
        "median_max_dd": float(np.median(dd)),
        "mean_max_dd": float(np.mean(dd)),
        "p90_max_dd": float(np.quantile(dd, 0.90)),
        "worst_max_dd": float(np.max(dd)),
    }


def probability_of_profit(paths: np.ndarray) -> float:
    """Fraction of paths ending above the starting bankroll."""
    paths = _validate_paths(paths)
    return float(np.mean(paths[:, -1] > paths[:, 0]))


def median_log_growth_rate(paths: np.ndarray) -> float:
    """Median per-step log growth rate across paths.

    ``median(log(W_T / W_0)) / T`` — the growth rate the typical path
    actually experiences, as opposed to the mean, which is dominated by
    a few lucky paths.
    """
    paths = _validate_paths(paths)
    n_steps = paths.shape[1] - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        log_growth = np.log(paths[:, -1] / paths[:, 0])
    return float(np.median(log_growth) / n_steps)


def growth_rate_stats(paths: np.ndarray) -> dict:
    """Median and mean per-step log growth rates."""
    paths = _validate_paths(paths)
    n_steps = paths.shape[1] - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        log_growth = np.log(paths[:, -1] / paths[:, 0]) / n_steps
    return {
        "median_log_growth_per_step": float(np.median(log_growth)),
        "mean_log_growth_per_step": float(np.mean(log_growth)),
    }
