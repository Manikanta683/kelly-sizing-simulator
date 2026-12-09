"""Head-to-head comparison of staking rules on the same outcomes.

Rules compared (all on identical outcome sequences — common random
numbers — so differences are the rule, not luck):

- ``flat``: stake a fixed dollar amount every bet.
- ``fixed_fraction``: stake a fixed fraction of the *current* bankroll
  every bet (e.g. 5% — not Kelly-sized, just a constant fraction).
- ``kelly`` / ``half_kelly`` / ``quarter_kelly``: stake the Kelly
  fraction (or a fraction of it) of the current bankroll.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .kelly import clamp_fraction, kelly_binary
from .metrics import (
    drawdown_stats,
    median_log_growth_rate,
    probability_of_profit,
    risk_of_ruin,
    terminal_wealth_stats,
)

__all__ = ["compare_staking", "summarise_paths"]


def summarise_paths(paths: np.ndarray, initial: float, label: str) -> dict:
    """One-row summary of a set of simulated paths."""
    tw = terminal_wealth_stats(paths)
    dd = drawdown_stats(paths)
    return {
        "strategy": label,
        "median_terminal": tw["median_terminal"],
        "mean_terminal": tw["mean_terminal"],
        "p10_terminal": tw["p10_terminal"],
        "p90_terminal": tw["p90_terminal"],
        "median_multiple": tw["median_multiple"],
        "prob_profit": probability_of_profit(paths),
        "risk_of_ruin_10pct": risk_of_ruin(paths, 0.10 * initial),
        "median_max_dd": dd["median_max_dd"],
        "worst_max_dd": dd["worst_max_dd"],
        "median_log_growth_per_bet": median_log_growth_rate(paths),
    }


def compare_staking(
    initial: float,
    p: float,
    b: float,
    n_bets: int,
    n_paths: int,
    flat_stake: float | None = None,
    fixed_fraction: float = 0.05,
    seed: int | None = None,
) -> pd.DataFrame:
    """Compare staking rules on the same binary-bet outcomes.

    Parameters
    ----------
    initial : float
        Starting bankroll.
    p : float
        True win probability.
    b : float
        Net odds.
    n_bets, n_paths : int
        Bets per path and number of paths.
    flat_stake : float, optional
        Fixed dollar stake for the ``flat`` rule. Defaults to 5% of the
        starting bankroll.
    fixed_fraction : float
        Fraction of current bankroll for the ``fixed_fraction`` rule.
    seed : int, optional
        Random seed; the same outcome matrix is replayed for every rule.

    Returns
    -------
    pandas.DataFrame
        One row per staking rule with terminal-wealth, ruin, drawdown
        and growth statistics.
    """
    if not np.isfinite(initial) or initial <= 0:
        raise ValueError(f"initial must be positive, got {initial!r}")
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p!r}")
    if not np.isfinite(b) or b <= 0:
        raise ValueError(f"b must be positive, got {b!r}")
    if flat_stake is None:
        flat_stake = 0.05 * initial
    if not np.isfinite(flat_stake) or flat_stake <= 0:
        raise ValueError(f"flat_stake must be positive, got {flat_stake!r}")
    if not np.isfinite(fixed_fraction) or not 0.0 < fixed_fraction <= 1.0:
        raise ValueError(f"fixed_fraction must be in (0, 1], got {fixed_fraction!r}")

    f_star = clamp_fraction(kelly_binary(p, b))
    rules: dict[str, float | None] = {
        "flat": None,  # handled separately (fixed dollars, not fraction)
        "fixed_fraction_5pct": fixed_fraction,
        "quarter_kelly": 0.25 * f_star,
        "half_kelly": 0.5 * f_star,
        "full_kelly": f_star,
    }

    rng = np.random.default_rng(seed)
    wins = rng.random((n_paths, n_bets)) < p

    def _paths_from_multipliers(multipliers: np.ndarray) -> np.ndarray:
        out = np.empty((n_paths, n_bets + 1), dtype=float)
        out[:, 0] = initial
        np.cumprod(multipliers, axis=1, out=out[:, 1:])
        out[:, 1:] *= initial
        return out

    def _paths_fraction(f: float) -> np.ndarray:
        multipliers = np.where(wins, 1.0 + f * b, 1.0 - f)
        return _paths_from_multipliers(multipliers)

    rows: list[dict] = []

    # Flat staking: bankroll moves by +/- flat_stake in dollars.
    flat_paths = np.empty((n_paths, n_bets + 1), dtype=float)
    flat_paths[:, 0] = initial
    increments = np.where(wins, flat_stake * b, -flat_stake)
    np.cumsum(increments, axis=1, out=flat_paths[:, 1:])
    flat_paths[:, 1:] += initial
    # A ruined bankroll stays ruined: once wealth hits 0 it cannot bet
    # again, so zero out everything after the first ruin step.
    ruined = flat_paths <= 0.0
    first_ruin = np.where(
        ruined.any(axis=1), ruined.argmax(axis=1), flat_paths.shape[1]
    )
    cols = np.arange(flat_paths.shape[1])
    flat_paths = np.where(cols[None, :] > first_ruin[:, None], 0.0, flat_paths)
    flat_paths = np.maximum(flat_paths, 0.0)
    rows.append(summarise_paths(flat_paths, initial, "flat"))

    for label, f in rules.items():
        if label == "flat":
            continue
        rows.append(summarise_paths(_paths_fraction(float(f)), initial, label))

    return pd.DataFrame(rows)
