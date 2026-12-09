"""random-path bankroll simulation for Kelly and competing staking rules.

All simulators use common random numbers when given the same seed, so
different staking rules can be compared on the *same* sequence of
outcomes — the difference in results is then the staking rule, not luck.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "simulate_binary_bankroll",
    "simulate_continuous_bankroll",
    "simulate_misestimated_kelly",
]


def _validate_sim_args(initial: float, n_bets: int, n_paths: int) -> None:
    if not np.isfinite(initial) or initial <= 0:
        raise ValueError(f"initial bankroll must be positive, got {initial!r}")
    if not isinstance(n_bets, (int, np.integer)) or n_bets <= 0:
        raise ValueError(f"n_bets must be a positive int, got {n_bets!r}")
    if not isinstance(n_paths, (int, np.integer)) or n_paths <= 0:
        raise ValueError(f"n_paths must be a positive int, got {n_paths!r}")


def simulate_binary_bankroll(
    initial: float,
    p: float,
    b: float,
    f: float,
    n_bets: int,
    n_paths: int,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate bankroll paths for a repeated binary bet.

    Each bet stakes fraction ``f`` of the current bankroll. On a win the
    bankroll multiplies by ``(1 + f*b)``; on a loss by ``(1 - f)``.

    Parameters
    ----------
    initial : float
        Starting bankroll.
    p : float
        True win probability.
    b : float
        Net odds (profit per 1 staked on a win).
    f : float
        Fraction of bankroll staked per bet, in [0, 1].
    n_bets, n_paths : int
        Number of bets per path and number of simulated paths.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray, shape (n_paths, n_bets + 1)
        Bankroll after each bet; column 0 is the starting bankroll.
    """
    _validate_sim_args(initial, n_bets, n_paths)
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p!r}")
    if not np.isfinite(b) or b <= 0:
        raise ValueError(f"b must be positive, got {b!r}")
    if not np.isfinite(f) or not 0.0 <= f <= 1.0:
        raise ValueError(f"f must be in [0, 1], got {f!r}")
    rng = np.random.default_rng(seed)
    wins = rng.random((n_paths, n_bets)) < p
    multipliers = np.where(wins, 1.0 + f * b, 1.0 - f)
    paths = np.empty((n_paths, n_bets + 1), dtype=float)
    paths[:, 0] = initial
    np.cumprod(multipliers, axis=1, out=paths[:, 1:])
    paths[:, 1:] *= initial
    return paths


def simulate_continuous_bankroll(
    initial: float,
    mu: float,
    sigma: float,
    f: float,
    n_periods: int,
    n_paths: int,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate bankroll paths for a continuous (lognormal) payoff.

    Each period the log return is ``(f*mu - 0.5*(f*sigma)**2) + f*sigma*Z``
    with ``Z ~ N(0, 1)``, i.e. the leveraged lognormal growth of a
    Kelly-style position.
    """
    _validate_sim_args(initial, n_periods, n_paths)
    if not np.isfinite(mu):
        raise ValueError(f"mu must be finite, got {mu!r}")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma!r}")
    if not np.isfinite(f) or f < 0:
        raise ValueError(f"f must be >= 0, got {f!r}")
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, n_periods))
    log_increments = (f * mu - 0.5 * (f * sigma) ** 2) + f * sigma * z
    paths = np.empty((n_paths, n_periods + 1), dtype=float)
    paths[:, 0] = initial
    np.cumsum(log_increments, axis=1, out=paths[:, 1:])
    paths[:, 1:] = initial * np.exp(paths[:, 1:])
    return paths


def simulate_misestimated_kelly(
    initial: float,
    p_true: float,
    p_believed: float,
    b: float,
    n_bets: int,
    n_paths: int,
    seed: int | None = None,
) -> dict:
    """What happens when the edge is overstated.

    The bettor stakes the Kelly fraction implied by ``p_believed`` but
    the outcomes are drawn with the true ``p_true``. Returns the
    believed fraction, the true Kelly fraction, and the simulated paths
    under both the believed fraction and the true Kelly fraction, on
    the same outcome sequences (common random numbers).
    """
    from .kelly import kelly_binary, clamp_fraction

    if not 0.0 < p_true < 1.0:
        raise ValueError(f"p_true must be in (0, 1), got {p_true!r}")
    if not 0.0 < p_believed < 1.0:
        raise ValueError(f"p_believed must be in (0, 1), got {p_believed!r}")
    f_believed = clamp_fraction(kelly_binary(p_believed, b))
    f_true = clamp_fraction(kelly_binary(p_true, b))
    rng = np.random.default_rng(seed)
    # Draw one shared outcome matrix and replay it under both fractions.
    wins = rng.random((n_paths, n_bets)) < p_true
    def _paths(f):
        multipliers = np.where(wins, 1.0 + f * b, 1.0 - f)
        out = np.empty((n_paths, n_bets + 1), dtype=float)
        out[:, 0] = initial
        np.cumprod(multipliers, axis=1, out=out[:, 1:])
        out[:, 1:] *= initial
        return out
    return {
        "f_believed": f_believed,
        "f_true": f_true,
        "paths_believed": _paths(f_believed),
        "paths_true_kelly": _paths(f_true),
    }
