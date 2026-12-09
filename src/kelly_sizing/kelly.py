"""Kelly criterion formulas.

The Kelly criterion chooses the bet size that maximises the expected
logarithm of wealth — i.e. the long-run compound growth rate — for a
repeated bet with a known edge. It assumes the edge (win probability and
payoff) is known exactly and that the same bet can be repeated many
times. Both assumptions are strong in real markets, which is why this
library spends as much time on misestimation and fractional Kelly as on
the formula itself.

Binary bet
----------
A bet pays ``b`` per 1 staked on a win (net odds ``b``) and loses the
stake on a loss. With win probability ``p`` and ``q = 1 - p`` the Kelly
fraction of the bankroll to stake is::

    f* = (b*p - q) / b

Continuous (lognormal) payoff
------------------------------
For an asset with excess return ``mu`` and volatility ``sigma`` per
period, the Kelly fraction is::

    f* = mu / sigma**2

Multiple simultaneous outcomes
-------------------------------
For a set of mutually exclusive outcomes with probabilities ``p`` and
net payoffs ``b`` per 1 staked, the Kelly fractions maximise expected
log growth and are found numerically.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

__all__ = [
    "kelly_binary",
    "kelly_continuous",
    "kelly_multi_outcome",
    "fractional_kelly",
    "clamp_fraction",
    "expected_log_growth_binary",
    "expected_log_growth_continuous",
]


def _validate_probability(p: float, name: str = "p") -> None:
    if not np.isfinite(p) or not 0.0 < p < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1, got {p!r}")


def kelly_binary(p: float, b: float) -> float:
    """Kelly fraction for a binary bet.

    Parameters
    ----------
    p : float
        Probability of winning, strictly between 0 and 1.
    b : float
        Net odds: profit per 1 staked on a win (b = 1 is even money).

    Returns
    -------
    float
        The raw Kelly fraction. It is negative when the bet has no edge
        (``b * p <= 1 - p``) — a negative fraction means "do not bet".
        It can exceed 1 for very large edges; use :func:`clamp_fraction`
        before staking.
    """
    _validate_probability(p)
    if not np.isfinite(b) or b <= 0:
        raise ValueError(f"b (net odds) must be positive, got {b!r}")
    return (b * p - (1.0 - p)) / b


def kelly_continuous(mu: float, sigma: float) -> float:
    """Kelly fraction for a continuous (lognormal) payoff.

    Parameters
    ----------
    mu : float
        Expected excess return per period.
    sigma : float
        Volatility (standard deviation) of returns per period, > 0.

    Returns
    -------
    float
        ``mu / sigma**2``. Negative when the expected excess return is
        negative — again, "do not bet".
    """
    if not np.isfinite(mu):
        raise ValueError(f"mu must be finite, got {mu!r}")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma!r}")
    return mu / sigma**2


def fractional_kelly(f_star: float, fraction: float) -> float:
    """Scale a Kelly fraction, e.g. half-Kelly (fraction=0.5).

    Parameters
    ----------
    f_star : float
        The full Kelly fraction.
    fraction : float
        Multiplier in [0, 1]; 1.0 is full Kelly, 0.5 half, 0.25 quarter.
    """
    if not np.isfinite(f_star):
        raise ValueError(f"f_star must be finite, got {f_star!r}")
    if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction!r}")
    return f_star * fraction


def clamp_fraction(f: float, lower: float = 0.0, upper: float = 1.0) -> float:
    """Clamp a bet fraction into ``[lower, upper]`` (default [0, 1]).

    A fraction above 1 means staking more than the bankroll (leverage /
    borrowing); a negative fraction means betting against your own edge.
    Neither is what a plain bankroll simulation should do.
    """
    if not np.isfinite(f):
        raise ValueError(f"fraction must be finite, got {f!r}")
    if lower > upper:
        raise ValueError(f"lower ({lower}) must be <= upper ({upper})")
    return float(min(max(f, lower), upper))


def expected_log_growth_binary(p: float, b: float, f: float) -> float:
    """Expected log growth per bet when staking fraction ``f``.

    ``E[log W] = p * log(1 + f*b) + (1 - p) * log(1 - f)``.

    Returns ``-inf`` when ``f >= 1`` and a loss is possible (ruin on the
    first loss), which is the correct mathematical answer: betting the
    whole bankroll guarantees eventual ruin with probability 1.
    """
    _validate_probability(p)
    if not np.isfinite(b) or b <= 0:
        raise ValueError(f"b (net odds) must be positive, got {b!r}")
    if not np.isfinite(f):
        raise ValueError(f"f must be finite, got {f!r}")
    if f < 0:
        raise ValueError(f"f must be >= 0, got {f!r}")
    if f >= 1.0:
        return float("-inf")
    return float(p * np.log1p(f * b) + (1.0 - p) * np.log1p(-f))


def expected_log_growth_continuous(mu: float, sigma: float, f: float) -> float:
    """Expected log growth per period for a continuous payoff at fraction ``f``.

    ``g(f) = f * mu - 0.5 * (f * sigma)**2``. Maximised at
    ``f* = mu / sigma**2`` with ``g(f*) = 0.5 * mu**2 / sigma**2``.
    """
    if not np.isfinite(mu):
        raise ValueError(f"mu must be finite, got {mu!r}")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma!r}")
    if not np.isfinite(f):
        raise ValueError(f"f must be finite, got {f!r}")
    return float(f * mu - 0.5 * (f * sigma) ** 2)


def kelly_multi_outcome(probabilities, payoffs) -> np.ndarray:
    """Kelly fractions for mutually exclusive outcomes.

    Maximises expected log growth ``sum(p_i * log(W_i))`` where ``W_i``
    is the bankroll multiplier if outcome ``i`` occurs. Staking
    ``f_j`` on bet ``j`` costs ``sum(f)`` up front; a bet that wins on
    outcome ``i`` returns its stake plus the net payoff, so
    ``W_i = 1 - sum(f) + sum_j f_j * gross_ji`` with ``gross_ji`` the
    gross return per 1 staked (``1 + payoffs[i, j]`` on a win, 0 on a
    loss). ``payoffs`` is a net-payoff matrix (usually diagonal: bet
    ``j`` only wins on outcome ``j``; a 0 entry means the stake is
    lost). Fractions are constrained to [0, 1] each and sum <= 1.

    Parameters
    ----------
    probabilities : array-like, shape (n,)
        Outcome probabilities; must sum to 1.
    payoffs : array-like, shape (n, n)
        Net payoff matrix.

    Returns
    -------
    np.ndarray
        Kelly fractions, shape (n,).
    """
    p = np.asarray(probabilities, dtype=float)
    r = np.asarray(payoffs, dtype=float)
    if p.ndim != 1 or r.ndim != 2 or r.shape[0] != p.shape[0]:
        raise ValueError("probabilities must be 1-D and payoffs (n, n)")
    if not np.all(np.isfinite(p)) or np.any(p <= 0) or np.any(p >= 1):
        raise ValueError("probabilities must be in (0, 1)")
    if not np.isclose(p.sum(), 1.0):
        raise ValueError(f"probabilities must sum to 1, got {p.sum()}")
    if not np.all(np.isfinite(r)):
        raise ValueError("payoffs must be finite")
    n = p.shape[0]

    gross = np.where(r > 0, 1.0 + r, 0.0)  # gross return per 1 staked

    def neg_log_growth(f):
        wealth = 1.0 - np.sum(f) + gross.T @ f
        if np.any(wealth <= 0):
            return 1e6
        return -float(np.sum(p * np.log(wealth)))

    result = minimize(
        neg_log_growth,
        x0=np.zeros(n),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "ineq", "fun": lambda f: 1.0 - np.sum(f)}],
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"Kelly optimisation failed: {result.message}")
    return np.clip(result.x, 0.0, 1.0)
