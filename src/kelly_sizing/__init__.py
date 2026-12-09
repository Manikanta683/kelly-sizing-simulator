"""Kelly criterion / bet-sizing simulator.

Formulas (:mod:`kelly_sizing.kelly`), random-path bankroll simulation
(:mod:`kelly_sizing.simulation`), risk metrics (:mod:`kelly_sizing.metrics`)
and head-to-head staking-rule comparison (:mod:`kelly_sizing.strategies`).
"""

from .kelly import (
    clamp_fraction,
    expected_log_growth_binary,
    expected_log_growth_continuous,
    fractional_kelly,
    kelly_binary,
    kelly_continuous,
    kelly_multi_outcome,
)
from .metrics import (
    drawdown_stats,
    growth_rate_stats,
    max_drawdown,
    median_log_growth_rate,
    probability_of_profit,
    risk_of_ruin,
    terminal_wealth_stats,
)
from .simulation import (
    simulate_binary_bankroll,
    simulate_continuous_bankroll,
    simulate_misestimated_kelly,
)
from .strategies import compare_staking, summarise_paths

__all__ = [
    "kelly_binary",
    "kelly_continuous",
    "kelly_multi_outcome",
    "fractional_kelly",
    "clamp_fraction",
    "expected_log_growth_binary",
    "expected_log_growth_continuous",
    "simulate_binary_bankroll",
    "simulate_continuous_bankroll",
    "simulate_misestimated_kelly",
    "terminal_wealth_stats",
    "risk_of_ruin",
    "max_drawdown",
    "drawdown_stats",
    "probability_of_profit",
    "median_log_growth_rate",
    "growth_rate_stats",
    "compare_staking",
    "summarise_paths",
]

__version__ = "0.1.0"
