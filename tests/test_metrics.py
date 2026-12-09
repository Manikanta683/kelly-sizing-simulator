"""Tests for risk metrics on simulated bankroll paths."""

import numpy as np
import pytest

from kelly_sizing.metrics import (
    drawdown_stats,
    growth_rate_stats,
    max_drawdown,
    median_log_growth_rate,
    probability_of_profit,
    risk_of_ruin,
    terminal_wealth_stats,
)
from kelly_sizing.simulation import simulate_binary_bankroll


def _flat_paths(value=1000.0, n_paths=5, n_steps=10):
    return np.full((n_paths, n_steps + 1), value)


def _growing_paths():
    # Each path doubles every step.
    return np.array([[1000.0, 2000.0, 4000.0], [1000.0, 2000.0, 4000.0]])


class TestTerminalWealth:
    def test_flat_paths(self):
        stats = terminal_wealth_stats(_flat_paths())
        assert stats["median_terminal"] == pytest.approx(1000.0)
        assert stats["median_multiple"] == pytest.approx(1.0)

    def test_doubling_paths(self):
        stats = terminal_wealth_stats(_growing_paths())
        assert stats["median_terminal"] == pytest.approx(4000.0)
        assert stats["median_multiple"] == pytest.approx(4.0)
        assert stats["min_terminal"] == pytest.approx(4000.0)

    def test_invalid_paths_raise(self):
        with pytest.raises(ValueError):
            terminal_wealth_stats(np.array([1000.0, 2000.0]))
        with pytest.raises(ValueError):
            terminal_wealth_stats(np.array([[1000.0, -5.0]]))


class TestRiskOfRuin:
    def test_flat_paths_never_ruined(self):
        assert risk_of_ruin(_flat_paths(), 100.0) == pytest.approx(0.0)

    def test_ruined_paths_counted(self):
        paths = np.array(
            [[1000.0, 500.0, 50.0], [1000.0, 900.0, 800.0], [1000.0, 100.0, 200.0]]
        )
        # Threshold 100: paths 1 (min 50) and 3 (min 100) are ruined.
        assert risk_of_ruin(paths, 100.0) == pytest.approx(2 / 3)

    def test_threshold_zero_only_counts_exact_zero(self):
        paths = np.array([[1000.0, 0.0, 0.0], [1000.0, 500.0, 600.0]])
        assert risk_of_ruin(paths, 0.0) == pytest.approx(0.5)

    def test_high_fraction_high_ruin_in_simulation(self):
        paths = simulate_binary_bankroll(1000, 0.55, 1.0, 0.9, 500, 2000, seed=42)
        assert risk_of_ruin(paths, 100.0) > 0.5

    def test_low_fraction_low_ruin_in_simulation(self):
        paths = simulate_binary_bankroll(1000, 0.55, 1.0, 0.05, 500, 2000, seed=42)
        assert risk_of_ruin(paths, 100.0) < 0.05

    def test_negative_threshold_raises(self):
        with pytest.raises(ValueError):
            risk_of_ruin(_flat_paths(), -1.0)


class TestDrawdown:
    def test_flat_paths_zero_drawdown(self):
        assert np.all(max_drawdown(_flat_paths()) == 0.0)

    def test_monotone_growth_zero_drawdown(self):
        assert np.all(max_drawdown(_growing_paths()) == 0.0)

    def test_known_drawdown(self):
        paths = np.array([[1000.0, 2000.0, 1000.0, 1500.0]])
        # Peak 2000, trough 1000 -> 50% drawdown.
        assert max_drawdown(paths)[0] == pytest.approx(0.5)

    def test_drawdown_bounded(self):
        paths = simulate_binary_bankroll(1000, 0.55, 1.0, 0.5, 200, 500, seed=2)
        dd = max_drawdown(paths)
        assert np.all(dd >= 0) and np.all(dd <= 1.0)

    def test_drawdown_stats_keys(self):
        stats = drawdown_stats(_flat_paths())
        assert stats["median_max_dd"] == pytest.approx(0.0)
        assert stats["worst_max_dd"] == pytest.approx(0.0)

    def test_kelly_drawdown_exceeds_half_kelly(self):
        full = simulate_binary_bankroll(1000, 0.55, 1.0, 0.10, 500, 2000, seed=42)
        half = simulate_binary_bankroll(1000, 0.55, 1.0, 0.05, 500, 2000, seed=42)
        assert drawdown_stats(full)["median_max_dd"] > drawdown_stats(half)["median_max_dd"]


class TestGrowthAndProfit:
    def test_probability_of_profit_flat(self):
        assert probability_of_profit(_flat_paths()) == pytest.approx(0.0)

    def test_probability_of_profit_growing(self):
        assert probability_of_profit(_growing_paths()) == pytest.approx(1.0)

    def test_median_log_growth_doubling(self):
        # log(4)/2 steps = log(2) per step.
        assert median_log_growth_rate(_growing_paths()) == pytest.approx(np.log(2))

    def test_median_log_growth_flat_is_zero(self):
        assert median_log_growth_rate(_flat_paths()) == pytest.approx(0.0)

    def test_growth_rate_stats_agree_with_median(self):
        stats = growth_rate_stats(_growing_paths())
        assert stats["median_log_growth_per_step"] == pytest.approx(np.log(2))
        assert stats["mean_log_growth_per_step"] == pytest.approx(np.log(2))

    def test_kelly_beats_half_kelly_on_median_growth(self):
        full = simulate_binary_bankroll(1000, 0.6, 1.0, 0.20, 500, 2000, seed=42)
        half = simulate_binary_bankroll(1000, 0.6, 1.0, 0.10, 500, 2000, seed=42)
        assert median_log_growth_rate(full) > median_log_growth_rate(half)
