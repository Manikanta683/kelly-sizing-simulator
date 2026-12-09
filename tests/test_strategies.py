"""Tests for the staking-rule comparison."""

import numpy as np
import pytest

from kelly_sizing.strategies import compare_staking, summarise_paths


class TestCompareStaking:
    def test_returns_all_five_rules(self):
        df = compare_staking(1000, 0.55, 1.0, 100, 200, seed=1)
        assert list(df["strategy"]) == [
            "flat",
            "fixed_fraction_5pct",
            "quarter_kelly",
            "half_kelly",
            "full_kelly",
        ]
        assert len(df) == 5

    def test_expected_columns_present(self):
        df = compare_staking(1000, 0.55, 1.0, 100, 200, seed=1)
        for col in [
            "median_terminal",
            "mean_terminal",
            "prob_profit",
            "risk_of_ruin_10pct",
            "median_max_dd",
            "median_log_growth_per_bet",
        ]:
            assert col in df.columns

    def test_reproducible_with_seed(self):
        a = compare_staking(1000, 0.55, 1.0, 100, 200, seed=11)
        b = compare_staking(1000, 0.55, 1.0, 100, 200, seed=11)
        assert a.equals(b)

    def test_kelly_highest_median_growth(self):
        df = compare_staking(1000, 0.6, 1.0, 500, 2000, seed=42)
        growth = dict(zip(df["strategy"], df["median_log_growth_per_bet"]))
        assert growth["full_kelly"] > growth["half_kelly"] > growth["quarter_kelly"]
        assert growth["full_kelly"] > growth["flat"]

    def test_full_kelly_highest_median_terminal_wealth(self):
        df = compare_staking(1000, 0.6, 1.0, 500, 2000, seed=42)
        med = dict(zip(df["strategy"], df["median_terminal"]))
        assert med["full_kelly"] > med["half_kelly"] > med["quarter_kelly"]

    def test_kelly_drawdown_exceeds_half_kelly(self):
        df = compare_staking(1000, 0.55, 1.0, 500, 2000, seed=42)
        dd = dict(zip(df["strategy"], df["median_max_dd"]))
        assert dd["full_kelly"] > dd["half_kelly"]

    def test_prob_profit_between_zero_and_one(self):
        df = compare_staking(1000, 0.55, 1.0, 100, 200, seed=1)
        assert df["prob_profit"].between(0.0, 1.0).all()

    def test_no_edge_kelly_stakes_nothing(self):
        # p = 0.5, even money: Kelly fraction is 0, so Kelly rows should
        # end flat at the starting bankroll.
        df = compare_staking(1000, 0.5, 1.0, 100, 200, seed=1)
        med = dict(zip(df["strategy"], df["median_terminal"]))
        assert med["full_kelly"] == pytest.approx(1000.0)
        assert med["half_kelly"] == pytest.approx(1000.0)

    def test_invalid_inputs_raise(self):
        with pytest.raises(ValueError):
            compare_staking(1000, 0.55, 1.0, 100, 200, fixed_fraction=0.0)
        with pytest.raises(ValueError):
            compare_staking(1000, 0.55, 1.0, 100, 200, flat_stake=-5.0)
        with pytest.raises(ValueError):
            compare_staking(-1000, 0.55, 1.0, 100, 200)


class TestSummarisePaths:
    def test_flat_paths_summary(self):
        paths = np.full((10, 51), 1000.0)
        row = summarise_paths(paths, 1000.0, "flat")
        assert row["strategy"] == "flat"
        assert row["median_terminal"] == pytest.approx(1000.0)
        assert row["prob_profit"] == pytest.approx(0.0)
        assert row["risk_of_ruin_10pct"] == pytest.approx(0.0)
        assert row["median_max_dd"] == pytest.approx(0.0)
