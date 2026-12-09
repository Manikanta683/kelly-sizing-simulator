"""Tests for the Kelly formulas in kelly_sizing.kelly."""

import numpy as np
import pytest

from kelly_sizing.kelly import (
    clamp_fraction,
    expected_log_growth_binary,
    expected_log_growth_continuous,
    fractional_kelly,
    kelly_binary,
    kelly_continuous,
    kelly_multi_outcome,
)


class TestKellyBinary:
    def test_even_money_p60(self):
        # f* = (1*0.6 - 0.4)/1 = 0.2
        assert kelly_binary(0.6, 1.0) == pytest.approx(0.2)

    def test_even_money_p55(self):
        assert kelly_binary(0.55, 1.0) == pytest.approx(0.1)

    def test_no_edge_is_zero(self):
        assert kelly_binary(0.5, 1.0) == pytest.approx(0.0)

    def test_negative_edge_is_negative(self):
        assert kelly_binary(0.4, 1.0) == pytest.approx(-0.2)

    def test_favourable_odds_raise_fraction(self):
        assert kelly_binary(0.5, 2.0) == pytest.approx(0.25)

    def test_unfavourable_odds_lower_fraction(self):
        # b=0.5, p=0.6: (0.3 - 0.4)/0.5 = -0.2 -> no edge despite p > 0.5
        assert kelly_binary(0.6, 0.5) == pytest.approx(-0.2)

    def test_high_edge_can_exceed_one(self):
        assert kelly_binary(0.9, 1.0) == pytest.approx(0.8)
        assert kelly_binary(0.99, 10.0) == pytest.approx(0.989)

    @pytest.mark.parametrize("p", [0.0, 1.0, -0.1, 1.5, float("nan")])
    def test_invalid_probability_raises(self, p):
        with pytest.raises(ValueError):
            kelly_binary(p, 1.0)

    @pytest.mark.parametrize("b", [0.0, -1.0, float("nan"), float("inf")])
    def test_invalid_odds_raises(self, b):
        with pytest.raises(ValueError):
            kelly_binary(0.6, b)


class TestKellyContinuous:
    def test_standard_values(self):
        assert kelly_continuous(0.08, 0.20) == pytest.approx(2.0)
        assert kelly_continuous(0.05, 0.25) == pytest.approx(0.8)

    def test_negative_mu_is_negative(self):
        assert kelly_continuous(-0.05, 0.2) < 0

    def test_zero_mu_is_zero(self):
        assert kelly_continuous(0.0, 0.2) == pytest.approx(0.0)

    def test_higher_vol_lowers_fraction(self):
        assert kelly_continuous(0.08, 0.4) < kelly_continuous(0.08, 0.2)

    @pytest.mark.parametrize("sigma", [0.0, -0.1, float("nan")])
    def test_invalid_sigma_raises(self, sigma):
        with pytest.raises(ValueError):
            kelly_continuous(0.08, sigma)


class TestFractionalAndClamp:
    def test_half_kelly(self):
        assert fractional_kelly(0.2, 0.5) == pytest.approx(0.1)

    def test_quarter_kelly(self):
        assert fractional_kelly(0.2, 0.25) == pytest.approx(0.05)

    def test_full_kelly_unchanged(self):
        assert fractional_kelly(0.2, 1.0) == pytest.approx(0.2)

    def test_fraction_out_of_range_raises(self):
        with pytest.raises(ValueError):
            fractional_kelly(0.2, 1.5)
        with pytest.raises(ValueError):
            fractional_kelly(0.2, -0.1)

    def test_clamp_caps_above_one(self):
        assert clamp_fraction(1.5) == pytest.approx(1.0)

    def test_clamp_floors_below_zero(self):
        assert clamp_fraction(-0.3) == pytest.approx(0.0)

    def test_clamp_keeps_interior(self):
        assert clamp_fraction(0.37) == pytest.approx(0.37)


class TestExpectedLogGrowth:
    def test_kelly_maximises_growth(self):
        p, b = 0.6, 1.0
        f_star = kelly_binary(p, b)
        g_star = expected_log_growth_binary(p, b, f_star)
        assert g_star > expected_log_growth_binary(p, b, 0.5 * f_star)
        assert g_star > expected_log_growth_binary(p, b, 2.0 * f_star)
        assert g_star > 0

    def test_zero_stake_zero_growth(self):
        assert expected_log_growth_binary(0.6, 1.0, 0.0) == pytest.approx(0.0)

    def test_full_bankroll_is_ruin(self):
        assert expected_log_growth_binary(0.6, 1.0, 1.0) == float("-inf")

    def test_negative_stake_raises(self):
        with pytest.raises(ValueError):
            expected_log_growth_binary(0.6, 1.0, -0.1)

    def test_continuous_growth_maximised_at_kelly(self):
        mu, sigma = 0.08, 0.20
        f_star = kelly_continuous(mu, sigma)
        g_star = expected_log_growth_continuous(mu, sigma, f_star)
        assert g_star == pytest.approx(0.5 * mu**2 / sigma**2)
        assert g_star > expected_log_growth_continuous(mu, sigma, 0.5 * f_star)
        assert g_star > expected_log_growth_continuous(mu, sigma, 2.0 * f_star)

    def test_continuous_zero_stake_zero_growth(self):
        assert expected_log_growth_continuous(0.08, 0.2, 0.0) == pytest.approx(0.0)


class TestKellyMultiOutcome:
    def test_two_outcomes_even_money(self):
        # Two outcomes, each p=0.5, each pays 2-for-1 on its own bet:
        # each has edge (2*0.5-0.5)/2 = 0.25, but they are mutually
        # exclusive so the optimiser splits the bankroll.
        f = kelly_multi_outcome([0.5, 0.5], [[2.0, 0.0], [0.0, 2.0]])
        assert f.shape == (2,)
        assert np.all(f >= 0) and np.all(f <= 1)
        assert f.sum() <= 1.0 + 1e-9
        # Symmetric problem -> symmetric fractions
        assert f[0] == pytest.approx(f[1], abs=1e-3)

    def test_no_edge_means_no_bet(self):
        # Fair odds: p=0.5, payoff 1 -> no edge on either outcome.
        f = kelly_multi_outcome([0.5, 0.5], [[1.0, 0.0], [0.0, 1.0]])
        assert np.all(f < 1e-3)

    def test_probabilities_must_sum_to_one(self):
        with pytest.raises(ValueError):
            kelly_multi_outcome([0.5, 0.6], [[1.0, 0.0], [0.0, 1.0]])

    def test_growth_at_optimum_beats_no_bet(self):
        p = np.array([0.6, 0.4])
        r = np.array([[1.0, 0.0], [0.0, 1.0]])
        f = kelly_multi_outcome(p, r)
        gross = np.where(r > 0, 1.0 + r, 0.0)
        wealth = 1.0 - f.sum() + gross.T @ f
        growth = float(np.sum(p * np.log(wealth)))
        assert growth > 0
