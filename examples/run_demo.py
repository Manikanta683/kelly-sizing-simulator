"""Demo: Kelly vs fractional Kelly vs flat staking on a repeated bet.

Setup: a binary bet paying even money (b = 1) with a 55% win
probability. The true Kelly fraction is f* = 0.10. Starting bankroll
$1,000, 500 bets, 5,000 simulated paths, seed 42.

Saves plots and a summary table to results/:
- results/median_growth.png — median bankroll path per staking rule
- results/terminal_wealth.png — distribution of terminal wealth
- results/summary.csv — full comparison table
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kelly_sizing import (
    clamp_fraction,
    kelly_binary,
    simulate_binary_bankroll,
    simulate_misestimated_kelly,
)
from kelly_sizing.strategies import compare_staking

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(exist_ok=True)

P, B = 0.55, 1.0
INITIAL = 1_000.0
N_BETS, N_PATHS, SEED = 500, 5_000, 42

f_star = clamp_fraction(kelly_binary(P, B))
print(f"True edge: p={P}, b={B} -> full Kelly f* = {f_star:.3f}")

# --- 1. Head-to-head staking comparison -------------------------------
summary = compare_staking(
    INITIAL, P, B, N_BETS, N_PATHS, flat_stake=0.05 * INITIAL, seed=SEED
)
print("\nStaking comparison (5,000 paths, 500 bets each):")
print(summary.round(2).to_string(index=False))
summary.to_csv(RESULTS / "summary.csv", index=False)

# --- 2. Median growth curves ------------------------------------------
fractions = {
    "flat ($50/bet)": None,
    "quarter Kelly (2.5%)": 0.25 * f_star,
    "half Kelly (5%)": 0.5 * f_star,
    "full Kelly (10%)": f_star,
}
rng = np.random.default_rng(SEED)
wins = rng.random((N_PATHS, N_BETS)) < P

plt.figure(figsize=(10, 6))
for label, f in fractions.items():
    if f is None:
        increments = np.where(wins, 50.0 * B, -50.0)
        paths = INITIAL + np.concatenate(
            [np.zeros((N_PATHS, 1)), np.cumsum(increments, axis=1)], axis=1
        )
        paths = np.maximum(paths, 0.0)
    else:
        paths = simulate_binary_bankroll(INITIAL, P, B, f, N_BETS, N_PATHS, seed=SEED)
    plt.plot(np.median(paths, axis=0), label=label)
plt.xlabel("Bets")
plt.ylabel("Median bankroll ($)")
plt.title("Median bankroll growth: staking rules (p=0.55, even money)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS / "median_growth.png", dpi=150)
plt.close()

# --- 3. Terminal wealth distribution ----------------------------------
plt.figure(figsize=(10, 6))
for label, f in [("half Kelly", 0.5 * f_star), ("full Kelly", f_star)]:
    paths = simulate_binary_bankroll(INITIAL, P, B, f, N_BETS, N_PATHS, seed=SEED)
    plt.hist(
        np.log10(paths[:, -1] / INITIAL),
        bins=60,
        alpha=0.6,
        label=label,
        density=True,
    )
plt.xlabel("log10(terminal wealth / starting bankroll)")
plt.ylabel("Density")
plt.title("Terminal wealth distribution after 500 bets")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS / "terminal_wealth.png", dpi=150)
plt.close()

# --- 4. Overbetting: believed edge vs true edge ------------------------
mis = simulate_misestimated_kelly(
    INITIAL, p_true=0.55, p_believed=0.65, b=B, n_bets=N_BETS, n_paths=N_PATHS, seed=SEED
)
med_believed = float(np.median(mis["paths_believed"][:, -1]))
med_true = float(np.median(mis["paths_true_kelly"][:, -1]))
print(
    f"\nMisestimation: true p=0.55 (Kelly {mis['f_true']:.2f}) but bettor "
    f"believes p=0.65 (stakes {mis['f_believed']:.2f}).\n"
    f"Median terminal wealth: believed-edge staking ${med_believed:,.0f} "
    f"vs true-Kelly staking ${med_true:,.0f} (from ${INITIAL:,.0f})."
)
print(f"\nPlots and summary saved to {RESULTS}/")
