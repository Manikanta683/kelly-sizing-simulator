# Kelly-Sizing Simulator

A Kelly criterion bet-sizing simulator: the formula, fractional Kelly,
Random-path bankroll growth, risk of ruin, drawdowns, and — most
importantly — what happens when your edge estimate is wrong.

The Kelly criterion maximises the expected *logarithm* of wealth, i.e.
the long-run compound growth rate. It is the theoretically optimal
bet size **if** the edge is known exactly and the bet can be repeated
many times. In real trading neither is true, so this project treats
the formula as the starting point and the sensitivity analysis as the
point.

## What it implements

| Module | Contents |
|---|---|
| `kelly.py` | Kelly fraction for binary bets `(b·p − q)/b`, continuous/lognormal payoffs `μ/σ²`, multi-outcome Kelly via numerical optimisation, fractional Kelly, expected log growth |
| `simulation.py` | Vectorised random-path bankroll paths (binary and continuous), misestimated-edge simulation on common random numbers |
| `metrics.py` | Terminal-wealth stats, risk of ruin, max drawdown, probability of profit, median/mean log growth rate |
| `strategies.py` | Head-to-head staking comparison on identical outcome sequences: flat, fixed-fraction, quarter / half / full Kelly |

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python examples/run_demo.py
pytest tests/ -q
```

The demo simulates a binary bet paying even money (`b = 1`) with a 55%
win probability — full Kelly `f* = 0.10` — starting from $1,000, 500
bets, 5,000 paths, seed 42. Results are written to `results/`.

## Sample results

Demo run on 9 Dec 2026 (seed 42, 5,000 paths × 500 bets, p = 0.55,
even money, $1,000 start). These are simulations, not trading results.

| Strategy | Median terminal | Mean terminal | P10 | P90 | P(profit) | Ruin ≤10% | Median max DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flat ($50/bet) | $3,500 | $3,489 | $2,100 | $4,900 | 97.5% | 2.5% | 34% |
| Quarter Kelly (2.5%) | $2,986 | $3,498 | $1,483 | $6,014 | 97.4% | 0.0% | 30% |
| Half Kelly (5%) | $6,529 | $12,047 | $1,608 | $26,509 | 95.4% | 0.1% | 53% |
| Full Kelly (10%) | $12,234 | $129,121 | $737 | $203,075 | 87.3% | 6.5% | 82% |

(Fixed 5% of bankroll is identical to half Kelly here because
`f* = 0.10`.)

![Median bankroll growth](results/median_growth.png)
![Terminal wealth distribution](results/terminal_wealth.png)

Read it the right way round:

- **Full Kelly grows fastest in the median** (12.2× vs 6.5× for half
  Kelly) — but the median path suffers an **82% drawdown**, 6.5% of
  paths fall below 10% of the starting bankroll, and the 10th
  percentile ends *below* the starting bankroll ($737). The mean ($129k)
  is a lottery-ticket statistic: a few paths explode while the typical
  path grinds through brutal swings.
- **Half Kelly gives up about half the median growth for far less
  pain**: 53% median drawdown, 0.1% ruin, 95% of paths profitable.
  This is why practitioners who use Kelly almost always use a fraction
  of it.
- **Flat staking is the smoothest** (34% median drawdown, 97.5%
  profitable) but grows linearly, not exponentially — $3,500 median
  after 500 bets.

### Overbetting destroys bankrolls

Same bet, but the bettor *believes* the win probability is 0.65 when
it is really 0.55, so they stake the believed Kelly fraction of 30%
instead of the true 10%:

| Staking | Median terminal wealth |
|---|---:|
| True Kelly (10%) | $12,234 |
| Believed-edge Kelly (30%) | $0 |

The overbettor's expected log growth per bet is negative (−0.016),
so the median path is ruined. **A 10-point overestimate of the edge
turns a winning bet into a guaranteed loser.** Kelly assumes the edge
is known; when it is estimated from noisy data, it almost never is.

## Honest limitations

- **Kelly assumes a known edge.** Real edges are estimated, and
  estimation error is usually the dominant risk — see the overbetting
  result above. Fractional Kelly is a hedge against that error, not a
  free lunch.
- **No real trading results are claimed.** Every number here comes
  from simulation of a synthetic binary bet. Nothing in
  this repo has been traded, backtested on live prices, or shown to
  make money in a market.
- **Log growth is not utility.** Maximising expected log wealth is
  optimal for long-run compounding only if you can tolerate the
  drawdowns; most people cannot, which is the practical case for
  fractional Kelly.
- **The multi-outcome optimiser** assumes mutually exclusive outcomes
  and that a losing stake is lost in full; it is a textbook
  construction, not a sportsbook model.

## Tests

95 tests, all passing:

```bash
pytest tests/ -q   # 95 passed
```

Coverage includes: Kelly formulas and edge cases (no edge, negative
edge, odds > 1), growth maximisation at the Kelly fraction, ruin at
`f = 1`, simulation shape/reproducibility, ruin and drawdown ordering
(full Kelly worse than half Kelly), misestimation reducing median
wealth, and the staking comparison ordering.
