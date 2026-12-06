# Cross-Sectional Structure of Momentum Risk

Can the shape and dependence of 1,000 US stocks help predict the risk of momentum portfolios—strategies that buy recent winners and sell recent losers?

In this independent research project, I described each month's stocks through distribution shape, dependence and rank dynamics, then compared clouds of ranks through sliced Wasserstein distances. I tested whether these representations and persistent hidden states improve forecasts of portfolio risk, measured by taking the logarithm of the sum of squared daily portfolio returns over the next 21 trading days.

## What I built

1. **Construct the portfolios.** Form monthly stock universes and portfolios from past returns. Compare raw momentum with residual momentum, which ranks returns after removing common market, size and value effects.
2. **Describe the cross-section.** Measure asymmetry, tail spread, co-movement of stock returns and changes in stock rankings. Mathematical identities expose repeated information: for example, sign entropy measures uncertainty in return signs but is determined by the balance of positive and negative signs. [Formulas and identity tests](METHODOLOGY.md#identities-that-expose-repeated-information).
3. **Compare distributions.** Represent each stock by its ranks in momentum, monthly return, market sensitivity and volatility (return variability). Sliced Wasserstein distances compare the clouds through ordered projections onto many lines. Distances to representative centers fitted on past months become forecast inputs.
4. **Model persistence.** Fit Gaussian hidden Markov models, which describe monthly observations with normal distributions associated with unobserved states that can persist. Compare filtered state probabilities based on current and past observations with emission-only probabilities based on the current observation to isolate persistence.
5. **Forecast and evaluate.** Fit models chronologically against established risk predictors, then test them on the reserved historical sample. Use a position ledger to evaluate trading rules after costs and a fixed robustness grid to check sensitivity to construction choices.

## What I found

Placebo tests showed that the first comparison rewarded added noise because it changed how strongly existing predictor coefficients were shrunk toward zero. I redesigned the comparison before opening the holdout, the sample reserved for final evaluation.

There, the shape, dependence and rank-dynamics features lowered forecast error by **4.62% for raw momentum and 4.09% for residual momentum**, but missed the pre-specified rule (**Holm-adjusted p = 0.051**, accounting for the two tests). Both uncertainty intervals included zero. Transport failed its main test; a secondary comparison with a richer pairwise-correlation benchmark slightly favored it. Filtered states did not establish incremental value, and improved net trading performance was not established.

![Cumulative forecast-loss improvement for raw and residual momentum](figures/forecast_loss.png)

Upward movement means smaller cumulative squared forecast errors than the established predictors. Gains are concentrated in particular periods. [Exact comparisons, geometric separation and limitations](docs/results_guide.md).

## Run the synthetic example

With Python 3.12 and `uv`, run from a clone of this repository:

```sh
uv sync --locked
uv run --locked python examples/synthetic_walkforward.py
```

Generated returns pass through feature construction, chronological forecasting and evaluation without credentials or market downloads. [Expected output](examples/README.md). The complete historical pipeline is also included; [reproduction instructions](docs/reproducibility.md) explain licensed inputs, frozen snapshots and evidence checks.

## Read more

[One-page case study](docs/case_study.pdf) · [Mathematical methods](METHODOLOGY.md) · [Test design and amendment](docs/research_design.md) · [Results](docs/results_guide.md) · [Code map and reproduction](docs/reproducibility.md#the-main-path) · [Dated research history](docs/research_history.md) · [Sources](docs/data_and_references.md)

Independent research by [ycho6626](https://github.com/ycho6626), 2026.
