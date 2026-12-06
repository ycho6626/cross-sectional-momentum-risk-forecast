# Cross-Sectional Structure of Momentum Risk

**Independent research project, 2026 | [ycho6626](https://github.com/ycho6626)**

Can the distribution of 1,000 US stocks help predict the risk of momentum portfolios that buy recent winners and sell recent losers? I built a pipeline that describes each month's stocks through shape, dependence and rank dynamics, then tests whether those descriptions improve forecasts of the next 21 trading days' portfolio risk.

## Representing distributions and persistence

I measured asymmetry, tail spread, correlations and changes in stock rankings. I also represented each stock as a point with four rank coordinates: momentum, monthly return, market sensitivity and volatility, or return variability. Sliced Wasserstein distances compare these clouds by projecting them onto many lines and comparing the ordered projections. Distances to centers fitted on earlier months become forecast inputs.

Gaussian hidden Markov models describe monthly observations with normal distributions associated with unobserved states. Filtered probabilities use current and past observations; emission-only probabilities use the current observation. Their comparison isolates the contribution of persistence.

Mathematical identities separate new representations from repeated information. Sign entropy measures uncertainty in return signs but is determined by their positive–negative balance, and a standardized rank transport gap reduces to a function of rank correlation. Property tests check these identities within their stated domains.

## Testing the representations

The first comparison rewarded added noise: placebo predictors changed the shrinkage of existing coefficients and improved the baseline without adding information. I redesigned it before opening the holdout, using separate penalties for ordered feature blocks and allowing a block to be excluded. The original results remain available as superseded evidence.

Annually refitted models use completed training targets and fit every learned transformation within training. A ledger tracks long and short positions, delayed trades, proceeds when stocks stop trading and costs. The complete Python pipeline connects licensed downloads to portfolio construction, features, forecasts, strategy accounts and published results. Synthetic tests and an example run without market-data access.

## Findings

Across 127 holdout month-end origins from December 2015 through June 2026, the shape, dependence and rank-dynamics features lowered error by **4.62% for raw momentum and 4.09% for residual momentum**. Residual momentum ranks returns after removing common factors. The gains missed the preset rule (**Holm-adjusted p = 0.051**, accounting for the two tests), and both improvement intervals included zero.

Transport failed its main comparison beyond pairwise rank correlations. A secondary comparison that also included their squares and products slightly favored it. Filtered states did not establish incremental value. Improved trading performance after costs was not established.

The study used an internally frozen historical holdout after a full-sample review of stock histories. Final-vintage inputs and few independent crash episodes limit generalization. Exact comparisons, the geometric separation diagnostic, reproduction results and the remaining limitations are linked below.

**Repository:** [github.com/ycho6626/cross-sectional-momentum-risk-forecast](https://github.com/ycho6626/cross-sectional-momentum-risk-forecast)
