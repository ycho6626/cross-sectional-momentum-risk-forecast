# How the comparisons were specified and amended

The study asks whether descriptions of the monthly stock cross-section add information beyond established momentum-risk predictors. Its primary test compares nine shape, dependence and rank-dynamics features, called L2, with the established feature set L1. Portfolio definitions and feature groups are in [Methodology](../METHODOLOGY.md). This page specifies the comparisons and explains the estimator amendment; [research history](research_history.md) records dates and [results](results_guide.md) reports the final findings.

## Samples and benchmarks

The design period provides 120 month-end forecast origins from December 30, 2005 through November 30, 2015. An origin is the date at which a forecast uses the information then available. The historical holdout contains 127 origins from December 31, 2015 through June 30, 2026; its final target ends on July 31, 2026. A holdout is a sample reserved for evaluation after model choices are fixed. Model development and selection use the design period.

L1-own is the HAR benchmark built from the portfolio's past variance. L1 adds established predictors. L2 adds the proposed cross-sectional features. CM contains pairwise rank correlations, Q contains their squares and products, and OT contains distances in the rank-cloud embedding. HMMF and HMME denote filtered and emission-only hidden-state probabilities.

| Comparison | Model and benchmark | Purpose |
|---|---|---|
| H3, primary | L1+L2 against L1, for RAW and RES | Test incremental information about next-21-day log realized variance. |
| Established predictors, secondary | L1 against L1-own | Test the entire established predictor set beyond the portfolio's own risk history. |
| H2 | L1 against L1 without the market-state block | Compare the market block's incremental contribution between RAW_c and RES on common eligible stocks; also report RAW minus RES. |
| H4, main transport comparison | L1+L2+CM+OT against L1+L2+CM | Test transport beyond the specified linear pairwise-rank benchmark. |
| H4Q, secondary transport comparison | L1+L2+CM+Q+OT against L1+L2+CM+Q | Test transport after adding nonlinear combinations of those pairwise correlations. |
| H5a | Best feature prefix plus HMMF against that prefix | Test filtered states beyond the design-selected features. |
| H5b | Best prefix plus HMMF against best prefix plus HMME | Test persistence beyond current-observation state probabilities. |

A prefix is a model containing consecutive feature groups in their fixed order. The design period selected L1+L2+CM for RAW and L1 for RES by lowest variance-forecast mean squared error, with ties favoring the shorter prefix. These choices were frozen for the holdout. Two-state HMMs are the primary state specification; three-state HMMs are secondary. Future return and left-tail targets are secondary outcomes.

## Chronological fitting

Models train on daily origins and refit on the first trading day of January. A training origin is eligible only when its entire 21-day target window ends before the refit. December month-end decisions retain the previous model because the January fit is not yet available.

Penalty selection uses the preceding 24 months of eligible training origins as validation. Inner-training targets must end at least 22 trading days before the first validation origin. Standardization, principal components, centroids, HMMs, tail thresholds and transferred strategy parameters are refitted on that inner training set. After selection, the final model uses the full eligible training sample. This prevents later observations from entering a transformation used to assess an earlier forecast.

Ridge regression minimizes mean squared forecast loss plus penalties on squared coefficients. The ordered blocks are HAR, other established predictors, market states, L2, CM and OT; L1m appends FRED macroeconomic predictors to L1. Each block gets its own penalty. Earlier selected penalties remain fixed while the next block is assessed. A block may be excluded by removing its columns, exactly recovering the smaller model. HAR remains included for variance forecasts. Each fit uses its training means and population standard deviations to standardize features and clips them at ±3 standard deviations during both fitting and prediction.

## Why the estimator changed

A placebo test adds predictors made from persistent random noise. In the original design, a single penalty controlled every feature. Adding four or ten noise variables lowered out-of-sample mean squared error in 78% or 82% of 200 RAW replications per block size. The extra variables changed the selected penalty and improved shrinkage of an overfit baseline, so the comparison could reward a larger model without information in its new predictors.

Before opening the holdout, the design changed to sequential block penalties, exact exclusion and clipped standardization. The amended test ran 800 design-period replications: RAW and RES, four or ten noise predictors, and 200 replications per series and block size. Mean incremental R² was negative in every case: −2.38%/−3.45% for RAW and −3.07%/−5.53% for RES, for four/ten predictors respectively. Clark–West rejection rates ranged from 3.0% to 8.5% at nominal 5%. Diebold–Mariano tests remained descriptive; RES with four noise predictors rejected at 10.5%.

The [original forecasts](../results/registered_forecasts_superseded.csv), [strategies](../results/registered_strategies_superseded.csv) and [placebo results](../results/registered_placebos_superseded.csv) remain as superseded evidence. The [amended placebo results](../results/placebo_audit.csv) are separate. The amendment changed the comparison procedure before the final evaluation; it did not replace the holdout result.

## Inference and robustness

Mean squared error (MSE) averages squared differences between predicted and observed log variance. Improvement is benchmark MSE minus candidate MSE. Incremental $R^2_{OOS}=1-SSE_{candidate}/SSE_{benchmark}$ expresses the same change relative to benchmark loss; $SSE$ is the sum of squared errors and OOS means out of sample.

Confidence intervals use 5,000 paired stationary-bootstrap draws of calendar months with mean block length 12 months. Resampling consecutive blocks preserves temporal dependence while pairing the same observations across models. Nested comparisons use one-sided Clark–West tests, which adjust the loss comparison for estimation noise from extra predictors. Three Newey–West lags account for dependence across monthly observations. Holm adjustment controls multiple testing across RAW and RES within each hypothesis. H3 requires the pre-specified 5% rule; rounding a p-value to 0.05 does not change the decision.

H5b compares two models that do not contain one another, so it uses a paired bootstrap interval and a descriptive two-sided Diebold–Mariano test rather than Clark–West. Diebold–Mariano tests a mean loss difference with dependence adjustment. Return and tail results remain secondary, and tail evidence is descriptive.

The pre-specified robustness grid changes one setting at a time: decile portfolios, a 2,000-stock universe, alternative terminal returns, exclusion of repaired capitalizations, trading costs, and daily forecast origins. L1m and the quadratic copula comparison are also retained. Daily evaluation uses 21 Newey–West lags and calendar-month bootstrap blocks. Sensitivities do not replace the frozen headline; [the results guide](results_guide.md#limitations) states the limits of their inference.

## Reconciliation and construction amendments

Before forecasting, the momentum portfolios were compared with published return series. The original RES correlation target was 0.85, with an explained-pass floor of 0.80. After the all-months comparison fell below that floor, the reconciliation sample was restricted to formations with complete 36-month panel windows, giving holding returns from 2001. Both original thresholds were retained. The [results guide](results_guide.md#data-and-portfolio-comparisons) reports the original and restricted samples together; the [dated history](research_history.md) identifies the amendment.

A separate construction-boundary defect created unused future target pairs. It was corrected before the freeze, and a bounded rerun produced identical numerical results. The frozen configuration and all superseded evidence remain available through [reproducibility](reproducibility.md).
