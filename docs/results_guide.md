# Results and their interpretation

The final test found smaller forecast errors from the proposed cross-sectional features, but did not establish their incremental value under the preset rule. The primary holdout contains 127 month-end origins from December 2015 through June 2026. Trading accounts cover January 2016 through July 2026. [Research design](research_design.md) defines the tests; [Methodology](../METHODOLOGY.md) defines portfolios and features.

RAW ranks past total returns, RES ranks returns left after removing common factors, and RAW_c uses RAW rankings on the RES-eligible stocks. The tables call the portfolio's own variance history **L1-own**, the established predictors **L1**, and the nine proposed shape, dependence and rank-dynamics features **L2**. Mean squared error (MSE) measures errors in log realized variance, not investment returns. Its units are squared log variance. An improvement interval below is an interval for the MSE difference, not for a percentage return or the percentage loss reduction.

## Forecast comparisons

The established predictors succeeded against the own-volatility HAR benchmark in the holdout. This was a registered secondary comparison. Both improvement intervals exclude zero, and both Holm-adjusted Clark–West p-values are below 0.0001.

| Series | HAR MSE | L1 MSE | Loss reduction vs HAR | MSE improvement, 95% CI | CW p, Holm |
|---|---:|---:|---:|---:|---:|
| RAW | 0.526094 | 0.428731 | 18.51% | 0.097364 [0.001939, 0.191308] | 0.0000613 |
| RES | 0.398589 | 0.328329 | 17.63% | 0.070261 [0.017896, 0.125850] | 0.0000472 |

Design-period evidence was weaker. Over 120 origins from December 2005 through November 2015, L1 increased RAW MSE by 12.19%; RES's 1.78% improvement had an interval including zero. [Exact design and holdout rows](../results/forecast_results.csv).

The primary comparison asks whether L2 adds beyond L1. Both improvement intervals include zero, and the Holm-adjusted p-value of 0.050728 exceeds the pre-specified 5% cutoff. The README rounds it to 0.051. The primary hypothesis is unsupported; this does not establish a zero effect.

| Series | L1 MSE | L1 + L2 MSE | Loss reduction vs L1 | MSE improvement, 95% CI | CW p, unadjusted | CW p, Holm |
|---|---:|---:|---:|---:|---:|---:|
| RAW | 0.428731 | 0.408918 | 4.62% | 0.019813 [−0.060176, 0.111449] | 0.025364 | 0.050728 |
| RES | 0.328329 | 0.314902 | 4.09% | 0.013426 [−0.018042, 0.045394] | 0.036754 | 0.050728 |

The market-state hypothesis is also unsupported. Its primary contrast asks whether market predictors contribute more to RAW_c than to RES on common eligible stocks. That contrast is −0.052487, with interval [−0.155715, 0.008268]. The [contrast table](../results/market_state_contrast.csv) also retains RAW minus RES.

### Transport and hidden states

CM contains six pairwise rank correlations; OT adds four distances to training-fitted centroids in the monthly rank-cloud embedding. In the main transport comparison, OT reduces holdout loss by 1.02% for RAW and 2.36% for RES relative to L1+L2+CM. Both intervals include zero, and the main test is not supported. The [secondary quadratic comparison](../results/quadratic_control.csv) first adds squares and products of the CM features. It slightly favors transport, with a positive bootstrap improvement interval for RES only.

Filtered Gaussian hidden Markov states did not establish incremental value. The two-state forecasts improve RAW by 1.59% and worsen RES by 3.29% relative to their design-selected prefixes. All intervals comparing filtered probabilities with emission-only probabilities include zero. Across twelve secondary intervals, two exclude zero: one favors transport beyond the quadratic control for RES and one is adverse for the three-state RAW model. The exact benchmarks are in [transport](../results/transport_comparison.csv), [state features](../results/state_features.csv) and [state persistence](../results/state_persistence.csv).

### What the geometric diagnostic measures

The empirical transport-separation ratio is **1.329**, below the descriptive threshold of **2**. For each of 20 seeded splits, the calculation takes equally sized, disjoint stock subsets within each month and retains their full-cloud ranks. It compares sliced Wasserstein distances between the two subsets of the same month with distances between subsets of adjacent months. The reported ratio divides the median adjacent-month distance by the median within-month distance.

Adjacent months therefore did not meet the chosen separation threshold relative to variation from splitting the stocks. This is a descriptive check on the measured geometry, not a significance test or a test of forecast value. It does not establish that the distributions are identical. [The calculation](../src/momenta/copula.py) reports the ratio without blocking the transport comparison.

The planted copula-shift test passes. Synthetic HMM recovery is 91.33% for filtered classification versus 78.00% for emission-only classification. These checks establish recovery under their generated examples; the empirical forecast comparisons above evaluate usefulness in the study.

### Concentration of the gains

[The cumulative-loss figure](../figures/forecast_loss.png) adds benchmark squared error minus candidate squared error through time. Upward movement favors the candidate. All plotted curves use L1 as their reference, which differs from the transport and state comparisons above.

Descriptive checks of saved errors show RAW's total L2 loss reduction of 2.52 concentrated in 2020 (+3.44), particularly the October 2020 origin (+5.39). Excluding 2020 leaves −0.93. RES's total of 1.71 is concentrated in 2026 (+2.05); excluding 2026 leaves −0.35. These rounded values are sums of squared-loss differences. L2 is slightly worse than L1 outside those respective years. The checks are post-unblinding exploratory descriptions, not additional registered tests or replacements for the full-sample result.

## Trading outcomes

Forecast-based exposure rules did not establish better net performance than historical-volatility scaling, the Barroso–Santa-Clara benchmark (BSC). The following Lo-adjusted Sharpe ratios measure mean excess return relative to volatility with an adjustment for serial dependence. Accounts trade monthly and pay **10 basis points per dollar of traded notional**, or 0.10%.

| Volatility-targeting rule | RAW net Sharpe | RES net Sharpe |
|---|---:|---:|
| Historical volatility (BSC) | 0.3013 | −0.0384 |
| L1 forecasts | 0.1629 | −0.1487 |
| L1 + L2 forecasts | 0.1240 | −0.1524 |
| L1 + L2 + copula + transport | 0.1636 | −0.1210 |
| Frozen best feature model + filtered states | 0.1812 | −0.1450 |

The [strategy table](../results/strategy_results.csv) retains gross and net metrics, drawdowns, worst months and turnover; [paired Sharpe intervals](../results/sharpe_differences.csv) describe uncertainty relative to BSC. Turnover measures annual traded notional relative to net asset value. DM-transfer (Daniel–Moskowitz) and BDP-transfer (Bianchi–De Polis–Petrella) calibrate their baseline parameters on long French momentum history and apply them to these stock portfolios.

Break-even cost means equality of annual arithmetic net means with BSC, not equality of Sharpe ratios; a missing crossing is not zero cost. Deflated Sharpe ratios account for the recorded population of trading specifications and remain descriptive. Their population contains 56 distinct specifications from completed design-period strategy attempts. Rows in [research_attempts.csv](../results/research_attempts.csv) also include cost and sample variants of a rule.

## Data and portfolio comparisons

The momentum books were compared with published series before forecasting. Correlation measures co-movement of the academic long–short return series. The Barroso–Santa-Clara rows instead compare annualized Sharpe ratios.

| Check | Sample | Result | Target |
|---|---|---:|---:|
| RAW against JKP `ret_12_1`, monthly | 324 months, 1999–2025 | 0.975 | 0.90 |
| RAW against JKP `ret_12_1`, daily | 6,791 days, 1999–2025 | 0.973 | 0.85 |
| RAW deciles against French D10−D1, monthly | 332 months, 1999–2026 | 0.864 | 0.90 |
| RES against JKP `resff3_12_1`, monthly | 312 months, 2000–2025 | 0.799 | 0.85 |
| Barroso–Santa-Clara unscaled Sharpe, French data | 1,016 months, 1927–2011 | 0.54 | 0.53 published |
| Barroso–Santa-Clara scaled Sharpe, French data | 1,016 months, 1927–2011 | 1.00 | 0.97 published |
| Data-quality gates | Full curated history | 38 of 38 pass | All |

RAW decile correlation is 0.8644 against its 0.90 target. French uses New York Stock Exchange breakpoints over a broader universe, and the published French D10−D1 and JKP series themselves correlate at only 0.837. D10−D1 is the return of the highest momentum decile minus that of the lowest.

RES correlation is 0.799 over all available months (2000–2025), below both the 0.85 target and the original 0.80 explained-pass floor. Restricting to complete 36-month panel windows (2001–2025) gives 0.816. The restriction was adopted after the original failure was seen. It ensures calendar availability in the panel, not 36 nonmissing observations for every stock; the individual regression minimum remains 24. A later post-holdout implementation review found no error, but the remaining JKP gap is not fully explained. The original and restricted results are retained in separate tables.

## Limitations

This is an internally frozen historical holdout following full-sample data-quality review, not a prospective experiment or independently timestamped public preregistration. Inputs are final-vintage snapshots; publication lags are not modeled. Some capitalization repairs use later share counts, category classifications are current snapshots, and terminal returns are partly imputed. Those restrictions qualify historical availability even when a fixed-vintage leakage test passes.

Residual momentum depends on the chosen factor model. Shared cross-sectional features come from RAW rankings, which limits interpretation of each strategy's intrinsic sensitivity. A rank-cloud centroid is a mean in the embedding space and need not correspond to a valid joint-distribution barycenter. Statistical states have no assigned economic names. The earliest full and inner HMM fits contain only 47 and 21 monthly observations. Many stocks enrich one monthly snapshot without adding observations to the time series of market states.

The retained stationary solver loses relative accuracy when one state is nearly absorbing, so that the other state's long-run probability is tiny. Against priors from a numerically stable calculation, emission-only probabilities on training months differ by more than 10⁻⁶ in 37 of the 88 design fits, including inner and full fits for both state counts. This distorts the generated design-period H5b comparator; its table is not part of the released CSVs. The largest probability change at holdout origins is 3.3 × 10⁻¹⁵. Filtered probabilities do not use this stationary prior, and the released results remain unchanged. The historical solver is retained to preserve the study as run.

There are few independent crash episodes, and the forecast gains are concentrated in particular years. Daily target windows overlap; the monthly placebo tests do not establish calibration of daily Clark–West p-values. The pre-specified sensitivities remain separate from the fixed headline. Trading returns exclude collateral interest, market impact and stock-borrow charges. Forecast improvements do not establish profitable alpha.

The `size_supported` label means that the completed L1-plus-noise experiment passed its bias and rejection-rate rules for that series. The experiment tests persistent random predictors appended to L1; it does not calibrate the learned transport or HMM comparisons that carry the same label.

## Published tables and figures

The files below preserve the full-precision values and named benchmarks. In forecast tables, `mse_improvement` is benchmark loss minus model loss. `r2_oos` is the fractional reduction in squared error relative to the named benchmark; multiply by 100 for a percentage. Use `cw_holm_pvalue` for the primary decision. HMMF denotes filtered probabilities, HMME emission-only probabilities, and their trailing number gives the state count.

| Published table | Question and reading |
|---|---|
| [primary_hypothesis.csv](../results/primary_hypothesis.csv) | Do cross-sectional features improve L1 risk forecasts? The primary comparison of L1+L2 with L1. |
| [forecast_results.csv](../results/forecast_results.csv) | How do the principal forecast models compare in design and holdout? Each row names its benchmark; adjacent rows do not automatically define a tested comparison. |
| [market_state_contrast.csv](../results/market_state_contrast.csv) | Does the market block contribute more to raw than residual momentum? The primary contrast uses RAW_c and RES on a common eligible universe. Positive values are the hypothesized direction. |
| [strategy_results.csv](../results/strategy_results.csv) | Do forecast models improve net trading outcomes? Compare like samples and costs. Headline Sharpe is Lo-adjusted; annual turnover measures traded notional relative to NAV. |
| [sharpe_differences.csv](../results/sharpe_differences.csv) | How uncertain are Sharpe differences relative to historical-volatility scaling? Read the cost and benchmark columns alongside the interval. |
| [transport_comparison.csv](../results/transport_comparison.csv) | Does transport add beyond L1+L2 and six linear copula moments? This comparison does not establish value beyond every possible dependence model. |
| [quadratic_control.csv](../results/quadratic_control.csv) | Does transport add after squares and interactions of the copula moments? This is a secondary control, separate from the primary hypothesis. |
| [state_features.csv](../results/state_features.csv) | Do filtered states add to the design-selected feature prefix? RAW and RES use different prefixes. Within this secondary family, two states are the main specification and three are a check. |
| [state_persistence.csv](../results/state_persistence.csv) | Does filtering improve on emission-only probabilities? This non-nested comparison uses paired loss intervals and descriptive two-sided tests. |
| [baseline_forecasts.csv](../results/baseline_forecasts.csv) | How do established predictors perform across variance, return and tail targets? Target-specific benchmarks differ; tail results have few events and remain descriptive. |
| [placebo_audit.csv](../results/placebo_audit.csv) | Does adding persistent noise appear useful under the amended estimator? Read mean incremental R² and rejection rates by series and number of added predictors. |
| [robustness.csv](../results/robustness.csv) | How do pre-specified construction and data assumptions affect results? These are sensitivity comparisons, not replacements chosen for their favorable outcomes. |
| [cost_sensitivity.csv](../results/cost_sensitivity.csv) | What happens at alternative notional trading costs? These are position-ledger replays; flat costs omit market impact and stock borrowing. |
| [registered_forecasts_superseded.csv](../results/registered_forecasts_superseded.csv) | What did the original shared-penalty estimator report? Retained for transparency; these forecasts were superseded before holdout evaluation. |
| [registered_strategies_superseded.csv](../results/registered_strategies_superseded.csv) | What trading results accompanied that original estimator? Historical evidence, not another candidate selected using the holdout. |
| [registered_placebos_superseded.csv](../results/registered_placebos_superseded.csv) | How did the original estimator behave under added noise? This table preserves test rejection rates for 200 RAW replications at each block size; the amended test is a separate table. |

The following tables describe the inputs and construction. SIC means Standard Industrial Classification, the industry-code system used in eligibility checks. The score-driven filter's parameter ν controls tail thickness in its skew-t distribution.

| Published table | Question and reading |
|---|---|
| [data_checks.csv](../results/data_checks.csv) | Did the curated data pass every registered gate? One row per check, with its criterion and value. |
| [data_availability.csv](../results/data_availability.csv) | Which snapshot and vintage did each input come from? First and last observation, publication timing, download time, source endpoint and digest prefix. Endpoints exclude credentials. |
| [price_integrity_by_year.csv](../results/price_integrity_by_year.csv) | Are price rows complete and unique? Counts of invalid, unkeyed, misfiled and duplicate rows by year. |
| [security_mapping.csv](../results/security_mapping.csv) | How many provider rows map to a permanent security identifier? Totals and unmapped counts by source table and year. |
| [data_coverage_by_year.csv](../results/data_coverage_by_year.csv) | How many stocks were priced and eligible each year, how large were the universes, and how did securities leave? Exit counts by delisting class. |
| [universe_by_month.csv](../results/universe_by_month.csv) | How was each monthly 1,000-stock universe formed? Candidates, market-cap coverage before and after repair, residual eligibility and repaired members. |
| [sic_by_year.csv](../results/sic_by_year.csv) | How often were industry codes rolled back to their historical values? Coverage, rollbacks and unpaired change records by year. |
| [cap_coverage_by_year.csv](../results/cap_coverage_by_year.csv) | How complete were observed, usable and repaired market caps? Annual minima and repair counts. |
| [cap_repair_status.csv](../results/cap_repair_status.csv) | Which capitalization repairs were accepted? Stock-months by source and status, with the implied turnover used as a plausibility check. |
| [delisting_value.csv](../results/delisting_value.csv) | How much portfolio weight did each delisting class carry? Event counts and formation weight; imputed classes are a disclosed limitation. |
| [data_flags.csv](../results/data_flags.csv) | How many price rows tripped the diagnostic flags? Flags are diagnostics; no price was changed because of one. |
| [reconciliation.csv](../results/reconciliation.csv) | Do the books match published momentum series? Correlation, required value, the floor for an explained pass and the status. The two explained rows are discussed above. |
| [reconciliation_all_months.csv](../results/reconciliation_all_months.csv) | What is the RES correlation over every available month? 0.799, below the 0.80 floor. This was the original gate sample; the table marks it descriptive because the 2001 rule adopted afterwards replaced it. |
| [bsc_replication.csv](../results/bsc_replication.csv) | Does historical-volatility scaling reproduce its published Sharpe ratios on French data, 1927–2011? Gap and tolerance per series. |
| [momentum_book_summary.csv](../results/momentum_book_summary.csv) | What do the unscaled books look like? Annual mean, volatility, Sharpe ratio, skew, worst month, drawdown and turnover for each series and construction, 1999–2026. |
| [long_history_summary.csv](../results/long_history_summary.csv) | How do published JKP raw and residual momentum behave over 1953–2025? Context for the shorter study sample. |
| [bdp_recovery.csv](../results/bdp_recovery.csv) | Did the score-driven skew-t filter recover known parameters before its first real fit? Relative error in ν and correlations of the recovered scale and shape paths. |
| [research_attempts.csv](../results/research_attempts.csv) | How many experiment attempts were logged, and when? Counts by kind, sample period and status, distinct specifications, and attempts started before the freeze tag. None of the 511 holdout-period attempts started before it. |

| Figure | What it shows |
|---|---|
| [Momentum books](../figures/momentum_books.png) | Gross unscaled account histories, with RAW's worst months marked. These supply risk context, not forecast evidence. |
| [Feature redundancy](../figures/feature_redundancy.png) | Design-period relationships between established and added features. The descriptive comparison does not select or residualize forecasting inputs. |
| [State timeline](../figures/state_timeline.png) | Filtered probabilities and centroid labels using the fit available at each origin. Numbered states are statistical summaries. |
| [Forecast loss](../figures/forecast_loss.png) | Cumulative paired squared-loss differences against L1. The plot's common reference differs from some registered secondary benchmarks. |
| [Net equity](../figures/net_equity.png) | Accounts after the headline trading cost. Daily marks do not imply daily rebalancing. |
