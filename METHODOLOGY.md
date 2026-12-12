# Representing the stock cross-section

Each month supplies a distribution of stocks as well as a history of portfolio returns. The study describes that distribution through its shape, dependence and changing ranks, then asks whether those descriptions help forecast momentum risk. A momentum portfolio buys recent winners and sells recent losers; its risk here is the variation in its returns over the next 21 trading days.

The representations draw on statistical mechanics, distribution geometry and time-series models. Mathematical identities expose quantities that repeat the same information. [Research design](docs/research_design.md) explains how the remaining features were tested, and the [results guide](docs/results_guide.md) gives the findings and limits.

## Portfolios and the risk target

The monthly universe contains the 1,000 largest eligible US common stocks by market capitalization, the market value of their outstanding shares. Eligibility requires a price of at least USD 5, at least 230 daily returns in the preceding 252 trading days and a complete momentum formation history. Permanent identifiers connect securities across ticker changes and corporate actions. Current delisted status and exchange do not determine historical membership.

Let $m$ index formation months, $d$ index trading days and $r_{i,d}$ be stock $i$'s daily total return, including distributions to shareholders. RAW ranks stocks by compounded returns over months $m-11,\ldots,m-1$, skipping month $m$. RES ranks the part of those returns left after a regression on common market, size and value factors. It fits an intercept and the monthly Fama–French three factors to excess stock returns over $m-35,\ldots,m$, requiring at least 24 complete observations. Excess returns subtract the risk-free rate. The RES score is the mean divided by the sample standard deviation of the regression residuals over $m-11,\ldots,m-1$; all eleven score months must exist. RAW_c uses RAW rankings on the RES-eligible stocks so the two signals can be compared on the same universe.

The primary portfolios buy the top third and sell the bottom third. Each side initially has unit weight. Within each side, weights are proportional to capitalization capped at the full universe's 80th percentile. Academic series used for comparison with published factors compound the two sides separately. Forecasts and trading results instead use a signed-position account, where purchases are positive positions and short sales are negative positions.

A forecast made after trading day $t$ executes at the close of $t+1$. Existing positions earn that day's return before the account rebalances. Write $x_{i,d}$ for a signed dollar position after that day's trading and $NAV_d$ for net asset value, the account's equity. The daily account return $P_d$ and forecast target $y_t$ are

$$
P_d=\frac{\sum_i x_{i,d-1}r_{i,d}}{NAV_{d-1}},\qquad
y_t=\log\!\left(\sum_{d=t+2}^{t+22}P_d^2\right).
$$

The sum of squared returns measures realized variance; its logarithm is the primary forecasting target. Positions drift with stock returns. When a stock leaves trading, its terminal proceeds move to cash until the next rebalance. The excess-return account convention excludes collateral interest.

At each rebalance, the cost fraction is $c\sum_i|x_i^{new}-x_i^{pretrade}|/NAV$, where $c$ is cost per dollar traded and the two position vectors are the target and drifted positions. The headline $c$ is 10 basis points, or 0.10%. This ledger charges formation and scaling trades together so offsetting trades are charged once. Volatility targeting adjusts exposure to a 12% annual risk target and caps the portfolio multiplier at two, giving gross exposure of four times NAV. The historical-volatility benchmark uses 126 daily squared account returns; model-based rules substitute the forecast variance.

## Common exposure and residual dependence

Stocks can move together because they share market exposure or because their residual returns covary. Write the vector of stock returns as $\mathbf r=B\mathbf f+\boldsymbol\varepsilon$, where $\mathbf f$ contains common factors, $B$ contains their stock loadings and $\boldsymbol\varepsilon$ contains residual returns. For signed portfolio weights $\mathbf a$, conditional orthogonality between factors and residuals gives

$$
\operatorname{Var}_t(\mathbf a^\top\mathbf r)
=\mathbf a^\top B\Sigma_{f,t}B^\top\mathbf a
+\mathbf a^\top\Sigma_{\varepsilon,t}\mathbf a.
$$

Here $\operatorname{Var}_t$ is variance conditional on information at $t$, and the two $\Sigma$ matrices are conditional factor and residual covariances. This motivates the RAW–RES comparison: sorting residual returns can change factor exposure, but does not force $\mathbf a^\top B=0$. The portfolio definitions follow [Daniel and Moskowitz](https://www.nber.org/papers/w20439) and [Blitz, Huij and Martens](https://repub.eur.nl/pub/22252/ResidualMomentum-2011.pdf).

## From shape to rank clouds

The feature groups add increasingly detailed descriptions. A feature is a numerical input to the forecast; the names below also identify rows in the released tables. Quantiles are cutoffs at specified fractions of the ordered observations.

| Group | What it measures and why it enters |
|---|---|
| HAR / L1-own | The account's log realized variance over 5, 21 and 126 days. This heterogeneous autoregressive benchmark combines short and longer risk histories. |
| L1 | HAR plus established predictors: historical risk of current holdings, market sensitivity, market volatility and trend, return dispersion, the momentum gap, comomentum, illiquidity and a score-driven scale–shape predictor. The momentum gap measures the spread in formation returns; comomentum measures residual dependence among past losers. |
| L2 | Nine features describing shape, dependence and rank dynamics. Bowley skewness measures asymmetry and Moors kurtosis measures tail spread using quantiles of momentum and one-month returns. The other features measure correlations within winners and losers and between the two groups, persistence of momentum ranks, and the association of past ranks with subsequent stock returns. |
| CM | Six pairwise Spearman correlations, which measure association between ranks of the four cloud coordinates. They provide a simpler dependence benchmark for transport. |
| Q | The six squared CM features and their fifteen pairwise products. These allow a secondary comparison with nonlinear combinations of pairwise dependence. |
| OT | Four distances from the monthly cloud embedding to centroids fitted on training months. They describe the cloud's position in the distribution geometry. |
| HMMF / HMME | Filtered and emission-only hidden-state probabilities. Their comparison tests the value of persistence beyond the current month's observation. |

L2 correlations use complete, positive-variance stock returns over a common 126-day window. Comomentum uses 52 weeks of returns after removing the three common factors. Shared cross-sectional features use RAW rankings; own-risk features differ by target portfolio.

Each stock becomes a point with four coordinates: momentum, its current one-month return, its market beta and its return standard deviation. Beta measures sensitivity to the market; beta and standard deviation use 126 daily returns. Each coordinate becomes its rank divided by $N+1$, where $N$ is the number of complete stocks in that month's cloud. Average ranks handle ties. The resulting empirical copula represents how the coordinates depend on one another after replacing their marginal scales with ranks.

Sliced Wasserstein distance compares clouds by projecting them onto many lines and comparing the ordered projected values. The implementation uses $L=128$ fixed unit directions $\theta_\ell$ and $G=101$ equally spaced quantile levels $p_g=(g-1)/(G-1)$. If $Q_{m,\ell}(p)$ is the projected quantile of month $m$ in direction $\ell$, its distance to month $m'$ is approximated by

$$
SW_2(m,m')=\sqrt{\frac{1}{LG}\sum_{\ell=1}^{L}\sum_{g=1}^{G}
\left[Q_{m,\ell}(p_g)-Q_{m',\ell}(p_g)\right]^2}.
$$

Flattening the projected quantiles and dividing by $\sqrt{LG}$ gives an embedding whose Euclidean distances equal this fixed-grid distance. K-means clusters the training embeddings into four centroids. Distances to those centroids become the OT features. Centroids are fitted again within each inner training split; later observations cannot move them.

## Hidden states and persistence

A Gaussian hidden Markov model (HMM) describes monthly observations as draws from unobserved states with different normal distributions. A transition matrix gives the probability of moving from one state to another. This lets the model describe persistence as well as the distribution of the current observation.

For each portfolio, principal component analysis compresses standardized and clipped L1+L2 features into three components. PCA chooses directions that explain training-sample variation. The HMM uses diagonal emission covariances, ten seeded initializations and two states; three states form a secondary specification. State order follows the mean of the first component. Every learned transformation is fitted on its own training sample.

Filtered probabilities combine the current observation with state probabilities carried forward from earlier months. Emission-only probabilities combine the current observation with estimated long-run state probabilities. The implementation obtains these stationary priors by least squares, clips negative estimates to zero and normalizes the result. Both calculations use the same fitted emissions, so the comparison tests the contribution of transition history. The [results guide](docs/results_guide.md#limitations) describes the numerical limitation of this estimate. A forward recursion computes filtered probabilities without using later observations; smoothed probabilities, which use future observations, do not enter forecasts.

## Identities that expose repeated information

These identities distinguish a new representation from a different expression of the same quantity. The [L1/L2 identity tests](tests/test_l2_identities.py) and [rank-weighted portfolio tests](tests/test_copula_identities.py) enforce their stated domains. Throughout this section, $N$ is the number of stocks and $T$ is the number of daily observations. Variances and covariances use population divisors $N$ or $T$, according to the dimension being averaged.

| Identity | Definitions, domain and implication |
|---|---|
| $S=H((1+M)/2)$ | $M$ is the mean of nonzero return signs, or breadth; $S$ is their entropy. Binary entropy is $H(p)=-p\log p-(1-p)\log(1-p)$, with $0\log0=0$. Entropy adds no information beyond breadth. For distinct observations, signs relative to the median balance exactly; an observation equal to the median is excluded. |
| $\overline D=(N-1)(\bar V-\bar C)/N+\operatorname{Var}_i(\bar r_i)$ | On a complete $T\times N$ return panel, $\overline D$ is mean daily cross-sectional variance, $\bar V$ is mean stock variance, $\bar C$ is mean off-diagonal covariance and $\bar r_i$ is stock $i$'s time-average return. Window dispersion is determined by these components. |
| $\bar\rho=(N\operatorname{Var}_d(\bar z_d)-1)/(N-1)$ | Standardize each nonconstant stock return over the same $T$ dates to obtain $z_{i,d}$; $\bar z_d$ is the mean across stocks. For $N\ge2$, mean pairwise correlation $\bar\rho$ is determined by the variance of this mean. For winner and loser sets $W,L$, mean cross-correlation is $\operatorname{Cov}_d(\bar z_{W,d},\bar z_{L,d})$. |
| $\sum_i\kappa(q_i-\bar q)v_i=N\kappa\operatorname{Cov}_i(q_i,v_i)$ | $q_i$ is a signal rank, $\bar q$ its mean, $\kappa$ an arbitrary weight scale and $v_i$ a raw return or beta. On finite complete observations with average ranks for ties, a rank-weighted return or beta equals this covariance expression. |
| $C_{label}-W_2^2=2(\overline{\xi\eta}_{sorted}-\overline{\xi\eta})$ | For equally weighted paired observations $\xi_i,\eta_i$, $C_{label}$ is their mean squared difference. One-dimensional squared Wasserstein distance $W_2^2$ instead pairs the sorted values. The bars denote mean products under those two pairings. Ties are allowed. For standardized ranks without ties, the gap is $2(1-\rho_S)$, where $\rho_S$ is Spearman correlation. |

The dispersion identity describes a window average. The rank-weighted identity describes those specific weights, rather than the implemented tercile weights. The one-dimensional transport-gap identity does not reduce the four-dimensional monthly cloud comparison to a single correlation. Shape statistics remain quantile-based proxies; they are not entropy estimates.

The identities are established mathematics, not claims of new theorems. Their role here is to avoid counting algebraic restatements as additional information. Statistical-mechanics analogies motivate the chosen representations without identifying a physical or economic mechanism. See [references](docs/data_and_references.md), [test design](docs/research_design.md) and [empirical findings](docs/results_guide.md).
