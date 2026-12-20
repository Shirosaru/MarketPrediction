# Model Mathematics and Fictional Examples

Every asset, holding, price and scenario in this document is invented for illustration. Nothing here represents a real portfolio or market quotation. The program can still fetch real market prices locally; outputs and journals are excluded from Git.

The definitions and selected algebraic properties below are formalized in [`ModelMath.lean`](../ModelMath.lean) using Lean 4 and Mathlib: positive prices imply return greater than -100%; the relative-return comparison is equivalent to a cross-product comparison for positive starting prices; the target is binary; each Brier error term is in $[0,1]$ for a valid probability and binary outcome; the feedback shrinkage stays in $[0,1]$; and the fictional stress arithmetic is exact. CI runs `lake build ModelMath` through the Lean GitHub Action. These proofs do not prove that the Python implementation matches every detail, that input data are correct, that logistic regression is calibrated, or that a strategy is profitable.

## Returns and Outcome

Let $P_{i,t}$ be an asset's completed daily close and $B_t$ be the benchmark's completed close. Only bars before the UTC evaluation date are used. For each lookback $k$ in $\{5,30\}$:

$$
r_{i,t,k}=\frac{P_{i,t}}{P_{i,t-k}}-1, \qquad
r_{B,t,k}=\frac{B_t}{B_{t-k}}-1.
$$

The feature vector is $x_t=(r_{i,t,5},r_{i,t,30},r_{B,t,5},r_{B,t,30})$. For horizon $h$, the target is:

$$
y_t=\mathbf{1}\!\left[\frac{P_{i,t+h}}{P_{i,t}}-1>\frac{B_{t+h}}{B_t}-1\right].
$$

An exact tie is zero; observations with missing endpoints are excluded. This target is relative performance, not whether the asset rose in dollars.

## Prediction and Validation

The model uses logistic regression with scikit-learn's default L2 regularization and $C=1$, without feature standardization:

$$
p_t=\frac{1}{1+\exp\!\left[-(\beta_0+\beta^T x_t)\right]}.
$$

The ordered labeled sample is split at index $\lfloor0.7N\rfloor$. With test-start date $T$, training dates satisfy $t+h<T$; test dates satisfy $t\geq T$. The model and the training-base-rate baseline are compared using Brier score, where lower is better:

$$
BS_{model}=\frac{1}{N_{test}}\sum_{t\in test}(p_t-y_t)^2, \qquad
BS_{base}=\frac{1}{N_{test}}\sum_{t\in test}(\bar y_{train}-y_t)^2.
$$

The original paper-only gate requires $BS_{model}<BS_{base}$; otherwise it abstains. One holdout and overlapping test windows do not establish calibration, independent sample size, or profitability.

## Learning from Past Outcomes

Only timely, matured forecasts matching the asset, horizon, and model version are considered; overlapping periods are excluded. The older feedback sample selects $w$ from $\{0,0.25,0.5,0.75,1\}$ to minimize:

$$
BS(w)=\frac{1}{N_{old}}\sum_{j\in old}\left(0.5+w(p_j-0.5)-y_j\right)^2.
$$

At least 10 older and 5 later non-overlapping outcomes are required. The selected weight must be positive and beat the constant $0.5$ Brier score on the later sample. If it does, $p_{adj}=0.5+w(p_{raw}-0.5)$; otherwise the system returns $p_{adj}=0.5$ and abstains. The original paper gate must also pass. This does not train Jev or guarantee an edge.

## Dummy Example

Suppose fictional Asset A rises from 10 units to 12 units while a fictional benchmark rises from 20 to 22 units. The asset return is 20%, the benchmark return is 10%, and the outperformance target is 1. These numbers are not market data.

For a hypothetical portfolio with weights $w_i$ and assumed asset returns $r_i$, its unrebalanced stress return before fees is $R=\sum_i w_i r_i$. For example, invented weights 60% and 40% with invented returns -20% and 0% give $R=-12\%$. This is not a maximum-loss guarantee.