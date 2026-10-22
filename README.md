# BW-IW-ELBO

Full-covariance Gaussian variational inference using the Bures–Wasserstein
geometry and an importance-weighted ELBO.

This repository contains the Hessian-form BW-IW-ELBO method, a general
automatic-differentiation implementation, and an optimized implementation for
Bayesian logistic regression. It includes a synthetic example and a Census
runner. It does not include the comparison algorithms or reproduce every
figure and comparison in the paper.

## Install and run

Tested with Python 3.12 on CPU, using float64 and one numerical-library thread.

```bash
python -m pip install -r requirements.txt
python run.py
python -m unittest discover -s tests -v
```

The example fits a three-dimensional logistic model and saves its terminal
Gaussian, training history, and independently evaluated metrics in `results/demo`.
Use a fresh `--output` directory for each run. Existing outputs are not overwritten.
The example is a short demonstration, not the full Section 4.2 convergence study.

## Implementation

- `bw_iw_elbo.py`: general and logistic gradient estimators, sampling, BW update.
- `census_data.py`: the fixed Census feature selections and standardization.
- `evaluation.py`: ELBO, IW-ELBO, nESS, and the Laplace-reference KL diagnostic.
- `run.py`: synthetic and Census experiments.

The covariance is unrestricted and full. Each Monte Carlo group contains `K`
samples; the estimator uses the distinguished first sample and averages over
groups, **without an additional factor of K**, matching the numerical
step-size convention used in the experiments. The update is
`mean += step_size * a` and `covariance = H @ covariance @ H.T`, where
`H = I + step_size * S` has eigenvalues clipped to `[0.1, 1.5]`.

The optimized logistic implementation combines sample-weighted analytic
Hessian contributions before forming the dense matrix. It retains the
Hessian-form estimator; it does not use the Stein-identity estimator.
Equivalent arithmetic rearrangements can change rounding and stochastic
trajectories, so exact reproduction across backends is not guaranteed.

For another smooth target, pass a differentiable scalar `log_target(z)` to
`autodiff_estimate`, then pass its `a, S` outputs to `update`.

## Census

Supply the **prepared, headerless** files `X.csv`, `X_validation.csv`,
`X_test.csv`, `y.csv`, `y_validation.csv`, and `y_test.csv`. Predictor files
have 104 columns, including an intercept. These files are not distributed
here; this loader does not prepare the raw UCI records.

The original split sizes are 24,129, 6,032, and 15,060 observations. Splits
are concatenated in that order to define one posterior-inference problem.
This is not a held-out prediction experiment. The intercept remains unscaled.
Other selected predictors are standardized using all combined observations.
The design is rounded to float32 and converted to float64 before inference.

The saved one-based feature positions are:

- `d=9`: `(1,32,4,31,2,7,5,63,55)`, retaining the original screening result.
- `d=96`: all columns except `(10,16,32,41,53,58,64,65)`, retaining the original
  rank-revealing QR result.

The runner verifies the resulting design hash against the paper's prepared
design. It does not silently fit a different dataset.

```bash
python run.py --dataset census --data-dir data/census --dimension 9 \
  --seeds 0 1 2 3 4 5 6 7 8 9 --output results/census_d9

python run.py --dataset census --data-dir data/census --dimension 96 \
  --seeds 0 1 2 3 4 5 6 7 8 9 --output results/census_d96
```

Both commands use 1,000 updates, step size `0.001`, 100 groups with `K=5`,
prior `N(0,10I)`, and initialization `N(0,5I)`. The terminal iterate is
retained. Evaluation uses 10,000 independent draws with seed `940001 + seed`.
nESS uses the full evaluation pool. ELBO/IW-ELBO omit the common Gaussian
prior normalizing constant. `KL_Lap_q` means `KL(p_Lap || q)`; the Laplace
approximation is a reference, not the exact posterior.

`comparison_settings.json` records the Census comparison settings for context.
Baseline implementations are not included; their published papers alone do
not specify all details needed to reproduce the comparisons.
