# BW-IW-ELBO

Core implementation of full-covariance Gaussian variational inference using
the Bures-Wasserstein geometry and an importance-weighted ELBO. The package
provides the Hessian-form algorithm, an optimized logistic-regression
estimator, and a small correlated-Gaussian example. Its scope is the core
method and an illustrative example; paper-specific experimental pipelines
and benchmark reproduction are outside this release.

## Quick start

Tested with Python 3.12 and PyTorch 2.7.0. All inputs use CPU `torch.float64`.

```bash
python -m pip install -r requirements.txt
python example.py
python -m unittest discover -s tests -v
```

The example learns both the mean and full covariance of a correlated Gaussian
from an identity covariance. It prints the fitted parameters and exact
Gaussian KL divergence. It uses a fixed random seed and creates no files.

## Core functions

All functions are in `bw_iw_elbo.py`.

| Function | Purpose and return value |
| --- | --- |
| `draw_samples(groups, K, dimension, generator=None)` | Standard-normal base draws with shape `(groups, K, dimension)`. |
| `autodiff_estimate(log_target, mu, cov, eps)` | General Hessian-form estimator; returns `a, S`. |
| `logistic_estimate(X, y, mu, cov, eps, prior_variance=10., chunk_groups=5)` | Optimized logistic estimator; returns `a, S, diagnostics`. |
| `update(mu, cov, a, S, step_size, lower=.1, upper=1.5)` | Full-covariance BW step; returns the new mean, covariance, and diagnostics. |

For a general smooth target, `log_target(z)` accepts one vector of shape `(d,)`
and returns a differentiable scalar log density. Its normalizing constant
may be omitted. The example shows how to combine sampling, estimation, and
updates in a short loop.

For logistic regression, supply a design matrix `X` of shape `(N, d)` and a
binary response vector `y` of shape `(N,)`. Add an intercept column to `X` if
desired. The prior is `N(0, prior_variance * I)` on all coefficients. The
optimized function batches log densities and scores and aggregates analytic
curvature contributions before constructing the weighted Hessian matrix.
The general estimator obtains each first-sample Hessian by automatic
differentiation. Both implement the same Hessian-form estimator.

## Numerical conventions

- The Gaussian covariance is full and positive definite. Cholesky
  decomposition is used for sampling; off-diagonal entries are unrestricted.
- Each group contains `K` importance samples. The estimator uses the first
  sample's squared normalized weight and averages across groups, with no
  additional factor of `K`. Step sizes must follow this convention.
- The ascent update is `mu_new = mu + step_size * a` and
  `cov_new = H @ cov @ H.T`, where `H = I + step_size * S`. The safeguard
  clips eigenvalues of `H` to `[0.1, 1.5]`. These are update-factor bounds,
  not bounds on covariance eigenvalues or a convergence guarantee.
- Logistic training-objective diagnostics omit the Gaussian prior's additive
  normalizing constant. Step sizes and sampling budgets are chosen for the
  target problem.

The tests compare the optimized and general estimators with direct
log-weight derivatives, check a correlated-Gaussian identity, and verify
the covariance update with and without clipping.
