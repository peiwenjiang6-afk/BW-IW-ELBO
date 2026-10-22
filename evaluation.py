"""Independent terminal evaluation for Bayesian logistic regression."""
import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def laplace_reference(X, y, prior_variance=10., tolerance=1e-10, max_iter=100):
    """Newton MAP and inverse-Hessian covariance, matching the Census reference."""
    d = X.shape[1]
    mean = torch.zeros(d, dtype=torch.float64)
    eye = torch.eye(d, dtype=torch.float64)
    for _ in range(max_iter):
        p = torch.sigmoid(X @ mean)
        gradient = X.T @ (y-p) - mean/prior_variance
        precision = X.T @ ((p*(1-p))[:, None]*X) + eye/prior_variance
        change = torch.linalg.solve(precision, gradient)
        mean += change
        if float(change.abs().max()) < tolerance:
            break
    else:
        raise RuntimeError("Laplace reference did not converge")
    p = torch.sigmoid(X @ mean)
    precision = X.T @ ((p*(1-p))[:, None]*X) + eye/prior_variance
    cov = torch.cholesky_inverse(torch.linalg.cholesky(precision))
    return mean, (cov+cov.T)/2


@torch.no_grad()
def evaluate(X, y, mu, cov, K=5, samples=10000, seed=940001,
             prior_variance=10., reference=None):
    """ELBO, IW-ELBO, nESS, and optionally KL(p_Lap||q).

    A local evaluation generator leaves training randomness unchanged.
    The Gaussian prior normalizing constant is omitted from both objectives.
    """
    if K < 1 or samples < 2*K or samples % K:
        raise ValueError("samples must be a multiple of K and at least 2K")
    d = len(mu)
    L = torch.linalg.cholesky(cov)
    generator = torch.Generator().manual_seed(seed)
    eps = torch.randn(samples, d, dtype=torch.float64, generator=generator)
    log_weights = []
    for start in range(0, samples, 100):
        e = eps[start:start+100]
        z = mu + e @ L.T
        recovered = torch.linalg.solve_triangular(L, (z-mu).T, upper=False).T
        error = float((.5*(recovered.square().sum(-1)-e.square().sum(-1))).abs().max())
        if not math.isfinite(error) or error > .05:
            raise FloatingPointError("Inaccurate Gaussian density evaluation")
        logits = X @ z.T
        ll = -F.binary_cross_entropy_with_logits(
            logits, y[:, None].expand_as(logits), reduction="none").sum(0)
        lp = ll-z.square().sum(-1)/(2*prior_variance)
        lq = -.5*(e.square().sum(-1)+d*math.log(2*math.pi))-L.diag().log().sum()
        log_weights.append(lp-lq)
    lw = torch.cat(log_weights)
    if not torch.isfinite(lw).all():
        raise FloatingPointError("Nonfinite evaluation weights")
    iw = torch.logsumexp(lw.reshape(-1, K), 1)-math.log(K)
    ess = torch.exp(2*torch.logsumexp(lw, 0)-torch.logsumexp(2*lw, 0))
    result = dict(ELBO=float(lw.mean()), IW_ELBO=float(iw.mean()),
                  IW_MCSE=float(iw.std(unbiased=True)/math.sqrt(len(iw))),
                  nESS_percent=float(100*ess/samples))
    if reference is not None:
        lap_mean, lap_cov = reference
        Lp = torch.linalg.cholesky((lap_cov+lap_cov.T)/2)
        A = torch.linalg.solve_triangular(L, Lp, upper=False)
        v = torch.linalg.solve_triangular(L, (mu-lap_mean)[:, None], upper=False)
        kl = .5*(A.square().sum()+v.square().sum()-d
                 +2*L.diag().log().sum()-2*Lp.diag().log().sum())
        result["KL_Lap_q"] = float(kl)
    return result
