"""Full-covariance, Hessian-form BW-IW-ELBO (CPU, float64)."""
import math
import torch
import torch.nn.functional as F


def _check_state(mu, cov):
    if mu.ndim != 1 or cov.shape != (mu.numel(), mu.numel()):
        raise ValueError("Expected a mean vector and a square full covariance")
    if any(t.device.type != "cpu" or t.dtype != torch.float64 for t in (mu, cov)):
        raise ValueError("This implementation uses CPU float64 tensors")
    if not (torch.isfinite(mu).all() and torch.isfinite(cov).all()
            and torch.allclose(cov, cov.T, atol=1e-12, rtol=1e-10)):
        raise ValueError("Mean/covariance must be finite, and covariance symmetric")


def _check_samples(mu, cov, eps):
    _check_state(mu, cov)
    if eps.ndim != 3 or eps.shape[-1] != mu.numel() or min(eps.shape) < 1:
        raise ValueError("eps must have shape (groups, K, dimension), with positive sizes")
    if eps.device.type != "cpu" or eps.dtype != torch.float64:
        raise ValueError("eps must be a CPU float64 tensor")


def draw_samples(groups, K, dimension, generator=None):
    """Draw independent standard normals with shape (groups, K, dimension).

    Each group is generated as a (dimension, K) array and transposed.
    Supply a CPU torch.Generator to control the random stream.
    """
    if min(groups, K, dimension) < 1:
        raise ValueError("groups, K and dimension must be positive")
    return torch.stack([
        torch.randn(dimension, K, dtype=torch.float64, generator=generator).T
        for _ in range(groups)
    ])


@torch.no_grad()
def logistic_estimate(X, y, mu, cov, eps, prior_variance=10., chunk_groups=5):
    """Optimized logistic a,S estimates; eps is (groups,K,d).

    The Gaussian prior is N(0, prior_variance I). Average contributions from
    all particles, aggregating logistic curvature before forming the Hessian.
    """
    _check_samples(mu, cov, eps)
    if not math.isfinite(prior_variance) or prior_variance <= 0 or chunk_groups < 1:
        raise ValueError("prior_variance and chunk_groups must be positive")
    if X.ndim != 2 or X.shape[1] != mu.numel() or y.shape != (len(X),):
        raise ValueError("Expected X with shape (observations,d), y with shape (observations,)")
    if any(t.device.type != "cpu" or t.dtype != torch.float64 for t in (X, y)):
        raise ValueError("X and y must be CPU float64 tensors")
    M, K, d = eps.shape
    L = torch.linalg.cholesky(cov)
    precision = torch.cholesky_inverse(L)
    mean = torch.zeros_like(mu)
    outer = torch.zeros_like(cov)
    curvature = torch.zeros_like(y)
    weight_sum = torch.zeros((), dtype=mu.dtype)
    elbo = iw = max_error = 0.
    for start in range(0, M, chunk_groups):
        e = eps[start:start+chunk_groups]
        B = len(e)
        z = mu + e @ L.T
        points = z.reshape(B*K, d)
        logits = X @ points.T
        ll = -F.binary_cross_entropy_with_logits(logits, y[:, None].expand_as(logits),
                                                  reduction='none').sum(0).reshape(B, K)
        lp = ll-z.square().sum(-1)/(2*prior_variance)
        lq = -.5*(d*math.log(2*math.pi)+e.square().sum(-1))-L.diag().log().sum()
        recovered = torch.linalg.solve_triangular(L, (z-mu).reshape(B*K, d).T,
                                                  upper=False).T.reshape(B, K, d)
        error = float((.5*(recovered.double().square().sum(-1)-e.double().square().sum(-1))).abs().max())
        max_error = max(max_error, error)
        if not math.isfinite(error) or error > .05:
            raise FloatingPointError(f'BW log-q round-trip error {error}')
        lw = lp-lq
        alpha = torch.softmax(lw, 1).reshape(-1)
        w = alpha.square()
        p = torch.sigmoid(logits)
        gp = (X.T @ (y[:, None]-p)).T-points/prior_variance
        h = gp+(points-mu)@precision
        mean += (w[:, None]*h).sum(0)
        outer += torch.einsum('b,bi,bj->ij', 2*w*(1-alpha), h, h)
        curvature += (p*(1-p))@w
        weight_sum += w.sum()
        elbo += float(lw.mean(1).sum())
        iw += float((torch.logsumexp(lw, 1)-math.log(K)).sum())
    eye = torch.eye(d, dtype=mu.dtype)
    S = (-X.T@(X*curvature[:, None])+weight_sum*(precision-eye/prior_variance)+outer)/(M*K)
    return mean/(M*K), (S+S.T)/2, dict(training_ELBO=elbo/M, training_IW_ELBO=iw/M,
                                 max_logq_error=max_error)


def autodiff_estimate(log_target, mu, cov, eps):
    """Reference estimator for a smooth scalar log_target(z), z of shape (d,).

    log_target may omit its normalizing constant. We differentiate it at
    each particle and average the contributions across groups and particles.
    """
    _check_samples(mu, cov, eps)
    mu, cov, eps = mu.detach(), cov.detach(), eps.detach()
    L = torch.linalg.cholesky(cov)
    precision = torch.cholesky_inverse(L)
    a, S = torch.zeros_like(mu), torch.zeros_like(cov)
    groups, K, d = eps.shape
    for e in eps:
        with torch.no_grad():
            z = mu + e @ L.T
            lp = torch.stack([log_target(point) for point in z])
            lq = -.5*(d*math.log(2*math.pi) + e.square().sum(-1)) - L.diag().log().sum()
            weights = torch.softmax(lp-lq, dim=0)
        for point, alpha in zip(z, weights):
            with torch.enable_grad():
                sample = point.detach().requires_grad_(True)
                gp = torch.autograd.grad(log_target(sample), sample)[0]
                hp = torch.autograd.functional.hessian(log_target, sample, vectorize=True)
            h = gp.detach() + precision @ (point-mu)
            a += alpha.square() * h
            S += alpha.square() * (hp.detach() + precision
                                   + 2*(1-alpha)*torch.outer(h, h))
    return a/(groups*K), (S+S.T)/(2*groups*K)


@torch.no_grad()
def update(mu, cov, a, S, step_size, lower=.1, upper=1.5):
    """BW ascent step with the original multiplicative covariance safeguard."""
    _check_state(mu, cov)
    if (not all(math.isfinite(x) for x in (step_size, lower, upper))
            or step_size <= 0 or not 0 < lower <= upper):
        raise ValueError("Require step_size>0 and 0<lower<=upper")
    if a.shape != mu.shape or S.shape != cov.shape:
        raise ValueError("a and S must match the mean and covariance shapes")
    if not (torch.isfinite(a).all() and torch.isfinite(S).all()):
        raise FloatingPointError("Nonfinite BW estimator")
    S = (S+S.T)/2
    H = torch.eye(len(mu), dtype=mu.dtype) + step_size*S
    vals, vecs = torch.linalg.eigh(H)
    clipped = bool((vals.min() < lower) or (vals.max() > upper))
    if clipped:
        H = vecs @ torch.diag(vals.clamp(lower, upper)) @ vecs.T
        H = (H+H.T)/2
    mu = mu + step_size*a
    cov = H @ cov @ H.T
    cov = (cov+cov.T)/2
    minimum = float(torch.linalg.eigvalsh(cov).min())
    if not (torch.isfinite(mu).all() and torch.isfinite(cov).all() and minimum > 0):
        raise FloatingPointError("Invalid parameters after BW update")
    return mu, cov, dict(H_clipped=int(clipped), min_covariance_eigenvalue=minimum)
