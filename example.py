"""Fit a correlated Gaussian using the general BW-IW-ELBO estimator."""
import torch

from bw_iw_elbo import autodiff_estimate, draw_samples, update


def main():
    torch.set_num_threads(1)
    dtype = torch.float64
    target_mean = torch.tensor([.5, -.5], dtype=dtype)
    target_cov = torch.tensor([[1., .7], [.7, 1.5]], dtype=dtype)
    precision = torch.linalg.inv(target_cov)

    def log_target(z):
        delta = z-target_mean
        return -.5*(delta @ precision @ delta)

    mean = torch.zeros(2, dtype=dtype)
    covariance = torch.eye(2, dtype=dtype)
    generator = torch.Generator().manual_seed(0)
    groups, K, step_size, updates = 16, 5, 1., 500
    clipped_updates = 0
    for _ in range(updates):
        eps = draw_samples(groups, K, len(mean), generator)
        a, S = autodiff_estimate(log_target, mean, covariance, eps)
        mean, covariance, diagnostic = update(mean, covariance, a, S, step_size)
        clipped_updates += diagnostic['H_clipped']

    q = torch.distributions.MultivariateNormal(mean, covariance)
    p = torch.distributions.MultivariateNormal(target_mean, target_cov)
    print(f'K={K}, groups={groups}, updates={updates}, step size={step_size:g}')
    print('Target mean:', target_mean)
    print('Fitted mean:', mean)
    print('Target covariance:\n', target_cov)
    print('Fitted covariance:\n', covariance)
    print(f'Exact Gaussian KL(q || p): {float(torch.distributions.kl_divergence(q, p)):.3e}')
    print(f'Updates using the covariance safeguard: {clipped_updates}')


if __name__ == '__main__':
    main()
