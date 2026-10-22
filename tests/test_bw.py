"""Small deterministic checks of the estimator, safeguard, and evaluation."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import math
from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bw_iw_elbo import autodiff_estimate, draw_samples, logistic_estimate, update
from evaluation import evaluate

torch.set_num_threads(1)
DTYPE = torch.float64


class BWTests(unittest.TestCase):
    def setUp(self):
        self.mu = torch.tensor([.2, -.1, .3], dtype=DTYPE)
        self.cov = torch.tensor([[1.5, .4, .2], [.4, .9, -.1], [.2, -.1, 1.2]],
                                dtype=DTYPE)

    def assertClose(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=2e-11, atol=2e-11)

    def test_logistic_against_direct_log_weight_derivatives(self):
        """Differentiate log p-log q directly, including q's full covariance."""
        X = torch.tensor([[1, -.5, .2], [1, .8, -.3], [1, .4, 1.2],
                          [1, -1, -.7]], dtype=DTYPE)
        y = torch.tensor([0, 1, 1, 0], dtype=DTYPE)
        def log_target(z):
            return -F.binary_cross_entropy_with_logits(
                X @ z, y, reduction="sum") - z.square().sum()/20
        q = torch.distributions.MultivariateNormal(self.mu, self.cov)
        def log_weight(z):
            return log_target(z)-q.log_prob(z)
        for K in (1, 5):
            with self.subTest(K=K):
                eps = draw_samples(4, K, 3, torch.Generator().manual_seed(12))
                groups = self.mu + eps @ torch.linalg.cholesky(self.cov).T
                expected_a = torch.zeros_like(self.mu)
                expected_S = torch.zeros_like(self.cov)
                for group in groups:
                    alpha = torch.softmax(torch.stack(
                        [log_weight(z) for z in group]), 0)[0].detach()
                    z = group[0].detach().requires_grad_(True)
                    gradient = torch.autograd.grad(log_weight(z), z)[0]
                    hessian = torch.autograd.functional.hessian(log_weight, z)
                    expected_a += alpha.square()*gradient
                    expected_S += alpha.square()*(
                        hessian + 2*(1-alpha)*torch.outer(gradient, gradient))
                expected_a /= len(groups)
                expected_S /= len(groups)
                a, S = autodiff_estimate(log_target, self.mu, self.cov, eps)
                self.assertClose(a, expected_a)
                self.assertClose(S, expected_S)
                for chunk in (1, 3):
                    a, S, _ = logistic_estimate(
                        X, y, self.mu, self.cov, eps, chunk_groups=chunk)
                    self.assertClose(a, expected_a)
                    self.assertClose(S, expected_S)

    def test_k1_correlated_gaussian_exact_identity(self):
        precision = torch.tensor([[1.2, .2, -.1], [.2, 1.5, .3],
                                  [-.1, .3, .9]], dtype=DTYPE)
        target_mean = torch.tensor([-.3, .5, .1], dtype=DTYPE)
        def log_target(z):
            delta = z-target_mean
            return -.5*(delta @ precision @ delta)
        half = torch.tensor([[.5, -.8, .2], [.9, .3, -.7]], dtype=DTYPE)
        eps = torch.cat([half, -half])[:, None, :]
        a, S = autodiff_estimate(log_target, self.mu, self.cov, eps)
        self.assertClose(a, precision @ (target_mean-self.mu))
        self.assertClose(S, torch.linalg.inv(self.cov)-precision)

    def test_update_with_and_without_clipping(self):
        a = torch.tensor([.4, -.2, .1], dtype=DTYPE)
        for S, eta, clipped in (
            (torch.eye(3, dtype=DTYPE)*.1, .2, 0),
            (torch.tensor([[3, .4, 0], [.4, -6, .3], [0, .3, .1]],
                          dtype=DTYPE), .3, 1),
        ):
            with self.subTest(clipped=clipped):
                H = torch.eye(3, dtype=DTYPE)+eta*S
                values, vectors = torch.linalg.eigh(H)
                if clipped:
                    H = vectors @ torch.diag(values.clamp(.1, 1.5)) @ vectors.T
                mean, covariance, diagnostic = update(
                    self.mu, self.cov, a, S, eta)
                self.assertClose(mean, self.mu+eta*a)
                self.assertClose(covariance, H @ self.cov @ H.T)
                self.assertEqual(diagnostic["H_clipped"], clipped)
                self.assertGreater(diagnostic["min_covariance_eigenvalue"], 0)

    def test_evaluation_for_exact_gaussian_posterior(self):
        # Zero predictors leave the posterior equal to the normalized prior.
        X = torch.zeros(2, 3, dtype=DTYPE)
        y = torch.tensor([0, 1], dtype=DTYPE)
        mu, cov = torch.zeros(3, dtype=DTYPE), 10*torch.eye(3, dtype=DTYPE)
        state = torch.random.get_rng_state().clone()
        result = evaluate(X, y, mu, cov, K=5, samples=20, reference=(mu, cov))
        expected = -2*math.log(2)+1.5*math.log(2*math.pi*10)
        self.assertAlmostEqual(result["ELBO"], expected, places=12)
        self.assertAlmostEqual(result["IW_ELBO"], expected, places=12)
        self.assertAlmostEqual(result["nESS_percent"], 100., places=10)
        self.assertAlmostEqual(result["KL_Lap_q"], 0., places=12)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
