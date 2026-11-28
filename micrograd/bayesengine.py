import math
import random

from micrograd.engine import Value


def _softplus(x):
    """softplus(x) = log(1 + exp(x)); numerically stable for large |x|."""
    # For large positive x, log1p(exp(x)) overflows; for large negative x it underflows to 0.
    # Standard stable form:
    if x > 0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


def _sigmoid(x):
    """sigmoid(x) = 1 / (1 + exp(-x)); stable variant."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class BayesValue:
    """A scalar Bayesian parameter: Gaussian q(w) = N(mu, softplus(rho)^2).

    Holds its own gradients (grad_mu, grad_rho). Produces regular Value
    nodes via .sample() (reparameterization trick) and .kl_to_standard_normal()
    (closed-form KL against an N(0, 1) prior). The returned Values carry
    custom _backward hooks that route gradient straight into grad_mu / grad_rho,
    so BayesValue plays the role of an autograd leaf without being a Value itself.
    """

    def __init__(self, mu, rho):
        self.mu = float(mu)
        self.rho = float(rho)
        self.grad_mu = 0.0
        self.grad_rho = 0.0

    def sigma(self):
        """Current posterior std, as a plain float."""
        return _softplus(self.rho)

    def sample(self):
        """Draw one reparameterized sample w = mu + sigma * eps, returned as a Value.

        The returned Value has no graph children; its _backward accumulates
        gradients into self.grad_mu and self.grad_rho using
            dw/dmu  = 1
            dw/drho = sigmoid(rho) * eps
        """
        eps = random.gauss(0.0, 1.0)
        sigma = self.sigma()
        out = Value(self.mu + sigma * eps)
        bv = self

        def _backward():
            bv.grad_mu += out.grad * 1.0
            bv.grad_rho += out.grad * _sigmoid(bv.rho) * eps

        out._backward = _backward
        return out

    def kl_to_standard_normal(self):
        """Closed-form KL(N(mu, sigma^2) || N(0, 1)), returned as a Value.

            KL = 0.5 * (mu^2 + sigma^2 - 1) - log(sigma)

        The returned Value has no graph children; its _backward accumulates
        gradients into self.grad_mu and self.grad_rho using
            dKL/dmu  = mu
            dKL/drho = (sigma - 1/sigma) * sigmoid(rho)
        """
        sigma = self.sigma()
        kl_data = 0.5 * (self.mu * self.mu + sigma * sigma - 1.0) - math.log(sigma)
        out = Value(kl_data)
        bv = self

        def _backward():
            bv.grad_mu += out.grad * bv.mu
            bv.grad_rho += out.grad * (sigma - 1.0 / sigma) * _sigmoid(bv.rho)

        out._backward = _backward
        return out

    def zero_grad(self):
        self.grad_mu = 0.0
        self.grad_rho = 0.0

    def __repr__(self):
        return f"BayesValue(mu={self.mu:.4f}, rho={self.rho:.4f}, sigma={self.sigma():.4f})"
