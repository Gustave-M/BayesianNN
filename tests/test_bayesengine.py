import math
import random

import pytest

from micrograd.bayesengine import BayesValue
from micrograd.engine import Value


def _softplus(x):
    if x > 0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


def _sigmoid(x):
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def test_sample_returns_value_with_correct_data():
    """sample() must return a Value whose .data matches mu + softplus(rho)*eps.

    This verifies the reparameterization formula is applied correctly and that
    the returned object is a proper Value node.
    """
    mu, rho = 1.5, -2.0
    # Determine what eps sample() will draw
    random.seed(0)
    eps = random.gauss(0.0, 1.0)
    # Re-seed so BayesValue.sample() draws the same eps
    random.seed(0)
    bv = BayesValue(mu=mu, rho=rho)
    w = bv.sample()
    assert isinstance(w, Value)
    assert w.data == pytest.approx(mu + _softplus(rho) * eps)


def test_sample_backward_routes_gradients():
    """w.backward() after sample() must accumulate dw/dmu and dw/drho into bv.

    This confirms the custom _backward hook correctly routes gradient through
    the reparameterization trick: dw/dmu=1, dw/drho=sigmoid(rho)*eps.
    """
    mu, rho = 1.5, -2.0
    # Recover the eps that sample() will use
    random.seed(0)
    eps = random.gauss(0.0, 1.0)
    random.seed(0)
    bv = BayesValue(mu=mu, rho=rho)
    w = bv.sample()
    w.backward()
    assert bv.grad_mu == pytest.approx(1.0)
    assert bv.grad_rho == pytest.approx(_sigmoid(rho) * eps)


def test_sample_leaves_bayesvalue_not_a_graph_child():
    """The Value returned by sample() must have no graph children (_prev == set()).

    BayesValue acts as a leaf in the autograd graph; gradient is routed via the
    custom _backward hook rather than through graph edges.
    """
    bv = BayesValue(mu=0.0, rho=0.0)
    w = bv.sample()
    assert w._prev == set()


def test_kl_zero_when_posterior_matches_prior():
    """KL(N(0, 1) || N(0, 1)) must equal exactly 0.

    When mu=0 and sigma=1 the posterior equals the prior; KL must vanish.
    rho = log(e-1) is the unique value where softplus(rho) == 1.
    """
    rho = math.log(math.e - 1.0)
    bv = BayesValue(mu=0.0, rho=rho)
    kl = bv.kl_to_standard_normal()
    assert kl.data == pytest.approx(0.0, abs=1e-12)


def test_kl_backward_gradients():
    """kl.backward() must write dKL/dmu and dKL/drho into bv.grad_mu / bv.grad_rho.

    Verifies the closed-form gradient formulas:
        dKL/dmu  = mu
        dKL/drho = (sigma - 1/sigma) * sigmoid(rho)
    """
    mu, rho = 0.7, -0.5
    bv = BayesValue(mu=mu, rho=rho)
    kl = bv.kl_to_standard_normal()
    kl.backward()
    sigma = _softplus(rho)
    expected_grad_mu = mu
    expected_grad_rho = (sigma - 1.0 / sigma) * _sigmoid(rho)
    assert bv.grad_mu == pytest.approx(expected_grad_mu)
    assert bv.grad_rho == pytest.approx(expected_grad_rho)


def test_zero_grad_resets_both():
    """zero_grad() must reset grad_mu and grad_rho to exactly 0.0.

    Required before each optimiser step to prevent gradient accumulation
    across training iterations.
    """
    bv = BayesValue(mu=1.0, rho=0.0)
    bv.grad_mu = 3.14
    bv.grad_rho = -2.71
    bv.zero_grad()
    assert bv.grad_mu == 0.0
    assert bv.grad_rho == 0.0


def test_gradients_accumulate_across_multiple_backwards():
    """Each sample().backward() call adds +1 to grad_mu, confirming += semantics.

    Mirrors micrograd's convention that .grad accumulates rather than
    overwrites, which is required for correct mini-batch gradient summation.
    """
    bv = BayesValue(mu=1.0, rho=0.0)
    w1 = bv.sample()
    w1.backward()
    bv.sample().backward()
    assert bv.grad_mu == pytest.approx(2.0)


def test_empirical_moments_match_mu_and_sigma():
    """N=20000 samples must yield mean and std close to mu and softplus(rho).

    A statistical sanity check: the reparameterization trick must produce a
    distribution with the correct first two moments.
    """
    random.seed(42)
    mu, rho = 0.3, 0.5
    sigma = _softplus(rho)
    n = 20000
    bv = BayesValue(mu=mu, rho=rho)
    samples = [bv.sample().data for _ in range(n)]
    empirical_mean = sum(samples) / n
    empirical_var = sum((x - empirical_mean) ** 2 for x in samples) / n
    empirical_std = math.sqrt(empirical_var)
    # Mean tolerance: 4 * sigma / sqrt(N)  (four-sigma band)
    mean_tol = 4.0 * sigma / math.sqrt(n)
    assert abs(empirical_mean - mu) < mean_tol
    # Std tolerance: within 5% of sigma
    assert abs(empirical_std - sigma) / sigma < 0.05


def test_repr_contains_mu_rho_sigma():
    """repr(bv) must contain 'BayesValue' and the formatted mu, rho, sigma values.

    A light smoke test ensuring the string representation is informative and
    correctly reflects the current parameter state.
    """
    mu, rho = 1.5, -2.0
    bv = BayesValue(mu=mu, rho=rho)
    r = repr(bv)
    assert "BayesValue" in r
    assert f"{mu:.4f}" in r
    assert f"{rho:.4f}" in r
    assert f"{_softplus(rho):.4f}" in r
