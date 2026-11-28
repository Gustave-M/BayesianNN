import math
import random

import pytest

from micrograd.bayesnn import BayesMLP
from micrograd.engine import Value
from micrograd.losses import bce_with_logits, elbo


def test_bce_at_zero_logit_half_target_equals_log2():
    """bce_with_logits(0, 0.5) == log(2): softplus(0)=log2 and the (1-y)*z term is 0."""
    result = bce_with_logits(Value(0.0), 0.5)
    assert result.data == pytest.approx(math.log(2.0), abs=1e-12)


def test_bce_returns_value():
    """bce_with_logits always returns a Value regardless of (z, y) pair."""
    assert isinstance(bce_with_logits(Value(0.0), 1.0), Value)
    assert isinstance(bce_with_logits(Value(2.5), 0.0), Value)
    assert isinstance(bce_with_logits(Value(-1.0), 0.3), Value)


def test_bce_gradient_equals_sigmoid_minus_y():
    """Analytic gradient of BCE w.r.t. z equals sigmoid(z) - y at several points."""
    cases = [(0.0, 1.0), (1.5, 0.0), (-2.3, 1.0), (0.7, 0.3)]
    for zv, yv in cases:
        z = Value(zv)
        loss = bce_with_logits(z, yv)
        loss.backward()
        sigmoid_zv = 1.0 / (1.0 + math.exp(-zv))
        expected = sigmoid_zv - yv
        assert z.grad == pytest.approx(expected, abs=1e-10), (
            f"failed at z={zv}, y={yv}: got {z.grad}, expected {expected}"
        )


def test_bce_hard_label_1_minimum_at_large_positive_logit():
    """With y=1, loss is monotonically decreasing: logit 10 < 0 < -5."""
    l_pos = bce_with_logits(Value(10.0), 1.0).data
    l_zero = bce_with_logits(Value(0.0), 1.0).data
    l_neg = bce_with_logits(Value(-5.0), 1.0).data
    assert l_pos < l_zero < l_neg


def test_bce_hard_label_0_minimum_at_large_negative_logit():
    """With y=0, loss is monotonically increasing: logit -10 < 0 < 5."""
    l_neg = bce_with_logits(Value(-10.0), 0.0).data
    l_zero = bce_with_logits(Value(0.0), 0.0).data
    l_pos = bce_with_logits(Value(5.0), 0.0).data
    assert l_neg < l_zero < l_pos


def test_bce_symmetry_at_z0():
    """bce(0, 1) == bce(0, 0) == log(2): both equal softplus(0)."""
    l1 = bce_with_logits(Value(0.0), 1.0).data
    l0 = bce_with_logits(Value(0.0), 0.0).data
    assert l1 == pytest.approx(l0, abs=1e-12)


def test_bce_numerical_gradient():
    """Analytic gradient of BCE matches central finite differences at z=0.4, y=0.7."""
    zv, yv, h = 0.4, 0.7, 1e-5

    def bce_data(zval):
        return bce_with_logits(Value(zval), yv).data

    numerical = (bce_data(zv + h) - bce_data(zv - h)) / (2 * h)
    z = Value(zv)
    bce_with_logits(z, yv).backward()
    assert z.grad == pytest.approx(numerical, rel=1e-4)


def test_elbo_equals_bce_plus_weighted_kl():
    """elbo = bce + kl_weight * kl, decomposed and re-assembled manually."""
    random.seed(0)
    m = BayesMLP(2, [4, 1])
    logit = m([1.0, 0.0])
    bce = bce_with_logits(logit, 1.0).data
    kl = m.kl().data
    loss = elbo(logit, 1.0, m, kl_weight=0.25).data
    assert loss == pytest.approx(bce + 0.25 * kl, rel=1e-12)


def test_elbo_default_kl_weight_is_one():
    """elbo with no kl_weight argument equals bce + 1.0 * kl."""
    random.seed(0)
    m = BayesMLP(2, [4, 1])
    logit = m([0.5, -0.5])
    loss = elbo(logit, 0.0, m).data
    expected = bce_with_logits(logit, 0.0).data + m.kl().data
    assert loss == pytest.approx(expected, rel=1e-12)


def test_elbo_backward_populates_grad_mu_and_grad_rho():
    """backward() through elbo must set grad_mu or grad_rho on >= 10 of 17 params."""
    random.seed(0)
    m = BayesMLP(2, [4, 1])
    m.zero_grad()
    logit = m([0.3, 0.7])
    elbo(logit, 1.0, m, kl_weight=1.0).backward()
    params = m.bayes_parameters()
    nonzero = sum(1 for p in params if p.grad_mu != 0.0 or p.grad_rho != 0.0)
    assert nonzero >= 10


def test_elbo_zero_kl_weight_reduces_to_bce():
    """elbo with kl_weight=0.0 equals pure bce, ignoring the KL term."""
    random.seed(0)
    m = BayesMLP(2, [4, 1])
    logit = m([0.1, 0.2])
    expected = bce_with_logits(logit, 1.0).data
    loss = elbo(logit, 1.0, m, kl_weight=0.0).data
    assert loss == pytest.approx(expected, rel=1e-12)


def test_bce_returns_new_value_each_call():
    """Two calls with the same arguments return distinct Value objects (no caching)."""
    v1 = bce_with_logits(Value(0.5), 1.0)
    v2 = bce_with_logits(Value(0.5), 1.0)
    assert v1 is not v2
    assert v1.data == pytest.approx(v2.data, abs=1e-12)
