import math

import pytest

from micrograd.engine import Value


def test_exp_forward():
    """exp() forward pass must match math.exp at three representative inputs."""
    assert Value(0.0).exp().data == pytest.approx(1.0)
    assert Value(1.0).exp().data == pytest.approx(math.e)
    assert Value(-2.0).exp().data == pytest.approx(math.exp(-2.0))


def test_exp_backward():
    """Gradient of exp(x) w.r.t. x equals exp(x) itself."""
    x = Value(2.0)
    y = x.exp()
    y.backward()
    assert y.data == pytest.approx(math.exp(2.0))
    assert x.grad == pytest.approx(math.exp(2.0))


def test_log_forward():
    """log() forward pass must match math.log at three representative inputs."""
    assert Value(1.0).log().data == pytest.approx(0.0)
    assert Value(math.e).log().data == pytest.approx(1.0)
    assert Value(0.5).log().data == pytest.approx(math.log(0.5))


def test_log_backward():
    """Gradient of log(x) w.r.t. x equals 1/x."""
    x = Value(3.0)
    y = x.log()
    y.backward()
    assert x.grad == pytest.approx(1.0 / 3.0)


def test_exp_log_chain_rule():
    """Gradient of log(exp(x) + 1) equals sigmoid(x) by the chain rule."""
    x = Value(2.0)
    y = (x.exp() + 1.0).log()
    y.backward()
    expected = math.exp(2.0) / (math.exp(2.0) + 1.0)
    assert x.grad == pytest.approx(expected)


def test_log_exp_inverse():
    """log(exp(x)) is the identity: forward value equals x and gradient equals 1."""
    x = Value(1.3)
    y = x.exp().log()
    y.backward()
    assert y.data == pytest.approx(1.3)
    assert x.grad == pytest.approx(1.0)


def test_exp_numerical_gradient():
    """Analytic gradient of exp(x) matches a central finite-difference estimate."""
    x0 = 0.7
    h = 1e-5
    numerical = (math.exp(x0 + h) - math.exp(x0 - h)) / (2 * h)
    x = Value(x0)
    y = x.exp()
    y.backward()
    assert x.grad == pytest.approx(numerical, rel=1e-4)


def test_log_numerical_gradient():
    """Analytic gradient of log(x) matches a central finite-difference estimate."""
    x0 = 2.3
    h = 1e-5
    numerical = (math.log(x0 + h) - math.log(x0 - h)) / (2 * h)
    x = Value(x0)
    y = x.log()
    y.backward()
    assert x.grad == pytest.approx(numerical, rel=1e-4)


def test_exp_negative_input_underflow_safe():
    """exp(-50) produces a finite, non-negative value and a finite gradient."""
    x = Value(-50.0)
    y = x.exp()
    y.backward()
    assert math.isfinite(y.data)
    assert y.data >= 0.0
    assert math.isfinite(x.grad)
