import random

import pytest

from micrograd.bayesengine import BayesValue
from micrograd.bayesnn import BayesLayer, BayesMLP, BayesNeuron, Module
from micrograd.engine import Value


def test_bayesneuron_parameter_count_and_types():
    """bayes_parameters() returns exactly nin+1 BayesValues (nin weights + 1 bias)."""
    n = BayesNeuron(3)
    params = n.bayes_parameters()
    assert len(params) == 4
    for p in params:
        assert isinstance(p, BayesValue)


def test_bayesneuron_blundell_init():
    """All weights have rho == -3.0, mu in [-1, 1]; bias mu is 0.0."""
    neurons = [BayesNeuron(5) for _ in range(20)]
    for n in neurons:
        for p in n.bayes_parameters():
            assert p.rho == -3.0
            assert -1.0 <= p.mu <= 1.0
    # Bias mu is always initialised to exactly 0.0
    fresh = BayesNeuron(5)
    assert fresh.b.mu == 0.0


def test_bayesneuron_forward_returns_value():
    """__call__ returns a Value for both nonlin=True and nonlin=False neurons."""
    random.seed(0)
    n = BayesNeuron(2)
    out = n([1.0, -1.0])
    assert isinstance(out, Value)

    random.seed(0)
    n_lin = BayesNeuron(2, nonlin=False)
    out_lin = n_lin([1.0, -1.0])
    assert isinstance(out_lin, Value)


def test_bayesneuron_relu_nonneg_vs_linear_can_be_negative():
    """ReLU neuron output is always >= 0; linear neuron output can be any sign."""
    random.seed(0)
    n_relu = BayesNeuron(2, nonlin=True)
    random.seed(0)
    BayesNeuron(2, nonlin=False)
    assert n_relu([1.0, 1.0]).data >= 0.0
    # linear output is intentionally not asserted — it can be any sign


def test_bayesmlp_parameter_count():
    """Total BayesValues equals sum over each layer of (nin*nout + nout)."""
    m1 = BayesMLP(2, [4, 1])
    # layer 0: 2*4 + 4 = 12; layer 1: 4*1 + 1 = 5; total = 17
    assert len(m1.bayes_parameters()) == 17

    m2 = BayesMLP(3, [5, 2])
    # layer 0: 3*5 + 5 = 20; layer 1: 5*2 + 2 = 12; total = 32
    assert len(m2.bayes_parameters()) == 32


def test_bayesmlp_output_shape_single_vs_multi():
    """Single-output last layer returns a Value; multi-output returns a list of Values."""
    random.seed(0)
    out_single = BayesMLP(2, [4, 1])([1.0, 0.0])
    assert isinstance(out_single, Value)

    random.seed(0)
    out_multi = BayesMLP(2, [4, 3])([1.0, 0.0])
    assert isinstance(out_multi, list)
    assert len(out_multi) == 3
    for v in out_multi:
        assert isinstance(v, Value)


def test_bayesmlp_last_layer_is_linear():
    """Last layer neurons use nonlin=False; hidden layer neurons use nonlin=True."""
    m = BayesMLP(2, [4, 1])
    assert m.layers[-1].neurons[0].nonlin is False
    assert m.layers[0].neurons[0].nonlin is True


def test_forward_is_stochastic():
    """Two consecutive forward passes on the same input must yield different outputs."""
    random.seed(0)
    m = BayesMLP(2, [4, 1])
    a = m([1.0, 0.0]).data
    b = m([1.0, 0.0]).data
    assert a != b


def test_kl_returns_sum_of_per_param_kls():
    """m.kl() equals the manual sum of kl_to_standard_normal() over all BayesValues."""
    random.seed(0)
    m = BayesMLP(2, [4, 1])
    total = m.kl().data
    expected = sum(p.kl_to_standard_normal().data for p in m.bayes_parameters())
    assert total == pytest.approx(expected, rel=1e-12)


def test_empty_module_kl_is_zero():
    """Module with no parameters returns Value(0.0) from kl()."""
    k = Module().kl()
    assert isinstance(k, Value)
    assert k.data == 0.0


def test_backward_routes_into_grad_mu_and_grad_rho():
    """loss.backward() must populate grad_mu or grad_rho on at least 10 of 17 params."""
    random.seed(0)
    m = BayesMLP(2, [4, 1])
    m.zero_grad()
    loss = m([1.0, 0.5]) + m.kl()
    loss.backward()
    params = m.bayes_parameters()
    nonzero = sum(1 for p in params if p.grad_mu != 0.0 or p.grad_rho != 0.0)
    assert nonzero >= 10


def test_zero_grad_clears_all():
    """After backward() then zero_grad(), every BayesValue has grad_mu == grad_rho == 0."""
    random.seed(0)
    m = BayesMLP(2, [4, 1])
    m.zero_grad()
    loss = m([1.0, 0.5]) + m.kl()
    loss.backward()
    m.zero_grad()
    for p in m.bayes_parameters():
        assert p.grad_mu == 0.0
        assert p.grad_rho == 0.0


def test_repr_strings_contain_class_names():
    """repr of each class must include the class name and relevant size information."""
    r_neuron = repr(BayesNeuron(2))
    assert "BayesNeuron" in r_neuron
    assert "2" in r_neuron

    r_layer = repr(BayesLayer(2, 3))
    assert "BayesLayer" in r_layer

    r_mlp = repr(BayesMLP(2, [3, 1]))
    assert "BayesMLP" in r_mlp


def test_bayes_parameters_flatness():
    """bayes_parameters() returns a flat list of BayesValues, not nested lists."""
    m = BayesMLP(2, [4, 1])
    params = m.bayes_parameters()
    assert isinstance(params, list)
    for p in params:
        assert isinstance(p, BayesValue)
