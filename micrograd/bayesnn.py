import random

from micrograd.bayesengine import BayesValue
from micrograd.engine import Value


class Module:
    """Base class for Bayesian modules. Mirrors micrograd.nn.Module but over BayesValue."""

    def zero_grad(self):
        for p in self.bayes_parameters():
            p.zero_grad()

    def bayes_parameters(self):
        return []

    def kl(self):
        """Sum of per-parameter KL(q || N(0, 1)), returned as a Value."""
        kls = [p.kl_to_standard_normal() for p in self.bayes_parameters()]
        if not kls:
            return Value(0.0)
        total = kls[0]
        for k in kls[1:]:
            total = total + k
        return total


class BayesNeuron(Module):
    def __init__(self, nin, nonlin=True):
        # Blundell-style init: mu ~ U(-1, 1), rho = -3 (sigma ~ 0.049)
        self.w = [BayesValue(random.uniform(-1, 1), -3.0) for _ in range(nin)]
        self.b = BayesValue(0.0, -3.0)
        self.nonlin = nonlin

    def __call__(self, x):
        # Fresh reparameterized sample of every weight and the bias, once per forward pass.
        ws = [wi.sample() for wi in self.w]
        act = sum((wi * xi for wi, xi in zip(ws, x)), self.b.sample())
        return act.relu() if self.nonlin else act

    def bayes_parameters(self):
        return self.w + [self.b]

    def __repr__(self):
        return f"{'ReLU' if self.nonlin else 'Linear'}BayesNeuron({len(self.w)})"


class BayesLayer(Module):
    def __init__(self, nin, nout, **kwargs):
        self.neurons = [BayesNeuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def bayes_parameters(self):
        return [p for n in self.neurons for p in n.bayes_parameters()]

    def __repr__(self):
        return f"BayesLayer of [{', '.join(str(n) for n in self.neurons)}]"


class BayesMLP(Module):
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        # Last layer is linear (outputs logits); all hidden layers are ReLU.
        self.layers = [
            BayesLayer(sz[i], sz[i + 1], nonlin=i != len(nouts) - 1)
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def bayes_parameters(self):
        return [p for layer in self.layers for p in layer.bayes_parameters()]

    def __repr__(self):
        return f"BayesMLP of [{', '.join(str(layer) for layer in self.layers)}]"
