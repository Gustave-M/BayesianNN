import random
from micrograd.bayesengine import BayesValue
import torch

class Module:
    pass
    # def zero_grad(self):
    #     for p in self.parameters():
    #         p.grad = 0

    # def parameters(self):
    #     return []

class BayesNeuron(Module):
    def __init__(self, nin, nonlin=True):
        self.w_mu = torch.zeros(nin)
        self.w_rho = torch.ones(nin)
        self.b_mu = torch.zeros(())
        self.b_rho = torch.ones(())

        self.nonlin = nonlin
    
    def __call__(self, x):
        w = self.w_mu + torch.log1p(torch.exp(self.w_rho)) * torch.randn_like(self.w_mu)
        b = self.b_mu + torch.log1p(torch.exp(self.b_rho)) * torch.randn_like(self.b_mu)

        return (w * x).sum() + b if not self.nonlin else torch.relu((w * x).sum() + b)

    def parameters(self):
        return [self.w_mu, self.w_rho, self.b_mu, self.b_rho]

    def __repr__(self):
        return f"{'ReLU' if self.nonlin else 'Linear'}BayesNeuron({len(self.w_mu)})"


class BayesLayer(Module):
    def __init__(self, nin, nout, **kwargs):
        self.neurons = [BayesNeuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out
    # TODO

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]

    def __repr__(self):
        return f"BayesLayer of [{', '.join(str(n) for n in self.neurons)}]"

class BayesMLP(Module):
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [BayesLayer(sz[i], sz[i+1], nonlin=i!=len(nouts)-1) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        return f"BayesMLP of [{', '.join(str(layer) for layer in self.layers)}]"
