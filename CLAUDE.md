# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Experimental implementation of a true Bayesian Neural Network in PyTorch. Each weight is a distribution `(mu, rho)` rather than a scalar. During inference, weights are sampled via the reparameterization trick: `w = mu + softplus(rho) * epsilon`. Uncertainty is estimated by running multiple stochastic forward passes and measuring spread of outputs.

Current task: XOR binary classification to validate the BNN learns correctly and uncertainty estimates behave as expected.

## Package Manager

Uses **uv** (not pip or poetry).

```powershell
uv run main.py          # Run the project
uv add <package>        # Add a dependency
uv sync                 # Install dependencies from lockfile
```

## Architecture

The `micrograd/` package has two parallel tracks:

- **`engine.py`** — Scalar autograd engine (`Value` class). Pure Python, no PyTorch. Borrowed from Karpathy's micrograd.
- **`nn.py`** — Standard MLP (`Neuron`, `Layer`, `MLP`) built on `Value`. Used as reference implementation.
- **`bayesnn.py`** — Bayesian MLP (`BayesNeuron`, `BayesLayer`, `BayesMLP`) using PyTorch tensors. This is the main implementation.

`BayesNeuron` holds `w_mu`, `w_rho`, `b_mu`, `b_rho` as plain `torch` tensors (not `nn.Parameter` yet — gradient tracking is not wired up). `softplus(rho)` is used to enforce positive std. Training/backprop infrastructure is still TODO.

## Roadmap

See `TODO.md` for the working checklist. Next step: refactor `bayesnn.py` off `torch` onto `BayesValue`.
