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

The `micrograd/` package:

- **`engine.py`** — Scalar autograd engine (`Value` class). Pure Python, no PyTorch. Borrowed from Karpathy's micrograd; `exp` / `log` ops added locally. Do not reformat the rest of this file (vendored).
- **`nn.py`** — Standard MLP (`Neuron`, `Layer`, `MLP`) built on `Value`. Used as reference implementation.
- **`bayesengine.py`** — `BayesValue`: a scalar Bayesian parameter holding `(mu, rho)` with its own `grad_mu` / `grad_rho`. Provides `.sample()` (reparameterization trick → `Value`) and `.kl_to_standard_normal()` (closed-form KL against `N(0, 1)` → `Value`). Not a subclass of `Value`; no arithmetic operators.
- **`bayesnn.py`** — Bayesian MLP (`BayesNeuron`, `BayesLayer`, `BayesMLP`) built on `BayesValue` + `Value`. Pure Python, no `torch`. Blundell init (`mu ~ U(-1, 1)`, `rho = -3.0`). Last layer linear (logits).
- **`losses.py`** — `bce_with_logits` and `elbo` built from `Value` arithmetic (no custom `_backward`).

Training loop and uncertainty demo for XOR live in `xor_comparison.ipynb` at the repo root.

## Roadmap

See `TODO.md` for the working checklist. Next step: refactor `bayesnn.py` off `torch` onto `BayesValue`.
