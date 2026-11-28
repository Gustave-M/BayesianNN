# BayesianNN — Roadmap

Current state: scalar `BayesValue` engine + `BayesMLP` on top of it + ELBO
loss (`micrograd/losses.py`) all landed, with pytest coverage (44 tests).
`Value` gained `exp` / `log` ops so BCE-with-logits is built as plain
Value arithmetic. Ready for training loop on XOR (item 3).

## Next steps

- [x] **1. Refactor `bayesnn.py`** — drop `torch`, rebuild `BayesNeuron` /
      `BayesLayer` / `BayesMLP` on `BayesValue` + `Value`. Add
      `bayes_parameters()` (returns `list[BayesValue]`) and `kl()`
      (sum of `kl_to_standard_normal()` over all `BayesValue`s).
- [x] **2. ELBO loss helper** (`micrograd/losses.py`):
      `elbo(y_pred, y_true, model, kl_weight)` returning
      NLL (BCE from sigmoid, or MSE) + `kl_weight * model.kl()`.
      Document the `1 / num_batches` KL re-weighting.
- [ ] **3. XOR training loop** (`train_xor.py` or `main.py`):
      4-point dataset, manual SGD updating `mu` and `rho` separately,
      per-epoch NLL / KL split logged.
- [ ] **4. Uncertainty demo**: after training, K=100 stochastic forward
      passes over a 2D grid; plot mean prediction and predictive std.
      Low std near training points, higher std far away = goal met.
- [ ] **5. README / notes**: short write-up of reparameterization +
      ELBO + closed-form Gaussian KL, with Blundell 2015 reference.

## Design decisions already locked in

- Pure-Python scalar engine; no `torch`, no numpy in core code.
- `BayesValue` is its own autograd leaf (holds `mu`, `rho`, `grad_mu`,
  `grad_rho` as floats). Not a subclass of `Value`. No arithmetic
  operators — explicit `.sample()` returns a `Value`.
- Prior: standard Normal `N(0, 1)`. Closed-form KL in
  `BayesValue.kl_to_standard_normal()`.
- `Value` gained `exp` and `log` ops (needed for BCE-with-logits built
  from plain Value arithmetic; no custom `_backward` hooks on the loss).
