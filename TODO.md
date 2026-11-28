# BayesianNN — Roadmap

Current state: scalar `BayesValue` engine landed (`micrograd/bayesengine.py`)
with pytest coverage. `bayesnn.py` still uses `torch` and has not been
refactored yet.

## Next steps

- [ ] **1. Refactor `bayesnn.py`** — drop `torch`, rebuild `BayesNeuron` /
      `BayesLayer` / `BayesMLP` on `BayesValue` + `Value`. Add
      `bayes_parameters()` (returns `list[BayesValue]`) and `kl()`
      (sum of `kl_to_standard_normal()` over all `BayesValue`s).
- [ ] **2. ELBO loss helper** (`micrograd/losses.py`):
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
- `Value` stays untouched (no `exp` / `log` added).
