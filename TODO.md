# BayesianNN — Roadmap

Current state: scalar `BayesValue` engine + `BayesMLP` + ELBO loss +
XOR training notebook (`xor_comparison.ipynb`) all landed, with pytest
coverage (44 tests). The notebook compares a deterministic MLP and a
Bayesian MLP on XOR, visualises how BNN uncertainty collapses during
training, and does weight-distribution comparison. Both models reach
4/4 accuracy with the tuned `KL_WEIGHT = 0.01`.

## Next steps

- [x] **1. Refactor `bayesnn.py`** — drop `torch`, rebuild `BayesNeuron` /
      `BayesLayer` / `BayesMLP` on `BayesValue` + `Value`. Add
      `bayes_parameters()` (returns `list[BayesValue]`) and `kl()`
      (sum of `kl_to_standard_normal()` over all `BayesValue`s).
- [x] **2. ELBO loss helper** (`micrograd/losses.py`):
      `elbo(y_pred, y_true, model, kl_weight)` returning
      NLL (BCE from sigmoid, or MSE) + `kl_weight * model.kl()`.
      Document the `1 / num_batches` KL re-weighting.
- [x] **3. XOR training loop** — delivered as `xor_comparison.ipynb` at
      repo root. Trains both deterministic `MLP` and `BayesMLP` on the
      4-point XOR dataset with manual SGD, logs NLL/KL/ELBO separately
      per epoch, snapshots `(mu, rho)` every 50 epochs for uncertainty
      analysis.
- [x] **4. Uncertainty demo** — delivered inside `xor_comparison.ipynb`:
      at every checkpoint, 50 MC forward passes over a 20×20 grid in
      `[-0.5, 1.5]²` produce heatmaps of mean P(y=1) and predictive std,
      plus a line plot of mean-grid-std over epochs showing uncertainty
      collapse. (K=100 was the originally-planned sample count; K=50 was
      used for runtime; swap at will.)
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
