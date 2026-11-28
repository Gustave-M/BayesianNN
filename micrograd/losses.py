"""Loss functions for Bayesian MLPs.

Provides BCE-with-logits (built from Value's exp/log so gradients flow
through standard autograd) and the (negative) ELBO used for training.
"""


def bce_with_logits(z, y):
    """Binary cross-entropy with logits.

    bce(z, y) = softplus(-z) + (1 - y) * z
              = log(1 + exp(-z)) + (1 - y) * z

    Equivalent to -[y*log(sigmoid(z)) + (1-y)*log(1-sigmoid(z))]. Built entirely
    from Value arithmetic so gradient flows via standard autograd (no manual
    _backward wiring). `z` must be a Value (the logit); `y` is a plain float
    target in [0, 1] (use 0.0 / 1.0 for hard labels).

    Note: this is the numerically naive form. For |z| larger than ~700 the
    inner exp overflows. In our XOR-scale networks logits stay small, so
    this is fine; a stable branch can be added later if needed.
    """
    neg_z = -z
    softplus_neg_z = (neg_z.exp() + 1.0).log()
    return softplus_neg_z + (1.0 - y) * z


def elbo(y_pred, y_true, model, kl_weight=1.0):
    """Negative ELBO for a single (y_pred logit, y_true label) example.

        -ELBO = BCE(y_pred, y_true) + kl_weight * KL(q(w) || p(w))

    Minimizing this returned Value approximates maximizing the evidence
    lower bound. `kl_weight` is typically 1/num_batches when summing BCE
    over a full epoch's worth of mini-batches, so the KL is counted once
    per pass over the dataset rather than once per batch (standard
    Bayes-by-Backprop re-weighting; see Blundell et al. 2015 eq. 8).

    Args:
        y_pred: Value, the model's raw logit for this example.
        y_true: float in {0.0, 1.0} (or [0, 1]).
        model: a micrograd.bayesnn.Module exposing .kl().
        kl_weight: float scaling applied to the KL term (default 1.0).

    Returns:
        Value representing the (negative) ELBO.
    """
    nll = bce_with_logits(y_pred, y_true)
    return nll + kl_weight * model.kl()
