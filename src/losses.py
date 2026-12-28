import numpy as np

def make_weights(y, econ=False):
    """Weight per observation: all 1 (Brier) or 3 for defaults (econ)."""
    y = np.asarray(y, dtype=float)
    return np.where(y == 1, 3.0, 1.0) if econ else np.ones_like(y)

def loss(y, p, w):
    """Weighted Brier loss: mean of w * (y - p)^2."""
    y = np.asarray(y, dtype=float)
    return np.mean(w * (y - p) ** 2)

def grad_a(y, p, w):
    """Gradient of the loss w.r.t. a (the sigmoid input), per observation.
    Assumes p = sigmoid(a), so it includes the factor p(1-p)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    return -2.0 / n * w * (y - p) * p * (1 - p)