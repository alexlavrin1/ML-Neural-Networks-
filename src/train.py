"""Training loop: minibatch Adam with optional L2 penalty and early stopping."""
import numpy as np
from src import network as nn, losses as ls
from src.optim import Adam


def copy_params(params):
    return {k: [P.copy() for P in params[k]] for k in params}


def train(X_tr, y_tr, X_es, y_es, econ, hidden=(32,), lr=1e-3, batch_size=256,
          l2=0.0, max_epochs=200, patience=10, seed=0):
    """Train one network.

    X_tr, y_tr : data the gradients are computed on
    X_es, y_es : separate early-stopping set (NOT the set you report scores on)
    econ       : False = Brier loss, True = weighted Brier (3 for defaults)
    Returns the parameters from the epoch with the lowest early-stopping loss,
    plus a history of losses per epoch.
    """
    rng = np.random.default_rng(seed)
    y_tr = np.asarray(y_tr, dtype=float)
    y_es = np.asarray(y_es, dtype=float)
    w_tr, w_es = ls.make_weights(y_tr, econ), ls.make_weights(y_es, econ)

    p0 = y_tr.mean()
    if econ:
        p0 = 3 * p0 / (1 + 2 * p0)                 # start at the constant optimum of the econ loss
    params = nn.init_params(X_tr.shape[1], hidden, p0, rng)
    opt = Adam(params, lr=lr)

    n = len(y_tr)
    best_loss, best_params, best_epoch = np.inf, copy_params(params), 0
    history = {"train": [], "es": []}

    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(n)                 # reshuffle every epoch
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            p, cache = nn.forward(X_tr[idx], params)
            grads = nn.backward(y_tr[idx], cache, params, w_tr[idx])
            if l2 > 0:                             # L2 penalty on weights only, not biases
                for l, W in enumerate(params["W"]):
                    grads["W"][l] = grads["W"][l] + 2 * l2 * W
            opt.step(params, grads)

        train_loss = ls.loss(y_tr, nn.forward(X_tr, params)[0], w_tr)
        es_loss = ls.loss(y_es, nn.forward(X_es, params)[0], w_es)
        history["train"].append(train_loss)
        history["es"].append(es_loss)

        if es_loss < best_loss:
            best_loss, best_params, best_epoch = es_loss, copy_params(params), epoch
        elif epoch - best_epoch >= patience:       # no improvement for `patience` epochs
            break

    history["best_epoch"] = best_epoch
    return best_params, history


def predict(X, params):
    return nn.forward(X, params)[0]