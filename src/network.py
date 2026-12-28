"""Feed-forward network with a configurable number of ReLU hidden layers
and a sigmoid output.

`hidden` is a tuple of layer widths, e.g. (32,) for one hidden layer of 32
units, (32, 16) for two layers, or () for no hidden layer (= a logit model).

Parameters are stored as lists: params["W"][l], params["b"][l] for layer l.
The last entry is always the output layer (width -> 1).
"""
import numpy as np
from src.losses import grad_a


def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-np.clip(a, -500, 500)))   # clip avoids overflow warnings


def init_params(d, hidden, p0, rng):
    """He-initialised hidden layers; small output layer with bias = logit(p0),
    so every observation starts with a prediction close to p0."""
    sizes = [d] + list(hidden)
    W, b = [], []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        W.append(rng.normal(0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)))
        b.append(np.full(fan_out, 0.01))         # small positive: avoids ReLU inputs of exactly 0
    W.append(rng.normal(0, np.sqrt(1.0 / sizes[-1]), size=(sizes[-1], 1)) * 0.1)
    b.append(np.array([np.log(p0 / (1 - p0))]))
    return {"W": W, "b": b}


def forward(X, params):
    W, b = params["W"], params["b"]
    A = X
    acts, zs = [X], []                       # inputs of each layer, pre-activations
    for l in range(len(W) - 1):              # hidden layers
        Z = A @ W[l] + b[l]                  # (n, width)
        A = np.maximum(0, Z)                 # ReLU
        zs.append(Z)
        acts.append(A)
    a = (A @ W[-1] + b[-1]).ravel()          # (n,) output logit
    p = sigmoid(a)
    return p, {"acts": acts, "zs": zs, "p": p}


def backward(y, cache, params, w):
    """Gradients of the loss w.r.t. every W[l] and b[l] (same structure as params)."""
    W = params["W"]
    acts, zs, p = cache["acts"], cache["zs"], cache["p"]
    L = len(W)
    gW, gb = [None] * L, [None] * L
    d = grad_a(y, p, w)[:, None]             # (n, 1) gradient w.r.t. output logit
    for l in reversed(range(L)):
        gW[l] = acts[l].T @ d                # input of layer l times its delta
        gb[l] = d.sum(axis=0)
        if l > 0:
            d = (d @ W[l].T) * (zs[l - 1] > 0)   # back through weights, then ReLU gate
    return {"W": gW, "b": gb}