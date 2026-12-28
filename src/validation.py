"""Validation: stratified K-fold splits."""
import numpy as np


def stratified_kfold(y, k=5, seed=0):
    """Return a list of k (train_idx, val_idx) pairs.

    Each fold keeps (almost) the same share of defaults as the full data.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for cls in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == cls))
        for f, chunk in enumerate(np.array_split(idx, k)):
            folds[f].extend(chunk)
    all_idx = np.arange(len(y))
    splits = []
    for f in range(k):
        val_idx = np.sort(np.array(folds[f]))
        train_idx = np.setdiff1d(all_idx, val_idx)
        splits.append((train_idx, val_idx))
    return splits