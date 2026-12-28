"""Cross-validation of one hyperparameter setting."""
import numpy as np
import pandas as pd
from src import preprocessing as pp, losses as ls
from src.validation import stratified_kfold
from src.train import train, predict


def cross_validate(X, y, econ, config, k=5, es_frac=0.1, seed=0, return_oof=False):
    """K-fold CV for one model and one hyperparameter setting.

    Per fold: the training part is split again into a gradient set and an
    early-stopping set; preprocessing is fitted on the gradient set only; the
    validation fold is used only for the final score.

    X : DataFrame with raw features;  y : 0/1 targets
    econ : False = Brier model, True = econ model
    config : dict of keyword arguments for train(), e.g. {"hidden": (32,), "lr": 1e-3}
    Returns mean validation scores under BOTH losses, plus per-fold details.
    """
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    rows = []
    oof = np.full(len(y), np.nan)
    for fold, (tr_idx, va_idx) in enumerate(stratified_kfold(y, k=k, seed=seed)):
        # split the training part into gradient set and early-stopping set
        perm = rng.permutation(tr_idx)
        n_es = int(es_frac * len(perm))
        es_idx, gd_idx = perm[:n_es], perm[n_es:]

        params_pp = pp.fit(X.iloc[gd_idx])                     # preprocessing: gradient set only
        X_gd = pp.transform(X.iloc[gd_idx], params_pp)
        X_es = pp.transform(X.iloc[es_idx], params_pp)
        X_va = pp.transform(X.iloc[va_idx], params_pp)

        params, hist = train(X_gd, y[gd_idx], X_es, y[es_idx], econ, seed=seed + fold, **config)
        p_va = predict(X_va, params)
        oof[va_idx] = p_va

        rows.append({
            "fold": fold,
            "brier": ls.loss(y[va_idx], p_va, ls.make_weights(y[va_idx], econ=False)),
            "econ": ls.loss(y[va_idx], p_va, ls.make_weights(y[va_idx], econ=True)),
            "mean_p": p_va.mean(),
            "best_epoch": hist["best_epoch"],
        })
    folds = pd.DataFrame(rows)
    summary = folds[["brier", "econ", "mean_p", "best_epoch"]].mean()
    if return_oof: 
        return summary, folds, oof
    return summary, folds
