"""Final run: train both models on the training data and predict X_test.csv.

Run from the repo's top folder:   python main.py
Output: predictions.npy, shape (n_test, 2)
        column 0 = Brier model, column 1 = econ model, rows in X_test.csv order.

Procedure is identical to the cross-validation: 90% of the training data is used
for gradients (and for fitting the preprocessing), 10% for early stopping.
"""
import numpy as np
import pandas as pd

from src import preprocessing as pp
from src.validation import stratified_kfold
from src.train import train, predict

SEED = 0

# Final settings: chosen by 5-fold CV (tuning/grid1.csv, grid2.csv) and the seed check
# (tuning/seed_check.csv), which showed lr 0.003 / batch 512 to be within seed noise of the best for both models
CONFIGS = {
    "brier": {"hidden": (32,), "lr": 0.003, "batch_size": 512},
    "econ":  {"hidden": (32,), "lr": 0.003, "batch_size": 512},
}

# ---- data -------------------------------------------------------------------
X = pd.read_csv("data/X_trn.csv")
y = pd.read_csv("data/Y_trn.csv").squeeze().to_numpy(dtype=float)
X_test = pd.read_csv("data/X_test.csv")
assert list(X.columns) == list(X_test.columns)

# ---- 90/10 split: gradient set and early-stopping set (stratified) ------------
gd_idx, es_idx = stratified_kfold(y, k=10, seed=SEED)[0]   # one fold of 10 = 10% early stopping

# ---- preprocessing: fitted on the gradient set only -------------------------------
params_pp = pp.fit(X.iloc[gd_idx])
X_gd = pp.transform(X.iloc[gd_idx], params_pp)
X_es = pp.transform(X.iloc[es_idx], params_pp)
X_te = pp.transform(X_test, params_pp)

# ---- train both models and predict the test set --------------------------------
preds = {}
for name, config in CONFIGS.items():
    params, hist = train(X_gd, y[gd_idx], X_es, y[es_idx],
                         econ=(name == "econ"), seed=SEED, **config)
    preds[name] = predict(X_te, params)
    print(f"{name:5} model: stopped at epoch {hist['best_epoch']}, "
          f"early-stopping loss {min(hist['es']):.4f}, "
          f"mean test prediction {preds[name].mean():.3f}")

# ---- save and check -------------------------------------------------------------
predictions = np.column_stack([preds["brier"], preds["econ"]])   # column order required by the instructions
np.save("predictions.npy", predictions)

check = np.load("predictions.npy")
assert check.shape == (len(X_test), 2), "wrong shape"
assert np.isfinite(check).all(), "non-finite values"
assert ((check >= 0) & (check <= 1)).all(), "values outside [0, 1]"
print(f"saved predictions.npy, shape {check.shape}: all checks passed")
