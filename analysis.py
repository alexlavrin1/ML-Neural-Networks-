"""Validation analysis for the report: 2x2 table, error balance and histogram.

Both models use the final setting below and differ only in the training loss.
Everything is computed on out-of-fold predictions from 5-fold cross-validation
on the training data; X_test.csv is never read.

Run from the repository root:  python analysis.py
Writes to results/:
  table_2x2.csv / .tex    validation loss of both models under both losses
  error_balance.csv       mean prediction and squared error, defaults vs non-defaults
  oof_predictions.csv     out-of-fold predictions of both models (first seed)
  hist_predictions.pdf / .png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src import losses as ls
from src.cv import cross_validate

DATA_DIR = "data"                       # folder with X_trn.csv and Y_trn.csv
OUT_DIR = "results"
CONFIG = {"hidden": (32,), "lr": 0.003, "batch_size": 512}   # final setting, same for both models
SEEDS = (0, 1, 2, 3, 4)                 # each seed: new folds and new initial weights
MODELS = {"brier": False, "econ": True} # model name -> econ flag of train()


def econ_optimum(p):
    """Prediction that minimises the econ loss when the true default probability is p."""
    return 3 * p / (1 + 2 * p)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    X = pd.read_csv(f"{DATA_DIR}/X_trn.csv")
    y = pd.read_csv(f"{DATA_DIR}/Y_trn.csv").iloc[:, 0].to_numpy(dtype=float)

    # ---- repeated 5-fold CV: scores per seed and out-of-fold predictions --------------------
    scores, oof = [], {m: [] for m in MODELS}
    for seed in SEEDS:
        for model, econ in MODELS.items():
            summary, _, p = cross_validate(X, y, econ, CONFIG, seed=seed, return_oof=True)
            scores.append({"model": model, "seed": seed, **summary.to_dict()})
            oof[model].append(p)
        print("seed", seed, "done", flush=True)
    scores = pd.DataFrame(scores)
    oof = {m: np.column_stack(v) for m, v in oof.items()}        # (n, number of seeds)

    # ---- 2x2 table: rows = training loss, columns = evaluation loss --------------------------
    table = scores.groupby("model")[["brier", "econ"]].mean().loc[list(MODELS)]
    spread = scores.groupby("model")[["brier", "econ"]].std().loc[list(MODELS)]
    out = table.join(spread, rsuffix="_sd_over_seeds")
    out.to_csv(f"{OUT_DIR}/table_2x2.csv")
    with open(f"{OUT_DIR}/table_2x2.tex", "w") as f:
        f.write("\\begin{tabular}{lcc}\n\\hline\n")
        f.write("Trained on & Brier score & Economic loss \\\\\n\\hline\n")
        for model, label in (("brier", "Brier score"), ("econ", "Economic loss")):
            f.write(f"{label} & {table.loc[model, 'brier']:.4f} & {table.loc[model, 'econ']:.4f} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n")
    print("\n2x2 validation table (mean over seeds)\n", table.round(4))
    print("\nstandard deviation over seeds\n", spread.round(4))

    # ---- error balance: defaults vs non-defaults ---------------------------------------------
    share = {"defaults": y.mean(), "non-defaults": 1 - y.mean()}
    rows = []
    for model in MODELS:
        P = oof[model]
        for group, mask in (("defaults", y == 1), ("non-defaults", y == 0)):
            sq_err = ((y[mask, None] - P[mask]) ** 2).mean()
            rows.append({"model": model, "group": group,
                         "mean_prediction": P[mask].mean(),
                         "mean_squared_error": sq_err,
                         "part_of_brier": share[group] * sq_err,
                         "part_of_econ": share[group] * sq_err * (3 if group == "defaults" else 1)})
        rows.append({"model": model, "group": "all", "mean_prediction": P.mean(),
                     "mean_squared_error": ((y[:, None] - P) ** 2).mean()})
    balance = pd.DataFrame(rows)
    balance.to_csv(f"{OUT_DIR}/error_balance.csv", index=False)
    print("\nerror balance (pooled over seeds)\n", balance.round(4).to_string(index=False))

    # ---- does the econ model equal the Brier model pushed through 3p / (1 + 2p)? -------------
    p_b, p_e = oof["brier"][:, 0], oof["econ"][:, 0]            # first seed: one prediction per row
    shifted = econ_optimum(p_b)
    print("\nBrier predictions pushed through 3p/(1+2p), first seed:")
    print("  mean %.4f (econ model: %.4f)" % (shifted.mean(), p_e.mean()))
    print("  econ loss %.4f (econ model: %.4f)" % (
        ls.loss(y, shifted, ls.make_weights(y, econ=True)), ls.loss(y, p_e, ls.make_weights(y, econ=True))))
    print("  correlation with econ model predictions: %.4f" % np.corrcoef(shifted, p_e)[0, 1])

    pd.DataFrame({"y": y.astype(int), "p_brier": p_b, "p_econ": p_e}).to_csv(
        f"{OUT_DIR}/oof_predictions.csv", index=False)

    # ---- figure ------------------------------------------------------------------------------
    blue, orange, grey = "#2a6fb0", "#d9731a", "#555555"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))

    bins = np.linspace(0, 1, 51)
    ax1.hist(p_b, bins=bins, color=blue, alpha=0.65, label="Brier model")
    ax1.hist(p_e, bins=bins, color=orange, alpha=0.65, label="Economic-loss model")
    ax1.axvline(p_b.mean(), color=blue, lw=1.2, ls="--")
    ax1.axvline(p_e.mean(), color=orange, lw=1.2, ls="--")
    top = ax1.get_ylim()[1] * 1.22                               # headroom for the labels
    ax1.set_ylim(0, top)
    ax1.text(p_b.mean() - 0.012, top * 0.98, "mean\n%.2f" % p_b.mean(), color=blue,
             ha="right", va="top", fontsize=7.5)
    ax1.text(p_e.mean() + 0.012, top * 0.98, "mean\n%.2f" % p_e.mean(), color=orange,
             ha="left", va="top", fontsize=7.5)
    ax1.set_xlim(0, 1)
    ax1.set_xlabel("Predicted default probability")
    ax1.set_ylabel("Observations")
    ax1.set_title("(a) Out-of-fold predictions", fontsize=9, loc="left")
    ax1.legend(frameon=False, fontsize=7.5, loc="center right")

    grid = np.linspace(0, 1, 201)
    ax2.scatter(p_b, p_e, s=2, color=orange, alpha=0.12, linewidths=0, rasterized=True)
    ax2.plot(grid, econ_optimum(grid), color="black", lw=1.2, label="$3p/(1+2p)$")
    ax2.plot(grid, grid, color=grey, lw=0.9, ls=":", label="no shift")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("Brier model prediction")
    ax2.set_ylabel("Economic-loss model prediction")
    ax2.set_title("(b) Same observation, both models", fontsize=9, loc="left")
    ax2.legend(frameon=False, fontsize=7.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/hist_predictions.pdf", dpi=300)
    fig.savefig(f"{OUT_DIR}/hist_predictions.png", dpi=200)
    print("\nfiles written to", OUT_DIR)


if __name__ == "__main__":
    main()
