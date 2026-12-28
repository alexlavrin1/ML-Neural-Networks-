"""Robustness check for the tuning: repeat the 5-fold CV of the best grid
settings over several seeds (each seed gives new folds and new initial weights).

Run from the repository root:  python seed_check.py
Writes tuning/seed_check.csv (one row per setting, model and seed).
"""
import time
import pandas as pd
from src.cv import cross_validate

DATA_DIR = "data"                       # folder with X_trn.csv and Y_trn.csv
SEEDS = (0, 1, 2, 3, 4)

# Best settings of grid1 (by rank under both losses) plus the grid2 favourites
CANDIDATES = [
    {"hidden": (32,),    "lr": 0.003,  "batch_size": 512},
    {"hidden": (32,),    "lr": 0.003,  "batch_size": 128},
    {"hidden": (32,),    "lr": 0.001,  "batch_size": 512},
    {"hidden": (32,),    "lr": 0.001,  "batch_size": 128},
    {"hidden": (32, 16), "lr": 0.001,  "batch_size": 128},
    {"hidden": (64,),    "lr": 0.0003, "batch_size": 128},
    {"hidden": (16,),    "lr": 0.003,  "batch_size": 128},
    {"hidden": (32,),    "lr": 0.01,   "batch_size": 1024},
    {"hidden": (32,),    "lr": 0.001,  "batch_size": 64},
]


def main():
    X = pd.read_csv(f"{DATA_DIR}/X_trn.csv")
    y = pd.read_csv(f"{DATA_DIR}/Y_trn.csv").iloc[:, 0].to_numpy()

    rows = []
    for config in CANDIDATES:
        for seed in SEEDS:
            for econ in (False, True):
                start = time.time()
                summary, _ = cross_validate(X, y, econ, config, seed=seed)
                rows.append({"model": "econ" if econ else "brier",
                             "hidden": str(config["hidden"]), "lr": config["lr"],
                             "batch_size": config["batch_size"], "seed": seed,
                             **summary.to_dict(), "seconds": round(time.time() - start, 1)})
                pd.DataFrame(rows).to_csv("tuning/seed_check.csv", index=False)
        print("done:", config, flush=True)

    res = pd.DataFrame(rows)
    keys = ["hidden", "lr", "batch_size"]
    for model in ("brier", "econ"):                     # each model under its own loss
        own = res[res.model == model].groupby(keys, sort=False)[model].agg(["mean", "std"])
        print(f"\n{model} model, validation {model} loss over {len(SEEDS)} seeds")
        print(own.sort_values("mean").round(5))


if __name__ == "__main__":
    main()
