# Machine Learning in Econometrics: Assignment (Group 12)

Two feed-forward neural networks predict the probability that an observation defaults.
Both networks share the same architecture, preprocessing and training settings; they differ
only in the training loss:

| Model | Training loss |
|---|---|
| Brier model | Brier score: mean of (y − p)² |
| Econ model | Weighted Brier score: weight 3 for defaults (y = 1), weight 1 otherwise |

The forward pass, losses, gradients and optimiser are written by hand in numpy.
No autograd, deep-learning libraries, ready-made neural network implementations or
optimisation routines are used.

---

## Reproducing `predictions.npy`

Requires **Python 3.12**.

```powershell
# 1. create a virtual environment in the repo folder and install the packages
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

# 2. create a folder data/ in the repo and put the three CSV files from Canvas in it,
#    named exactly: data/X_trn.csv, data/Y_trn.csv, data/X_test.csv
#    (if your copy is called y_trn.csv, rename it to Y_trn.csv: Mac/Linux are case-sensitive)

# 3. train both final models and write predictions.npy
.venv\Scripts\python main.py
```

On Mac/Linux, use `.venv/bin/python` instead of `.venv\Scripts\python`.

`main.py` takes a few seconds and ends with `all checks passed`. Output:
`predictions.npy`, shape (5000, 2); column 0 = Brier model, column 1 = econ model,
rows in `X_test.csv` order. All randomness is seeded, so repeated runs give identical predictions.

`data/` and `predictions.npy` are in `.gitignore` and are not part of the repository.

---

## Project structure

```
Machine-Learning-Assignment/
├── data/                    # CSV files from Canvas (not in git)
├── src/                     # the network and training code
│   ├── preprocessing.py     # signed log + standardisation (fit / transform)
│   ├── validation.py        # stratified k-fold splits
│   ├── losses.py            # (weighted) Brier loss and its gradient
│   ├── network.py           # network: init, forward pass, backward pass
│   ├── optim.py             # Adam optimiser
│   ├── train.py             # training loop: minibatches, early stopping
│   └── cv.py                # cross-validation of one hyperparameter setting
├── notebooks/
│   ├── data_exploration.ipynb   # exploratory data analysis
│   ├── checks.ipynb             # tests of the src/ code, incl. gradient check
│   └── tuning.ipynb             # grid search (grid 1, grid 2) and model selection
├── tuning/
│   ├── grid1.csv            # grid search results
│   ├── grid2.csv            # edge check around the grid-1 winners
│   └── seed_check.csv       # best settings repeated over 5 seeds
├── results/                 # output of analysis.py (tables and figure for the report)
├── main.py                  # final run: CSVs -> predictions.npy
├── seed_check.py            # robustness check of the tuning over 5 seeds
├── analysis.py              # validation analysis for the report
├── requirements.txt
└── README.md
```

| Script | What it does | Writes | Runtime |
|---|---|---|---|
| `main.py` | trains both final models, predicts `X_test` | `predictions.npy` | seconds |
| `seed_check.py` | repeats 5-fold CV of the best settings over 5 seeds | `tuning/seed_check.csv` | ~5–10 min |
| `analysis.py` | 2×2 table, error balance, prediction histograms (5 seeds, out-of-fold) | `results/` | ~2–3 min |

All scripts run from the repository's top folder and use only the training data for any
choice; `X_test.csv` is read only by `main.py`, for the final predictions.

---

## Method

### Data and preprocessing (`src/preprocessing.py`)

- 25,000 training observations, 5,000 test observations, 23 anonymised integer features,
  no missing values. Default rate: **0.2212**.
- Heavy-tailed features (X01, X02, X08–X12, X14, X18–X21, X23; values up to ~1.7 million)
  are transformed by a signed log, sign(x) · log(1 + |x|).
- All features are then standardised to mean 0 and standard deviation 1.
- `fit` estimates the means and standard deviations on training data only; `transform`
  applies them unchanged to validation and test data.

### Network (`src/network.py`, `src/losses.py`)

- One hidden layer of 32 ReLU units and a sigmoid output. The number of layers is
  configurable via `hidden`, e.g. `(32,)` or `(32, 16)`.
- He initialisation for the hidden layer; hidden biases start at 0.01.
- Small output weights and an output bias equal to the logit of the constant prediction that
  is optimal under the model's loss: the default rate π for the Brier model, 3π/(1 + 2π)
  for the econ model.
- Loss: mean of w · (y − p)², with w = 1 (Brier) or w = 3 for defaults (econ).
  Gradient w.r.t. the sigmoid input: −(2/n) · w · (y − p) · p(1 − p).
- Backpropagation is verified with a finite-difference gradient check (`notebooks/checks.ipynb`):
  worst relative error ≤ 6.2e-5 for 0, 1 and 2 hidden layers and both losses.

### Optimisation (`src/optim.py`, `src/train.py`)

- Adam (β₁ = 0.9, β₂ = 0.999, ε = 1e-8) on minibatches, reshuffled every epoch.
- Early stopping: stop after 10 epochs without improvement on the early-stopping set
  (at most 200 epochs) and keep the parameters of the best epoch.
- No L2 penalty.

### Validation (`src/validation.py`, `src/cv.py`)

Stratified 5-fold cross-validation; every fold keeps the 22.1% default rate. Within each fold:

| Part | Size | Used for |
|---|---|---|
| Gradient set | 90% of the training part (~18,000) | gradients; fitting the preprocessing |
| Early-stopping set | 10% of the training part (~2,000) | deciding when to stop |
| Validation fold | 5,000 | the reported score only |

Every CV run scores the validation predictions under both losses.

### Final run (`main.py`)

Same procedure as within a CV fold, on all training data: a stratified 90/10 split
(22,500 for gradients, 2,500 for early stopping), preprocessing fitted on the 90%,
both models trained with the final settings, then `X_test` predicted.

---

## Hyperparameter tuning

**Grid 1** (`tuning/grid1.csv`, `notebooks/tuning.ipynb`): all 24 combinations, for both models.

| Hyperparameter | Candidate values |
|---|---|
| hidden | (16,), (32,), (64,), (32, 16) |
| learning rate | 0.0003, 0.001, 0.003 |
| batch size | 128, 512 |

Both models must share one architecture, so the architecture is chosen on a common scale:
per model the relative improvement over its best constant prediction, 1 − L / L_const, and
the architecture with the highest average across the two models. This gave `(32,)`; all
architectures were within CV noise of each other.

**Grid 2** (`tuning/grid2.csv`): an edge check around grid-1 winners at the edge of the grid
(Brier: lr ∈ {0.003, 0.01} × batch ∈ {512, 1024}; econ: lr 0.001 × batch ∈ {64, 128}).
No setting improved the loss by more than 0.0003.

**Seed check** (`tuning/seed_check.csv`, `seed_check.py`): the best settings repeated over
5 seeds (new folds and initial weights per seed). The remaining differences in learning rate
and batch size were within seed noise, e.g. for the econ model:

| Econ model, `(32,)` | Econ loss, mean over 5 seeds | SD |
|---|---|---|
| lr 0.001, batch 128 | 0.27368 | 0.00030 |
| lr 0.003, batch 512 | 0.27372 | 0.00047 |

Both models therefore use the same training settings, so they differ only in the loss.

### Final settings

| | Architecture | Learning rate | Batch size |
|---|---|---|---|
| Brier model | (32,) | 0.003 | 512 |
| Econ model | (32,) | 0.003 | 512 |

---

## Results (`analysis.py`, `results/`)

Out-of-fold predictions from 5-fold CV, repeated over 5 seeds, final settings.

### 2×2 validation table (mean over 5 seeds; SD in brackets)

| Trained on \ evaluated with | Brier score | Econ loss |
|---|---|---|
| Brier score | **0.1370** (0.0002) | 0.3298 (0.0016) |
| Econ loss | 0.1723 (0.0013) | **0.2737** (0.0005) |

For reference, the best constant prediction scores 0.1723 (Brier) and 0.3583 (econ loss).

### Prediction distribution and error balance

| | Brier model | Econ model |
|---|---|---|
| Mean prediction | 0.221 | 0.402 |
| Mean prediction, defaults | 0.393 | 0.598 |
| Mean prediction, non-defaults | 0.172 | 0.346 |
| MSE, defaults | 0.436 | 0.229 |
| MSE, non-defaults | 0.052 | 0.156 |

### Theory check

For a true default probability π, the econ loss is minimised at p* = 3π/(1 + 2π), the Brier
score at p* = π. Passing the Brier model's out-of-fold predictions through 3p/(1 + 2p)
(first seed) gives:

| | Brier predictions through 3p/(1 + 2p) | Econ model |
|---|---|---|
| Mean prediction | 0.395 | 0.402 |
| Econ loss | 0.2764 | 0.2736 |
| Correlation | 0.976 | |

The figure `results/hist_predictions.pdf` shows (a) the histograms of both models'
out-of-fold predictions and (b) the econ model's prediction against the Brier model's for each
observation, with the curve 3p/(1 + 2p).

### Final run (`main.py`)

| Model | Stopped at epoch | Early-stopping loss | Mean test prediction |
|---|---|---|---|
| Brier | 23 | 0.1389 | 0.218 |
| Econ | 24 | 0.2799 | 0.402 |
