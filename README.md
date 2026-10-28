# Predicting Battery State of Health from Charging Data

ECE 5831, Fall 2026. Neural networks that estimate a lithium-ion cell's state of health (SoH) from part
of one charging session, always tested on a cell the model has never seen.

Data: the NASA battery aging dataset, Kaggle CSV distribution
([kaggle.com/datasets/patrickfleith/nasa-battery-dataset](https://www.kaggle.com/datasets/patrickfleith/nasa-battery-dataset)).
Only the four room-temperature cells B0005, B0006, B0007 and B0018 are used.

## What is in here

```
run_all.py              one command runs everything (or one step at a time)
src/batterysoh/
  config.py             cells, voltages, feature names: the only place constants live
  data.py               step 1: raw records -> one row per cycle (+ charging curves, LSTM sequences)
  scoring.py            step 2: leave-one-cell-out and random-split scoring, used by every model
  models.py             linear baseline, feed-forward network, 1D CNN, LSTM (Keras)
  train.py              step 3: tune, refit and score every model; input ablation
  analysis.py           step 4: tables, figures, SUMMARY.md
results/                outputs of the run shipped with this folder (see "Results" below)
notebooks/walkthrough.ipynb   a short tour of the project that reads results/ (does not retrain)
docs/                   proposal, roadmap and final report (PDF)
requirements.txt
```

## How to run it

1. **Python.** Use the course conda environment, then install the packages:

   ```
   conda activate ece-5831-2026
   pip install -r requirements.txt
   ```
   (`tensorflow-cpu` is about 300 MB. Any TensorFlow 2.16+ works; Keras 3 comes with it.)

2. **Data.** Download the dataset from the Kaggle page (free account) and unzip it. You get a folder
   with `metadata.csv`, `data/` and `extra_infos/`. About 585 MB.

3. **Smoke test** (3–5 minutes): checks that everything works end to end with a reduced search.

   ```
   python run_all.py all --data "C:\path\to\nasa-battery-dataset" --quick
   ```

4. **Full run** (about 40–60 minutes on a laptop, CPU only):

   ```
   python run_all.py all --data "C:\path\to\nasa-battery-dataset"
   ```

   Or one step at a time: `prepare` (needs `--data`), `train`, `analyze`. Each step reads what the
   previous one wrote to `results/` (change the folder with `--results`).

Everything that matters ends up in `results/`:

| File | What it is |
|---|---|
| `cycles.csv` | one row per cycle: cell, cycle number, measured capacity, SoH, the charging indicators |
| `curves.npz` | the charging curves fed to the CNN (voltage and current, 360 samples at 10 s) |
| `results.json` | every score, per cell and per seed, plus the tuning log |
| `predictions.csv` | held-out predictions of every model for every cycle |
| `tables/*.md`, `tables/*.csv` | model comparison, RMSE per cell, RMSE by SoH range, input ablation, tuning log |
| `figures/*.png` | capacity fade, random-split vs unseen-cell gap, predictions, per-cell bars, ablation |
| `SUMMARY.md` | the headline numbers in words |

## How the project works

**Label.** For every discharge, SoH = measured capacity / 2.0 Ah × 100. The experiments stopped near
70 % (NASA's end-of-life criterion, 1.4 Ah).

**Inputs** come only from the charge just before that discharge, and mainly from the part of it that
every charging session passes through, the 3.95–4.15 V window:

* *Hand-made indicators* (7 numbers): seconds from 3.95 to 4.05 V, from 4.05 to 4.15 V, from 4.15 V to the
  end of constant current; seconds in the constant-voltage phase for the current to fall to 1.0, 0.5 and
  0.25 A; temperature rise across the window. Used by linear regression, the feed-forward network and
  (as a history of the last 5 cycles) the LSTM.
* *The charging curve itself*: voltage and current sampled every 10 s for 60 minutes from the moment
  the cell reaches 3.95 V. Used by the 1D CNN.

Two reference inputs are scored but are not fair partial-charge inputs: the cycle number, and the
total constant-current time (which needs a charge from an empty cell).

**Models.** Linear regression (baseline); a feed-forward network with hidden layers of 20, 10 and 5
units (the architecture of an earlier ECE 5831 project); a small 1D convolutional network; an LSTM.

**Scoring** (the part that matters). Leave-one-cell-out: train on three cells, test on the fourth,
four rotations. For the neural networks, hyperparameters (four settings each) and the number of
epochs are chosen by an inner leave-one-cell-out over the three training cells (each serves once as
the validation cell); the model is then refitted on all three and scored on the unseen cell,
averaged over 5 random initializations. Every
model is also scored on a random 70/30 split of cycles, the usual (easier) test, so the gap between
the two is measured. Errors are in SoH points (1 point = 0.02 Ah).

**Rules kept throughout.** The test cell is never used for training, tuning or scaling the inputs.
Nothing from the discharge being predicted is an input (its duration *is* the capacity
measurement). Cycles with an unusable charge record (12 of 636) are dropped by one fixed rule before
any model is trained.

## Results of the shipped run

RMSE in SoH points (1 point = 0.02 Ah), lower is better:

| Model | Inputs | Random split | Unseen cell |
|---|---|---|---|
| Cycle count (reference) | cycle number | 3.60 | 4.47 |
| Linear, full charge (reference) | 7 indicators + full CC time | 0.97 | 1.32 |
| **Linear regression (baseline)** | 7 charging indicators | 1.62 | **2.66** |
| Feed-forward network | 7 charging indicators | 0.72 | 2.89 |
| 1D CNN | charging curve | 1.98 | 3.35 |
| LSTM | indicators of last 5 cycles | 0.54 | 3.10 |

* On a cell it has never seen, plain linear regression on the seven charging indicators is the hardest
  model to beat (2.66). The feed-forward network beat it on three of the four cells but lost badly on
  B0018 (6.24 vs 2.45), which decides the mean.
* The random split flatters every model, by 1.6x (linear) to 5.8x (LSTM).
* The time to climb from 3.95 to 4.05 V carries most of the health information: without it the linear
  model's error rises from 2.66 to 6.35.

Full tables, per-cell numbers, the tuning log and the written summary are in `results/`; the final
report is in `docs/`. Linear-regression rows are deterministic; network rows can move by a few tenths
between machines and library versions.

## Reusing the code

```python
import sys; sys.path.insert(0, "src")
from batterysoh import data, config as C
tab, curves = data.load_prepared("results")      # after `python run_all.py prepare ...`
usable = data.usable_rows(tab)
X = data.feature_matrix(usable, C.PARTIAL_FEATURES)
y = usable["soh_pct"].to_numpy()
```
