"""Step 2 of the pipeline: the scoring harness every model goes through.

Two scores for every model, always reported side by side:

* leave-one-cell-out (LOCO): train on three cells, test on the fourth, four rotations. Hyperparameters
  and the number of epochs are chosen by an inner leave-one-cell-out over the three training cells
  (each serves once as the validation cell); the test cell is never used. Then the model is refitted
  on all three training cells and scored on the test cell.
* random split: cycles from all cells shuffled, 70 % train / 30 % test. This is the usual (easier)
  test; the gap between the two scores is one of the project's results.

Scores are in SoH points (1 point = 1 % of rated capacity = 0.02 Ah).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split

from . import config as C


@dataclass
class Rotation:
    test: str
    train: list[str]    # the three other cells; each serves in turn as the validation cell during tuning


def rotations(cells: list[str] = C.CELLS) -> list[Rotation]:
    return [Rotation(test=test, train=[c for c in cells if c != test]) for test in cells]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = np.asarray(y_pred, float).ravel() - np.asarray(y_true, float).ravel()
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
            "max_err": float(np.max(np.abs(err)))}


def _mean_metrics(ms: list[dict]) -> dict:
    return {k: float(np.mean([m[k] for m in ms])) for k in ("rmse", "mae", "max_err")}


def run_loco(make_model, grid: list[dict], X: np.ndarray, y: np.ndarray, cells: np.ndarray,
             seeds: int = 5, tune_seed: int = 0, log=print) -> dict:
    """Leave-one-cell-out score of one model family.

    make_model(cfg, seed) -> an estimator with fit(X, y, X_val=None, y_val=None, epochs=None),
    predict(X), attributes needs_validation (bool) and best_epoch (int or None).

    Tuning is an inner leave-one-cell-out over the three training cells: for every config, each
    training cell serves once as the validation cell (fit on the other two, early-stop on it). The
    config with the lowest mean validation RMSE wins, with the median of its three best epoch counts.
    The model is then refitted on all three training cells and scored on the test cell, `seeds` times.
    Returns per-rotation results, the tuning log, mean metrics, and per-cycle predictions
    (averaged over seeds) in the order of X.
    """
    pred_mean = np.full(len(y), np.nan)
    per_cell, tuning_log, per_seed_mean_rmse = {}, [], np.zeros(seeds)
    for rot in rotations():
        tr, te = cells != rot.test, cells == rot.test
        # --- tuning on the training cells only (the test cell is never touched)
        best = None
        for cfg in grid:
            m0 = make_model(cfg, tune_seed)
            if not m0.needs_validation:
                entry = {"test": rot.test, "config": cfg, "val_rmse_per_cell": None, "val_rmse": None, "best_epoch": None}
            else:
                val_rmse, epochs = {}, []
                for val in rot.train:
                    va = cells == val
                    fit_on = tr & ~va
                    m = make_model(cfg, tune_seed)
                    m.fit(X[fit_on], y[fit_on], X[va], y[va])
                    val_rmse[val] = metrics(y[va], m.predict(X[va]))["rmse"]
                    epochs.append(m.best_epoch)
                entry = {"test": rot.test, "config": cfg, "val_rmse_per_cell": val_rmse,
                         "val_rmse": float(np.mean(list(val_rmse.values()))), "best_epoch": int(np.median(epochs))}
            tuning_log.append(entry)
            if best is None or (entry["val_rmse"] is not None and entry["val_rmse"] < best["val_rmse"]):
                best = entry
        # --- refit on all three training cells with the chosen config, then score the unseen cell
        ms, preds = [], []
        for s in range(seeds):
            m = make_model(best["config"], s)
            m.fit(X[tr], y[tr], epochs=best["best_epoch"])
            p = m.predict(X[te])
            preds.append(p)
            ms.append(metrics(y[te], p))
            per_seed_mean_rmse[s] += ms[-1]["rmse"] / len(C.CELLS)
        pred_mean[te] = np.mean(preds, axis=0)
        per_cell[rot.test] = {"config": best["config"], "epochs": best["best_epoch"], "val_rmse": best["val_rmse"],
                              "mean": _mean_metrics(ms), "per_seed": ms}
        log(f"    held-out {rot.test}: RMSE {per_cell[rot.test]['mean']['rmse']:.2f}  "
            f"(config {best['config']}, epochs {best['best_epoch']})")
    chosen = Counter(tuple(sorted(per_cell[c]["config"].items())) for c in C.CELLS).most_common(1)[0][0]
    return {
        "per_cell": per_cell,
        "mean": _mean_metrics([per_cell[c]["mean"] for c in C.CELLS]),
        "rmse_spread_over_seeds": [float(per_seed_mean_rmse.min()), float(per_seed_mean_rmse.max())],
        "tuning_log": tuning_log,
        "common_config": dict(chosen),
        "common_epochs": int(np.median([per_cell[c]["epochs"] or 0 for c in C.CELLS])) or None,
        "predictions": pred_mean,
    }


def run_loco_fixed(make_model, cfg: dict, epochs, X: np.ndarray, y: np.ndarray, cells: np.ndarray,
                   seeds: int = 3) -> dict:
    """Leave-one-cell-out with a fixed config and epoch count (no tuning). Used for the input ablation,
    where only the inputs change and the tuning is kept as in the full run."""
    per_cell = {}
    for rot in rotations():
        tr, te = cells != rot.test, cells == rot.test
        ms = []
        for s in range(seeds):
            m = make_model(cfg, s)
            m.fit(X[tr], y[tr], epochs=epochs)
            ms.append(metrics(y[te], m.predict(X[te])))
        per_cell[rot.test] = _mean_metrics(ms)
    return {"per_cell": per_cell, "mean": _mean_metrics(list(per_cell.values()))}


def run_random_split(make_model, cfg: dict, X: np.ndarray, y: np.ndarray, n_splits: int = 5,
                     test_size: float = 0.3, val_size: float = 0.15, log=print) -> dict:
    """Random 70/30 split of cycles, repeated n_splits times. Models that early-stop take a further
    val_size share of the training rows as their validation set."""
    ms = []
    for s in range(n_splits):
        idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=test_size, random_state=s)
        m = make_model(cfg, s)
        if m.needs_validation:
            idx_fit, idx_val = train_test_split(idx_tr, test_size=val_size, random_state=s)
            m.fit(X[idx_fit], y[idx_fit], X[idx_val], y[idx_val])
        else:
            m.fit(X[idx_tr], y[idx_tr])
        ms.append(metrics(y[idx_te], m.predict(X[idx_te])))
    out = {"mean": _mean_metrics(ms), "per_split": ms, "config": cfg}
    log(f"    random split: RMSE {out['mean']['rmse']:.2f}")
    return out
