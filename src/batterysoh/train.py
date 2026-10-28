"""Step 3 of the pipeline: the experiment. Tunes, refits and scores every model, then writes
results.json (all scores and the tuning log) and predictions.csv (per-cycle held-out predictions).
"""
from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from .models import MODEL_SPECS, make_model
from .scoring import run_loco, run_loco_fixed, run_random_split

NEURAL = ("ffn", "cnn", "lstm")


def _inputs(usable: pd.DataFrame, curves_usable: np.ndarray) -> dict:
    return {
        "features": D.feature_matrix(usable, C.PARTIAL_FEATURES),
        "features_full": D.feature_matrix(usable, C.FULL_CHARGE_FEATURES),
        "cycle": usable[["cycle"]].to_numpy(np.float32),
        "curves": curves_usable,
        "sequences": D.sequence_matrix(usable, C.PARTIAL_FEATURES),
    }


def run_experiment(results_dir: str, seeds: int = 5, n_random_splits: int = 5, quick: bool = False,
                   models=("linear", "ffn", "cnn", "lstm"), log=print) -> dict:
    t_start = time.time()
    tab, curves = D.load_prepared(results_dir)
    usable = D.usable_rows(tab)
    curves_usable = curves[tab.index[tab["usable"]].to_numpy()]
    y = usable["soh_pct"].to_numpy(np.float64)
    cells = usable["battery"].to_numpy()
    X = _inputs(usable, curves_usable)
    kw = dict(max_epochs=60, patience=15) if quick else {}
    if quick:
        seeds, n_random_splits = min(seeds, 2), min(n_random_splits, 2)
    abl_seeds = 1 if quick else 3

    results = {"_meta": {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "quick_mode": quick, "seeds": seeds, "n_random_splits": n_random_splits,
        "n_cycles": int(len(tab)), "n_usable": int(len(usable)),
        "usable_per_cell": {c: int((cells == c).sum()) for c in C.CELLS},
        "partial_features": C.PARTIAL_FEATURES, "full_charge_features": C.FULL_CHARGE_FEATURES,
        "curve": {"len": C.CURVE_LEN, "step_s": C.CURVE_STEP_S, "channels": list(C.CURVE_CHANNELS)},
        "lstm_history": C.LSTM_HISTORY, "cells": D.describe_cells(tab).to_dict(orient="records"),
        "python": platform.python_version(),
    }, "models": {}, "ablation": {}}
    preds = usable[["battery", "cycle", "soh_pct"]].copy()

    def family(name, inputs_key, label, grid=None):
        t0 = time.time()
        spec = MODEL_SPECS.get(name, {})
        grid = grid if grid is not None else spec["grid"]
        if quick:
            grid = grid[:2]
        base = "linear" if name not in NEURAL else name
        mk = lambda cfg, seed: make_model(base, cfg, seed, **(kw if base in NEURAL else {}))
        log(f"\n{label}  (inputs: {inputs_key})")
        loco = run_loco(mk, grid, X[inputs_key], y, cells, seeds=seeds, log=log)
        rand = run_random_split(mk, loco["common_config"], X[inputs_key], y, n_splits=n_random_splits, log=log)
        preds[f"pred_{name}"] = loco.pop("predictions")
        results["models"][name] = {"label": label, "inputs": inputs_key, "loco": loco, "random": rand,
                                   "seconds": round(time.time() - t0, 1)}
        return loco

    # --- reference rows: how much does a cycle count, or a full charge from empty, give away?
    family("cycle_count", "cycle", "Cycle count only (reference)", grid=[{}])
    family("linear_full", "features_full", "Linear regression, full-charge inputs (reference)", grid=[{}])
    # --- the four models of the proposal
    for name in models:
        loco = family(name, MODEL_SPECS[name]["inputs"], MODEL_SPECS[name]["label"])
        # --- input ablation for the two indicator models: drop one charging number at a time
        if name in ("linear", "ffn"):
            log(f"  ablation ({name}): dropping one input at a time")
            cfg, epochs = loco["common_config"], loco["common_epochs"]
            mk = lambda c, s: make_model(name, c, s, **(kw if name in NEURAL else {}))
            full = run_loco_fixed(mk, cfg, epochs, X["features"], y, cells, seeds=abl_seeds if name == "ffn" else 1)
            drop = {}
            for j, feat in enumerate(C.PARTIAL_FEATURES):
                Xd = np.delete(X["features"], j, axis=1)
                drop[feat] = run_loco_fixed(mk, cfg, epochs, Xd, y, cells, seeds=abl_seeds if name == "ffn" else 1)["mean"]["rmse"]
                log(f"    without {feat:14s}: RMSE {drop[feat]:.2f}")
            results["ablation"][name] = {"all_inputs_rmse": full["mean"]["rmse"], "drop_one_rmse": drop,
                                         "config": cfg, "epochs": epochs}

    results["_meta"]["total_seconds"] = round(time.time() - t_start, 1)
    with open(os.path.join(results_dir, C.RESULTS_JSON), "w") as f:
        json.dump(results, f, indent=1)
    preds.to_csv(os.path.join(results_dir, C.PREDICTIONS_CSV), index=False)
    log(f"\nWrote {C.RESULTS_JSON} and {C.PREDICTIONS_CSV} to {results_dir} in {results['_meta']['total_seconds'] / 60:.1f} min")
    return results
