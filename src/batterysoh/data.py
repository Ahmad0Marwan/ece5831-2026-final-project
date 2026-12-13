"""Step 1 of the pipeline: from the raw Kaggle records to one row per cycle.

The Kaggle folder holds metadata.csv (one row per record: a charge, a discharge or an impedance
test) and data/<uid>.csv (the measurements of that record). For each discharge of the four cells
we keep its measured capacity as the label and read the inputs from the charge just before it.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------------- locating the data
def find_dataset_dir(path: str) -> str:
    """Accept the folder that holds metadata.csv, or a folder one level above it."""
    if os.path.isfile(os.path.join(path, "metadata.csv")):
        return path
    for sub in sorted(os.listdir(path)):
        if os.path.isfile(os.path.join(path, sub, "metadata.csv")):
            return os.path.join(path, sub)
    raise SystemExit(f"metadata.csv not found in {path} or in its subfolders. "
                     "Point --data at the unzipped Kaggle download.")


def load_metadata(dataset_dir: str) -> pd.DataFrame:
    meta = pd.read_csv(os.path.join(dataset_dir, "metadata.csv"))
    missing = [c for c in C.CELLS if c not in set(meta["battery_id"])]
    if missing:
        raise SystemExit(f"Cells {missing} are missing from metadata.csv. Is this the right dataset?")
    return meta


def read_record(dataset_dir: str, filename: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(dataset_dir, "data", filename))


# --------------------------------------------------------------------------- reading one charge
def first_crossing(t: np.ndarray, y: np.ndarray, level: float, rising: bool = True) -> float:
    """Time at which y first crosses `level` (linear interpolation).
    NaN if the level is never reached, or if y is already past it at the first sample."""
    hit = np.where(y >= level)[0] if rising else np.where(y <= level)[0]
    if len(hit) == 0 or hit[0] == 0:
        return np.nan
    j = hit[0]
    return t[j - 1] + (level - y[j - 1]) * (t[j] - t[j - 1]) / (y[j] - y[j - 1])


def charge_features(df: pd.DataFrame) -> dict:
    """Hand-made indicators from one charge record (1.5 A constant current, then 4.2 V constant voltage).
    Returns {} when the record is unusable (truncated, no CC phase, or already above 3.95 V at the start)."""
    t = df["Time"].to_numpy(float)
    v = df["Voltage_measured"].to_numpy(float)
    i = df["Current_measured"].to_numpy(float)
    temp = df["Temperature_measured"].to_numpy(float)
    in_cc = i > C.CC_CURRENT_MIN
    if len(df) < 50 or in_cc.sum() < 10:
        return {}
    a = int(np.argmax(in_cc))                       # first constant-current sample
    b = len(i) - 1 - int(np.argmax(in_cc[::-1]))    # last constant-current sample
    tc, vc = t[a:b + 1], v[a:b + 1]
    t_lo = first_crossing(tc, vc, C.WIN_LO)
    t_mid = first_crossing(tc, vc, C.WIN_MID)
    t_hi = first_crossing(tc, vc, C.WIN_HI)
    if np.isnan(t_lo) or np.isnan(t_mid) or np.isnan(t_hi):
        return {}
    out = {
        "cc_v_start_v": float(vc[min(3, len(vc) - 1)]),
        "cc_total_s": float(tc[-1] - tc[0]),
        "t_395_405_s": float(t_mid - t_lo),
        "t_405_415_s": float(t_hi - t_mid),
        "t_415_cv_s": float(tc[-1] - t_hi),
        "temp_rise_c": float(temp[b] - np.interp(t_lo, t, temp)),
        "curve_t0_s": float(t_lo),
    }
    tv, iv = t[b:], i[b:]                           # constant-voltage phase: the current tapers
    for lv in C.CV_TAPER_LEVELS:
        key = f"cv_t_{str(lv).replace('.', 'p')}_s"
        out[key] = float(first_crossing(tv, iv, lv, rising=False) - tv[0])
    return out


def charge_curve(df: pd.DataFrame, t0: float) -> np.ndarray:
    """Voltage and current sampled every CURVE_STEP_S seconds for CURVE_HORIZON_S seconds from t0
    (the moment the cell reaches WIN_LO). Beyond the end of the record the last value is repeated."""
    t = df["Time"].to_numpy(float)
    grid = t0 + C.CURVE_STEP_S * np.arange(C.CURVE_LEN)
    v = np.interp(grid, t, df["Voltage_measured"].to_numpy(float))
    i = np.interp(grid, t, df["Current_measured"].to_numpy(float))
    return np.stack([v, i], axis=1).astype(np.float32)


def discharge_time(df: pd.DataFrame) -> float:
    """Seconds under the 2 A load. This IS the capacity measurement, so it is never an input."""
    t = df["Time"].to_numpy(float)
    i = df["Current_measured"].to_numpy(float)
    on = i < -1.0
    if on.sum() < 5:
        return np.nan
    a = int(np.argmax(on))
    b = len(i) - 1 - int(np.argmax(on[::-1]))
    return float(t[b] - t[a])


# --------------------------------------------------------------------------- the per-cycle table
def build_cycle_table(dataset_dir: str):
    """One row per discharge of every cell in C.CELLS, paired with the charge just before it.
    Returns (table, curves): curves[k] is the charging curve of table row k (NaN where unusable)."""
    meta = load_metadata(dataset_dir)
    rows, curves = [], []
    for cell in C.CELLS:
        recs = meta[meta["battery_id"] == cell].sort_values("test_id")
        last_charge, k = None, 0
        for _, r in recs.iterrows():
            if r["type"] == "charge":
                last_charge = r["filename"]
            elif r["type"] == "discharge":
                k += 1
                row = {"battery": cell, "cycle": k, "capacity_ah": pd.to_numeric(r["Capacity"], errors="coerce"),
                       "discharge_file": r["filename"], "charge_file": last_charge}
                row["dis_time_s"] = discharge_time(read_record(dataset_dir, r["filename"]))
                curve = np.full((C.CURVE_LEN, 2), np.nan, dtype=np.float32)
                if last_charge is not None:
                    cdf = read_record(dataset_dir, last_charge)
                    feats = charge_features(cdf)
                    if feats:
                        row.update(feats)
                        curve = charge_curve(cdf, feats["curve_t0_s"])
                rows.append(row)
                curves.append(curve)
                last_charge = None                  # a charge serves one discharge only
    tab = pd.DataFrame(rows)
    tab["soh_pct"] = 100.0 * tab["capacity_ah"] / C.RATED_AH
    lo, hi = C.CAPACITY_OK_AH
    tab["usable"] = (tab[C.FULL_CHARGE_FEATURES].notna().all(axis=1) & tab["capacity_ah"].notna()
                     & tab["capacity_ah"].between(lo, hi))
    return tab, np.stack(curves)


def usable_rows(tab: pd.DataFrame) -> pd.DataFrame:
    return tab[tab["usable"]].reset_index(drop=True)


# --------------------------------------------------------------------------- inputs for the models
def feature_matrix(tab: pd.DataFrame, features: list[str]) -> np.ndarray:
    return tab[features].to_numpy(np.float32)


def sequence_matrix(tab: pd.DataFrame, features: list[str], history: int = C.LSTM_HISTORY) -> np.ndarray:
    """For the LSTM: row k becomes the indicators of the last `history` usable cycles of the same cell,
    the current cycle last. Earlier cycles are repeated when a cell has fewer than `history` so far.
    Sequences never cross cells, so a held-out cell stays entirely unseen."""
    X = feature_matrix(tab, features)
    cycle = tab["cycle"].to_numpy()
    out = np.zeros((len(tab), history, X.shape[1]), dtype=np.float32)
    for cell, idx in tab.groupby("battery").indices.items():    # idx = row positions, not labels
        idx = idx[np.argsort(cycle[idx])]
        for pos, k in enumerate(idx):
            take = [idx[max(0, pos - h)] for h in range(history - 1, -1, -1)]
            out[k] = X[take]
    return out


def save_prepared(tab: pd.DataFrame, curves: np.ndarray, results_dir: str) -> None:
    os.makedirs(results_dir, exist_ok=True)
    tab.to_csv(os.path.join(results_dir, C.CYCLES_CSV), index=False)
    np.savez_compressed(os.path.join(results_dir, C.CURVES_NPZ), curves=curves)


def load_prepared(results_dir: str):
    tab = pd.read_csv(os.path.join(results_dir, C.CYCLES_CSV))
    curves = np.load(os.path.join(results_dir, C.CURVES_NPZ))["curves"]
    return tab, curves


def prepared_cells(results_dir: str) -> list[str]:
    """The cells that `prepare` wrote to results/cycles.csv, in order (so train/analyze use the same list)."""
    path = os.path.join(results_dir, C.CYCLES_CSV)
    if not os.path.isfile(path):
        raise SystemExit(f"{path} not found: run `python run_all.py prepare --data ...` first.")
    return list(pd.read_csv(path, usecols=["battery"])["battery"].drop_duplicates())


def describe_cells(tab: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cell in C.CELLS:
        g = tab[tab.battery == cell]
        below = g[g.capacity_ah < C.RATED_AH * C.EOL_SOH / 100]
        cutoff, ambient, load = C.CELL_INFO[cell]
        rows.append({"cell": cell, "cycles": int(len(g)), "usable": int(g.usable.sum()),
                     "cutoff_v": cutoff, "ambient_c": ambient, "discharge": load,
                     "first_ah": round(float(g.capacity_ah.iloc[0]), 3), "last_ah": round(float(g.capacity_ah.iloc[-1]), 3),
                     "first_cycle_below_70pct": int(below.cycle.iloc[0]) if len(below) else None})
    return pd.DataFrame(rows)
