"""Step 4 of the pipeline: tables, figures and a written summary from results.json and predictions.csv.
Everything here is derived; rerunning it never changes a score.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import config as C

# --- chart style: thin marks, hairline grid, text in ink colors, a validated blue ramp for ordered series
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CELL_COLOR = {"B0005": "#2a78d6", "B0006": "#eb6834", "B0007": "#1baf7a", "B0018": "#eda100"}
EXTRA_COLORS = ["#7c4dff", "#d6336c", "#0e9aa7", "#8d6e63", "#5c6bc0", "#c0ca33", "#ff7043", "#26a69a"]


def cell_color(cell: str) -> str:
    """The four default cells keep their colors; any other cell gets one from EXTRA_COLORS in list order."""
    if cell in CELL_COLOR:
        return CELL_COLOR[cell]
    extra = [c for c in C.CELLS if c not in CELL_COLOR]
    return EXTRA_COLORS[extra.index(cell) % len(EXTRA_COLORS)]
MODEL_COLOR = {"linear": "#2a78d6", "ffn": "#eb6834", "cnn": "#1baf7a", "lstm": "#eda100"}
LIGHT_BLUE, DARK_BLUE = "#86b6ef", "#184f95"
MAIN = ["linear", "ffn", "cnn", "lstm"]
ORDER = ["cycle_count", "linear_full", "linear", "ffn", "cnn", "lstm"]
SHORT = {"cycle_count": "Cycle count (reference)", "linear_full": "Linear, full charge (reference)",
         "linear": "Linear regression", "ffn": "Feed-forward network", "cnn": "1D CNN", "lstm": "LSTM"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.75, "axes.labelcolor": INK2, "axes.labelsize": 9,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 5, "ytick.major.pad": 5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": False, "legend.fontsize": 8.5,
    })
    return plt


def _save(fig, path):
    fig.tight_layout(pad=0.5)
    fig.savefig(path, dpi=200)
    import matplotlib.pyplot as plt
    plt.close(fig)


# ------------------------------------------------------------------------------------------ tables
def load_results(results_dir):
    R = json.load(open(os.path.join(results_dir, C.RESULTS_JSON)))
    P = pd.read_csv(os.path.join(results_dir, C.PREDICTIONS_CSV))
    T = pd.read_csv(os.path.join(results_dir, C.CYCLES_CSV))
    return R, P, T


def comparison_table(R) -> pd.DataFrame:
    rows = []
    for k in ORDER:
        if k not in R["models"]:
            continue
        m = R["models"][k]
        lo, ra = m["loco"], m["random"]
        rows.append({"model": SHORT[k], "inputs": m["inputs"],
                     "random_split_rmse": ra["mean"]["rmse"], "unseen_cell_rmse": lo["mean"]["rmse"],
                     "unseen_cell_mae": lo["mean"]["mae"], "unseen_cell_max_err": lo["mean"]["max_err"],
                     "unseen_rmse_spread_over_seeds": f"{lo['rmse_spread_over_seeds'][0]:.2f} to {lo['rmse_spread_over_seeds'][1]:.2f}",
                     "gap_x": lo["mean"]["rmse"] / ra["mean"]["rmse"]})
    return pd.DataFrame(rows)


def per_cell_table(R) -> pd.DataFrame:
    rows = []
    for k in ORDER:
        if k in R["models"]:
            rows.append({"model": SHORT[k], **{c: R["models"][k]["loco"]["per_cell"][c]["mean"]["rmse"] for c in C.CELLS}})
    return pd.DataFrame(rows)


def by_range_table(P) -> pd.DataFrame:
    rows = []
    hi, lo = P.soh_pct >= 80, P.soh_pct < 80
    for k in ORDER:
        col = f"pred_{k}"
        if col in P:
            e = P[col] - P.soh_pct
            rows.append({"model": SHORT[k], "rmse_soh_80_and_above": float(np.sqrt(np.mean(e[hi] ** 2))),
                         "rmse_soh_below_80": float(np.sqrt(np.mean(e[lo] ** 2))),
                         "n_cycles_80_and_above": int(hi.sum()), "n_cycles_below_80": int(lo.sum())})
    return pd.DataFrame(rows)


def ablation_table(R) -> pd.DataFrame:
    rows = []
    for feat in C.PARTIAL_FEATURES:
        row = {"input_removed": feat}
        for k in ("linear", "ffn"):
            if k in R["ablation"]:
                a = R["ablation"][k]
                row[f"{k}_rmse_without"] = a["drop_one_rmse"][feat]
                row[f"{k}_change"] = a["drop_one_rmse"][feat] - a["all_inputs_rmse"]
        rows.append(row)
    base = {"input_removed": "(none: all inputs)"}
    for k in ("linear", "ffn"):
        if k in R["ablation"]:
            base[f"{k}_rmse_without"] = R["ablation"][k]["all_inputs_rmse"]
            base[f"{k}_change"] = 0.0
    return pd.DataFrame([base] + rows)


def tuning_table(R) -> pd.DataFrame:
    rows = []
    for k in MAIN[1:]:
        if k in R["models"]:
            for e in R["models"][k]["loco"]["tuning_log"]:
                rows.append({"model": SHORT[k], "test_cell": e["test"], "config": json.dumps(e["config"]),
                             **{f"val_rmse_{c}": (e["val_rmse_per_cell"] or {}).get(c) for c in C.CELLS},
                             "mean_val_rmse": e["val_rmse"], "epochs": e["best_epoch"]})
    return pd.DataFrame(rows)


def _md(df: pd.DataFrame, floatfmt=".2f") -> str:
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else format(v, floatfmt))
    cols = list(d.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in d.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


# ----------------------------------------------------------------------------------------- figures
def fig_capacity_fade(T, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.set_axisbelow(True); ax.grid(axis="y", color=GRID, linewidth=0.75)
    ax.axhline(C.EOL_SOH, color=MUTED, linewidth=0.9)
    ax.text(1, C.EOL_SOH - 1, "End-of-life criterion: 70% (1.4 Ah)", color=INK2, fontsize=8, va="top")
    for cell in C.CELLS:
        g = T[T.battery == cell]
        ax.plot(g.cycle, g.soh_pct, color=cell_color(cell), linewidth=1.5, label=f"{cell} (cut-off {C.CUTOFF_V[cell]} V)")
    ax.set_xlabel("Discharge cycle"); ax.set_ylabel("State of health (100% = 2.0 Ah)")
    ax.set_yticks(range(60, 101, 10)); ax.set_yticklabels([f"{v}%" for v in range(60, 101, 10)])
    ax.legend(ncol=2, loc="upper right", labelcolor=INK2)
    _save(fig, path)


def fig_random_vs_unseen(R, path):
    plt = _plt()
    from matplotlib.lines import Line2D
    keys = [k for k in ORDER if k in R["models"]]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(keys) + 1.3))
    ax.set_axisbelow(True); ax.grid(axis="x", color=GRID, linewidth=0.75)
    for row, k in enumerate(keys):
        y = len(keys) - 1 - row
        r, u = R["models"][k]["random"]["mean"]["rmse"], R["models"][k]["loco"]["mean"]["rmse"]
        ax.plot([r, u], [y, y], color=AXIS, linewidth=1.5, solid_capstyle="round", zorder=2)
        ax.plot(r, y, "o", color=LIGHT_BLUE, markersize=8, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        ax.plot(u, y, "o", color=DARK_BLUE, markersize=8, markeredgecolor="white", markeredgewidth=1.5, zorder=4)
        ax.annotate(f"{u:.1f}", (u, y), xytext=(8, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels([SHORT[k] for k in reversed(keys)], color=INK)
    ax.set_ylim(-0.6, len(keys) - 0.4); ax.set_xlim(0, None)
    ax.set_xlabel("RMSE in SoH points (lower is better)")
    ax.spines["bottom"].set_visible(False)
    handles = [Line2D([0], [0], marker="o", linestyle="none", color=c, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
               for c in (LIGHT_BLUE, DARK_BLUE)]
    fig.legend(handles, ["Random split of cycles", "Cell held out of training"], loc="upper right", ncol=2,
               labelcolor=INK2, bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(pad=0.5, rect=(0, 0, 1, 0.93)); fig.savefig(path, dpi=200); plt.close(fig)


def fig_predictions(R, P, path, best_neural):
    """Held-out predictions per cell: the linear baseline and the best neural network against the measurement."""
    plt = _plt()
    ncols = 2
    nrows = (len(C.CELLS) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.5, 2.6 * nrows), sharey=True, squeeze=False)
    for ax in axes.ravel()[len(C.CELLS):]:
        ax.set_visible(False)
    for ax, cell in zip(axes.ravel(), C.CELLS):
        g = P[P.battery == cell]
        ax.set_axisbelow(True); ax.grid(axis="y", color=GRID, linewidth=0.75)
        ax.plot(g.cycle, g.soh_pct, color=INK2, linewidth=1.6, label="Measured")
        ax.plot(g.cycle, g["pred_linear"], color=LIGHT_BLUE, linewidth=1.4, label=SHORT["linear"])
        ax.plot(g.cycle, g[f"pred_{best_neural}"], color=DARK_BLUE, linewidth=1.4, label=SHORT[best_neural])
        r_lin = R["models"]["linear"]["loco"]["per_cell"][cell]["mean"]["rmse"]
        r_nn = R["models"][best_neural]["loco"]["per_cell"][cell]["mean"]["rmse"]
        ax.set_title(f"{cell} held out: linear {r_lin:.1f}, {SHORT[best_neural]} {r_nn:.1f}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Discharge cycle")
    for row in axes:
        row[0].set_ylabel("SoH (%)")
    axes[0, 0].legend(loc="lower left", labelcolor=INK2)
    _save(fig, path)


def fig_per_cell(R, path):
    plt = _plt()
    keys = [k for k in MAIN if k in R["models"]]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.set_axisbelow(True); ax.grid(axis="y", color=GRID, linewidth=0.75)
    w = 0.72 / len(keys)
    top = 0
    for j, k in enumerate(keys):
        vals = [R["models"][k]["loco"]["per_cell"][c]["mean"]["rmse"] for c in C.CELLS]
        top = max(top, max(vals))
        xs = np.arange(len(C.CELLS)) + (j - (len(keys) - 1) / 2) * w
        ax.bar(xs, vals, width=w * 0.85, color=MODEL_COLOR[k], label=SHORT[k])
    ax.set_xticks(range(len(C.CELLS))); ax.set_xticklabels([f"{c} held out" for c in C.CELLS], color=INK)
    ax.set_ylim(0, top * 1.12); ax.set_ylabel("RMSE in SoH points")
    fig.legend(ncol=4, loc="upper center", labelcolor=INK2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.5, rect=(0, 0, 1, 0.92)); fig.savefig(path, dpi=200); plt.close(fig)


def fig_ablation(R, path):
    plt = _plt()
    keys = [k for k in ("linear", "ffn") if k in R["ablation"]]
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.set_axisbelow(True); ax.grid(axis="x", color=GRID, linewidth=0.75)
    h = 0.8 / len(keys)
    for j, k in enumerate(keys):
        a = R["ablation"][k]
        vals = [a["drop_one_rmse"][f] - a["all_inputs_rmse"] for f in C.PARTIAL_FEATURES]
        ys = np.arange(len(C.PARTIAL_FEATURES)) + (j - (len(keys) - 1) / 2) * h
        ax.barh(ys, vals, height=h * 0.75, color=MODEL_COLOR[k], label=f"{SHORT[k]} (all inputs: {a['all_inputs_rmse']:.2f})")
    ax.axvline(0, color=AXIS, linewidth=0.9)
    ax.set_yticks(range(len(C.PARTIAL_FEATURES))); ax.set_yticklabels(C.PARTIAL_FEATURES, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("Change in unseen-cell RMSE when the input is removed (positive = the input helped)")
    ax.legend(loc="lower right", labelcolor=INK2)
    _save(fig, path)


# ----------------------------------------------------------------------------------------- summary
def write_summary(R, comp, per_cell, by_range, abl, path):
    meta = R["_meta"]
    main = comp[comp.model.isin([SHORT[k] for k in MAIN])]
    best = main.sort_values("unseen_cell_rmse").iloc[0]
    lin = comp[comp.model == SHORT["linear"]].iloc[0]
    neural = main[main.model != SHORT["linear"]]
    beat = neural[neural.unseen_cell_rmse < lin.unseen_cell_rmse]
    hardest = per_cell[per_cell.model.isin([SHORT[k] for k in MAIN])][C.CELLS].mean().idxmax()
    lines = [
        "# Results summary", "",
        f"Generated {meta['created']} from {meta['n_usable']} usable cycles of {meta['n_cycles']} "
        f"({', '.join(f'{c}: {n}' for c, n in meta['usable_per_cell'].items())}). "
        f"Seeds per model: {meta['seeds']}; random splits: {meta['n_random_splits']}"
        + (" (QUICK MODE: reduced search, not final numbers)" if meta["quick_mode"] else "") + ".", "",
        "## Headline", "",
        f"- Best model on a cell it has never seen: **{best.model}**, RMSE **{best.unseen_cell_rmse:.2f}** SoH points "
        f"(MAE {best.unseen_cell_mae:.2f}, worst single error {best.unseen_cell_max_err:.1f}).",
        f"- The linear baseline on the same partial-charge inputs scores {lin.unseen_cell_rmse:.2f} on an unseen cell.",
        (f"- Neural models that beat the baseline on unseen cells: {', '.join(beat.model)}." if len(beat)
         else "- No neural model beat the linear baseline on unseen cells."),
        f"- Random-split scores are {main.gap_x.min():.1f}x to {main.gap_x.max():.1f}x lower than unseen-cell scores "
        f"for the same models: the usual test flatters every model, the flexible ones most.",
        f"- Hardest cell to predict when held out: {hardest} (highest average RMSE across the four models).",
        "",
        "## Model comparison (RMSE in SoH points, lower is better)", "", _md(comp),
        "", "## RMSE per held-out cell", "", _md(per_cell),
        "", "## RMSE by SoH range (held-out predictions)", "", _md(by_range),
        "", "## Input ablation (unseen-cell RMSE without each input)", "", _md(abl),
        "", "Reference rows: *cycle count* shows what age alone predicts; *full charge* adds the total "
        "constant-current time, which needs a charge from an empty cell and so is not a fair partial-charge input.",
    ]
    open(path, "w").write("\n".join(lines) + "\n")


def run_analysis(results_dir: str, log=print) -> None:
    R, P, T = load_results(results_dir)
    tdir, fdir = os.path.join(results_dir, "tables"), os.path.join(results_dir, "figures")
    os.makedirs(tdir, exist_ok=True); os.makedirs(fdir, exist_ok=True)
    comp, pc, br, abl, tun = comparison_table(R), per_cell_table(R), by_range_table(P), ablation_table(R), tuning_table(R)
    for name, df in (("comparison", comp), ("per_cell", pc), ("by_soh_range", br), ("ablation", abl), ("tuning_log", tun)):
        df.to_csv(os.path.join(tdir, f"{name}.csv"), index=False)
        open(os.path.join(tdir, f"{name}.md"), "w").write(_md(df) + "\n")
    neural = [k for k in MAIN[1:] if k in R["models"]]
    best_neural = min(neural, key=lambda k: R["models"][k]["loco"]["mean"]["rmse"])
    fig_capacity_fade(T, os.path.join(fdir, "fig1_capacity_fade.png"))
    fig_random_vs_unseen(R, os.path.join(fdir, "fig2_random_vs_unseen.png"))
    fig_predictions(R, P, os.path.join(fdir, "fig3_predictions_per_cell.png"), best_neural)
    fig_per_cell(R, os.path.join(fdir, "fig4_rmse_per_cell.png"))
    fig_ablation(R, os.path.join(fdir, "fig5_input_ablation.png"))
    write_summary(R, comp, pc, br, abl, os.path.join(results_dir, "SUMMARY.md"))
    log(f"Wrote tables/, figures/ and SUMMARY.md to {results_dir}")
    log("\n" + _md(comp[["model", "random_split_rmse", "unseen_cell_rmse", "unseen_cell_mae", "unseen_cell_max_err"]]))
