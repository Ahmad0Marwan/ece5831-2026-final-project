#!/usr/bin/env python3
"""Writes notebooks/walkthrough.ipynb: a short, runnable tour of the project that reads the outputs
of `python run_all.py all ...` (it does not retrain the neural networks). Run this once after
editing the cells below; the notebook itself is what people open.
"""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell("""# Battery state of health from charging data: a walkthrough

This notebook reads the outputs of `python run_all.py all --data <kaggle folder>` (see the README)
and walks through the project step by step. It retrains only the fast linear baseline; the neural
network scores come from `results/results.json`.

Run the cells in order. The working directory is assumed to be the project folder's `notebooks/`."""))

cells.append(nbf.v4.new_code_cell("""import os, sys, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display

PROJECT = os.path.abspath("..")
sys.path.insert(0, os.path.join(PROJECT, "src"))
from batterysoh import config as C, data as D, scoring as S, analysis as A
from batterysoh.models import make_model

RESULTS = os.environ.get("BATTERYSOH_RESULTS", os.path.join(PROJECT, "results"))
tab, curves = D.load_prepared(RESULTS)
usable = D.usable_rows(tab)
print(f"{len(tab)} cycles, {len(usable)} usable")
D.describe_cells(tab)"""))

cells.append(nbf.v4.new_markdown_cell("""## 1. The label: state of health per cycle

Every discharge measures the capacity the cell could deliver. SoH = capacity / 2.0 Ah."""))

cells.append(nbf.v4.new_code_cell("""fig, ax = plt.subplots(figsize=(8, 3.4))
for cell in C.CELLS:
    g = tab[tab.battery == cell]
    ax.plot(g.cycle, g.soh_pct, label=cell, color=A.CELL_COLOR[cell])
ax.axhline(70, color="gray", lw=0.8); ax.set_xlabel("Discharge cycle"); ax.set_ylabel("SoH (%)"); ax.legend()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("""## 2. The inputs: numbers read from the charge before each discharge

All inputs come from the 3.95–4.15 V part of the charge (and the constant-voltage taper after it),
so a charging session does not have to start from an empty cell."""))

cells.append(nbf.v4.new_code_cell("""usable[["battery", "cycle", "soh_pct"] + C.PARTIAL_FEATURES].head(8).round(2)"""))

cells.append(nbf.v4.new_code_cell("""# How each indicator relates to SoH (Pearson correlation, all cells pooled)
usable[C.PARTIAL_FEATURES].corrwith(usable.soh_pct).round(2).to_frame("corr_with_soh")"""))

cells.append(nbf.v4.new_code_cell("""# One charging curve as the CNN sees it: voltage and current for 60 min from the 3.95 V crossing
k = usable.index[(usable.battery == "B0005") & (usable.cycle == 60)][0]
row = tab.index[tab.usable][k]
t = C.CURVE_STEP_S * np.arange(C.CURVE_LEN) / 60
fig, ax1 = plt.subplots(figsize=(8, 3))
ax1.plot(t, curves[row, :, 0], color=A.DARK_BLUE); ax1.set_ylabel("Voltage (V)"); ax1.set_xlabel("Minutes after reaching 3.95 V")
ax2 = ax1.twinx(); ax2.plot(t, curves[row, :, 1], color=A.MODEL_COLOR["ffn"]); ax2.set_ylabel("Current (A)")
plt.title("B0005, cycle 60"); plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("""## 3. The scoring tool: random split versus a cell the model has never seen

`scoring.run_loco` trains on three cells and tests on the fourth, four times over.
`scoring.run_random_split` is the usual 70/30 shuffle. Here with the linear baseline (seconds to run)."""))

cells.append(nbf.v4.new_code_cell("""X = D.feature_matrix(usable, C.PARTIAL_FEATURES)
y = usable.soh_pct.to_numpy()
cells_arr = usable.battery.to_numpy()
mk = lambda cfg, seed: make_model("linear", cfg, seed)
loco = S.run_loco(mk, [{}], X, y, cells_arr, seeds=1, log=lambda *a: None)
rand = S.run_random_split(mk, {}, X, y, n_splits=5, log=lambda *a: None)
print(f"Linear regression: random split RMSE {rand['mean']['rmse']:.2f}  |  unseen cell RMSE {loco['mean']['rmse']:.2f}")
pd.DataFrame({c: loco["per_cell"][c]["mean"] for c in C.CELLS}).T.round(2)"""))

cells.append(nbf.v4.new_markdown_cell("""## 4. All models, from the full run

These numbers come from `results/results.json`, written by `python run_all.py train`."""))

cells.append(nbf.v4.new_code_cell("""R, P, T = A.load_results(RESULTS)
display(Markdown(open(os.path.join(RESULTS, "SUMMARY.md")).read()))"""))

cells.append(nbf.v4.new_code_cell("""for f in ["fig2_random_vs_unseen.png", "fig3_predictions_per_cell.png", "fig4_rmse_per_cell.png", "fig5_input_ablation.png"]:
    display(Image(os.path.join(RESULTS, "figures", f), width=760))"""))

cells.append(nbf.v4.new_markdown_cell("""## 5. Tuning log

Which setting each network chose for each held-out cell, by inner leave-one-cell-out over the three training cells (mean validation RMSE)."""))

cells.append(nbf.v4.new_code_cell("""A.tuning_table(R).round(2)"""))

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
out = os.path.join(HERE, "walkthrough.ipynb")
nbf.write(nb, out)
print("wrote", out)
