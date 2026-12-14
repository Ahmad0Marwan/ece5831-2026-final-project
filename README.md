# Predicting Battery State of Health from Charging Data

ECE 5831 · Fall 2026 · Final project

Estimates a lithium-ion cell's **state of health** (SoH, the capacity left as a percentage of its 2.0 Ah rating) from one partial charging session, and scores every model on a **cell it was never trained on**, not on a random split of cycles.

**Team:** Ahmad Almahaini · Raima Arif · Tarek Obeid

## Links

- **Presentation slides:** https://docs.google.com/presentation/d/1icsinJmc9e-IGiBZblU2yKlOl0QxmiuN/edit?usp=drive_link&ouid=110620004818315125408&rtpof=true&sd=true
- **Final report:** https://drive.google.com/file/d/1L24FgTyRsinX4BEIRxnNIt2WIid_ufr1/view?usp=drive_link
- **Dataset:** NASA Battery Dataset on Kaggle, by P. Fleith: https://www.kaggle.com/datasets/patrickfleith/nasa-battery-dataset
- **Walkthrough notebook (executed):** [`final-project.ipynb`](final-project.ipynb)

## Main result

Four cells (B0005, B0006, B0007, B0018), leave-one-cell-out, unseen-cell RMSE in SoH points:

| Model | Unseen cell | Random split |
|---|---|---|
| **Linear regression** (7 charging indicators) | **2.66** | 1.62 |
| Feed-forward network (same 7 inputs) | 2.89 | 0.72 |
| 1D CNN (charging curve) | 3.35 | 1.98 |
| LSTM (last 5 cycles) | 3.10 | 0.54 |

On cells the models have never seen, no neural network beat the linear baseline. The random-split test scores were 1.6 to 5.8 times better than the unseen-cell scores for the same models, so the random split overstates how well these models would work on a new battery.

A five-cell **quick pilot** (adding B0036) reverses this ranking: the LSTM (2.29) and 1D CNN (2.87) beat the linear baseline (3.35). That run used reduced search and two seeds, so it is not the final result; see `results_5cells_quick/`.

## Repository layout

```
final-project.ipynb     walkthrough: loads and displays the results, with run commands
run_all.py              entry point: prepare / train / analyze / all
src/batterysoh/         the code (config, data, models, scoring, analysis)
results/                final four-cell results: tables, figures, predictions, SUMMARY.md
results_5cells_quick/   five-cell quick pilot
requirements.txt        Python packages
README.md               this file
```

## How to run

Requires Python 3.10 or newer.

1. Download the dataset from the Kaggle link above and unzip it into a folder named `data` in this project folder.
2. Install the packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the full pipeline (four cells, about 40 minutes to 1 hour):
   ```bash
   python run_all.py all --data data
   ```
   For a 10-minute check with a reduced search, add `--quick`.
4. Optional, five cells (about 2 to 2.5 hours):
   ```bash
   python run_all.py all --data data --cells B0005,B0006,B0007,B0018,B0036 --results results_5cells
   ```
5. Open `final-project.ipynb` to see the results, figures and run commands. The notebook loads the saved results and does not need the raw data.

The linear-regression numbers are exact. Neural-network numbers can move by a few tenths between machines.

## Method in brief

- **Label:** measured discharge capacity ÷ 2.0 Ah × 100, per cycle.
- **Inputs:** only from the charge before each discharge, within the 3.95–4.15 V window: seven indicators, the 360 × 2 charging curve, or the last five cycles of indicators.
- **Test:** leave-one-cell-out. The test cell is never used for training, tuning or scaling. Network settings are tuned by an inner leave-one-cell-out over the training cells.
- **Reference rows:** cycle number alone, and full constant-current time (which needs a charge from empty, so it is not a fair partial-charge input).

## Files not in this repository

The Kaggle data (`data/`) is not included; download it from the link above. The slides and the report are linked above.
