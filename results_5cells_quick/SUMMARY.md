# Results summary

Generated 2026-10-28T01:44:41+00:00 from 818 usable cycles of 833 (B0005: 165, B0006: 165, B0007: 165, B0018: 129, B0036: 194). Seeds per model: 2; random splits: 2 (QUICK MODE: reduced search, not final numbers).

## Headline

- Best model on a cell it has never seen: **LSTM**, RMSE **2.29** SoH points (MAE 1.93, worst single error 5.2).
- The linear baseline on the same partial-charge inputs scores 3.35 on an unseen cell.
- Neural models that beat the baseline on unseen cells: 1D CNN, LSTM.
- Random-split scores are 1.3x to 4.2x lower than unseen-cell scores for the same models: the usual test flatters every model, the flexible ones most.
- Hardest cell to predict when held out: B0036 (highest average RMSE across the four models).

## Model comparison (RMSE in SoH points, lower is better)

| model | inputs | random_split_rmse | unseen_cell_rmse | unseen_cell_mae | unseen_cell_max_err | unseen_rmse_spread_over_seeds | gap_x |
|---|---|---|---|---|---|---|---|
| Cycle count (reference) | cycle | 6.01 | 6.95 | 5.98 | 12.28 | 6.95 to 6.95 | 1.16 |
| Linear, full charge (reference) | features_full | 1.10 | 1.30 | 1.05 | 6.59 | 1.30 to 1.30 | 1.18 |
| Linear regression | features | 1.77 | 3.35 | 2.87 | 9.84 | 3.35 to 3.35 | 1.89 |
| Feed-forward network | features | 0.81 | 3.44 | 3.00 | 7.62 | 2.96 to 3.91 | 4.23 |
| 1D CNN | curves | 2.19 | 2.87 | 2.48 | 7.44 | 2.85 to 2.89 | 1.31 |
| LSTM | sequences | 0.75 | 2.29 | 1.93 | 5.25 | 2.24 to 2.34 | 3.04 |

## RMSE per held-out cell

| model | B0005 | B0006 | B0007 | B0018 | B0036 |
|---|---|---|---|---|---|
| Cycle count (reference) | 4.27 | 8.26 | 2.82 | 6.83 | 12.54 |
| Linear, full charge (reference) | 1.01 | 1.66 | 1.56 | 0.68 | 1.59 |
| Linear regression | 1.56 | 4.35 | 2.59 | 2.14 | 6.11 |
| Feed-forward network | 1.24 | 3.51 | 1.39 | 2.62 | 8.40 |
| 1D CNN | 2.73 | 2.24 | 3.46 | 4.12 | 1.80 |
| LSTM | 1.04 | 4.40 | 1.78 | 1.64 | 2.57 |

## RMSE by SoH range (held-out predictions)

| model | rmse_soh_80_and_above | rmse_soh_below_80 | n_cycles_80_and_above | n_cycles_below_80 |
|---|---|---|---|---|
| Cycle count (reference) | 8.05 | 7.90 | 454 | 364 |
| Linear, full charge (reference) | 1.45 | 1.31 | 454 | 364 |
| Linear regression | 4.41 | 3.15 | 454 | 364 |
| Feed-forward network | 5.44 | 2.66 | 454 | 364 |
| 1D CNN | 2.98 | 2.65 | 454 | 364 |
| LSTM | 2.08 | 2.91 | 454 | 364 |

## Input ablation (unseen-cell RMSE without each input)

| input_removed | linear_rmse_without | linear_change | ffn_rmse_without | ffn_change |
|---|---|---|---|---|
| (none: all inputs) | 3.35 | 0.00 | 3.93 | 0.00 |
| t_395_405_s | 7.84 | 4.49 | 4.04 | 0.11 |
| t_405_415_s | 2.27 | -1.08 | 3.57 | -0.35 |
| t_415_cv_s | 3.33 | -0.02 | 2.52 | -1.40 |
| cv_t_1p0_s | 4.79 | 1.44 | 2.29 | -1.63 |
| cv_t_0p5_s | 3.33 | -0.02 | 2.58 | -1.34 |
| cv_t_0p25_s | 3.56 | 0.21 | 2.65 | -1.28 |
| temp_rise_c | 3.87 | 0.52 | 4.65 | 0.72 |

Reference rows: *cycle count* shows what age alone predicts; *full charge* adds the total constant-current time, which needs a charge from an empty cell and so is not a fair partial-charge input.
