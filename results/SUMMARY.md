# Results summary

Generated 2026-10-27T16:29:32+00:00 from 624 usable cycles of 636 (B0005: 165, B0006: 165, B0007: 165, B0018: 129). Seeds per model: 5; random splits: 5.

## Headline

- Best model on a cell it has never seen: **Linear regression**, RMSE **2.66** SoH points (MAE 2.17, worst single error 7.1).
- The linear baseline on the same partial-charge inputs scores 2.66 on an unseen cell.
- No neural model beat the linear baseline on unseen cells.
- Random-split scores are 1.6x to 5.8x lower than unseen-cell scores for the same models: the usual test flatters every model, the flexible ones most.
- Hardest cell to predict when held out: B0018 (highest average RMSE across the four models).

## Model comparison (RMSE in SoH points, lower is better)

| model | inputs | random_split_rmse | unseen_cell_rmse | unseen_cell_mae | unseen_cell_max_err | unseen_rmse_spread_over_seeds | gap_x |
|---|---|---|---|---|---|---|---|
| Cycle count (reference) | cycle | 3.60 | 4.47 | 4.08 | 8.49 | 4.47 to 4.47 | 1.24 |
| Linear, full charge (reference) | features_full | 0.97 | 1.32 | 1.06 | 7.08 | 1.32 to 1.32 | 1.36 |
| Linear regression | features | 1.62 | 2.66 | 2.17 | 7.13 | 2.66 to 2.66 | 1.64 |
| Feed-forward network | features | 0.72 | 2.89 | 2.48 | 6.10 | 2.44 to 3.25 | 4.00 |
| 1D CNN | curves | 1.98 | 3.35 | 2.94 | 7.95 | 2.97 to 3.57 | 1.69 |
| LSTM | sequences | 0.54 | 3.10 | 2.68 | 6.28 | 2.62 to 4.50 | 5.77 |

## RMSE per held-out cell

| model | B0005 | B0006 | B0007 | B0018 |
|---|---|---|---|---|
| Cycle count (reference) | 1.51 | 4.84 | 5.99 | 5.52 |
| Linear, full charge (reference) | 0.92 | 2.13 | 1.40 | 0.84 |
| Linear regression | 1.23 | 4.44 | 2.51 | 2.45 |
| Feed-forward network | 1.03 | 2.34 | 1.95 | 6.24 |
| 1D CNN | 2.47 | 3.26 | 3.66 | 4.02 |
| LSTM | 1.34 | 4.97 | 2.23 | 3.85 |

## RMSE by SoH range (held-out predictions)

| model | rmse_soh_80_and_above | rmse_soh_below_80 | n_cycles_80_and_above | n_cycles_below_80 |
|---|---|---|---|---|
| Cycle count (reference) | 4.06 | 5.23 | 272 | 352 |
| Linear, full charge (reference) | 1.25 | 1.58 | 272 | 352 |
| Linear regression | 2.30 | 3.32 | 272 | 352 |
| Feed-forward network | 2.86 | 3.39 | 272 | 352 |
| 1D CNN | 3.38 | 3.12 | 272 | 352 |
| LSTM | 2.73 | 3.44 | 272 | 352 |

## Input ablation (unseen-cell RMSE without each input)

| input_removed | linear_rmse_without | linear_change | ffn_rmse_without | ffn_change |
|---|---|---|---|---|
| (none: all inputs) | 2.66 | 0.00 | 2.91 | 0.00 |
| t_395_405_s | 6.35 | 3.69 | 5.42 | 2.51 |
| t_405_415_s | 2.65 | -0.01 | 2.96 | 0.05 |
| t_415_cv_s | 2.67 | 0.01 | 3.03 | 0.13 |
| cv_t_1p0_s | 4.07 | 1.42 | 3.08 | 0.18 |
| cv_t_0p5_s | 2.69 | 0.03 | 2.61 | -0.30 |
| cv_t_0p25_s | 2.55 | -0.10 | 3.04 | 0.14 |
| temp_rise_c | 3.32 | 0.67 | 2.85 | -0.06 |

Reference rows: *cycle count* shows what age alone predicts; *full charge* adds the total constant-current time, which needs a charge from an empty cell and so is not a fair partial-charge input.
