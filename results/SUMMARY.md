# Results summary

Generated 2026-10-28T01:24:10+00:00 from 624 usable cycles of 636 (B0005: 165, B0006: 165, B0007: 165, B0018: 129). Seeds per model: 2; random splits: 2 (QUICK MODE: reduced search, not final numbers).

## Headline

- Best model on a cell it has never seen: **Linear regression**, RMSE **2.66** SoH points (MAE 2.17, worst single error 7.1).
- The linear baseline on the same partial-charge inputs scores 2.66 on an unseen cell.
- No neural model beat the linear baseline on unseen cells.
- Random-split scores are 1.6x to 3.5x lower than unseen-cell scores for the same models: the usual test flatters every model, the flexible ones most.
- Hardest cell to predict when held out: B0006 (highest average RMSE across the four models).

## Model comparison (RMSE in SoH points, lower is better)

| model | inputs | random_split_rmse | unseen_cell_rmse | unseen_cell_mae | unseen_cell_max_err | unseen_rmse_spread_over_seeds | gap_x |
|---|---|---|---|---|---|---|---|
| Cycle count (reference) | cycle | 3.61 | 4.47 | 4.08 | 8.49 | 4.47 to 4.47 | 1.24 |
| Linear, full charge (reference) | features_full | 0.77 | 1.32 | 1.06 | 7.08 | 1.32 to 1.32 | 1.71 |
| Linear regression | features | 1.59 | 2.66 | 2.17 | 7.13 | 2.66 to 2.66 | 1.67 |
| Feed-forward network | features | 0.80 | 2.83 | 2.45 | 6.96 | 2.45 to 3.21 | 3.52 |
| 1D CNN | curves | 2.33 | 3.83 | 3.16 | 9.78 | 3.40 to 4.26 | 1.64 |
| LSTM | sequences | 0.86 | 2.94 | 2.49 | 6.59 | 2.90 to 2.98 | 3.41 |

## RMSE per held-out cell

| model | B0005 | B0006 | B0007 | B0018 |
|---|---|---|---|---|
| Cycle count (reference) | 1.51 | 4.84 | 5.99 | 5.52 |
| Linear, full charge (reference) | 0.92 | 2.13 | 1.40 | 0.84 |
| Linear regression | 1.23 | 4.44 | 2.51 | 2.45 |
| Feed-forward network | 1.21 | 3.30 | 1.78 | 5.02 |
| 1D CNN | 2.58 | 5.51 | 2.82 | 4.42 |
| LSTM | 1.37 | 3.85 | 1.97 | 4.56 |

## RMSE by SoH range (held-out predictions)

| model | rmse_soh_80_and_above | rmse_soh_below_80 | n_cycles_80_and_above | n_cycles_below_80 |
|---|---|---|---|---|
| Cycle count (reference) | 4.06 | 5.23 | 272 | 352 |
| Linear, full charge (reference) | 1.25 | 1.58 | 272 | 352 |
| Linear regression | 2.30 | 3.32 | 272 | 352 |
| Feed-forward network | 3.09 | 1.70 | 272 | 352 |
| 1D CNN | 3.52 | 3.98 | 272 | 352 |
| LSTM | 2.53 | 3.35 | 272 | 352 |

## Input ablation (unseen-cell RMSE without each input)

| input_removed | linear_rmse_without | linear_change | ffn_rmse_without | ffn_change |
|---|---|---|---|---|
| (none: all inputs) | 2.66 | 0.00 | 3.34 | 0.00 |
| t_395_405_s | 6.35 | 3.69 | 4.59 | 1.26 |
| t_405_415_s | 2.65 | -0.01 | 2.40 | -0.94 |
| t_415_cv_s | 2.67 | 0.01 | 2.22 | -1.11 |
| cv_t_1p0_s | 4.07 | 1.42 | 2.59 | -0.74 |
| cv_t_0p5_s | 2.69 | 0.03 | 2.72 | -0.61 |
| cv_t_0p25_s | 2.55 | -0.10 | 3.22 | -0.11 |
| temp_rise_c | 3.32 | 0.67 | 2.97 | -0.37 |

Reference rows: *cycle count* shows what age alone predicts; *full charge* adds the total constant-current time, which needs a charge from an empty cell and so is not a fair partial-charge input.
