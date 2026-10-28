| model | inputs | random_split_rmse | unseen_cell_rmse | unseen_cell_mae | unseen_cell_max_err | unseen_rmse_spread_over_seeds | gap_x |
|---|---|---|---|---|---|---|---|
| Cycle count (reference) | cycle | 3.61 | 4.47 | 4.08 | 8.49 | 4.47 to 4.47 | 1.24 |
| Linear, full charge (reference) | features_full | 0.77 | 1.32 | 1.06 | 7.08 | 1.32 to 1.32 | 1.71 |
| Linear regression | features | 1.59 | 2.66 | 2.17 | 7.13 | 2.66 to 2.66 | 1.67 |
| Feed-forward network | features | 0.80 | 2.83 | 2.45 | 6.96 | 2.45 to 3.21 | 3.52 |
| 1D CNN | curves | 2.33 | 3.83 | 3.16 | 9.78 | 3.40 to 4.26 | 1.64 |
| LSTM | sequences | 0.86 | 2.94 | 2.49 | 6.59 | 2.90 to 2.98 | 3.41 |
