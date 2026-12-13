| model | inputs | random_split_rmse | unseen_cell_rmse | unseen_cell_mae | unseen_cell_max_err | unseen_rmse_spread_over_seeds | gap_x |
|---|---|---|---|---|---|---|---|
| Cycle count (reference) | cycle | 3.60 | 4.47 | 4.08 | 8.49 | 4.47 to 4.47 | 1.24 |
| Linear, full charge (reference) | features_full | 0.97 | 1.32 | 1.06 | 7.08 | 1.32 to 1.32 | 1.36 |
| Linear regression | features | 1.62 | 2.66 | 2.17 | 7.13 | 2.66 to 2.66 | 1.64 |
| Feed-forward network | features | 0.72 | 2.89 | 2.48 | 6.10 | 2.44 to 3.25 | 4.00 |
| 1D CNN | curves | 1.98 | 3.35 | 2.94 | 7.95 | 2.97 to 3.57 | 1.69 |
| LSTM | sequences | 0.54 | 3.10 | 2.68 | 6.28 | 2.62 to 4.50 | 5.77 |
