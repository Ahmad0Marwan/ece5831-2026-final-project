| model | inputs | random_split_rmse | unseen_cell_rmse | unseen_cell_mae | unseen_cell_max_err | unseen_rmse_spread_over_seeds | gap_x |
|---|---|---|---|---|---|---|---|
| Cycle count (reference) | cycle | 6.01 | 6.95 | 5.98 | 12.28 | 6.95 to 6.95 | 1.16 |
| Linear, full charge (reference) | features_full | 1.10 | 1.30 | 1.05 | 6.59 | 1.30 to 1.30 | 1.18 |
| Linear regression | features | 1.77 | 3.35 | 2.87 | 9.84 | 3.35 to 3.35 | 1.89 |
| Feed-forward network | features | 0.81 | 3.44 | 3.00 | 7.62 | 2.96 to 3.91 | 4.23 |
| 1D CNN | curves | 2.19 | 2.87 | 2.48 | 7.44 | 2.85 to 2.89 | 1.31 |
| LSTM | sequences | 0.75 | 2.29 | 1.93 | 5.25 | 2.24 to 2.34 | 3.04 |
