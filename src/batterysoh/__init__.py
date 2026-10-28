"""Battery state-of-health (SoH) estimation on cells the model has never seen.

ECE 5831, Fall 2026. Data: NASA battery aging dataset, Kaggle CSV distribution
(https://www.kaggle.com/datasets/patrickfleith/nasa-battery-dataset).

Modules
  config    constants: cells, voltages, feature names, file names
  data      from the raw records to one row per cycle (+ charging curves, LSTM sequences)
  scoring   leave-one-cell-out and random-split evaluation
  models    linear baseline, feed-forward network, 1D CNN, LSTM (Keras)
  train     the experiment: tune, refit, score every model, write results.json
  analysis  tables, figures and the written summary
"""
__version__ = "1.0.0"
