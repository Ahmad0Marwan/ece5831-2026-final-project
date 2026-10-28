"""The four models. All share one interface so the scoring harness can treat them alike:

    m = make_model(name, cfg, seed)
    m.fit(X, y, X_val=None, y_val=None, epochs=None)   # X_val given: early-stop on it and record best_epoch
    m.predict(X)                                        # SoH in points
    m.needs_validation, m.best_epoch

Inputs and the target are standardized inside each model, using the training data only.
Keras (TensorFlow) is imported only when a neural network is built, so the data and analysis
steps run without it.
"""
from __future__ import annotations

import os

import numpy as np
from sklearn.linear_model import LinearRegression

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# Hyperparameter grids searched on the validation cell. Small on purpose: four settings each.
MODEL_SPECS = {
    "linear": {"label": "Linear regression (baseline)", "inputs": "features", "grid": [{}]},
    "ffn": {"label": "Feed-forward network", "inputs": "features",
            "grid": [{"lr": 1e-3, "l2": 0.0}, {"lr": 3e-3, "l2": 0.0}, {"lr": 1e-3, "l2": 1e-3}, {"lr": 3e-3, "l2": 1e-3}]},
    "cnn": {"label": "1D convolutional network", "inputs": "curves",
            "grid": [{"lr": 1e-3, "dropout": 0.0}, {"lr": 1e-3, "dropout": 0.2}, {"lr": 3e-3, "dropout": 0.0}, {"lr": 3e-3, "dropout": 0.2}]},
    "lstm": {"label": "LSTM", "inputs": "sequences",
             "grid": [{"lr": 1e-3, "units": 16}, {"lr": 1e-3, "units": 32}, {"lr": 3e-3, "units": 16}, {"lr": 3e-3, "units": 32}]},
}


def _quiet_tensorflow():
    """Hide TensorFlow's start-up and retracing notices; errors still show."""
    try:
        import logging
        import tensorflow as tf
        tf.get_logger().setLevel(logging.ERROR)
        logging.getLogger("absl").setLevel(logging.ERROR)
    except Exception:
        pass


class _Standardizer:
    """Mean/std per feature (2D) or per channel (3D), fitted on training data only."""

    def fit(self, X):
        axes = tuple(range(X.ndim - 1))
        self.mean = X.mean(axis=axes, keepdims=True)
        self.std = X.std(axis=axes, keepdims=True) + 1e-8
        return self

    def __call__(self, X):
        return (X - self.mean) / self.std


class LinearModel:
    name, needs_validation, best_epoch = "linear", False, None

    def __init__(self, cfg=None, seed=0):
        self.reg = LinearRegression()

    def fit(self, X, y, X_val=None, y_val=None, epochs=None):
        self.sx = _Standardizer().fit(X)
        self.reg.fit(self.sx(X), y)
        return self

    def predict(self, X):
        return self.reg.predict(self.sx(X))


class KerasModel:
    """A Keras network with early stopping on a validation set, or a fixed number of passes over the data.

    To keep Keras's per-epoch overhead small on this tiny dataset, one Keras epoch is `passes_per_epoch`
    passes over the training data; the validation loss is checked once per Keras epoch, so early stopping
    works in steps of `passes_per_epoch` passes. `best_epoch` is always reported in passes over the data."""
    needs_validation = True

    def __init__(self, name, build_fn, cfg, seed, max_epochs=400, patience=40, batch_size=32, passes_per_epoch=5):
        self.name, self.build_fn, self.cfg, self.seed = name, build_fn, dict(cfg) if cfg else {}, seed
        self.max_epochs, self.patience, self.batch_size, self.k = max_epochs, patience, batch_size, passes_per_epoch
        self.best_epoch = None

    def _dataset(self, Xs, ys):
        import tensorflow as tf
        n = len(Xs)
        return (tf.data.Dataset.from_tensor_slices((Xs.astype(np.float32), ys.astype(np.float32)))
                .shuffle(n, seed=self.seed, reshuffle_each_iteration=True).batch(self.batch_size).repeat())

    def fit(self, X, y, X_val=None, y_val=None, epochs=None):
        import math
        import keras
        _quiet_tensorflow()
        keras.backend.clear_session()
        keras.utils.set_random_seed(self.seed)
        self.sx = _Standardizer().fit(X)
        self.y_mean, self.y_std = float(np.mean(y)), float(np.std(y)) + 1e-8
        Xs, ys = self.sx(X), (y - self.y_mean) / self.y_std
        steps = math.ceil(len(X) / self.batch_size)          # steps in one pass over the data
        self.model = self.build_fn(X.shape[1:], self.cfg)
        self.model.compile(optimizer=keras.optimizers.Adam(learning_rate=self.cfg.get("lr", 1e-3)), loss="mse",
                           steps_per_execution=steps)
        ds = self._dataset(Xs, ys)
        if X_val is not None and epochs is None:
            stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=math.ceil(self.patience / self.k),
                                                 restore_best_weights=True)
            h = self.model.fit(ds, epochs=math.ceil(self.max_epochs / self.k), steps_per_epoch=self.k * steps,
                               validation_data=(self.sx(X_val).astype(np.float32), ((y_val - self.y_mean) / self.y_std).astype(np.float32)),
                               callbacks=[stop], shuffle=False, verbose=0)
            self.best_epoch = (int(np.argmin(h.history["val_loss"])) + 1) * self.k
        else:
            n_pass = int(epochs) if epochs else self.max_epochs
            self.model.fit(ds, epochs=math.ceil(n_pass / self.k), steps_per_epoch=self.k * steps, shuffle=False, verbose=0)
            self.best_epoch = n_pass
        return self

    def predict(self, X):
        p = np.asarray(self.model(self.sx(X).astype(np.float32), training=False)).ravel()
        return p * self.y_std + self.y_mean


def build_ffn(input_shape, cfg):
    """Three hidden layers of 20, 10 and 5 units: the architecture of the earlier ECE 5831 project."""
    import keras
    from keras import layers, regularizers
    reg = regularizers.l2(cfg.get("l2", 0.0)) if cfg.get("l2", 0.0) > 0 else None
    return keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Dense(20, activation="relu", kernel_regularizer=reg),
        layers.Dense(10, activation="relu", kernel_regularizer=reg),
        layers.Dense(5, activation="relu", kernel_regularizer=reg),
        layers.Dense(1),
    ])


def build_cnn(input_shape, cfg):
    """Reads the charging curve (voltage and current over time) and learns its own indicators."""
    import keras
    from keras import layers
    f = cfg.get("filters", 16)
    return keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(f, 7, activation="relu", padding="same"),
        layers.MaxPooling1D(4),
        layers.Conv1D(2 * f, 5, activation="relu", padding="same"),
        layers.MaxPooling1D(4),
        layers.Conv1D(2 * f, 3, activation="relu", padding="same"),
        layers.GlobalAveragePooling1D(),
        layers.Dense(16, activation="relu"),
        layers.Dropout(cfg.get("dropout", 0.0)),
        layers.Dense(1),
    ])


def build_lstm(input_shape, cfg):
    """Reads the indicators of the last few cycles, the current one last."""
    import keras
    from keras import layers
    return keras.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(cfg.get("units", 32)),
        layers.Dense(1),
    ])


_BUILDERS = {"ffn": build_ffn, "cnn": build_cnn, "lstm": build_lstm}


def make_model(name: str, cfg: dict, seed: int, **kw):
    if name == "linear":
        return LinearModel(cfg, seed)
    return KerasModel(name, _BUILDERS[name], cfg, seed, **kw)
