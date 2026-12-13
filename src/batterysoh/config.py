"""Constants shared by every step. Change them here, nowhere else."""

# The cells used, in the order of the leave-one-cell-out rotations. Default: the four room-temperature
# cells with a 2 A discharge. Override with `python run_all.py prepare --cells B0005,B0006,B0007,B0018,B0036`
# (see README, "Running with more cells"); train/analyze pick the list up from results/cycles.csv.
CELLS = ["B0005", "B0006", "B0007", "B0018"]

# Every cell in the dataset: discharge cut-off voltage, ambient temperature (°C) and discharge load,
# from NASA's readme files (extra_infos/README_*.txt). All cells are charged the same way
# (1.5 A constant current to 4.2 V, then constant voltage to 20 mA), so the charging inputs work for any of them.
CELL_INFO = {
    "B0005": (2.7, 24, "2 A"), "B0006": (2.5, 24, "2 A"), "B0007": (2.2, 24, "2 A"), "B0018": (2.5, 24, "2 A"),
    "B0025": (2.0, 24, "4 A square wave"), "B0026": (2.2, 24, "4 A square wave"),
    "B0027": (2.5, 24, "4 A square wave"), "B0028": (2.7, 24, "4 A square wave"),
    "B0029": (2.0, 43, "4 A"), "B0030": (2.2, 43, "4 A"), "B0031": (2.5, 43, "4 A"), "B0032": (2.7, 43, "4 A"),
    "B0033": (2.0, 24, "4 A"), "B0034": (2.2, 24, "4 A"), "B0036": (2.7, 24, "2 A"),
    "B0038": (2.2, "24/44", "1, 2 and 4 A"), "B0039": (2.5, "24/44", "1, 2 and 4 A"), "B0040": (2.7, "24/44", "1, 2 and 4 A"),
    "B0041": (2.0, 4, "4 A and 1 A"), "B0042": (2.2, 4, "4 A and 1 A"), "B0043": (2.5, 4, "4 A and 1 A"), "B0044": (2.7, 4, "4 A and 1 A"),
    "B0045": (2.0, 4, "1 A"), "B0046": (2.2, 4, "1 A"), "B0047": (2.5, 4, "1 A"), "B0048": (2.7, 4, "1 A"),
    "B0049": (2.0, 4, "2 A"), "B0050": (2.2, 4, "2 A"), "B0051": (2.5, 4, "2 A"), "B0052": (2.7, 4, "2 A"),
    "B0053": (2.0, 4, "2 A"), "B0054": (2.2, 4, "2 A"), "B0055": (2.5, 4, "2 A"), "B0056": (2.7, 4, "2 A"),
}
CUTOFF_V = {cell: info[0] for cell, info in CELL_INFO.items()}


def set_cells(cells) -> None:
    """Replace the cell list in place, so every module (and every default argument) sees the same list."""
    cells = [c.strip().upper() for c in cells if c.strip()]
    unknown = [c for c in cells if c not in CELL_INFO]
    if unknown:
        raise SystemExit(f"Unknown cells {unknown}. Known: {', '.join(CELL_INFO)}")
    if len(cells) < 3:
        raise SystemExit("At least 3 cells are needed (leave-one-cell-out tuning holds out one of the training cells).")
    CELLS[:] = cells


RATED_AH = 2.0          # rated capacity; SoH = capacity / RATED_AH * 100
EOL_SOH = 70.0          # NASA's end-of-life criterion: 1.4 Ah = 70 %
# A capacity reading outside this range is a failed test, not a measurement (a 2 Ah cell cannot deliver 2.4 Ah;
# 0.07 Ah is an aborted discharge). Never triggers for the four default cells. Widen it for the 4 °C groups,
# whose capacity is low because of the temperature, not because of aging.
CAPACITY_OK_AH = (1.0, 2.1)

# The partial charging window: every charge that follows a discharge passes through it.
WIN_LO, WIN_MID, WIN_HI = 3.95, 4.05, 4.15
CC_CURRENT_MIN = 1.4    # samples with current above this are in the constant-current (1.5 A) phase
CV_TAPER_LEVELS = (1.0, 0.5, 0.25)   # CV phase: seconds for the current to fall to these levels

# Charging curve fed to the 1D CNN: voltage and current sampled every CURVE_STEP_S seconds
# for CURVE_HORIZON_S seconds, starting when the cell first reaches WIN_LO.
CURVE_STEP_S = 10
CURVE_HORIZON_S = 3600
CURVE_LEN = CURVE_HORIZON_S // CURVE_STEP_S   # 360 samples
CURVE_CHANNELS = ("voltage_v", "current_a")

# Hand-made charging indicators, all read from the charge just before the discharge being predicted.
PARTIAL_FEATURES = [
    "t_395_405_s",   # seconds from 3.95 V to 4.05 V at constant current
    "t_405_415_s",   # seconds from 4.05 V to 4.15 V
    "t_415_cv_s",    # seconds from 4.15 V to the start of the constant-voltage phase
    "cv_t_1p0_s",    # CV phase: seconds for the current to fall to 1.0 A
    "cv_t_0p5_s",    #                                              0.5 A
    "cv_t_0p25_s",   #                                              0.25 A
    "temp_rise_c",   # battery temperature rise from 3.95 V to the end of constant current
]
# Reference set: needs a charge that starts from an empty cell, so it is reported but not the headline.
FULL_CHARGE_FEATURES = PARTIAL_FEATURES + ["cc_total_s"]

LSTM_HISTORY = 5        # the LSTM sees the indicators of this many cycles, the current one included

# File names under the results folder.
CYCLES_CSV = "cycles.csv"
CURVES_NPZ = "curves.npz"
RESULTS_JSON = "results.json"
PREDICTIONS_CSV = "predictions.csv"
