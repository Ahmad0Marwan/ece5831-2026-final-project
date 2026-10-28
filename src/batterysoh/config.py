"""Constants shared by every step. Change them here, nowhere else."""

# The four room-temperature cells, in the order used for the leave-one-cell-out rotations.
CELLS = ["B0005", "B0006", "B0007", "B0018"]

# Discharge cut-off voltage per cell, from NASA's readme (extra_infos/README_05_06_07_18.txt).
CUTOFF_V = {"B0005": 2.7, "B0006": 2.5, "B0007": 2.2, "B0018": 2.5}

RATED_AH = 2.0          # rated capacity; SoH = capacity / RATED_AH * 100
EOL_SOH = 70.0          # NASA's end-of-life criterion: 1.4 Ah = 70 %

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
