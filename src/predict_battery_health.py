
import pandas as pd
import numpy as np
import joblib

from pathlib import Path


# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "battery_cycles_all.csv"

SOH_MODEL_PATH = BASE_DIR / "models" / "final_soh_model.joblib"
SOH_METADATA_PATH = BASE_DIR / "models" / "final_soh_metadata.joblib"

RUL_MODEL_PATH = BASE_DIR / "models" / "final_rul_model.joblib"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ==========================================
# LOAD MODELS
# ==========================================

print("Loading models...")

# SOH model
soh_model = joblib.load(SOH_MODEL_PATH)
soh_metadata = joblib.load(SOH_METADATA_PATH)

SOH_FEATURES = soh_metadata["features"]

# RUL model package
rul_package = joblib.load(RUL_MODEL_PATH)

rul_model = rul_package["model"]
RUL_FEATURES = rul_package["features"]

NOMINAL_CAPACITY_AH = rul_package["nominal_capacity_ah"]
EOL_CAPACITY_AH = rul_package["eol_capacity_ah"]
ROLLING_WINDOW = rul_package["rolling_window"]

print("SOH model loaded.")
print("RUL model loaded.")

print("\nSOH features:", SOH_FEATURES)
print("RUL features:", RUL_FEATURES)
print("RUL rolling window:", ROLLING_WINDOW)


# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(DATA_PATH)

df = df.sort_values(
    ["battery_id", "cycle_number"]
).reset_index(drop=True)

print("\nDataset loaded:", df.shape)


# ==========================================
# RUL FEATURE ENGINEERING
# ==========================================

def engineer_rul_features(history):

    history = history.copy()

    history = history.sort_values("cycle_number")

    history["capacity_rolling_mean"] = (
        history["capacity_ah"]
        .rolling(window=ROLLING_WINDOW)
        .mean()
    )

    history["temperature_rolling_mean"] = (
        history["mean_temperature"]
        .rolling(window=ROLLING_WINDOW)
        .mean()
    )

    history = history.dropna(
        subset=RUL_FEATURES
    )

    return history


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_battery_health(battery_id, cycle_number):

    battery_id = battery_id.upper()

    battery_df = df[
        df["battery_id"] == battery_id
    ].copy()

    if battery_df.empty:

        raise ValueError(
            f"Battery {battery_id} not found."
        )

    battery_df = battery_df.sort_values(
        "cycle_number"
    )

    # --------------------------------------
    # SELECT HISTORICAL DATA
    # --------------------------------------

    history = battery_df[
        battery_df["cycle_number"] <= cycle_number
    ].copy()

    if history.empty:

        raise ValueError(
            "No historical cycles available."
        )

    # --------------------------------------
    # GET CURRENT CYCLE
    # --------------------------------------

    current_cycle = battery_df[
        battery_df["cycle_number"] == cycle_number
    ]

    if current_cycle.empty:

        raise ValueError(
            f"Cycle {cycle_number} not found "
            f"for battery {battery_id}."
        )

    current_cycle = current_cycle.iloc[0]

    # --------------------------------------
    # SOH PREDICTION
    # --------------------------------------

    X_soh = pd.DataFrame(
        [
            current_cycle[SOH_FEATURES].to_dict()
        ],
        columns=SOH_FEATURES
    )

    predicted_soh = soh_model.predict(X_soh)[0]

    # --------------------------------------
    # RUL FEATURE ENGINEERING
    # --------------------------------------

    engineered_history = engineer_rul_features(
        history
    )

    engineered_current = engineered_history[
        engineered_history["cycle_number"] == cycle_number
    ]

    if engineered_current.empty:

        raise ValueError(
            f"Insufficient historical cycles for RUL. "
            f"At least {ROLLING_WINDOW} cycles are required."
        )

    engineered_current = engineered_current.iloc[0]

    # --------------------------------------
    # RUL PREDICTION
    # --------------------------------------

    X_rul = pd.DataFrame(
        [
            engineered_current[RUL_FEATURES].to_dict()
        ],
        columns=RUL_FEATURES
    )

    predicted_rul = rul_model.predict(X_rul)[0]

    predicted_rul = max(0.0, float(predicted_rul))

    # --------------------------------------
    # BATTERY HEALTH INTERPRETATION
    # --------------------------------------

    eol_soh = (
        EOL_CAPACITY_AH / NOMINAL_CAPACITY_AH
    ) * 100

    if predicted_soh > 90:

        health_status = "Excellent"

    elif predicted_soh > 80:

        health_status = "Good"

    elif predicted_soh > eol_soh:

        health_status = "Degraded"

    else:

        health_status = "Near / Below Dataset EOL Threshold"

    # --------------------------------------
    # RESULT
    # --------------------------------------

    result = {
        "Battery ID": battery_id,
        "Cycle Number": cycle_number,
        "Predicted SOH (%)": round(
            float(predicted_soh), 2
        ),
        "Predicted RUL (cycles)": round(
            predicted_rul, 2
        ),
        "Health Status": health_status
    }

    return result


# ==========================================
# INTERACTIVE EXECUTION
# ==========================================

print("\nAvailable batteries:")

available_batteries = sorted(
    df["battery_id"].unique()
)

print(available_batteries)

battery_id = input(
    "\nEnter battery ID (e.g. B0005): "
).strip().upper()

battery_df = df[
    df["battery_id"] == battery_id
]

if battery_df.empty:

    print("\nInvalid battery ID.")

else:

    min_cycle = int(
        battery_df["cycle_number"].min()
    )

    max_cycle = int(
        battery_df["cycle_number"].max()
    )

    print(
        f"\nAvailable cycles: "
        f"{min_cycle} to {max_cycle}"
    )

    try:

        cycle_number = int(
            input("Enter cycle number: ")
        )

        result = predict_battery_health(
            battery_id,
            cycle_number
        )

        # ----------------------------------
        # DISPLAY RESULTS
        # ----------------------------------

        print("\n" + "=" * 55)
        print("BATTERY HEALTH PREDICTION")
        print("=" * 55)

        for key, value in result.items():

            print(f"{key}: {value}")

        print("=" * 55)

        # ----------------------------------
        # SAVE RESULT
        # ----------------------------------

        result_df = pd.DataFrame(
            [result]
        )

        result_path = (
            RESULTS_DIR /
            "latest_battery_prediction.csv"
        )

        result_df.to_csv(
            result_path,
            index=False
        )

        print(
            "\nPrediction saved to:",
            result_path
        )

    except ValueError as error:

        print("\nInput / prediction error:", error)
