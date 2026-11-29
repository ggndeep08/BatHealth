
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "battery_cycles_all.csv"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

NOMINAL_CAPACITY = 2.0
EOL_CAPACITY = 1.4

BATTERIES = ["B0005", "B0006", "B0018"]

FEATURES = [
    "capacity_rolling_mean",
    "cycle_number",
    "mean_voltage",
    "temperature_rolling_mean"
]

MODEL_PARAMS = {
    "n_estimators": 200,
    "random_state": 42,
    "min_samples_leaf": 2
}


# ============================================================
# DATA PREPARATION
# ============================================================

def prepare_data():

    df = pd.read_csv(DATA_PATH)

    df = df[df["battery_id"].isin(BATTERIES)].copy()

    # Find EOL cycle for every battery
    eol_cycles = {}

    for battery in BATTERIES:

        battery_df = df[df["battery_id"] == battery]

        eol_rows = battery_df[
            battery_df["capacity_ah"] <= EOL_CAPACITY
        ]

        if eol_rows.empty:
            raise ValueError(
                f"No EOL cycle found for {battery}"
            )

        eol_cycles[battery] = int(
            eol_rows["cycle_number"].min()
        )

    # Keep cycles up to and including EOL
    df = df[
        df.apply(
            lambda row: row["cycle_number"]
            <= eol_cycles[row["battery_id"]],
            axis=1
        )
    ].copy()

    # Calculate RUL target
    df["rul_cycles"] = df.apply(
        lambda row: eol_cycles[row["battery_id"]]
        - row["cycle_number"],
        axis=1
    )

    # Sort chronologically
    df = df.sort_values(
        ["battery_id", "cycle_number"]
    ).reset_index(drop=True)

    # Capacity rolling mean
    df["capacity_rolling_mean"] = (
        df.groupby("battery_id")["capacity_ah"]
        .transform(lambda x: x.rolling(window=5).mean())
    )

    # Temperature rolling mean
    df["temperature_rolling_mean"] = (
        df.groupby("battery_id")["mean_temperature"]
        .transform(lambda x: x.rolling(window=5).mean())
    )

    # Drop initial cycles without rolling history
    df = df.dropna(subset=FEATURES).reset_index(drop=True)

    return df, eol_cycles


# ============================================================
# MODEL CREATION
# ============================================================

def create_model():

    return RandomForestRegressor(**MODEL_PARAMS)


# ============================================================
# LEAVE-ONE-BATTERY-OUT VALIDATION
# ============================================================

def validate_model(df):

    metrics = []
    predictions_list = []

    print("\n" + "=" * 60)
    print("FINAL RUL MODEL - LOBO VALIDATION")
    print("=" * 60)

    for test_battery in BATTERIES:

        train_df = df[
            df["battery_id"] != test_battery
        ]

        test_df = df[
            df["battery_id"] == test_battery
        ]

        X_train = train_df[FEATURES]
        y_train = train_df["rul_cycles"]

        X_test = test_df[FEATURES]
        y_test = test_df["rul_cycles"]

        model = create_model()

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        # RUL cannot be negative
        predictions = np.maximum(predictions, 0)

        mae = mean_absolute_error(
            y_test, predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(
            y_test, predictions
        )

        metrics.append({
            "test_battery": test_battery,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        prediction_df = pd.DataFrame({
            "battery_id": test_battery,
            "cycle_number": test_df["cycle_number"].values,
            "actual_rul": y_test.values,
            "predicted_rul": predictions
        })

        predictions_list.append(prediction_df)

        print(
            f"{test_battery} | "
            f"MAE: {mae:.3f} | "
            f"RMSE: {rmse:.3f} | "
            f"R2: {r2:.3f}"
        )

    metrics_df = pd.DataFrame(metrics)

    predictions_df = pd.concat(
        predictions_list,
        ignore_index=True
    )

    print("\nAverage LOBO Performance:")

    print(
        metrics_df[["MAE", "RMSE", "R2"]]
        .mean()
        .to_string()
    )

    return metrics_df, predictions_df


# ============================================================
# PLOT VALIDATION PREDICTIONS
# ============================================================

def plot_predictions(predictions_df):

    for battery in BATTERIES:

        battery_df = predictions_df[
            predictions_df["battery_id"] == battery
        ]

        plt.figure(figsize=(10, 5))

        plt.plot(
            battery_df["cycle_number"],
            battery_df["actual_rul"],
            label="Actual RUL",
            linewidth=2
        )

        plt.plot(
            battery_df["cycle_number"],
            battery_df["predicted_rul"],
            label="Predicted RUL",
            linestyle="--",
            linewidth=2
        )

        plt.xlabel("Cycle Number")
        plt.ylabel("RUL (Cycles)")

        plt.title(
            f"Final RUL Model - {battery}"
        )

        plt.legend()
        plt.grid(alpha=0.3)

        plt.tight_layout()

        plt.savefig(
            RESULTS_DIR / f"final_rul_{battery}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()


# ============================================================
# TRAIN FINAL MODEL ON ALL BATTERIES
# ============================================================

def train_final_model(df):

    X = df[FEATURES]
    y = df["rul_cycles"]

    final_model = create_model()

    final_model.fit(X, y)

    model_package = {
        "model": final_model,
        "features": FEATURES,
        "nominal_capacity_ah": NOMINAL_CAPACITY,
        "eol_capacity_ah": EOL_CAPACITY,
        "rolling_window": 5,
        "battery_ids": BATTERIES,
        "model_type": "RandomForestRegressor",
        "model_params": MODEL_PARAMS
    }

    model_path = MODELS_DIR / "final_rul_model.joblib"

    joblib.dump(
        model_package,
        model_path
    )

    print("\nFinal model trained on all eligible batteries.")

    print("Model saved to:")
    print(model_path)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("Preparing dataset...")

    df, eol_cycles = prepare_data()

    print("\nEOL cycles:")
    print(eol_cycles)

    print("\nDataset shape:", df.shape)

    # LOBO validation
    metrics_df, predictions_df = validate_model(df)

    # Save validation metrics
    metrics_df.to_csv(
        RESULTS_DIR / "final_rul_metrics.csv",
        index=False
    )

    # Save validation predictions
    predictions_df.to_csv(
        RESULTS_DIR / "final_rul_predictions.csv",
        index=False
    )

    # Generate plots
    plot_predictions(predictions_df)

    # Train final model using all eligible batteries
    train_final_model(df)

    print("\n" + "=" * 60)
    print("FINAL RUL MODEL COMPLETED")
    print("=" * 60)
