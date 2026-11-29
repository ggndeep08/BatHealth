
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "battery_cycles_all.csv"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# ==========================================
# CONFIGURATION
# ==========================================

FEATURES = [
    "cycle_number",
    "mean_voltage",
    "mean_current",
    "mean_temperature"
]

TARGET = "soh_percent"


# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
print("Batteries:", df["battery_id"].unique())


# ==========================================
# LOBO VALIDATION
# ==========================================

batteries = sorted(df["battery_id"].unique())

metrics = []
predictions_data = []

print("\nFINAL SOH MODEL - LOBO VALIDATION")
print("=" * 60)

for test_battery in batteries:

    train_df = df[df["battery_id"] != test_battery]
    test_df = df[df["battery_id"] == test_battery]

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    metrics.append({
        "battery_id": test_battery,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    for cycle, actual, predicted in zip(
        test_df["cycle_number"],
        y_test,
        predictions
    ):
        predictions_data.append({
            "battery_id": test_battery,
            "cycle_number": cycle,
            "actual_soh": actual,
            "predicted_soh": predicted
        })

    print(
        f"{test_battery} | "
        f"MAE: {mae:.3f} | "
        f"RMSE: {rmse:.3f} | "
        f"R2: {r2:.3f}"
    )


# ==========================================
# SAVE VALIDATION RESULTS
# ==========================================

metrics_df = pd.DataFrame(metrics)
predictions_df = pd.DataFrame(predictions_data)

metrics_df.to_csv(
    RESULTS_DIR / "final_soh_metrics.csv",
    index=False
)

predictions_df.to_csv(
    RESULTS_DIR / "final_soh_predictions.csv",
    index=False
)

print("\nAVERAGE LOBO PERFORMANCE")
print("-" * 40)

print("MAE:", round(metrics_df["MAE"].mean(), 4))
print("RMSE:", round(metrics_df["RMSE"].mean(), 4))
print("R2:", round(metrics_df["R2"].mean(), 4))


# ==========================================
# TRAIN FINAL MODEL ON ALL BATTERIES
# ==========================================

X_all = df[FEATURES]
y_all = df[TARGET]

final_model = LinearRegression()
final_model.fit(X_all, y_all)

# Save model
model_path = MODELS_DIR / "final_soh_model.joblib"

joblib.dump(final_model, model_path)

print("\nFinal model trained on all batteries.")
print("Model saved at:", model_path)


# ==========================================
# SAVE MODEL METADATA
# ==========================================

metadata = {
    "model_name": "Final SOH Linear Regression",
    "features": FEATURES,
    "target": TARGET,
    "nominal_capacity_ah": 2.0,
    "training_batteries": batteries,
    "validation_method": "Leave-One-Battery-Out",
    "average_mae": metrics_df["MAE"].mean(),
    "average_rmse": metrics_df["RMSE"].mean(),
    "average_r2": metrics_df["R2"].mean()
}

joblib.dump(
    metadata,
    MODELS_DIR / "final_soh_metadata.joblib"
)


# ==========================================
# VISUALIZATION
# ==========================================

for battery in batteries:

    battery_df = predictions_df[
        predictions_df["battery_id"] == battery
    ]

    plt.figure(figsize=(10, 6))

    plt.plot(
        battery_df["cycle_number"],
        battery_df["actual_soh"],
        label="Actual SOH",
        linewidth=2
    )

    plt.plot(
        battery_df["cycle_number"],
        battery_df["predicted_soh"],
        label="Predicted SOH",
        linestyle="--",
        linewidth=2
    )

    plt.xlabel("Cycle Number")
    plt.ylabel("SOH (%)")
    plt.title(f"Final SOH Model - {battery}")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.savefig(
        RESULTS_DIR / f"final_soh_{battery}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("FINAL SOH MODEL COMPLETED")
print("=" * 60)

print("Algorithm: Linear Regression")
print("Features:", FEATURES)
print("Target:", TARGET)
print("Validation: LOBO")
print("Training batteries:", len(batteries))
print("Saved model:", model_path)
print("Saved metrics:", RESULTS_DIR / "final_soh_metrics.csv")
print("Saved predictions:", RESULTS_DIR / "final_soh_predictions.csv")
