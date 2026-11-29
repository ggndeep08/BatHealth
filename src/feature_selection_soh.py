
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==============================
# PATHS
# ==============================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "battery_cycles_all.csv"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)


# ==============================
# LOAD DATA
# ==============================

df = pd.read_csv(DATA_PATH)

target = "soh_percent"

feature_sets = {
    "Full Features": [
        "cycle_number",
        "mean_voltage",
        "mean_current",
        "mean_temperature"
    ],

    "Cycle + Voltage": [
        "cycle_number",
        "mean_voltage"
    ],

    "Cycle + Temperature": [
        "cycle_number",
        "mean_temperature"
    ],

    "Cycle Only": [
        "cycle_number"
    ]
}


batteries = sorted(df["battery_id"].unique())

print("Dataset shape:", df.shape)
print("Batteries:", batteries)
print("\nFeature Selection Experiment")
print("=" * 60)


# ==============================
# LOBO VALIDATION
# ==============================

all_metrics = []
all_predictions = []

for feature_set_name, features in feature_sets.items():

    print(f"\nTesting: {feature_set_name}")
    print("Features:", features)

    fold_metrics = []

    for test_battery in batteries:

        train_df = df[df["battery_id"] != test_battery]
        test_df = df[df["battery_id"] == test_battery]

        X_train = train_df[features]
        y_train = train_df[target]

        X_test = test_df[features]
        y_test = test_df[target]

        # Train model
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Predict
        predictions = model.predict(X_test)

        # Evaluation
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        fold_metrics.append({
            "feature_set": feature_set_name,
            "test_battery": test_battery,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        # Store predictions
        for cycle, actual, predicted in zip(
            test_df["cycle_number"],
            y_test,
            predictions
        ):
            all_predictions.append({
                "feature_set": feature_set_name,
                "battery_id": test_battery,
                "cycle_number": cycle,
                "actual_soh": actual,
                "predicted_soh": predicted
            })

    # Store individual battery metrics
    all_metrics.extend(fold_metrics)

    # Average performance across batteries
    fold_df = pd.DataFrame(fold_metrics)

    avg_mae = fold_df["MAE"].mean()
    avg_rmse = fold_df["RMSE"].mean()
    avg_r2 = fold_df["R2"].mean()

    print(f"Average MAE:  {avg_mae:.4f}")
    print(f"Average RMSE: {avg_rmse:.4f}")
    print(f"Average R2:   {avg_r2:.4f}")


# ==============================
# SAVE RESULTS
# ==============================

metrics_df = pd.DataFrame(all_metrics)

metrics_df.to_csv(
    RESULTS_DIR / "soh_feature_selection_by_battery.csv",
    index=False
)

predictions_df = pd.DataFrame(all_predictions)

predictions_df.to_csv(
    RESULTS_DIR / "soh_feature_selection_predictions.csv",
    index=False
)


# ==============================
# SUMMARY TABLE
# ==============================

summary_df = (
    metrics_df.groupby("feature_set")[["MAE", "RMSE", "R2"]]
    .mean()
    .reset_index()
)

summary_df = summary_df.sort_values("MAE")

summary_df.to_csv(
    RESULTS_DIR / "soh_feature_selection_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL FEATURE SELECTION RESULTS")
print("=" * 60)

print(summary_df.to_string(index=False))


# ==============================
# VISUALIZATION
# ==============================

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

metrics = ["MAE", "RMSE", "R2"]

for ax, metric in zip(axes, metrics):

    sorted_df = summary_df.sort_values(
        metric,
        ascending=(metric != "R2")
    )

    ax.bar(
        sorted_df["feature_set"],
        sorted_df[metric]
    )

    ax.set_title(metric)
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("SOH Feature Selection - Linear Regression")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "soh_feature_selection_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nResults saved in:", RESULTS_DIR)
