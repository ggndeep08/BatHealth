
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "processed" / "battery_cycles_all.csv"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

FEATURES = [
    "cycle_number",
    "mean_voltage",
    "mean_current",
    "mean_temperature",
]

MODELS = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        min_samples_leaf=2,
    ),
}

EOL_CAPACITY = 1.4

# Keep each battery's records only up to its first EOL cycle.
eligible = []

print("--- EOL CHECK ---")

for battery_id, group in df.groupby("battery_id"):
    group = group.sort_values("cycle_number").copy()

    eol_rows = group[group["capacity_ah"] <= EOL_CAPACITY]

    if eol_rows.empty:
        print(f"{battery_id}: EOL not observed; excluded.")
        continue

    eol_cycle = int(eol_rows.iloc[0]["cycle_number"])

    # Keep pre-EOL cycles and the first EOL cycle.
    group = group[group["cycle_number"] <= eol_cycle].copy()

    # Recalculate RUL for this retained interval.
    group["rul_cycles"] = eol_cycle - group["cycle_number"]

    eligible.append(group)

    print(
        f"{battery_id}: EOL cycle={eol_cycle}, "
        f"records retained={len(group)}"
    )

if len(eligible) < 2:
    raise ValueError("Need at least two batteries with observed EOL.")

rul_df = pd.concat(eligible, ignore_index=True)

print("\nEligible batteries:", sorted(rul_df["battery_id"].unique()))
print("Total pre-EOL records:", len(rul_df))

# Leave one eligible battery out at a time.
all_metrics = []
all_predictions = []

for test_battery in sorted(rul_df["battery_id"].unique()):
    train = rul_df[rul_df["battery_id"] != test_battery].copy()
    test = rul_df[rul_df["battery_id"] == test_battery].copy()

    X_train = train[FEATURES]
    y_train = train["rul_cycles"]
    X_test = test[FEATURES]
    y_test = test["rul_cycles"]

    print(f"\n--- Test battery: {test_battery} ---")
    print("Training batteries:", sorted(train["battery_id"].unique()))
    print("Train records:", len(train), "| Test records:", len(test))

    for model_name, template in MODELS.items():
        model = clone(template)
        model.fit(X_train, y_train)

        predicted = model.predict(X_test)

        mae = mean_absolute_error(y_test, predicted)
        rmse = mean_squared_error(y_test, predicted) ** 0.5
        r2 = r2_score(y_test, predicted)

        all_metrics.append({
            "model": model_name,
            "test_battery": test_battery,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })

        for cycle, actual, estimate in zip(
            test["cycle_number"], y_test, predicted
        ):
            all_predictions.append({
                "model": model_name,
                "test_battery": test_battery,
                "cycle_number": cycle,
                "actual_rul": actual,
                "predicted_rul": estimate,
            })

        print(
            f"{model_name}: MAE={mae:.2f} cycles, "
            f"RMSE={rmse:.2f}, R2={r2:.3f}"
        )

metrics_df = pd.DataFrame(all_metrics)
predictions_df = pd.DataFrame(all_predictions)

metrics_path = RESULTS_DIR / "rul_pre_eol_metrics.csv"
predictions_path = RESULTS_DIR / "rul_pre_eol_predictions.csv"

metrics_df.to_csv(metrics_path, index=False)
predictions_df.to_csv(predictions_path, index=False)

print("\n--- AVERAGE METRICS ---")
print(
    metrics_df.groupby("model")[["MAE", "RMSE", "R2"]]
    .mean()
    .round(3)
)

print("\nSaved metrics:", metrics_path)
print("Saved predictions:", predictions_path)
