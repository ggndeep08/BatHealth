
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "processed" / "battery_cycles_all.csv"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

EOL_CAPACITY = 1.4

df = pd.read_csv(DATA_FILE)
df = df.sort_values(["battery_id", "cycle_number"]).copy()

# Retain records through each battery's first observed EOL cycle.
eligible = []

for battery_id, group in df.groupby("battery_id", sort=True):
    group = group.sort_values("cycle_number").copy()
    eol_rows = group[group["capacity_ah"] <= EOL_CAPACITY]

    if eol_rows.empty:
        print(f"{battery_id}: EOL not observed; excluded from RUL.")
        continue

    eol_cycle = int(eol_rows.iloc[0]["cycle_number"])
    group = group[group["cycle_number"] <= eol_cycle].copy()
    group["rul_cycles"] = eol_cycle - group["cycle_number"]

    eligible.append(group)
    print(f"{battery_id}: EOL at cycle {eol_cycle}")

df = pd.concat(eligible, ignore_index=True)

# Engineer features independently within each battery.
def add_features(group):
    group = group.sort_values("cycle_number").copy()

    group["capacity_change"] = group["capacity_ah"].diff()
    group["voltage_change"] = group["mean_voltage"].diff()

    group["capacity_rolling_mean"] = (
        group["capacity_ah"].rolling(5, min_periods=1).mean()
    )

    group["temperature_rolling_mean"] = (
        group["mean_temperature"].rolling(5, min_periods=1).mean()
    )

    return group

df = pd.concat(
    [
        add_features(group)
        for _, group in df.groupby("battery_id", sort=True)
    ],
    ignore_index=True,
)

print("\nColumns after feature engineering:")
print(df.columns.tolist())

print("\nRecords per battery:")
print(df["battery_id"].value_counts())

# First-cycle differences are unknown, so omit those rows.
FEATURES = [
    "cycle_number",
    "mean_voltage",
    "mean_current",
    "mean_temperature",
    "capacity_change",
    "voltage_change",
    "capacity_rolling_mean",
    "temperature_rolling_mean",
]

df = df.dropna(subset=FEATURES + ["rul_cycles"]).copy()

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        min_samples_leaf=2,
    ),
}

all_metrics = []
all_predictions = []

for test_battery in sorted(df["battery_id"].unique()):
    train = df[df["battery_id"] != test_battery]
    test = df[df["battery_id"] == test_battery]

    print(f"\n--- Test battery: {test_battery} ---")

    for model_name, template in models.items():
        model = clone(template)
        model.fit(train[FEATURES], train["rul_cycles"])

        # RUL cannot be negative.
        predicted = model.predict(test[FEATURES]).clip(min=0)

        actual = test["rul_cycles"]

        mae = mean_absolute_error(actual, predicted)
        rmse = mean_squared_error(actual, predicted) ** 0.5
        r2 = r2_score(actual, predicted)

        all_metrics.append({
            "model": model_name,
            "test_battery": test_battery,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })

        for cycle, y, estimate in zip(
            test["cycle_number"], actual, predicted
        ):
            all_predictions.append({
                "model": model_name,
                "test_battery": test_battery,
                "cycle_number": cycle,
                "actual_rul": y,
                "predicted_rul": estimate,
            })

        print(
            f"{model_name}: MAE={mae:.2f}, "
            f"RMSE={rmse:.2f}, R2={r2:.3f}"
        )

metrics = pd.DataFrame(all_metrics)
predictions = pd.DataFrame(all_predictions)

metrics_path = RESULTS_DIR / "rul_engineered_metrics.csv"
predictions_path = RESULTS_DIR / "rul_engineered_predictions.csv"

metrics.to_csv(metrics_path, index=False)
predictions.to_csv(predictions_path, index=False)

print("\n--- AVERAGE METRICS ---")
print(metrics.groupby("model")[["MAE", "RMSE", "R2"]].mean().round(3))

print("\nSaved:", metrics_path)
print("Saved:", predictions_path)
