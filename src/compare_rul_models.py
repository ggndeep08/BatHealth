
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =========================================================
# 1. LOAD DATA
# =========================================================

df = pd.read_csv("data/processed/battery_cycles_all.csv")

print("Original dataset shape:", df.shape)


# =========================================================
# 2. SELECT BATTERIES WITH OBSERVED END OF LIFE
# =========================================================

eligible_batteries = ["B0005", "B0006", "B0018"]

df = df[df["battery_id"].isin(eligible_batteries)].copy()


# =========================================================
# 3. CALCULATE EOL AND RUL
# =========================================================

def prepare_battery(group):

    group = group.sort_values("cycle_number").copy()

    # First cycle where capacity reaches 1.4 Ah
    eol_cycles = group.loc[
        group["capacity_ah"] <= 1.4, "cycle_number"
    ]

    if eol_cycles.empty:
        return None

    eol_cycle = eol_cycles.iloc[0]

    # Keep only cycles up to EOL
    group = group[group["cycle_number"] <= eol_cycle].copy()

    # Recalculate RUL
    group["rul_cycles"] = eol_cycle - group["cycle_number"]

    # Feature engineering
    group["capacity_change"] = group["capacity_ah"].diff()

    group["voltage_change"] = group["mean_voltage"].diff()

    group["capacity_rolling_mean"] = (
        group["capacity_ah"]
        .rolling(window=5, min_periods=1)
        .mean()
    )

    group["temperature_rolling_mean"] = (
        group["mean_temperature"]
        .rolling(window=5, min_periods=1)
        .mean()
    )

    return group


# Prepare each battery separately
prepared = []

for battery_id, group in df.groupby("battery_id"):

    result = prepare_battery(group)

    if result is not None:
        prepared.append(result)

df = pd.concat(prepared, ignore_index=True)


# Drop rows with missing engineered features
df = df.dropna().reset_index(drop=True)

print("Prepared dataset shape:", df.shape)
print("\nRows per battery:")
print(df.groupby("battery_id").size())


# =========================================================
# 4. DEFINE FEATURES
# =========================================================

baseline_features = [
    "cycle_number",
    "mean_voltage",
    "mean_current",
    "mean_temperature"
]

engineered_features = baseline_features + [
    "capacity_change",
    "voltage_change",
    "capacity_rolling_mean",
    "temperature_rolling_mean"
]

target = "rul_cycles"


# =========================================================
# 5. LEAVE-ONE-BATTERY-OUT EVALUATION
# =========================================================

results = []

predictions = []

for test_battery in eligible_batteries:

    train_df = df[df["battery_id"] != test_battery]
    test_df = df[df["battery_id"] == test_battery]

    y_train = train_df[target]
    y_test = test_df[target]

    print(f"\nTesting on {test_battery}")
    print("Training batteries:",
          train_df["battery_id"].unique())

    for model_name, features in [
        ("Baseline RF", baseline_features),
        ("Engineered RF", engineered_features)
    ]:

        model = RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            min_samples_leaf=2
        )

        model.fit(train_df[features], y_train)

        y_pred = model.predict(test_df[features])

        # Apply identical clipping to both models
        y_pred = np.clip(y_pred, 0, None)

        mae = mean_absolute_error(y_test, y_pred)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        r2 = r2_score(y_test, y_pred)

        results.append({
            "test_battery": test_battery,
            "model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        predictions.append(pd.DataFrame({
            "battery_id": test_battery,
            "cycle_number": test_df["cycle_number"].values,
            "actual_rul": y_test.values,
            "predicted_rul": y_pred,
            "model": model_name
        }))

        print(
            f"{model_name} | "
            f"MAE: {mae:.2f} | "
            f"RMSE: {rmse:.2f} | "
            f"R2: {r2:.3f}"
        )


# =========================================================
# 6. SAVE RESULTS
# =========================================================

results_df = pd.DataFrame(results)

predictions_df = pd.concat(
    predictions,
    ignore_index=True
)

results_df.to_csv(
    "results/rul_fair_comparison_metrics.csv",
    index=False
)

predictions_df.to_csv(
    "results/rul_fair_comparison_predictions.csv",
    index=False
)


# =========================================================
# 7. AVERAGE PERFORMANCE
# =========================================================

print("\n" + "=" * 50)
print("AVERAGE MODEL PERFORMANCE")
print("=" * 50)

average_results = (
    results_df.groupby("model")[["MAE", "RMSE", "R2"]]
    .mean()
    .round(3)
)

print(average_results)

print("\nResults saved successfully!")
