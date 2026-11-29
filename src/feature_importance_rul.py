
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor


# =========================================================
# 1. LOAD DATA
# =========================================================

df = pd.read_csv("data/processed/battery_cycles_all.csv")

eligible_batteries = ["B0005", "B0006", "B0018"]

df = df[df["battery_id"].isin(eligible_batteries)].copy()


# =========================================================
# 2. PREPARE DATA AND ENGINEER FEATURES
# =========================================================

def prepare_battery(group):

    group = group.sort_values("cycle_number").copy()

    # Find first EOL cycle
    eol_cycles = group.loc[
        group["capacity_ah"] <= 1.4,
        "cycle_number"
    ]

    if eol_cycles.empty:
        return None

    eol_cycle = eol_cycles.iloc[0]

    # Retain only pre-EOL observations
    group = group[
        group["cycle_number"] <= eol_cycle
    ].copy()

    # Recalculate RUL
    group["rul_cycles"] = (
        eol_cycle - group["cycle_number"]
    )

    # Feature engineering
    group["capacity_change"] = (
        group["capacity_ah"].diff()
    )

    group["voltage_change"] = (
        group["mean_voltage"].diff()
    )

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


prepared = []

for battery_id, group in df.groupby("battery_id"):

    result = prepare_battery(group)

    if result is not None:
        prepared.append(result)

df = pd.concat(
    prepared,
    ignore_index=True
)

df = df.dropna().reset_index(drop=True)

print("Prepared data shape:", df.shape)


# =========================================================
# 3. DEFINE FEATURES AND TARGET
# =========================================================

features = [
    "cycle_number",
    "mean_voltage",
    "mean_current",
    "mean_temperature",
    "capacity_change",
    "voltage_change",
    "capacity_rolling_mean",
    "temperature_rolling_mean"
]

target = "rul_cycles"


# =========================================================
# 4. LEAVE-ONE-BATTERY-OUT FEATURE IMPORTANCE
# =========================================================

eligible_batteries = ["B0005", "B0006", "B0018"]

importance_results = []

for test_battery in eligible_batteries:

    train_df = df[
        df["battery_id"] != test_battery
    ]

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        min_samples_leaf=2
    )

    model.fit(
        train_df[features],
        train_df[target]
    )

    importance = model.feature_importances_

    fold_importance = pd.DataFrame({
        "feature": features,
        "importance": importance,
        "test_battery": test_battery
    })

    importance_results.append(
        fold_importance
    )

    print(
        f"\nFeature importance when testing {test_battery}:"
    )

    print(
        fold_importance
        .sort_values("importance", ascending=False)
        .round(4)
        .to_string(index=False)
    )


# =========================================================
# 5. AVERAGE IMPORTANCE ACROSS FOLDS
# =========================================================

importance_df = pd.concat(
    importance_results,
    ignore_index=True
)

average_importance = (
    importance_df
    .groupby("feature")["importance"]
    .mean()
    .sort_values(ascending=False)
)

print("\n" + "=" * 50)
print("AVERAGE FEATURE IMPORTANCE")
print("=" * 50)

print(average_importance.round(4))


# =========================================================
# 6. SAVE RESULTS
# =========================================================

average_importance.to_csv(
    "results/rul_feature_importance.csv",
    header=["importance"]
)

importance_df.to_csv(
    "results/rul_feature_importance_by_fold.csv",
    index=False
)


# =========================================================
# 7. VISUALIZE FEATURE IMPORTANCE
# =========================================================

plt.figure(figsize=(10, 6))

average_importance.sort_values().plot(
    kind="barh"
)

plt.title(
    "Random Forest Feature Importance - RUL"
)

plt.xlabel("Average Importance")
plt.ylabel("Feature")

plt.grid(
    axis="x",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "results/rul_feature_importance.png",
    dpi=300
)

plt.show()

print("\nFeature importance analysis completed!")
print("Graph saved: results/rul_feature_importance.png")
