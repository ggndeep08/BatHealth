
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error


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

    # Keep cycles up to EOL
    group = group[
        group["cycle_number"] <= eol_cycle
    ].copy()

    # Calculate RUL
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

print("Prepared dataset shape:", df.shape)


# =========================================================
# 3. FEATURES AND TARGET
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

batteries = ["B0005", "B0006", "B0018"]


# =========================================================
# 4. LEAVE-ONE-BATTERY-OUT PERMUTATION IMPORTANCE
# =========================================================

all_importances = []

for test_battery in batteries:

    print("\n" + "=" * 50)
    print(f"Testing on {test_battery}")
    print("=" * 50)

    train_df = df[
        df["battery_id"] != test_battery
    ]

    test_df = df[
        df["battery_id"] == test_battery
    ]

    X_train = train_df[features]
    y_train = train_df[target]

    X_test = test_df[features]
    y_test = test_df[target]

    # Train model
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        min_samples_leaf=2
    )

    model.fit(X_train, y_train)

    # Baseline test MAE
    baseline_pred = np.clip(
        model.predict(X_test),
        0,
        None
    )

    baseline_mae = mean_absolute_error(
        y_test,
        baseline_pred
    )

    print(f"Baseline MAE: {baseline_mae:.3f}")

    # Permutation importance using MAE
    perm_result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=30,
        random_state=42,
        n_jobs=-1
    )

    fold_importance = pd.DataFrame({
        "feature": features,
        "importance": perm_result.importances_mean,
        "importance_std": perm_result.importances_std,
        "test_battery": test_battery
    })

    # Display results
    print("\nPermutation Importance:")
    print(
        fold_importance
        .sort_values("importance", ascending=False)
        .round(4)
        .to_string(index=False)
    )

    all_importances.append(fold_importance)


# =========================================================
# 5. AVERAGE IMPORTANCE ACROSS BATTERIES
# =========================================================

importance_df = pd.concat(
    all_importances,
    ignore_index=True
)

average_importance = (
    importance_df
    .groupby("feature")["importance"]
    .mean()
    .sort_values(ascending=False)
)

print("\n" + "=" * 50)
print("AVERAGE PERMUTATION IMPORTANCE")
print("=" * 50)

print(average_importance.round(4))


# =========================================================
# 6. SAVE RESULTS
# =========================================================

average_importance.to_csv(
    "results/rul_permutation_importance.csv",
    header=["importance"]
)

importance_df.to_csv(
    "results/rul_permutation_importance_by_fold.csv",
    index=False
)


# =========================================================
# 7. VISUALIZE
# =========================================================

plt.figure(figsize=(10, 6))

average_importance.sort_values().plot(
    kind="barh"
)

plt.title(
    "Permutation Feature Importance - RUL"
)

plt.xlabel(
    "Increase in MAE after feature shuffling"
)

plt.ylabel("Feature")

plt.grid(
    axis="x",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "results/rul_permutation_importance.png",
    dpi=300
)

plt.show()

print("\nPermutation importance analysis completed!")
print("Graph saved: results/rul_permutation_importance.png")

