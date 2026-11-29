
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "processed" / "battery_cycles_all.csv"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

# Inputs available from the current discharge record.
# Do not include capacity or either target as an input.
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


def evaluate_target(target):
    print(f"\n{'=' * 55}")
    print(f"TARGET: {target}")
    print("=" * 55)

    usable = df.dropna(subset=[target]).copy()
    results = []
    predictions = []

    for test_battery in sorted(usable["battery_id"].unique()):
        train = usable[usable["battery_id"] != test_battery]
        test = usable[usable["battery_id"] == test_battery]

        if train.empty or test.empty:
            continue

        X_train = train[FEATURES]
        y_train = train[target]
        X_test = test[FEATURES]
        y_test = test[target]

        for model_name, model_template in MODELS.items():
            # Create a fresh model for each fold
            import sklearn.base
            model = sklearn.base.clone(model_template)
            model.fit(X_train, y_train)
            predicted = model.predict(X_test)

            mae = mean_absolute_error(y_test, predicted)
            rmse = mean_squared_error(y_test, predicted) ** 0.5
            r2 = r2_score(y_test, predicted)

            results.append({
                "target": target,
                "model": model_name,
                "test_battery": test_battery,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
            })

            for cycle, actual, estimate in zip(
                test["cycle_number"], y_test, predicted
            ):
                predictions.append({
                    "target": target,
                    "model": model_name,
                    "test_battery": test_battery,
                    "cycle_number": cycle,
                    "actual": actual,
                    "predicted": estimate,
                })

            print(
                f"{model_name:18s} | Test: {test_battery} | "
                f"MAE: {mae:.3f} | RMSE: {rmse:.3f} | R2: {r2:.3f}"
            )

    return results, predictions


all_results = []
all_predictions = []

for target in ["soh_percent", "rul_cycles"]:
    results, predictions = evaluate_target(target)
    all_results.extend(results)
    all_predictions.extend(predictions)

results_df = pd.DataFrame(all_results)
predictions_df = pd.DataFrame(all_predictions)

results_path = RESULTS_DIR / "model_metrics.csv"
predictions_path = RESULTS_DIR / "model_predictions.csv"

results_df.to_csv(results_path, index=False)
predictions_df.to_csv(predictions_path, index=False)

print("\n--- AVERAGE METRICS BY TARGET AND MODEL ---")
print(
    results_df.groupby(["target", "model"])[["MAE", "RMSE", "R2"]]
    .mean()
    .round(3)
)

print(f"\nMetrics saved to: {results_path}")
print(f"Predictions saved to: {predictions_path}")
