
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "battery_cycles_all.csv"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

NOMINAL_CAPACITY = 2.0
EOL_CAPACITY = 1.4

FEATURE_SETS = {
    "Full Engineered": [
        "cycle_number",
        "mean_voltage",
        "mean_current",
        "mean_temperature",
        "capacity_change",
        "voltage_change",
        "capacity_rolling_mean",
        "temperature_rolling_mean"
    ],

    "Reduced": [
        "capacity_rolling_mean",
        "cycle_number",
        "mean_voltage",
        "temperature_rolling_mean"
    ],

    "Minimal": [
        "capacity_rolling_mean",
        "cycle_number"
    ]
}


# ============================================================
# DATA PREPARATION
# ============================================================

def prepare_data():

    df = pd.read_csv(DATA_PATH)

    # Only batteries that reached EOL
    batteries = ["B0005", "B0006", "B0018"]

    df = df[df["battery_id"].isin(batteries)].copy()

    # Determine EOL cycle for each battery
    eol_cycles = {}

    for battery in batteries:

        battery_data = df[df["battery_id"] == battery]

        eol_rows = battery_data[
            battery_data["capacity_ah"] <= EOL_CAPACITY
        ]

        if len(eol_rows) == 0:
            raise ValueError(f"{battery} did not reach EOL.")

        eol_cycle = eol_rows["cycle_number"].min()

        eol_cycles[battery] = eol_cycle

    # Keep cycles up to and including EOL
    df = df[
        df.apply(
            lambda row: row["cycle_number"]
            <= eol_cycles[row["battery_id"]],
            axis=1
        )
    ].copy()

    # Calculate RUL
    df["rul_cycles"] = df.apply(
        lambda row: eol_cycles[row["battery_id"]]
        - row["cycle_number"],
        axis=1
    )

    # Sort chronologically
    df = df.sort_values(
        ["battery_id", "cycle_number"]
    ).reset_index(drop=True)

    # Feature engineering
    df["capacity_change"] = (
        df.groupby("battery_id")["capacity_ah"].diff()
    )

    df["voltage_change"] = (
        df.groupby("battery_id")["mean_voltage"].diff()
    )

    df["capacity_rolling_mean"] = (
        df.groupby("battery_id")["capacity_ah"]
        .transform(lambda x: x.rolling(window=5).mean())
    )

    df["temperature_rolling_mean"] = (
        df.groupby("battery_id")["mean_temperature"]
        .transform(lambda x: x.rolling(window=5).mean())
    )

    # Drop rows with missing engineered features
    df = df.dropna().reset_index(drop=True)

    return df


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_models(df):

    batteries = sorted(df["battery_id"].unique())

    all_metrics = []
    all_predictions = []

    for model_name, features in FEATURE_SETS.items():

        print("\n" + "=" * 60)
        print(f"MODEL: {model_name}")
        print("=" * 60)

        for test_battery in batteries:

            train_df = df[
                df["battery_id"] != test_battery
            ]

            test_df = df[
                df["battery_id"] == test_battery
            ]

            X_train = train_df[features]
            y_train = train_df["rul_cycles"]

            X_test = test_df[features]
            y_test = test_df["rul_cycles"]

            # Same model parameters for every feature set
            model = RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                min_samples_leaf=2
            )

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

            all_metrics.append({
                "model": model_name,
                "test_battery": test_battery,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2
            })

            # Save predictions for later plotting
            prediction_df = pd.DataFrame({
                "model": model_name,
                "battery_id": test_battery,
                "cycle_number": test_df["cycle_number"].values,
                "actual_rul": y_test.values,
                "predicted_rul": predictions
            })

            all_predictions.append(prediction_df)

            print(
                f"{test_battery} | "
                f"MAE: {mae:.2f} | "
                f"RMSE: {rmse:.2f} | "
                f"R2: {r2:.3f}"
            )

    metrics_df = pd.DataFrame(all_metrics)

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    return metrics_df, predictions_df


# ============================================================
# SUMMARY
# ============================================================

def create_summary(metrics_df):

    summary = (
        metrics_df.groupby("model")
        [["MAE", "RMSE", "R2"]]
        .mean()
        .reset_index()
    )

    print("\n" + "=" * 60)
    print("AVERAGE MODEL PERFORMANCE")
    print("=" * 60)

    print(
        summary.to_string(
            index=False,
            formatters={
                "MAE": "{:.3f}".format,
                "RMSE": "{:.3f}".format,
                "R2": "{:.3f}".format
            }
        )
    )

    summary.to_csv(
        RESULTS_DIR / "rul_feature_selection_summary.csv",
        index=False
    )

    return summary


# ============================================================
# VISUALIZATION
# ============================================================

def plot_comparison(summary):

    metrics = ["MAE", "RMSE", "R2"]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 5)
    )

    for ax, metric in zip(axes, metrics):

        ax.bar(
            summary["model"],
            summary[metric]
        )

        ax.set_title(f"Average {metric}")
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.3)

        # Display values above bars
        for i, value in enumerate(summary[metric]):

            ax.text(
                i,
                value,
                f"{value:.3f}",
                ha="center",
                va="bottom"
            )

    plt.suptitle(
        "Feature Selection - RUL Model Comparison",
        fontsize=15
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "rul_feature_selection_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("Preparing dataset...")

    df = prepare_data()

    print("Dataset shape:", df.shape)
    print("\nBattery distribution:")
    print(df["battery_id"].value_counts())

    metrics_df, predictions_df = evaluate_models(df)

    # Save detailed metrics
    metrics_df.to_csv(
        RESULTS_DIR / "rul_feature_selection_metrics.csv",
        index=False
    )

    # Save predictions
    predictions_df.to_csv(
        RESULTS_DIR / "rul_feature_selection_predictions.csv",
        index=False
    )

    # Average metrics
    summary = create_summary(metrics_df)

    # Comparison graph
    plot_comparison(summary)

    print("\nExperiment completed successfully!")
    print("Results saved in:", RESULTS_DIR)
