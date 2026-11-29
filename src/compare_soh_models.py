
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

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

BATTERIES = ["B0005", "B0006", "B0007", "B0018"]

FEATURES = [
    "cycle_number",
    "mean_voltage",
    "mean_current",
    "mean_temperature"
]

TARGET = "soh_percent"


# ============================================================
# MODELS
# ============================================================

MODELS = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        min_samples_leaf=2
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        random_state=42
    )
}


# ============================================================
# DATA PREPARATION
# ============================================================

def prepare_data():

    df = pd.read_csv(DATA_PATH)

    df = df[
        df["battery_id"].isin(BATTERIES)
    ].copy()

    df = df.dropna(
        subset=FEATURES + [TARGET]
    ).reset_index(drop=True)

    print("Dataset shape:", df.shape)

    print("\nBattery distribution:")
    print(df["battery_id"].value_counts())

    return df


# ============================================================
# LOBO VALIDATION
# ============================================================

def evaluate_models(df):

    all_metrics = []
    all_predictions = []

    for model_name, model_template in MODELS.items():

        print("\n" + "=" * 60)
        print(f"MODEL: {model_name}")
        print("=" * 60)

        for test_battery in BATTERIES:

            train_df = df[
                df["battery_id"] != test_battery
            ]

            test_df = df[
                df["battery_id"] == test_battery
            ]

            X_train = train_df[FEATURES]
            y_train = train_df[TARGET]

            X_test = test_df[FEATURES]
            y_test = test_df[TARGET]

            # Fresh model for each fold
            from sklearn.base import clone

            model = clone(model_template)

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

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

            prediction_df = pd.DataFrame({
                "model": model_name,
                "battery_id": test_battery,
                "cycle_number": test_df["cycle_number"].values,
                "actual_soh": y_test.values,
                "predicted_soh": predictions
            })

            all_predictions.append(prediction_df)

            print(
                f"{test_battery} | "
                f"MAE: {mae:.3f} | "
                f"RMSE: {rmse:.3f} | "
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
    print("AVERAGE SOH MODEL PERFORMANCE")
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
        RESULTS_DIR / "soh_model_comparison_summary.csv",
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
        figsize=(17, 5)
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

        for i, value in enumerate(summary[metric]):

            ax.text(
                i,
                value,
                f"{value:.3f}",
                ha="center",
                va="bottom"
            )

    plt.suptitle(
        "SOH Model Comparison - LOBO Validation",
        fontsize=15
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "soh_model_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# PREDICTION GRAPHS
# ============================================================

def plot_predictions(predictions_df):

    for model_name in predictions_df["model"].unique():

        for battery in BATTERIES:

            battery_df = predictions_df[
                (predictions_df["model"] == model_name)
                &
                (predictions_df["battery_id"] == battery)
            ]

            plt.figure(figsize=(10, 5))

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

            plt.title(
                f"{model_name} - {battery}"
            )

            plt.legend()
            plt.grid(alpha=0.3)

            plt.tight_layout()

            filename = (
                f"soh_{model_name.lower().replace(' ', '_')}"
                f"_{battery}.png"
            )

            plt.savefig(
                RESULTS_DIR / filename,
                dpi=300,
                bbox_inches="tight"
            )

            plt.close()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("Preparing SOH dataset...")

    df = prepare_data()

    metrics_df, predictions_df = evaluate_models(df)

    # Save detailed metrics
    metrics_df.to_csv(
        RESULTS_DIR / "soh_model_comparison_metrics.csv",
        index=False
    )

    # Save predictions
    predictions_df.to_csv(
        RESULTS_DIR / "soh_model_comparison_predictions.csv",
        index=False
    )

    # Summary
    summary = create_summary(metrics_df)

    # Graphs
    plot_comparison(summary)
    plot_predictions(predictions_df)

    print("\nSOH model comparison completed!")
    print("Results saved in:", RESULTS_DIR)
