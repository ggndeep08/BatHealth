
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"

predictions = pd.read_csv(
    RESULTS_DIR / "model_predictions.csv"
)

for target in ["soh_percent", "rul_cycles"]:
    for model_name in predictions["model"].unique():
        for battery_id in predictions["test_battery"].unique():
            subset = predictions[
                (predictions["target"] == target)
                & (predictions["model"] == model_name)
                & (predictions["test_battery"] == battery_id)
            ].sort_values("cycle_number")

            if subset.empty:
                continue

            plt.figure(figsize=(10, 5))

            plt.plot(
                subset["cycle_number"],
                subset["actual"],
                label="Actual",
                linewidth=2,
            )
            plt.plot(
                subset["cycle_number"],
                subset["predicted"],
                label="Predicted",
                linestyle="--",
                linewidth=2,
            )

            ylabel = (
                "SOH (%)" if target == "soh_percent"
                else "RUL (cycles)"
            )

            plt.title(
                f"{target} — {model_name} — {battery_id}"
            )
            plt.xlabel("Discharge cycle")
            plt.ylabel(ylabel)
            plt.legend()
            plt.grid(alpha=0.3)
            plt.tight_layout()

            filename = (
                f"{target}_{model_name.replace(' ', '_')}"
                f"_{battery_id}.png"
            )
            plt.savefig(RESULTS_DIR / filename, dpi=150)
            plt.close()

print("Prediction graphs saved in:", RESULTS_DIR)
