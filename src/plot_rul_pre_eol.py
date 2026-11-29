
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"

df = pd.read_csv(
    RESULTS_DIR / "rul_pre_eol_predictions.csv"
)

for battery_id in sorted(df["test_battery"].unique()):
    for model_name in sorted(df["model"].unique()):
        subset = df[
            (df["test_battery"] == battery_id)
            & (df["model"] == model_name)
        ].sort_values("cycle_number")

        if subset.empty:
            continue

        plt.figure(figsize=(10, 5))

        plt.plot(
            subset["cycle_number"],
            subset["actual_rul"],
            label="Actual RUL",
            linewidth=2,
        )

        plt.plot(
            subset["cycle_number"],
            subset["predicted_rul"],
            label="Predicted RUL",
            linestyle="--",
            linewidth=2,
        )

        plt.xlabel("Discharge cycle")
        plt.ylabel("RUL (cycles)")
        plt.title(f"Pre-EOL RUL: {battery_id} — {model_name}")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()

        filename = (
            f"rul_pre_eol_{battery_id}_"
            f"{model_name.replace(' ', '_')}.png"
        )

        plt.savefig(RESULTS_DIR / filename, dpi=150)
        plt.close()

print("Revised RUL plots saved in:", RESULTS_DIR)
