
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

df = pd.read_csv(RESULTS / "rul_engineered_predictions.csv")

for battery in sorted(df["test_battery"].unique()):
    subset = df[
        (df["test_battery"] == battery)
        & (df["model"] == "Random Forest")
    ].sort_values("cycle_number")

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

    plt.title(f"Engineered Random Forest — {battery}")
    plt.xlabel("Discharge cycle")
    plt.ylabel("Remaining useful life (cycles)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / f"rul_engineered_{battery}.png",
        dpi=150,
    )
    plt.close()

print("Saved engineered RUL plots in:", RESULTS)
