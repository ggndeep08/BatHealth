
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "results/rul_fair_comparison_predictions.csv"
)

batteries = ["B0005", "B0006", "B0018"]

for battery in batteries:

    battery_df = df[df["battery_id"] == battery]

    baseline = battery_df[
        battery_df["model"] == "Baseline RF"
    ]

    engineered = battery_df[
        battery_df["model"] == "Engineered RF"
    ]

    plt.figure(figsize=(12, 6))

    plt.plot(
        baseline["cycle_number"],
        baseline["actual_rul"],
        label="Actual RUL",
        linewidth=2.5
    )

    plt.plot(
        baseline["cycle_number"],
        baseline["predicted_rul"],
        label="Baseline RF",
        linestyle="--"
    )

    plt.plot(
        engineered["cycle_number"],
        engineered["predicted_rul"],
        label="Engineered RF",
        linestyle="--"
    )

    plt.title(f"Baseline vs Engineered Random Forest — {battery}")

    plt.xlabel("Discharge Cycle")
    plt.ylabel("Remaining Useful Life (cycles)")

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        f"results/rul_comparison_{battery}.png",
        dpi=300
    )

    plt.show()

print("Comparison graphs saved!")
