
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "processed" / "battery_cycles.csv"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

plt.figure(figsize=(10, 5))

plt.plot(
    df["cycle_number"],
    df["soh_percent"],
    marker=".",
    markersize=4,
    linewidth=1.5,
    label="Measured SOH",
)

plt.axhline(
    70,
    linestyle="--",
    label="EOL threshold (70% SOH)",
)

plt.xlabel("Discharge cycle")
plt.ylabel("State of Health (%)")
plt.title("NASA Battery B0005: State of Health")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

output_file = RESULTS_DIR / "soh_degradation.png"
plt.savefig(output_file, dpi=150)
plt.show()

print("SOH graph saved to:", output_file)
print(f"Initial SOH: {df['soh_percent'].iloc[0]:.2f}%")
print(f"Final SOH: {df['soh_percent'].iloc[-1]:.2f}%")
