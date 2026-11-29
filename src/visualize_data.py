
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "processed" / "battery_cycles.csv"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

EOL_CAPACITY = 1.4

# Find the first cycle at or below the EOL threshold
eol_rows = df[df["capacity_ah"] <= EOL_CAPACITY]

plt.figure(figsize=(10, 5))

plt.plot(
    df["cycle_number"],
    df["capacity_ah"],
    marker=".",
    markersize=4,
    linewidth=1.5,
    label="Measured discharge capacity",
)

plt.axhline(
    EOL_CAPACITY,
    linestyle="--",
    label="EOL threshold (1.4 Ah)",
)

if not eol_rows.empty:
    eol_cycle = int(eol_rows.iloc[0]["cycle_number"])

    plt.axvline(
        eol_cycle,
        linestyle=":",
        label=f"First EOL cycle: {eol_cycle}",
    )

    print("First EOL cycle:", eol_cycle)
    print(
        "Capacity at first EOL:",
        round(eol_rows.iloc[0]["capacity_ah"], 4),
        "Ah",
    )
else:
    print("The EOL threshold was not reached.")

plt.title("NASA Battery B0005: Capacity Degradation")
plt.xlabel("Discharge cycle")
plt.ylabel("Capacity (Ah)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

output_file = RESULTS_DIR / "capacity_degradation.png"
plt.savefig(output_file, dpi=150)
plt.show()

print("Graph saved to:", output_file)
