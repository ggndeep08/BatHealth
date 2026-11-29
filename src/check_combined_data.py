
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "processed" / "battery_cycles_all.csv"

df = pd.read_csv(DATA_FILE)

print("\n--- DATASET OVERVIEW ---")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

print("\n--- RECORDS PER BATTERY ---")
print(df.groupby("battery_id").size())

print("\n--- CAPACITY AND SOH BY BATTERY ---")
print(
    df.groupby("battery_id")[
        ["capacity_ah", "soh_percent"]
    ].agg(["count", "min", "max", "mean"]).round(3)
)

print("\n--- RUL LABELS ---")
print(
    df.groupby("battery_id")["rul_cycles"]
    .agg(["count", "min", "max"])
)

print("\n--- MISSING VALUES ---")
print(df.isna().sum())

print("\n--- FIRST FIVE ROWS ---")
print(df.head().to_string(index=False))
