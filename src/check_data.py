
from pathlib import Path
import pandas as pd

project_dir = Path(__file__).resolve().parent.parent
csv_path = project_dir / "data" / "processed" / "battery_cycles.csv"

df = pd.read_csv(csv_path)

print("\n--- DATASET OVERVIEW ---")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\n--- FIRST 5 ROWS ---")
print(df.head().to_string(index=False))

print("\n--- STATISTICS ---")
print(df[["capacity_ah", "soh_percent", "rul_cycles"]].describe())

print("\n--- MISSING VALUES ---")
print(df.isna().sum())

print("\n--- END-OF-LIFE CHECK ---")
print("Minimum capacity:", df["capacity_ah"].min())
print("Maximum capacity:", df["capacity_ah"].max())
print("Minimum SOH:", df["soh_percent"].min())
print("Missing RUL labels:", df["rul_cycles"].isna().sum())
