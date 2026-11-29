
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATTERY_IDS = ["B0005", "B0006", "B0007", "B0018"]

def mean_measurement(record, field):
    values = np.asarray(record[field]).astype(float).flatten()
    return float(np.mean(values)) if values.size else np.nan

all_rows = []

for battery_id in BATTERY_IDS:
    matches = list(RAW_DIR.rglob(f"{battery_id}.mat"))

    if not matches:
        print(f"WARNING: {battery_id}.mat not found. Skipping.")
        continue

    print(f"Processing {battery_id}...")
    mat = loadmat(matches[0])
    battery = mat[battery_id][0, 0]
    operations = battery["cycle"].flatten()

    discharge_number = 0

    for operation in operations:
        operation_type = str(operation["type"][0])

        if operation_type != "discharge":
            continue

        discharge_number += 1
        record = operation["data"][0, 0]

        capacity = float(record["Capacity"].flatten()[0])

        all_rows.append({
            "battery_id": battery_id,
            "cycle_number": discharge_number,
            "capacity_ah": capacity,
            "mean_voltage": mean_measurement(
                record, "Voltage_measured"
            ),
            "mean_current": mean_measurement(
                record, "Current_measured"
            ),
            "mean_temperature": mean_measurement(
                record, "Temperature_measured"
            ),
        })

df = pd.DataFrame(all_rows)

if df.empty:
    raise ValueError("No discharge records were extracted.")

df["soh_percent"] = df["capacity_ah"] / 2.0 * 100

# Derive RUL separately for each battery
df["rul_cycles"] = np.nan

for battery_id, indices in df.groupby("battery_id").groups.items():
    battery_df = df.loc[indices].sort_values("cycle_number")
    eol = battery_df.loc[
        battery_df["capacity_ah"] <= 1.4, "cycle_number"
    ]

    if not eol.empty:
        eol_cycle = int(eol.iloc[0])
        df.loc[indices, "rul_cycles"] = (
            eol_cycle - df.loc[indices, "cycle_number"]
        ).clip(lower=0)

output_file = OUTPUT_DIR / "battery_cycles_all.csv"
df.to_csv(output_file, index=False)

print("\nExtraction complete!")
print("\nRecords per battery:")
print(df.groupby("battery_id").size())
print("\nFirst EOL cycle per battery:")
for battery_id, group in df.groupby("battery_id"):
    eol = group.loc[group["capacity_ah"] <= 1.4, "cycle_number"]
    print(f"{battery_id}: {int(eol.iloc[0]) if not eol.empty else 'Not reached'}")

print(f"\nSaved: {output_file}")
