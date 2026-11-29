
from pathlib import Path
from scipy.io import loadmat

project_dir = Path(__file__).resolve().parent.parent
matches = list((project_dir / "data" / "raw").rglob("B0005.mat"))

if not matches:
    raise FileNotFoundError("B0005.mat not found inside data/raw")

data = loadmat(matches[0])
print("File loaded successfully!")

# Access the actual top-level variable
battery = data["B0005"][0, 0]
print("\nBattery fields:", battery.dtype.names)

# Extract the cycle records
cycles = battery["cycle"].flatten()
print("Total operations:", len(cycles))

print("\nFirst 10 operations:")
for i, cycle in enumerate(cycles[:10], start=1):
    operation = str(cycle["type"][0])
    print(f"{i}. {operation}")

print("\nFirst discharge record:")
for cycle in cycles:
    if str(cycle["type"][0]) == "discharge":
        record = cycle["data"][0, 0]
        print("Available measurements:", record.dtype.names)
        print("Capacity:", record["Capacity"].flatten()[0])
        break
