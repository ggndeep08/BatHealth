
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

model_path = BASE_DIR / "models" / "final_rul_model.joblib"

saved_object = joblib.load(model_path)

print("Object type:", type(saved_object))

if isinstance(saved_object, dict):

    print("\nDictionary keys:")

    for key, value in saved_object.items():

        print(f"\nKey: {key}")
        print("Type:", type(value))

        if hasattr(value, "predict"):
            print("This object supports predict().")

else:

    print("Supports predict:", hasattr(saved_object, "predict"))
