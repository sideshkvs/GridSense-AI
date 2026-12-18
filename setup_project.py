
import os
import sys
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

REQUIRED_FILES = [
    "data/cleaned_electricity.csv",
    "data/predictions.csv",
    "data/anomaly_results.csv",
    "models/demand_forecast.pkl",
    "models/features.pkl",
    "models/anomaly_model.pkl",
    "models/anomaly_features.pkl"
]


def setup_project():

    if all(
        (BASE_DIR / file).is_file()
        for file in REQUIRED_FILES
    ):
        print("GridSense AI is ready!")
        return

    print("Preparing GridSense AI...")

    (BASE_DIR / "data").mkdir(exist_ok=True)
    (BASE_DIR / "models").mkdir(exist_ok=True)

    scripts = [
        "src/data_collection.py",
        "src/preprocessing.py",
        "src/forecasting.py",
        "src/anomaly_detection.py"
    ]

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    for script in scripts:

        print(f"Running {script}...")

        subprocess.run(
            [sys.executable, str(BASE_DIR / script)],
            cwd=BASE_DIR,
            env=env,
            check=True
        )

    print("GridSense AI setup completed!")


if __name__ == "__main__":
    setup_project()
