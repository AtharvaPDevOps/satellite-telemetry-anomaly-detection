import pandas as pd

EXPECTED_COLUMNS = [
    "battery_voltage",
    "temperature",
    "solar_current",
    "cpu_load",
    "altitude",
    "status",
]


def load_data(file_path):
    df = pd.read_csv(file_path)

    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError("Dataset columns are invalid.")

    if df.isnull().values.any():
        raise ValueError("Dataset contains missing values.")

    if not set(df["status"]).issubset({"Normal", "Anomaly"}):
        raise ValueError("Dataset contains invalid status labels.")

    X = df.drop(columns=["status"])
    y = df["status"]

    return X, y
