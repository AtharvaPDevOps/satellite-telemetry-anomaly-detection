from joblib import load
import pandas as pd


def test_prediction():
    model = load("model.pkl")

    sample = pd.DataFrame([
        {
            "battery_voltage": 20.2,
            "temperature": 72,
            "solar_current": 0.3,
            "cpu_load": 98,
            "altitude": 520,
        }
    ])

    prediction = model.predict(sample)

    assert prediction[0] == "Anomaly"
