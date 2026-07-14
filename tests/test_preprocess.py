from src.preprocess import load_data


def test_load_data():
    X, y = load_data("data/telemetry.csv")

    assert X.shape == (20, 5)
    assert y.shape == (20,)
