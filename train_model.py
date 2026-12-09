from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "agro_data.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "yield_model.pkl"


def train_model():
    data = pd.read_csv(DATA_PATH)
    features = ["rainfall", "temperature", "fertilizer", "soil_quality"]
    target = "yield"
    model = LinearRegression()
    model.fit(data[features], data[target])
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model


if __name__ == "__main__":
    train_model()
    print(f"Model saved to {MODEL_PATH}")
