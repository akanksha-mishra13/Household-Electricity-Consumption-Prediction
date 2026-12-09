
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "modeling_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"

def predict_next_hour():

    # Load data and trained model
    df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    model = joblib.load(MODEL_PATH)

    # Latest available feature row
    X = df.drop(columns=["target"])
    latest_features = X.iloc[[-1]]

    # Predict next hour
    prediction = model.predict(latest_features)[0]

    next_time = latest_features.index[-1] + pd.Timedelta(hours=1)

    return prediction, next_time


if __name__ == "__main__":

    prediction, next_time = predict_next_hour()

    print("\nNEXT HOUR ELECTRICITY PREDICTION")
    print("--------------------------------")
    print("Prediction time:", next_time)
    print(f"Predicted Global Active Power: {prediction:.3f} kW")
