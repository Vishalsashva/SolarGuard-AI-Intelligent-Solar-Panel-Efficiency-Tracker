"""
model.py - SolarGuard AI Machine Learning Model
Trains a Random Forest Regressor to predict solar panel efficiency.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
import os

def train_model():
    """Load dataset, train the model, and save it to disk."""
    # ── Load Dataset ──────────────────────────────────────────────
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path  = os.path.join(base_dir, "dataset.csv")
    df = pd.read_csv(csv_path)

    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(df.head())

    # ── Features & Target ─────────────────────────────────────────
    features = ["temperature", "irradiance", "humidity"]
    target   = "efficiency"

    X = df[features].values
    y = df[target].values

    # ── Train / Test Split ────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ── Scaling ───────────────────────────────────────────────────
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # ── Model ─────────────────────────────────────────────────────
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # ── Evaluation ────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    mae    = mean_absolute_error(y_test, y_pred)
    r2     = r2_score(y_test, y_pred)
    print(f"\nModel Performance → MAE: {mae:.4f} | R²: {r2:.4f}")

    # ── Persist ───────────────────────────────────────────────────
    model_path  = os.path.join(base_dir, "model.pkl")
    scaler_path = os.path.join(base_dir, "scaler.pkl")

    with open(model_path,  "wb") as f:
        pickle.dump(model,  f)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    print(f"\nModel  saved → {model_path}")
    print(f"Scaler saved → {scaler_path}")
    return model, scaler


def load_model():
    """Load a previously trained model and scaler from disk."""
    base_dir    = os.path.dirname(os.path.abspath(__file__))
    model_path  = os.path.join(base_dir, "model.pkl")
    scaler_path = os.path.join(base_dir, "scaler.pkl")

    if not os.path.exists(model_path):
        print("No saved model found – training now …")
        return train_model()

    with open(model_path,  "rb") as f:
        model  = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    print("Model loaded from disk.")
    return model, scaler


def predict_efficiency(temperature: float, irradiance: float, humidity: float):
    """
    Return a dict with predicted efficiency, status, and suggestions.
    """
    model, scaler = load_model()

    features = np.array([[temperature, irradiance, humidity]])
    features  = scaler.transform(features)
    efficiency = float(model.predict(features)[0])
    efficiency = max(0.0, min(100.0, efficiency))   # clamp to [0, 100]

    # ── Ideal efficiency for these conditions ─────────────────────
    ideal_efficiency = min(100.0, 100.0 - max(0, temperature - 25) * 0.5)

    # ── Determine status & suggestion ─────────────────────────────
    drop = ideal_efficiency - efficiency

    if efficiency >= 95:
        status     = "Excellent"
        suggestion = "System operating at peak performance. Keep up the maintenance schedule."
        color      = "#22c55e"
    elif efficiency >= 85:
        status     = "Normal"
        suggestion = "Performance is within acceptable range. Monitor for gradual changes."
        color      = "#84cc16"
    elif efficiency >= 75:
        status     = "Slight Drop"
        suggestion = "Check for surface dust or minor shading. A gentle cleaning may help."
        color      = "#eab308"
    elif efficiency >= 60:
        status     = "Efficiency Drop Detected"
        suggestion = "Clean panels immediately. Inspect for shading objects or soiling."
        color      = "#f97316"
    else:
        status     = "Critical – Immediate Action"
        suggestion = "Serious issue detected. Check wiring, heavy shading, or panel damage."
        color      = "#ef4444"

    # Extra tips based on individual sensor readings
    tips = []
    if temperature > 45:
        tips.append("High temperature detected — consider improved ventilation.")
    if humidity > 65:
        tips.append("High humidity may cause condensation — inspect seals.")
    if irradiance < 700:
        tips.append("Low irradiance — check for clouds, shading, or panel orientation.")

    return {
        "efficiency":       round(efficiency,       2),
        "ideal_efficiency": round(ideal_efficiency, 2),
        "status":           status,
        "suggestion":       suggestion,
        "color":            color,
        "tips":             tips,
        "drop":             round(drop, 2),
    }


# ── Run standalone to train & test ───────────────────────────────
if __name__ == "__main__":
    train_model()
    result = predict_efficiency(35, 900, 50)
    print("\nSample prediction:", result)
