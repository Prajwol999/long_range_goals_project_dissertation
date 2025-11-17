########################################################
# train_model.py — Train a RandomForest long-shot model
########################################################

import pandas as pd
import pathlib
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


DATA_PATH = pathlib.Path(__file__).parents[1] / "data" / "processed" / "cleaned_data.csv"
MODEL_PATH = pathlib.Path(__file__).parents[1] / "models" / "longrange_model.pkl"
SCALER_PATH = pathlib.Path(__file__).parents[1] / "models" / "scaler.pkl"


def train_model(df: pd.DataFrame):
    long_df = df[df["is_long_range"] == 1].copy()

    num_cols = ["shot_distance", "shot_angle", "shot_x", "shot_y", "pressure_level"]
    cat_cols = ["league", "body_part", "gk_position", "defensive_pressure", "formation", "match_state"]

    for col in cat_cols:
        long_df[col] = long_df[col].astype("category").cat.codes

    X = long_df[num_cols + cat_cols]
    y = long_df["is_goal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = RandomForestClassifier(
        n_estimators=250,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train_scaled, y_train)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    print("Model saved:")
    print(f" → {MODEL_PATH}")
    print(f" → {SCALER_PATH}")


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    train_model(df)
