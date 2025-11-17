###############################################
# utils.py — Helper functions for Streamlit app
###############################################

import pandas as pd
import pathlib


def load_csv(path: pathlib.Path) -> pd.DataFrame:
    """Load CSV and apply basic type conversions."""
    df = pd.read_csv(path)

    int_cols = ["season", "pressure_level", "is_goal", "is_long_range"]
    for col in int_cols:
        if col in df.columns:
            df[col] = df[col].astype(int)

    return df


def summarize_era(df: pd.DataFrame, era_range: tuple):
    """Return clean summary for era comparison."""
    d = df[(df["season"] >= era_range[0]) & (df["season"] <= era_range[1])]
    if d.empty:
        return None

    return pd.Series({
        "shots": len(d),
        "long_shots": d["is_long_range"].sum(),
        "share_long_shots": d["is_long_range"].mean(),
        "avg_distance": d["shot_distance"].mean(),
        "avg_pressure": d["pressure_level"].mean(),
        "goal_rate": d["is_goal"].mean(),
    })
