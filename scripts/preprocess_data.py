#######################################################
# preprocess_data.py — Clean & prepare data for ML use
#######################################################

import pandas as pd
import pathlib


RAW_DATA = pathlib.Path(__file__).parents[1] / "data" / "raw" / "europe_top5_longrange_2500_with_coords.csv"
PROCESSED_DATA = pathlib.Path(__file__).parents[1] / "data" / "processed" / "cleaned_data.csv"


def preprocess(df: pd.DataFrame):
    # Remove duplicates
    df = df.drop_duplicates()

    # Drop rows with missing essential values
    df = df.dropna(subset=["shot_distance", "shot_angle", "is_goal"])

    # Enforce correct data types
    df["season"] = df["season"].astype(int)
    df["is_goal"] = df["is_goal"].astype(int)
    df["is_long_range"] = df["is_long_range"].astype(int)

    return df


if __name__ == "__main__":
    df_raw = pd.read_csv(RAW_DATA)
    df_clean = preprocess(df_raw)
    df_clean.to_csv(PROCESSED_DATA, index=False)
    print(f"Saved cleaned dataset → {PROCESSED_DATA}")
