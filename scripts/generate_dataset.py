############################################################
# generate_dataset.py — Create synthetic football shot data
############################################################

import numpy as np
import pandas as pd
import pathlib


def generate_dataset(n=2500, seed=42):
    np.random.seed(seed)

    leagues = ["Premier League", "La Liga", "Serie A", "Bundesliga", "Ligue 1"]
    teams = ["Team A", "Team B", "Team C", "Team D"]
    players = [f"Player {i}" for i in range(1, 21)]
    formations = ["4-3-3", "4-4-2", "4-2-3-1", "3-5-2"]
    match_states = ["Winning", "Drawing", "Losing"]
    gk_positions = ["On Line", "6-yard Box", "Penalty Spot", "Sweeper"]
    def_pressure = ["Low", "Medium", "High"]
    body_parts = ["Foot", "Head", "Other"]

    data = {
        "shot_id": np.arange(1, n + 1),
        "season": np.random.randint(2008, 2025, n),
        "league": np.random.choice(leagues, n),
        "minute": np.random.randint(1, 91, n),
        "team": np.random.choice(teams, n),
        "player": np.random.choice(players, n),
        "shot_distance": np.round(np.random.normal(25, 8, n), 1),
        "shot_angle": np.round(np.random.uniform(5, 35, n), 1),
        "body_part": np.random.choice(body_parts, n),
        "pressure_level": np.random.randint(1, 6, n),
        "is_goal": np.random.binomial(1, 0.08, n),
        "formation": np.random.choice(formations, n),
        "match_state": np.random.choice(match_states, n),
        "gk_position": np.random.choice(gk_positions, n),
        "defensive_pressure": np.random.choice(def_pressure, n),
    }

    df = pd.DataFrame(data)

    # Long-range definition: > 23m
    df["is_long_range"] = (df["shot_distance"] > 23).astype(int)

    # Shot coordinates (goal = 105, 34)
    df["shot_x"] = 105 - df["shot_distance"]
    df["shot_y"] = np.random.uniform(10, 58, n)

    # Synthetic xG
    df["xg"] = np.where(df["is_long_range"] == 1,
                        np.random.uniform(0.01, 0.05, n),
                        np.random.uniform(0.05, 0.20, n)).round(3)

    return df


if __name__ == "__main__":
    df = generate_dataset(2500)
    output_path = pathlib.Path(__file__).parents[1] / "data" / "raw" / "europe_top5_longrange_2500_with_coords.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved dataset to {output_path}")
