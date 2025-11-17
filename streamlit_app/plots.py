######################################################
# plots.py — All reusable shot map & visualization code
######################################################

import plotly.express as px
import pandas as pd


def pitch_scatter(df: pd.DataFrame, color_by="is_long_range"):
    """Scatter plot for shot locations on a 105x68 pitch."""
    if df.empty:
        return None

    fig = px.scatter(
        df,
        x="shot_x",
        y="shot_y",
        color=color_by,
        hover_data=["season", "league", "team", "shot_distance", "is_goal"],
        range_x=[0, 105],
        range_y=[0, 68],
        height=500,
    )

    fig.update_layout(
        title="Shot Locations (Scatter)",
        xaxis_title="Pitch Length (m)",
        yaxis_title="Pitch Width (m)",
        yaxis_scaleanchor="x",
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def pitch_heatmap(df: pd.DataFrame):
    """2D heatmap for shot density."""
    if df.empty:
        return None

    fig = px.density_heatmap(
        df,
        x="shot_x",
        y="shot_y",
        nbinsx=30,
        nbinsy=20,
        color_continuous_scale="Turbo",
        range_x=[0, 105],
        range_y=[0, 68],
        height=500,
    )

    fig.update_layout(
        title="Shot Density Heatmap",
        xaxis_title="Pitch Length (m)",
        yaxis_title="Pitch Width (m)",
        yaxis_scaleanchor="x",
    )
    fig.update_yaxes(autorange="reversed")
    return fig
