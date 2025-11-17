###############################################
# app.py — Long-Range Goals Analytics Dashboard
# How to run:
#   cd streamlit_app
#   streamlit run app.py
#
# Required packages (install via requirements.txt):
#   streamlit
#   pandas
#   numpy
#   scikit-learn
#   plotly
###############################################

import pathlib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------------
# Streamlit Page Config
# --------------------------------------------------------

st.set_page_config(
    page_title="Long-Range Goals Dashboard",
    layout="wide",
)

DATA_PATH = (
    pathlib.Path(__file__).parents[1]
    / "data"
    / "raw"
    / "europe_top5_longrange_2500_with_coords.csv"
)


# --------------------------------------------------------
# Load Data
# --------------------------------------------------------

@st.cache_data
def load_data(path: pathlib.Path):
    df = pd.read_csv(path)

    df["season"] = df["season"].astype(int)
    df["is_long_range"] = df["is_long_range"].astype(int)
    df["is_goal"] = df["is_goal"].astype(int)
    df["pressure_level"] = df["pressure_level"].astype(int)

    return df


df = load_data(DATA_PATH)

st.sidebar.title("Long-Range Goals Dashboard")
st.sidebar.markdown(
    "A data-driven study on the decline of long-range goals in Europe’s Top 5 leagues."
)


# --------------------------------------------------------
# Sidebar Filters
# --------------------------------------------------------

seasons = sorted(df["season"].unique())
leagues = sorted(df["league"].unique())

season_range = st.sidebar.slider(
    "Season range",
    min_value=int(min(seasons)),
    max_value=int(max(seasons)),
    value=(int(min(seasons)), int(max(seasons))),
    step=1,
)

league_filter = st.sidebar.multiselect(
    "Leagues",
    options=leagues,
    default=leagues,
    key="sidebar_league_filter",          # ← UNIQUE KEY
)

shot_type_filter = st.sidebar.radio(
    "Shot type",
    ["All shots", "Long-range only", "Non long-range"],
)


mask = (
    (df["season"] >= season_range[0])
    & (df["season"] <= season_range[1])
    & (df["league"].isin(league_filter))
)

df_filtered = df[mask].copy()

if shot_type_filter == "Long-range only":
    df_filtered = df_filtered[df_filtered["is_long_range"] == 1]
elif shot_type_filter == "Non long-range":
    df_filtered = df_filtered[df_filtered["is_long_range"] == 0]


# --------------------------------------------------------
# Helper Functions
# --------------------------------------------------------

def compute_overview_metrics(data: pd.DataFrame):
    total = len(data)
    long_shots = data["is_long_range"].sum()
    goals = data["is_goal"].sum()
    long_goals = data[(data["is_goal"] == 1) & (data["is_long_range"] == 1)].shape[0]

    return {
        "total_shots": total,
        "long_shots": long_shots,
        "pct_long_shots": round((long_shots / total * 100) if total > 0 else 0, 2),
        "total_goals": goals,
        "long_goals": long_goals,
        "overall_goal_rate": round((goals / total * 100) if total > 0 else 0, 2),
        "long_goal_rate": round((long_goals / long_shots * 100) if long_shots > 0 else 0, 2),
    }


def make_pitch_scatter(data, color_by="is_long_range"):
    if data.empty:
        return None

    fig = px.scatter(
        data,
        x="shot_x",
        y="shot_y",
        color=color_by,
        hover_data=["league", "season", "team", "shot_distance", "shot_angle", "is_goal"],
        range_x=[0, 105],
        range_y=[0, 68],
        height=500,
    )
    fig.update_layout(
        title="Shot Location Scatter (Pitch View)",
        xaxis_title="Pitch Length (m)",
        yaxis_title="Pitch Width (m)",
        yaxis_scaleanchor="x",
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def make_pitch_heatmap(data):
    if data.empty:
        return None

    fig = px.density_heatmap(
        data,
        x="shot_x",
        y="shot_y",
        nbinsx=30,
        nbinsy=20,
        color_continuous_scale="Viridis",
        height=500,
    )
    fig.update_layout(
        title="Shot Density Heatmap (Pitch View)",
        xaxis_title="Pitch Length (m)",
        yaxis_title="Pitch Width (m)",
        yaxis_scaleanchor="x",
    )
    fig.update_yaxes(autorange="reversed")
    return fig


# --------------------------------------------------------
# Machine Learning Model
# --------------------------------------------------------

@st.cache_resource
def train_ml_model(df_all: pd.DataFrame):
    data = df_all[df_all["is_long_range"] == 1].copy()
    if data.empty or data["is_goal"].nunique() < 2:
        return None, None, None, None

    num_cols = ["shot_distance", "shot_angle", "shot_x", "shot_y", "pressure_level"]
    cat_cols = ["league", "body_part", "gk_position",
                "defensive_pressure", "formation", "match_state"]

    for col in cat_cols:
        data[col] = data[col].astype("category").cat.codes

    feature_cols = num_cols + cat_cols
    X = data[feature_cols]
    y = data["is_goal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=200, random_state=42, n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    try:
        auc = roc_auc_score(y_test, y_prob)
    except ValueError:
        auc = np.nan

    return model, scaler, feature_cols, {"accuracy": accuracy, "auc": auc}


# --------------------------------------------------------
# Layout: Tabs
# --------------------------------------------------------

st.title("A Data-driven Study on the Decline of Long-Range Goals")

tab_overview, tab_tactical, tab_ml, tab_compare = st.tabs(
    ["📈 Overview", "🎯 Tactical Maps", "🤖 ML Insights", "⚖️ Era Comparison"]
)


# --------------------------------------------------------
# TAB 1 — OVERVIEW
# --------------------------------------------------------

with tab_overview:
    st.subheader("Global Overview")

    metrics = compute_overview_metrics(df_filtered)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Shots", metrics["total_shots"])
    col2.metric("Long-Range Shots", metrics["long_shots"],
                f"{metrics['pct_long_shots']}%")
    col3.metric("Total Goals", metrics["total_goals"],
                f"{metrics['overall_goal_rate']}%")
    col4.metric("Long-Range Goals", metrics["long_goals"],
                f"{metrics['long_goal_rate']}%")

    st.markdown("---")

    st.subheader("Trend of Long-Range Shots & Goals")

    season_group = df.groupby("season").agg(
        total_shots=("shot_id", "count"),
        long_shots=("is_long_range", "sum"),
        total_goals=("is_goal", "sum"),
        long_goals=("is_goal",
                    lambda x: ((df.loc[x.index, "is_long_range"] == 1)
                               & (x == 1)).sum()),
    )

    season_group["share_long_shots"] = (
        season_group["long_shots"] / season_group["total_shots"]
    )
    season_group["share_long_goals"] = (
        season_group["long_goals"] / season_group["total_goals"].replace(0, np.nan)
    )

    season_group = season_group.reset_index()

    fig_trend = px.line(
        season_group,
        x="season",
        y=["share_long_shots", "share_long_goals"],
        markers=True,
        labels={"value": "Share", "variable": "Metric"},
        title="Share of Long-Range Shots and Goals (Season Trend)",
    )

    st.plotly_chart(fig_trend, use_container_width=True)


# --------------------------------------------------------
# TAB 2 — TACTICAL MAPS
# --------------------------------------------------------

with tab_tactical:
    st.subheader("Tactical Shot Maps")

    col_left, col_right = st.columns([2, 1])

    with col_right:
        league_tac = st.multiselect(
            "Leagues",
            leagues,
            default=leagues,
            key="tactical_league_filter",      # ← UNIQUE KEY
        )
        season_tac = st.slider(
            "Season Range",
            min_value=int(min(seasons)),
            max_value=int(max(seasons)),
            value=(int(min(seasons)), int(max(seasons))),
        )
        only_goals = st.checkbox("Goals Only")
        long_only = st.checkbox("Long-Range Only")
        plot_type = st.radio("Plot Type", ["Heatmap", "Scatter"])

    tac_mask = (
        (df["season"] >= season_tac[0])
        & (df["season"] <= season_tac[1])
        & (df["league"].isin(league_tac))
    )
    df_tac = df[tac_mask].copy()

    if long_only:
        df_tac = df_tac[df_tac["is_long_range"] == 1]
    if only_goals:
        df_tac = df_tac[df_tac["is_goal"] == 1]

    with col_left:
        if plot_type == "Heatmap":
            fig = make_pitch_heatmap(df_tac)
        else:
            color_by = st.selectbox(
                "Colour by",
                ["is_goal", "is_long_range", "league",
                 "defensive_pressure", "gk_position"],
                index=0,
            )
            fig = make_pitch_scatter(df_tac, color_by)

        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data for selected filters.")


# --------------------------------------------------------
# TAB 3 — MACHINE LEARNING
# --------------------------------------------------------

with tab_ml:
    st.subheader("ML: Predicting Long-Range Goal Probability")

    with st.spinner("Training model..."):
        model, scaler, feature_cols, metrics_ml = train_ml_model(df)

    if model is None:
        st.error("Not enough variation to train model.")
    else:
        col1, col2 = st.columns(2)
        col1.metric("Accuracy", f"{metrics_ml['accuracy']*100:.2f}%")
        col2.metric("ROC-AUC", f"{metrics_ml['auc']:.3f}"
                    if not np.isnan(metrics_ml["auc"]) else "N/A")

        importances = model.feature_importances_
        fi_df = pd.DataFrame(
            {"feature": feature_cols, "importance": importances}
        ).sort_values("importance", ascending=False)

        st.markdown("### Feature Importance")
        st.plotly_chart(
            px.bar(fi_df, x="importance", y="feature",
                   orientation="h", height=400),
            use_container_width=True,
        )

        st.markdown("### What-if Scenario")

        with st.form("predict_form"):
            colA, colB, colC = st.columns(3)

            with colA:
                dist_in = st.slider("Distance (m)", 5.0, 40.0, 26.0)
                angle_in = st.slider("Angle (°)", 5.0, 35.0, 18.0)
                press_in = st.slider("Pressure (1-5)", 1, 5, 3)

            with colB:
                league_in = st.selectbox("League", df["league"].unique())
                body_in = st.selectbox("Body Part", df["body_part"].unique())
                gk_in = st.selectbox("GK Position", df["gk_position"].unique())

            with colC:
                defpress_in = st.selectbox(
                    "Defensive Pressure", df["defensive_pressure"].unique())
                form_in = st.selectbox("Formation", df["formation"].unique())
                state_in = st.selectbox("Match State", df["match_state"].unique())

            # Approximate shot position
            shot_x_sim = 105 - dist_in
            shot_y_sim = 34

            submitted = st.form_submit_button("Predict")

        if submitted:
            row = pd.DataFrame([{
                "shot_distance": dist_in,
                "shot_angle": angle_in,
                "shot_x": shot_x_sim,
                "shot_y": shot_y_sim,
                "pressure_level": press_in,
                "league": league_in,
                "body_part": body_in,
                "gk_position": gk_in,
                "defensive_pressure": defpress_in,
                "formation": form_in,
                "match_state": state_in,
            }])

            # encode
            for col in ["league", "body_part", "gk_position",
                        "defensive_pressure", "formation", "match_state"]:
                cats = df[col].astype("category").cat.categories
                row[col] = pd.Categorical(row[col], categories=cats).codes

            Xnew = scaler.transform(row[feature_cols])
            prob = model.predict_proba(Xnew)[0][1]

            st.success(
                f"Estimated probability of scoring: **{prob*100:.2f}%**"
            )


# --------------------------------------------------------
# TAB 4 — ERA COMPARISON
# --------------------------------------------------------

with tab_compare:
    st.subheader("Era Comparison")

    min_s, max_s = int(df["season"].min()), int(df["season"].max())

    era1 = st.slider("Era 1", min_s, max_s, (min_s, (min_s + max_s)//2))
    era2 = st.slider("Era 2", min_s, max_s,
                     ((min_s + max_s)//2 + 1, max_s))

    def summarize(data, era):
        d = data[(data["season"] >= era[0]) &
                 (data["season"] <= era[1])]
        if d.empty:
            return None

        return pd.Series({
            "shots": len(d),
            "long_shots": d["is_long_range"].sum(),
            "share_long": d["is_long_range"].mean(),
            "avg_distance": d["shot_distance"].mean(),
            "avg_pressure": d["pressure_level"].mean(),
            "goal_rate": d["is_goal"].mean()
        })

    era1_sum = summarize(df, era1)
    era2_sum = summarize(df, era2)

    if era1_sum is None or era2_sum is None:
        st.warning("No data available for these eras.")
    else:
        comp = pd.DataFrame({
            "metric": ["shots", "long_shots", "share_long",
                       "avg_distance", "avg_pressure", "goal_rate"],
            "Era 1": era1_sum.values,
            "Era 2": era2_sum.values,
        })

        st.dataframe(comp, use_container_width=True)
        st.plotly_chart(
            px.bar(comp, x="metric", y=["Era 1", "Era 2"],
                   barmode="group", height=450),
            use_container_width=True,
        )

