"""Streamlit explorer: how much does the League One table after N games tell you?

Run from the repo root after ./run_pipeline.sh:   streamlit run app/streamlit_app.py
"""
import pathlib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = PROC / "results"
NAMES = {"pos": "League position", "ppg": "Points per game", "gdpg": "Goal difference per game",
         "shot_share": "Shot share", "sot_share": "Shots-on-target share", "combined": "Combined (PPG + GD + SoT share)"}

st.set_page_config(page_title="League One early form", layout="wide")
st.title("How much does the League One table after N games tell you?")
st.caption("League One 2005-06 to 2025-26 from Football-Data.co.uk, official final tables from Wikipedia. "
           "By Anthony Adusei-Poku (@anthony07-max).")


@st.cache_data
def load():
    snaps = pd.read_csv(PROC / "snapshots.csv")
    return (snaps[snaps.code != 2627], pd.read_csv(RES / "outcomes_by_exact_position.csv"),
            pd.read_csv(RES / "predictor_comparison.csv"), pd.read_csv(RES / "orient_seasons.csv"),
            pd.read_csv(RES / "current_season_projection.csv"))


hist, exact, comp, orient, cur = load()
tab1, tab2, tab3, tab4 = st.tabs(["What happens next?", "Which metric?", "Leyton Orient", "2026-27 projection"])

with tab1:
    c1, c2 = st.columns(2)
    n = c1.select_slider("Games played", [5, 10, 15, 20], value=10)
    pos = c2.slider("League position after N games", 1, 24, 12)
    row = exact[(exact.n == n) & (exact.pos == pos)].iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("Finished top 6", f"{row.top6:.0%}")
    b.metric("Promoted", f"{row.promoted:.0%}")
    c.metric("Relegated", f"{row.relegated:.0%}")
    d.metric("Team-seasons in sample", int(row.teams))
    g = hist[hist.n == n]
    fig = px.scatter(g, x="pos", y="official_pos", hover_data=["season", "team", "pts", "final_pts"],
                     labels={"pos": f"Position after {n} games", "official_pos": "Official final position"},
                     opacity=.5)
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    comp["metric"] = comp.predictor.map(NAMES)
    st.write("Out-of-sample R² for points per game over the rest of the season (each season predicted by a model "
             "fitted on the other 20).")
    st.plotly_chart(px.bar(comp, x="n", y="r2_rest_ppg", color="metric", barmode="group",
                           labels={"n": "Games played", "r2_rest_ppg": "R²"}), use_container_width=True)
    st.dataframe(comp.drop(columns="predictor").round(3), use_container_width=True)

with tab3:
    st.write("Orient's League One seasons: position after 5/10/15/20 games, the projection made at each point "
             "(model fitted without that season) and what actually happened.")
    st.dataframe(orient, use_container_width=True)

with tab4:
    st.write("Projected final points from the table alone (points banked + predicted rest-of-season PPG). "
             "This ignores squad, injuries and fixtures, so treat it as a base rate, not a forecast.")
    st.dataframe(cur.round(2), use_container_width=True)
    fig = px.bar(cur, x="team", y=["p_top6", "p_bottom4"], barmode="group",
                 labels={"value": "Probability", "team": ""})
    st.plotly_chart(fig, use_container_width=True)
