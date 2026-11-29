"""Explore - Inspect a minute: how confident the model is, and why."""
from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import common as c

ctx = c.context()
t, proba = ctx["test"], ctx["proba"]

c.page_header("Inspect a minute",
              "Pick any minute of the test week and see the model's confidence",
              eyebrow="Explore · Single prediction")

with st.container(border=True, key="glass_pick"):
    a, b = st.columns([1, 2])
    scen = a.selectbox("Scenario", ctx["order"],
                       index=ctx["order"].index("Damper stuck at 10%")
                       if "Damper stuck at 10%" in ctx["order"] else 0)
    rows = t[t["scenario_name"] == scen]
    t0, t1 = (rows["Datetime"].min().to_pydatetime(),
              rows["Datetime"].max().to_pydatetime())
    when = b.slider("Minute", min_value=t0, max_value=t1,
                    value=t0 + timedelta(hours=14),
                    step=timedelta(minutes=1), format="MMM DD HH:mm")

hit = rows[rows["Datetime"] == pd.Timestamp(when)]
if hit.empty:
    st.info("No data for that minute.")
    st.stop()
i = hit.index[0]
row, probs = t.loc[i], proba.loc[i]

m = st.columns(3, border=True)
m[0].metric("True class", c.CLASS_NAME[row["label"]])
m[1].metric("Predicted", c.CLASS_NAME[row["pred"]])
m[2].metric("Result", "Correct" if row["correct"] else "Wrong",
            help=f"The model was {probs.max():.0%} sure of its answer.")

left, right = st.columns([2, 3])
with left:
    st.subheader("Confidence")
    fig = go.Figure(go.Bar(
        x=[probs[k] for k in c.CLASSES], y=[c.CLASS_NAME[k] for k in c.CLASSES],
        orientation="h", text=[f"{probs[k]:.0%}" for k in c.CLASSES],
        textposition="outside",
        marker=dict(color=[c.CLASS_COLOR[k] for k in c.CLASSES], cornerradius=4),
        hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_layout(xaxis=dict(range=[0, 1.15], tickformat=".0%"),
                      yaxis=dict(autorange="reversed"))
    st.plotly_chart(c.style(fig, 230), width="stretch")
    st.caption({
        "random_forest": "Random Forest: the average of what its trees say for "
                         "this minute.",
        "decision_tree": "Decision Tree: the class mix of the training minutes in "
                         "the leaf this minute ends up in.",
        "gradient_boosting": "Gradient Boosting: the trees' summed scores, turned "
                             "into probabilities.",
        "logistic_regression": "Logistic Regression: each class's weighted sum of "
                               "the features, turned into probabilities.",
    }.get(ctx["key"], ""))
with right:
    st.subheader("Top features vs. normal")
    imp = c.importance(ctx)
    normal = t[t["label"] == "fault_free"]
    top = imp.head(8).index
    st.dataframe(pd.DataFrame({
        "Feature": top,
        "This minute": [row[f] for f in top],
        "Normal (median)": [normal[f].median() for f in top],
        "Normal range (25-75 %)": [f"{normal[f].quantile(.25):.3f} to "
                                   f"{normal[f].quantile(.75):.3f}" for f in top],
    }), hide_index=True, width="stretch",
        column_config={k: st.column_config.NumberColumn(format="%.3f")
                       for k in ["This minute", "Normal (median)"]})
    st.caption("If a value is far outside the normal range, the model has a clear "
               "clue. If every value looks normal, the fault is hard to see.")
