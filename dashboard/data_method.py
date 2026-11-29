"""Page 2 - Data & method: where the data comes from, features, split, tuning."""

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import common as c

ctx = c.context()

c.page_header("Data & method", "From raw sensor files to a tested model, in five steps",
              eyebrow="02 · Pipeline")

st.graphviz_chart("""
digraph {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#EEE0FA", color="#DCC8EC",
        fontname="Helvetica", fontsize=12, margin="0.22,0.12", fontcolor="#4C114B"];
  edge [color="#8E4A8C", penwidth=1.4, arrowsize=0.8];
  raw   [label="1. Raw data\\nLBNL simulated AHU\\n9 scenario files"];
  may   [label="2. Keep May 2018\\n1 row per minute\\n401,760 rows"];
  feat  [label="3. Features\\n30 per minute"];
  split [label="4. Split by time\\ntrain / gap / test"];
  tune  [label="5. Tune & choose model\\ngrouped CV on train"];
  test  [label="Final test\\nused once", fillcolor="#4C114B", color="#4C114B",
         fontcolor="#EEE0FA"];
  raw -> may -> feat -> split -> tune -> test;
}
""", width="stretch")

# ---- 1-2: scenarios -----------------------------------------------------------
st.subheader("The data: 9 scenarios, each a full month")
left, right = st.columns([3, 2])
with left:
    st.dataframe(ctx["scenarios"], hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="%d")
                                for k in ["Train minutes", "Test minutes"]})
with right:
    st.markdown(
        "The LBNL dataset simulates the **same building, same weather**, once "
        "healthy and once for each fault. So every minute of May appears 9 times, "
        "once per scenario.\n\n"
        "The 4 damper levels and 4 bias levels are merged into one class each. "
        "That leaves **4× more fault minutes than fault-free minutes**, so the "
        "models use `class_weight=\"balanced\"` and are scored with **macro-F1**.")

# ---- 3: features --------------------------------------------------------------
st.subheader("The features: what the model looks at")
st.dataframe(pd.DataFrame([
    ["Raw signal", 7, "OA_TEMP, MA_TEMP, RA_TEMP, SA_TEMP, OA_DMPR, OA_DMPR_DM, SYS_CTL",
     "What the sensors read, plus whether the building is occupied."],
    ["Residual", 1, "damper_resid = damper position - command",
     "≈ 0 when the damper obeys. Not 0 when it is stuck."],
    ["Residual", 1, "ma_resid = mixed-air temp - expected mixed-air temp",
     "Expected from the damper position. Large when the air mix is wrong."],
    ["Residual", 1, "sa_resid = supply-air temp - setpoint",
     "Moves when the supply-air reading is biased."],
    ["Rolling statistic", 20, "mean & std over 15 and 60 min of the 3 residuals, "
     "MA_TEMP and OA_DMPR",
     "Smooth out noise and catch offsets that persist, not one-minute spikes."],
], columns=["Group", "Count", "Features", "Why it helps"]),
    hide_index=True, width="stretch")
st.caption("30 features in total. Residuals are the key idea: compare what a signal "
           "**is** with what it **should be**. A fault shows up as a gap between "
           "the two.")

# ---- 4: split ------------------------------------------------------------------
st.subheader("The split: by time, never shuffled")
spans = pd.DataFrame([
    dict(Part="Train", Start="2018-05-01", End="2018-05-24", Note="May 1-23"),
    dict(Part="Gap", Start="2018-05-24", End="2018-05-25", Note="May 24 (dropped)"),
    dict(Part="Test", Start="2018-05-25", End="2018-06-01", Note="May 25-31"),
])
fig = px.timeline(spans, x_start="Start", x_end="End", y=["May 2018"] * 3, color="Part",
                  text="Note", color_discrete_map={"Train": "#8E4A8C", "Gap": "#EEE0FA",
                                                   "Test": "#4C114B"})
fig.update_traces(textposition="inside", insidetextanchor="middle",
                  textfont=dict(size=14), hovertemplate="%{text}<extra></extra>")
fig.for_each_trace(lambda tr: tr.update(texttemplate=" ") if tr.name == "Gap" else None)
fig.update_layout(showlegend=False, yaxis_title=None, bargap=0.2)
fig.update_xaxes(range=["2018-05-01", "2018-06-01"], dtick=7 * 24 * 3600 * 1000,
                 tick0="2018-05-01", tickformat="%b %d")
st.plotly_chart(c.style(fig, 140), width="stretch")
st.markdown(
    "Minutes next to each other are almost identical. A random shuffle would put "
    "neighbours in both train and test, and the score would look better than it "
    "really is. So the **last week is the test set**, and the **day before it "
    "(May 24, the thin light gap) is dropped**. That way the 60-minute rolling "
    "windows never reach across the boundary.")

# ---- 5: tuning ------------------------------------------------------------------
st.subheader("Choosing the model: grouped cross-validation on the training weeks only")
st.markdown(
    "- The training weeks are cut into **5 time blocks** (~5 days each). Each fold "
    "holds out whole blocks, again so neighbouring minutes never leak.\n"
    "- Every model is tuned with a grid search using the **same folds**, so the "
    "scores below can be compared directly.\n"
    "- The model with the highest CV macro-F1 is the pick. Each model is then "
    "retrained on all training data, and **only then** is it run on the test week.")
cv = c.compare_models()[["Model", "CV macro-F1", "Best settings"]]
cv.insert(1, "How it works",
          [c.MODEL_ABOUT.get(s, "") for s in c.available_models()])
st.dataframe(cv, hide_index=True, width="stretch",
             column_config={"CV macro-F1": st.column_config.ProgressColumn(
                 "CV macro-F1", format="%.3f", min_value=0, max_value=1),
                 "How it works": st.column_config.TextColumn(width="large")})
st.caption("Sorted by CV score. The top row is the model the dashboard opens with.")
