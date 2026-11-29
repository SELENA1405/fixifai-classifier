"""Explore - Timeline: signals for one scenario, with true vs. predicted class."""
from datetime import timedelta

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard import common as c

ctx = c.context()
t = ctx["test"]
t0 = t["Datetime"].min().to_pydatetime()
t1 = t["Datetime"].max().to_pydatetime()
DAY = timedelta(days=1)

c.page_header("Timeline explorer",
              "Watch the signals the model reads, and see where it gets the class "
              "right or wrong", eyebrow="Explore · Time series")

PRESETS = {"Hard: damper stuck at 10%": "Damper stuck at 10%",
           "Easy: damper stuck at 100%": "Damper stuck at 100%",
           "Hard: fault-free": "Fault-free"}

# widget state (set before the widgets, so presets can move them)
st.session_state.setdefault("tl_preset", next(iter(PRESETS)))
st.session_state.setdefault("tl_scen", PRESETS[next(iter(PRESETS))])
st.session_state.setdefault("tl_window", (t0, t0 + DAY))
st.session_state.setdefault("tl_signals", ["damper_resid", "sa_resid", "MA_TEMP"])


def apply_preset():
    p = st.session_state.tl_preset
    if p:
        st.session_state.tl_scen = PRESETS[p]
        st.session_state.tl_window = (t0, t0 + DAY)


def clear_preset():
    st.session_state.tl_preset = None


def explain(scen):
    """What to notice in this scenario, measured over the whole test week."""
    d = t[t["scenario_name"] == scen]
    acc = d["correct"].mean()
    wrong = d.loc[~d["correct"], "pred"]
    text = f"Over the whole test week, **{acc:.0%}** of this scenario's minutes are correct"
    if len(wrong):
        top = wrong.value_counts(normalize=True)
        text += (f". When wrong, the model mostly says **{c.CLASS_NAME[top.index[0]]}** "
                 f"({top.iloc[0]:.0%} of mistakes)")
    text += "."
    if scen == "Damper stuck at 10%":
        same = d["damper_resid"].abs() < 0.01
        text += (" **Why it's hard:** while the building is occupied, the controller "
                 "usually asks for the 10 % minimum opening anyway. The stuck damper "
                 "then does exactly what it's told, so `damper_resid` = 0 and the "
                 f"fault can't be seen. In those minutes the model gets "
                 f"{d.loc[same, 'correct'].mean():.0%} right, against "
                 f"{d.loc[~same, 'correct'].mean():.0%} whenever the command differs "
                 "from 10 %.")
    elif scen == "Damper stuck at 100%":
        off = (d["damper_resid"].abs() >= 0.01).mean()
        text += (" **Why it's easy:** the damper is fully open while the controller "
                 f"almost never asks for that. `damper_resid` is clearly non-zero in "
                 f"{off:.0%} of minutes.")
    elif scen == "Fault-free":
        text += (" **Why it's hard:** a ±2 sensor bias is small enough to look like "
                 "normal variation, so the line between *Fault-free* and *Sensor "
                 "bias* is blurry.")
    return text


# ---- controls -------------------------------------------------------------------
st.segmented_control("Quick examples", list(PRESETS), key="tl_preset",
                     on_change=apply_preset)
with st.container(border=True, key="glass_controls"):
    a, b = st.columns([1, 2])
    scen = a.selectbox("Scenario", ctx["order"], key="tl_scen", on_change=clear_preset)
    window = b.slider("Time window", min_value=t0, max_value=t1, key="tl_window",
                      step=timedelta(hours=1), format="MMM DD HH:mm",
                      on_change=clear_preset)
    signals = st.multiselect("Signals to plot", list(c.SIGNAL_INFO), key="tl_signals",
                             help="damper_resid / ma_resid / sa_resid are the residual "
                                  "features. The rest are raw sensor signals.")

c.takeaway(explain(scen))

view = t[(t["scenario_name"] == scen) &
         (t["Datetime"] >= window[0]) & (t["Datetime"] <= window[1])]
if view.empty:
    st.info("No data in this window.")
    st.stop()

# ---- numbers for this window -------------------------------------------------------
m = st.columns(3, border=True)
m[0].metric("Correct in this window", f"{view['correct'].mean():.1%}")
m[1].metric("True class", c.CLASS_NAME[view["label"].iloc[0]])
top = view["pred"].value_counts(normalize=True)
m[2].metric("Most common prediction", f"{c.CLASS_NAME[top.index[0]]} ({top.iloc[0]:.0%})")

# ---- chart: one small panel per signal + class strips ------------------------------
n = len(signals)
fig = make_subplots(rows=n + 1, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                    row_heights=[1.0] * n + [0.4],
                    subplot_titles=[c.SIGNAL_INFO[s] for s in signals] + [""])
for i, s in enumerate(signals, start=1):
    fig.add_trace(go.Scatter(
        x=view["Datetime"], y=view[s], mode="lines", name=s,
        line=dict(color=c.INK, width=2),
        hovertemplate="%{x|%b %d %H:%M}<br>" + s + ": %{y:.3f}<extra></extra>"),
        row=i, col=1)
fig.add_trace(c.class_strips(view["Datetime"], {"True": view["label"],
                                                "Predicted": view["pred"]}),
              row=n + 1, col=1)
fig.update_yaxes(autorange="reversed", showgrid=False, row=n + 1, col=1)
fig.update_xaxes(showgrid=False)
fig.update_layout(showlegend=False, hovermode="x unified")
st.plotly_chart(c.style(fig, 170 * n + 150), width="stretch")
c.class_legend()
st.caption("Bottom strip: the **True** row is the real class, and the **Predicted** row "
           "is the model's answer. Where the colours differ, the model is wrong.")

with st.expander("Show the data for this window"):
    st.dataframe(view[["Datetime", "label", "pred", "correct"] + signals],
                 hide_index=True, width="stretch")
