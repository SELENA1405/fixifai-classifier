"""Try the model - give it raw sensor readings and get a class for every minute."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard import common as c
from prepare_data import add_features  # noqa: E402  (src/ is on the path via common)

ctx = c.context()
bundle = ctx["bundle"]

REQUIRED = ["Datetime", "OA_TEMP", "RA_TEMP", "MA_TEMP", "SA_TEMP", "SA_TEMPSPT",
            "OA_DMPR", "OA_DMPR_DM", "SYS_CTL"]
COLUMN_INFO = {"Datetime": "Date and time, one row per minute",
               "SA_TEMPSPT": "Supply-air temperature setpoint (°F)",
               **c.SIGNAL_INFO}
WARMUP = 60            # the 60-minute rolling features need an hour of history
MAX_ROWS = 20_000      # about two weeks of 1-minute data

# a day from the test week, turned back into raw readings (setpoint = SA_TEMP - sa_resid)
EXAMPLES = {
    "Damper stuck at 75% · May 27": ("damper_stuck_0.75", "2018-05-27", "Damper stuck"),
    "Sensor bias +2 · May 28": ("coi_bias_2.0", "2018-05-28", "Sensor bias"),
    "Fault-free · May 28": ("normal_0.0", "2018-05-28", "Fault-free"),
    "Damper stuck at 10% · May 30 (hard one)": ("damper_stuck_0.1", "2018-05-30",
                                                 "Damper stuck"),
}


@st.cache_data
def example(name):
    scen, day, _ = EXAMPLES[name]
    t = c.load_data()["test"]
    d = t[(t["scenario"] == scen) & (t["Datetime"].dt.strftime("%Y-%m-%d") == day)]
    out = d[[k for k in REQUIRED if k != "SA_TEMPSPT"]].copy()
    out["SA_TEMPSPT"] = (d["SA_TEMP"] - d["sa_resid"]).round(2)
    return out[REQUIRED].reset_index(drop=True)


def clean(raw):
    """Check an uploaded table. Returns (readings or None, list of notes)."""
    missing = [k for k in REQUIRED if k not in raw.columns]
    if missing:
        return None, ["Missing column(s): " + ", ".join(f"`{k}`" for k in missing)
                      + ". See *What should the file look like?* below."]
    df = raw[REQUIRED].copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    df[REQUIRED[1:]] = df[REQUIRED[1:]].apply(pd.to_numeric, errors="coerce")
    notes, bad = [], int(df.isna().any(axis=1).sum())
    if bad:
        notes.append(f"{bad:,} rows with a missing or non-numeric value were skipped.")
    df = df.dropna().sort_values("Datetime").drop_duplicates("Datetime")
    if len(df) > MAX_ROWS:
        notes.append(f"Only the first {MAX_ROWS:,} minutes are used.")
        df = df.iloc[:MAX_ROWS]
    if len(df) < WARMUP + 1:
        return None, notes + [f"Need more than {WARMUP} minutes of readings: the "
                              "model's rolling features look back one hour."]
    gaps = int((df["Datetime"].diff().dropna() != pd.Timedelta(minutes=1)).sum())
    if gaps:
        notes.append("The readings are not exactly 1 minute apart in "
                     f"{gaps:,} place{'s' if gaps > 1 else ''}. "
                     "The rolling features assume 1-minute data, so predictions near "
                     "those places are less reliable.")
    return df.reset_index(drop=True), notes


def predict(readings):
    feats = add_features(readings.assign(scenario="upload"))
    proba = bundle["model"].predict_proba(feats[bundle["features"]])
    p = pd.DataFrame(proba, columns=bundle["model"].classes_)[c.CLASSES]
    return feats["Datetime"], p, p.idxmax(axis=1)


# ---- page --------------------------------------------------------------------------
c.page_header("Make a prediction",
              "Give the model raw AHU sensor readings and it labels every minute",
              eyebrow="Try the model · Inference")

with st.container(border=True, key="glass_source"):
    source = st.segmented_control("Readings", ["Use an example", "Upload a CSV"],
                                  default="Use an example", key="pred_source") \
        or "Use an example"
    known = None
    if source == "Use an example":
        a, b = st.columns([2, 1], vertical_alignment="bottom")
        name = a.selectbox("Example (one day from the test week)", list(EXAMPLES),
                           key="pred_example")
        raw, known = example(name), EXAMPLES[name][2]
        b.download_button("Download as CSV", raw.to_csv(index=False),
                          file_name="example_readings.csv", mime="text/csv",
                          icon=":material/download:", width="stretch",
                          help="Also a template for your own file.")
    else:
        file = st.file_uploader("CSV with one row per minute", type="csv")
        if file is None:
            st.caption("Download an example from *Use an example* to see the format.")
            raw = None
        else:
            try:
                raw = pd.read_csv(file)
            except Exception as e:     # bad encoding, not a CSV, ...
                st.error(f"Could not read the file: {e}")
                raw = None

with st.expander("What should the file look like?"):
    st.markdown("A CSV with **one row per minute**, at least a bit over an hour long, "
                "and these columns (other columns are ignored):")
    st.dataframe(pd.DataFrame({"Column": REQUIRED,
                               "Meaning": [COLUMN_INFO[k] for k in REQUIRED]}),
                 hide_index=True, width="stretch")
    st.caption("The model builds the same 30 features it was trained on from these. "
               "The first 59 minutes only warm up the 60-minute rolling features, so "
               "they get no prediction.")

if raw is None:
    st.stop()
readings, notes = clean(raw)
for n in notes:
    st.warning(n, icon=":material/warning:")
if readings is None:
    st.stop()

times, proba, pred = predict(readings)
share = pred.value_counts(normalize=True)
top, fault_share = share.index[0], (pred != "fault_free").mean()

# ---- verdict -------------------------------------------------------------------------
st.subheader(f"What {ctx['name']} says")
if fault_share >= 0.5:
    worst = pred[pred != "fault_free"].value_counts().index[0]
    verdict = (f"This unit looks **faulty**: {fault_share:.0%} of the minutes are flagged, "
               f"mostly as **{c.CLASS_NAME[worst]}**.")
else:
    verdict = (f"This unit looks **mostly healthy**: {1 - fault_share:.0%} of the minutes "
               "are labelled fault-free.")
if known:
    verdict += f" (The right answer for this example is **{known}**.)"
c.takeaway(verdict)

m = st.columns(4, border=True)
m[0].metric("Minutes labelled", f"{len(pred):,}",
            help=f"{len(readings):,} readings, minus the first {WARMUP - 1} minutes "
                 "that warm up the rolling features.")
m[1].metric(f"Most common answer ({share.iloc[0]:.0%})", c.CLASS_NAME[top],
            help="The class the model gave most often, and the share of minutes.")
m[2].metric("Minutes flagged as a fault", f"{fault_share:.0%}")
m[3].metric("Average confidence", f"{proba.max(axis=1).mean():.0%}",
            help="How sure the model was of its answer, averaged over the minutes.")

# ---- chart: probability of each class over time + the predicted class strip ----------
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[1, 0.16],
                    vertical_spacing=0.06)
for k in c.CLASSES:
    fig.add_trace(go.Scatter(
        x=times, y=proba[k], mode="lines", name=c.CLASS_NAME[k],
        line=dict(color=c.CLASS_COLOR[k], width=2),
        hovertemplate=c.CLASS_NAME[k] + ": %{y:.0%}<extra></extra>"), row=1, col=1)
fig.add_trace(c.class_strips(times, {"Answer": pred}), row=2, col=1)
fig.update_yaxes(range=[0, 1.02], tickformat=".0%", title="Probability", row=1, col=1)
fig.update_yaxes(showgrid=False, row=2, col=1)
fig.update_xaxes(showgrid=False, row=2, col=1)
fig.update_layout(hovermode="x unified", legend=dict(orientation="h", y=1.12, x=0))
st.plotly_chart(c.style(fig, 420), width="stretch")
st.caption("Top: how likely the model thinks each class is, minute by minute. Bottom: "
           "its answer (the most likely class).")

# ---- table + download ----------------------------------------------------------------
out = pd.DataFrame({"Datetime": times.values,
                    "Prediction": pred.map(c.CLASS_NAME).values,
                    "Confidence": proba.max(axis=1).values,
                    **{f"P({c.CLASS_NAME[k]})": proba[k].values for k in c.CLASSES}})
with st.expander("Show every minute"):
    st.dataframe(out, hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="percent")
                                for k in out.columns if k.startswith("P(")
                                or k == "Confidence"})
st.download_button("Download predictions (CSV)", out.to_csv(index=False),
                   file_name="predictions.csv", mime="text/csv",
                   icon=":material/download:")
