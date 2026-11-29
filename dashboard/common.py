"""
Shared pieces for every dashboard page: loading data and models, the class
colours and names, and small helpers so every page looks the same.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from build_app_data import APP_COUNTS, APP_TEST, split_for_app  # noqa: E402
from prepare_data import (DATA_FILE, add_features, feature_columns,  # noqa: E402
                          load_raw)

DATA_PATH = ROOT / DATA_FILE
RESULTS = ROOT / "results"


def model_files():
    """Every trained model the scripts saved: {slug: path}."""
    return {p.stem.removeprefix("model_"): p
            for p in sorted(RESULTS.glob("model_*.joblib"))}


MODEL_ABOUT = {
    "decision_tree": "One tree of yes/no questions. Easy to read.",
    "random_forest": "Many trees trained on random parts of the data, which vote.",
    "gradient_boosting": "Trees built one after another, each fixing the "
                         "previous ones' mistakes.",
    "logistic_regression": "A linear model: a weighted sum of the (scaled) features "
                           "per class. Simple baseline.",
}

# ------------------------------------------------------------- the classes --
CLASSES = ["fault_free", "damper_stuck", "sensor_bias"]
CLASS_NAME = {"fault_free": "Fault-free", "damper_stuck": "Damper stuck",
              "sensor_bias": "Sensor bias"}
# One fixed colour per class, used on every page (colour-blind-safe set).
CLASS_COLOR = {"fault_free": "#257de0", "damper_stuck": "#f47230",
               "sensor_bias": "#00b894"}
CLASS_TINT = {"fault_free": "#d6e7fa", "damper_stuck": "#fde0d1",
              "sensor_bias": "#ccf1e9"}
CLASS_WHAT = {
    "fault_free": "The AHU runs normally.",
    "damper_stuck": "The outdoor-air damper is jammed at a fixed opening "
                    "(10, 25, 75 or 100 %), whatever the controller asks for.",
    "sensor_bias": "The `coi_bias` fault from the LBNL data, at levels -4, -2, +2 "
                   "and +4. It shows up most in the supply-air temperature.",
}
CLASS_SIGNATURE = {
    "fault_free": "All residuals stay in their normal range.",
    "damper_stuck": "Damper position no longer matches the command, so "
                    "`damper_resid` moves away from 0.",
    "sensor_bias": "Supply-air temperature drifts from its setpoint, so "
                   "`sa_resid` shifts.",
}

INK = "#8a8a8a"           # neutral colour for anything that is not a class
GRID = "rgba(128,128,128,0.15)"
BLUE_RAMP = ["#eef5fe", "#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"]

SIGNAL_INFO = {
    "damper_resid": "Damper position minus command",
    "ma_resid": "Mixed-air temp minus expected",
    "sa_resid": "Supply-air temp minus setpoint",
    "MA_TEMP": "Mixed-air temperature (°F)",
    "SA_TEMP": "Supply-air temperature (°F)",
    "OA_TEMP": "Outdoor-air temperature (°F)",
    "RA_TEMP": "Return-air temperature (°F)",
    "OA_DMPR": "Outdoor-air damper position (0-1)",
    "OA_DMPR_DM": "Outdoor-air damper command (0-1)",
    "SYS_CTL": "Occupied (1) / unoccupied (0)",
}


def scenario_label(fault_type, level):
    if fault_type == "normal":
        return "Fault-free"
    if fault_type == "damper_stuck":
        return f"Damper stuck at {level * 100:.0f}%"
    return f"Sensor bias {level:+g}"


# ------------------------------------------------------------ data/models --
@st.cache_resource(show_spinner="Loading data...")
def load_data():
    # the small prepared files (src/build_app_data.py) if they exist, which is
    # what runs online; otherwise build the same thing from the full CSV
    if APP_TEST.exists() and APP_COUNTS.exists():
        test, counts = pd.read_parquet(APP_TEST), pd.read_parquet(APP_COUNTS)
    else:
        test, counts = split_for_app(add_features(load_raw(DATA_PATH)))
    for d in (test, counts):
        d["scenario_name"] = [scenario_label(t, l)
                              for t, l in zip(d["fault_type"], d["fault_level"])]

    order = (counts.sort_values(["fault_type", "fault_level"])["scenario_name"].tolist())
    order = ["Fault-free"] + [s for s in order if s != "Fault-free"]

    scenarios = pd.DataFrame({
        "Class": test.groupby("scenario_name")["label"].first().map(CLASS_NAME),
        "Train minutes": counts.set_index("scenario_name")["train_minutes"],
        "Test minutes": test.groupby("scenario_name").size(),
    }).loc[order].rename_axis("Scenario").reset_index()

    return {"test": test, "features": feature_columns(test), "order": order,
            "scenarios": scenarios, "n_train": int(counts["train_minutes"].sum()),
            "n_test": len(test)}


@st.cache_resource(show_spinner="Loading model...")
def _load_bundle(path, mtime):         # mtime: reload when the model is retrained
    return joblib.load(path)


def _key(slug):
    path = model_files()[slug]
    return str(path), path.stat().st_mtime


def load_bundle(slug):
    return _load_bundle(*_key(slug))


@st.cache_resource(show_spinner="Classifying the test week...")
def _score(path, mtime):
    bundle = _load_bundle(path, mtime)
    test = load_data()["test"]
    X = test[bundle["features"]]
    pred = bundle["model"].predict(X)
    proba = pd.DataFrame(bundle["model"].predict_proba(X),
                         columns=bundle["model"].classes_)[CLASSES]
    scored = test.assign(pred=pred, correct=(pred == test["label"].values))
    return scored, proba


@st.cache_resource(show_spinner="Measuring feature importance (shuffling each "
                                "feature in turn)...")
def _importance(path, mtime):
    """Permutation importance: how much macro-F1 drops when one feature is
    shuffled. Works the same for every model type, so models can be compared.
    Measured on every 10th test minute (a post-hoc explanation, not selection)."""
    bundle = _load_bundle(path, mtime)
    sample = load_data()["test"].iloc[::10]
    r = permutation_importance(bundle["model"], sample[bundle["features"]],
                               sample["label"], scoring="f1_macro", n_repeats=3,
                               random_state=bundle["seed"])
    return pd.Series(r.importances_mean, index=bundle["features"]
                     ).sort_values(ascending=False)


def importance(ctx):
    return _importance(*_key(ctx["key"]))


def available_models():
    """Model slugs, best cross-validation score first."""
    return sorted(model_files(), key=lambda s: -load_bundle(s)["cv_macro_f1"])


def best_model():
    return available_models()[0]


def check_ready():
    """Show a friendly error (and return False) if data or models are missing."""
    if not (APP_TEST.exists() or DATA_PATH.exists()):
        st.error(f"No data found. Build `{DATA_FILE}` with `python src/build_data.py`, "
                 "then `python src/build_app_data.py`.")
        return False
    if not model_files():
        st.error("No trained model in `results/`. Run the scripts in `notebooks/` "
                 "first (see the README).")
        return False
    return True


def model_label(slug):
    name = load_bundle(slug)["name"]
    return f"{name} (best CV)" if slug == best_model() else name


def context():
    """Everything a page needs about the model picked in the sidebar."""
    key = st.session_state.get("model_key")
    if key not in model_files():
        key = best_model()
    bundle = load_bundle(key)
    scored, proba = _score(*_key(key))
    return {"key": key, "bundle": bundle, "name": bundle["name"],
            "test": scored, "proba": proba, **{k: v for k, v in load_data().items()
                                               if k != "test"}}


def compare_models():
    """One row per model: CV score (used to choose) and test scores."""
    rows = []
    for slug in available_models():
        b = load_bundle(slug)
        t, _ = _score(*_key(slug))
        rows.append({"Model": b["name"], "CV macro-F1": b["cv_macro_f1"],
                     "Test macro-F1": f1_score(t["label"], t["pred"], average="macro"),
                     "Test accuracy": accuracy_score(t["label"], t["pred"]),
                     "Best settings": ", ".join(f"{k}={v}"
                                                for k, v in b["settings"].items())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------- the numbers --
def headline(ctx):
    t = ctx["test"]
    return {"accuracy": accuracy_score(t["label"], t["pred"]),
            "macro_f1": f1_score(t["label"], t["pred"], average="macro"),
            "cv_macro_f1": ctx["bundle"]["cv_macro_f1"],
            "n_test": len(t)}


def per_class(ctx):
    t = ctx["test"]
    p, r, f, s = precision_recall_fscore_support(t["label"], t["pred"],
                                                 labels=CLASSES, zero_division=0)
    return pd.DataFrame({"Class": [CLASS_NAME[c] for c in CLASSES],
                         "Recall": r, "Precision": p, "F1": f, "Minutes": s})


def per_scenario(ctx):
    t = ctx["test"]
    out = (t.groupby(["scenario_name", "label"])["correct"].mean()
           .reset_index().set_index("scenario_name").loc[ctx["order"]].reset_index())
    return out.rename(columns={"scenario_name": "scenario", "correct": "accuracy"})


def confusion(ctx):
    t = ctx["test"]
    return confusion_matrix(t["label"], t["pred"], labels=CLASSES)


def takeaways(ctx):
    """Three plain-English findings, computed so they match the chosen model."""
    pc = per_class(ctx).set_index("Class")
    best, worst = pc["Recall"].idxmax(), pc["Recall"].idxmin()
    cm = confusion(ctx)
    w = [k for k in CLASSES if CLASS_NAME[k] == worst][0]
    i = CLASSES.index(w)
    n, pred_c = max((cm[i, j], CLASSES[j]) for j in range(3) if j != i)
    ps = per_scenario(ctx)
    easy = ps[ps["accuracy"] >= 0.99]["scenario"].tolist()
    hard = ps.nsmallest(3, "accuracy")
    hard_txt = ", ".join(f"{s} ({a:.0%})" for s, a in zip(hard["scenario"], hard["accuracy"]))
    items = [
        f"**{best}** is the easiest class: {pc.loc[best, 'Recall']:.0%} of its minutes "
        "are recognised.",
        f"**{worst}** is the hardest: only {pc.loc[worst, 'Recall']:.0%} are recognised. "
        f"Most of the misses are labelled **{CLASS_NAME[pred_c]}** "
        f"({n:,} of {cm[i].sum():,} minutes).",
    ]
    if easy:
        items.append(f"Big faults are easy ({', '.join(easy)}: 99-100 %). Small faults are "
                     f"hard: {hard_txt}. A small fault looks a lot like normal operation.")
    else:
        items.append(f"The hardest scenarios are {hard_txt}.")
    return items


# ----------------------------------------------------------------- layout --
# app chrome palette (never used for a class)
BERRY, MAUVE = "#4C114B", "#EEE0FA"
BERRY_MID, BERRY_LINE = "#8E4A8C", "#DCC8EC"     # lighter shades of berry

CSS = """
<style>
/* numbers read like an experiment log */
[data-testid="stMetricValue"] { font-family: "JetBrains Mono", monospace;
  font-weight: 600; letter-spacing: -0.02em; }
[data-testid="stMetricLabel"] p { font-size: .8rem; text-transform: uppercase;
  letter-spacing: .06em; opacity: .75; }
.eyebrow { font-family: "JetBrains Mono", monospace; font-size: .75rem;
  letter-spacing: .12em; text-transform: uppercase; color: #8E4A8C;
  margin-bottom: -.6rem; }
/* frosted glass: translucent fill, light edge, soft shadow, blur (no gradients) */
[class*="st-key-glass"], [data-testid="stColumn"]:has([data-testid="stMetric"]),
[data-testid="stExpander"] details {
  background: rgba(255, 255, 255, .55) !important;
  border: 1px solid rgba(220, 200, 236, .75) !important;
  border-radius: .9rem !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .9), 0 8px 24px rgba(76, 17, 75, .07);
  backdrop-filter: blur(14px) saturate(140%);
  -webkit-backdrop-filter: blur(14px) saturate(140%); }
[data-testid="stSidebar"] [class*="st-key-glass"] {
  background: rgba(255, 255, 255, .45) !important;
  border-color: rgba(255, 255, 255, .85) !important; }
.hero { background: rgba(238, 224, 250, .7); border: 1px solid rgba(255, 255, 255, .85);
  border-radius: 1rem; padding: 2rem 2.2rem 1.6rem; color: #4C114B; margin-bottom: .5rem;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .9), 0 10px 30px rgba(76, 17, 75, .09);
  backdrop-filter: blur(14px) saturate(140%);
  -webkit-backdrop-filter: blur(14px) saturate(140%); }
.hero .eyebrow { color: #8E4A8C; margin: 0 0 .5rem; }
.hero h1 { font-family: "Space Grotesk", sans-serif; color: #4C114B; font-size: 2.3rem;
  line-height: 1.15; margin: 0 0 .5rem; padding: 0; }
.hero p { color: #4C114B; opacity: .85; font-size: 1.02rem; max-width: 46rem; margin: 0 0 1.1rem; }
.stats { display: flex; flex-wrap: wrap; gap: .5rem 1.6rem; margin-bottom: 1rem;
  font-family: "JetBrains Mono", monospace; font-size: .85rem; color: #4C114B; }
.stats b { color: #4C114B; font-size: 1.05rem; font-weight: 600; margin-right: .3rem; }
.badge { display: inline-block; font-family: "JetBrains Mono", monospace;
  font-size: .72rem; padding: .18rem .55rem; border-radius: 999px; margin: 0 .3rem .3rem 0;
  border: 1px solid #4C114B; color: #EEE0FA; background: #4C114B; }
.card-label { font-family: "JetBrains Mono", monospace; font-size: .7rem;
  letter-spacing: .12em; text-transform: uppercase; color: #8E4A8C; margin-bottom: .6rem; }
.scores { display: flex; gap: .8rem; }
.scores div { flex: 1; }
.scores small { display: block; font-size: .66rem; letter-spacing: .08em;
  text-transform: uppercase; opacity: .6; }
.scores b { font-family: "JetBrains Mono", monospace; font-size: 1.35rem;
  font-weight: 600; color: #4C114B; }
.kv { font-family: "JetBrains Mono", monospace; font-size: .8rem; line-height: 1.7; }
.kv span { opacity: .6; }
</style>
"""


def inject_css():
    st.html(CSS)


def page_header(title, subtitle, eyebrow=None):
    if eyebrow:
        st.markdown(f"<div class='eyebrow'>{eyebrow}</div>", unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)


def hero(eyebrow, title, text, stats, badges):
    """Dark banner at the top of the overview page."""
    st.html(
        f"<div class='hero'><div class='eyebrow'>{eyebrow}</div><h1>{title}</h1>"
        f"<p>{text}</p><div class='stats'>"
        + "".join(f"<div><b>{v}</b>{k}</div>" for k, v in stats.items())
        + "</div><div>" + "".join(f"<span class='badge'>{b}</span>" for b in badges)
        + "</div></div>")


def model_card(slug):
    """Sidebar summary of the selected model: scores + tuned hyperparameters."""
    b = load_bundle(slug)
    t, _ = _score(*_key(slug))
    test_f1 = f1_score(t["label"], t["pred"], average="macro")
    with st.container(border=True, key="glass_model_card"):
        st.html("<div class='card-label'>Model card</div><div class='scores'>"
                f"<div><small>CV F1</small><b>{b['cv_macro_f1']:.3f}</b></div>"
                f"<div><small>Test F1</small><b>{test_f1:.3f}</b></div></div>")
        st.html("<div class='kv'>" + "".join(
            f"<div><span>{k}</span> = {v}</div>" for k, v in b["settings"].items())
            + f"<div><span>features</span> = {len(b['features'])}</div>"
            + f"<div><span>seed</span> = {b.get('seed', '')}</div></div>")


def takeaway(text):
    st.info(text, icon=":material/lightbulb:")


def chip(cls):
    return (f"<span style='display:inline-block;width:12px;height:12px;border-radius:3px;"
            f"background:{CLASS_COLOR[cls]};vertical-align:middle;margin-right:6px'></span>")


def class_legend():
    st.markdown(" &nbsp;&nbsp; ".join(chip(c) + CLASS_NAME[c] for c in CLASSES),
                unsafe_allow_html=True)


def style(fig, height):
    """Shared plot look: tight margins, faint grid, no clutter."""
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      font=dict(size=13, family="Inter, sans-serif"),
                      plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def class_strips(times, rows):
    """Coloured label timeline: one heatmap, one row per {name: labels}.
    (One heatmap on purpose - two separate ones on one subplot fail to render.)"""
    scale = []
    for i, c in enumerate(CLASSES):
        scale += [[i / 3, CLASS_COLOR[c]], [(i + 1) / 3, CLASS_COLOR[c]]]
    return go.Heatmap(
        x=times, y=list(rows), zmin=-0.5, zmax=2.5,
        z=[[CLASSES.index(c) for c in labels] for labels in rows.values()],
        customdata=[[CLASS_NAME[c] for c in labels] for labels in rows.values()],
        colorscale=scale, showscale=False, ygap=2,
        hovertemplate="%{x|%b %d %H:%M}<br>%{y}: %{customdata}<extra></extra>")
