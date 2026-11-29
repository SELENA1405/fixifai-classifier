"""Page 1 - Overview: the problem, the three classes, and the headline result."""
import streamlit as st

from dashboard import common as c

ctx = c.context()
h = c.headline(ctx)

n_models = len(c.available_models())
c.hero(
    "Supervised ML · multi-class time-series classification",
    "Detecting AHU faults from sensor data",
    "A classifier that reads an air-handling unit's sensors every minute and says "
    "whether it is healthy, has a stuck damper, or has a biased sensor. Trained "
    "and tuned on the LBNL fault-detection dataset, tested on a held-out week.",
    {"rows": "401,760",   # raw minutes: 9 scenarios x 31 days x 1,440
     "features": len(ctx["features"]), "classes": 3, "models compared": n_models,
     "test macro-F1": f"{h['macro_f1']:.3f}"},
    ["Python", "pandas", "scikit-learn", "Plotly", "Streamlit",
     "GroupKFold CV", "LBNL FDD · SDAHU"])

st.markdown(
    "An **air-handling unit (AHU)** heats, cools and ventilates a building. When a "
    "part fails quietly, for example a jammed damper or a biased sensor, the building "
    "keeps running but wastes energy and gets less comfortable. Nobody notices "
    "until someone checks by hand.\n\n"
    "**Goal:** look at the AHU's sensor readings each minute and say "
    "automatically whether it is healthy, and if not, which fault it has.")

st.subheader("The task: three classes, one prediction per minute")
for col, cls in zip(st.columns(3), c.CLASSES):
    with col.container(border=True, height="stretch", key=f"glass_{cls}"):
        st.markdown(f"{c.chip(cls)} **{c.CLASS_NAME[cls]}**", unsafe_allow_html=True)
        st.markdown(c.CLASS_WHAT[cls])
        st.caption("In the data: " + c.CLASS_SIGNATURE[cls])

st.subheader(f"Test-set performance · {ctx['name']}")
m = st.columns(4, border=True)
m[0].metric("Accuracy", f"{h['accuracy']:.1%}",
            help="Share of test minutes that got the right class.")
m[1].metric("Macro-F1", f"{h['macro_f1']:.3f}",
            help="F1 averaged over the three classes, with each class counting "
                 "equally. Fairer than accuracy, because there are fewer "
                 "fault-free minutes.")
m[2].metric("Cross-validation macro-F1", f"{h['cv_macro_f1']:.3f}",
            help="Score while tuning, on the training weeks only. It is close to "
                 "the test score, so the model was not overfitted to the tuning.")
m[3].metric("Test minutes", f"{h['n_test']:,}",
            help="May 25-31, 9 scenarios × 7 days × 1,440 minutes.")
best = c.load_bundle(c.best_model())["name"]
st.caption(f"{n_models} models were compared, and **{best}** had the best "
           "cross-validation score. Switch models in the sidebar. The full "
           "comparison is on the **Results** page.")

st.subheader("Key takeaways")
with st.container(border=True, key="glass_takeaways"):
    for line in c.takeaways(ctx):
        st.markdown(f"- {line}")

st.caption("Read on in the sidebar: **Data & method** shows how it was built, "
           "**Results** where it works and where it doesn't, and **How the model "
           "decides** what's inside the model. The **Explore** pages let you dig "
           "into any day or minute yourself.")
