"""
FixifAI fault classifier - Streamlit dashboard (entry point).

    streamlit run app.py

Pages live in dashboard/ (one file per page); shared loading, colours and
helpers are in dashboard/common.py. Needs data/may_combined.csv
(src/build_data.py) and the trained models in results/
(notebooks/model_trees.py).
"""
import streamlit as st

from dashboard import common

st.set_page_config(page_title="FixifAI Fault Classifier", page_icon=":material/air:",
                   layout="wide")

st.logo("assets/logo.svg", size="large", icon_image="assets/mark.svg")
common.inject_css()

if not common.check_ready():
    st.stop()

page = st.navigation({
    "The project": [
        st.Page("dashboard/overview.py", title="1. Overview",
                icon=":material/home:", default=True),
        st.Page("dashboard/data_method.py", title="2. Data & method",
                icon=":material/database:"),
        st.Page("dashboard/results.py", title="3. Results",
                icon=":material/insights:"),
        st.Page("dashboard/model_logic.py", title="4. How the model decides",
                icon=":material/account_tree:"),
    ],
    "Try the model": [
        st.Page("dashboard/predict.py", title="Make a prediction",
                icon=":material/model_training:"),
    ],
    "Explore": [
        st.Page("dashboard/timeline.py", title="Timeline explorer",
                icon=":material/timeline:"),
        st.Page("dashboard/minute.py", title="Inspect a minute",
                icon=":material/search:"),
    ],
})

with st.sidebar:
    st.radio("Model", common.available_models(), key="model_key",
             format_func=common.model_label)
    common.model_card(st.session_state["model_key"])
    st.caption("Test scores are on the **held-out week (May 25-31)**, which the "
               "model never saw during training or tuning.")

page.run()
