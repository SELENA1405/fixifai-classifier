"""Page 3 - Results: per class, per scenario, and which features matter."""
import plotly.graph_objects as go
import streamlit as st

from dashboard import common as c

ctx = c.context()
names = [c.CLASS_NAME[k] for k in c.CLASSES]

c.page_header(f"Results: {ctx['name']}",
              "Everything on this page is measured on the test week (May 25-31)",
              eyebrow="03 · Evaluation")
c.takeaway(" ".join(c.takeaways(ctx)[1:2]))

# ---- model comparison ------------------------------------------------------------
st.subheader("1. How do the models compare?")
cmp = c.compare_models()
st.dataframe(
    cmp.style.apply(lambda r: ["font-weight: 600" if r["Model"] == ctx["name"] else ""
                               for _ in r], axis=1),
    hide_index=True, width="stretch",
    column_config={k: st.column_config.ProgressColumn(k, format="%.3f",
                                                      min_value=0, max_value=1)
                   for k in ["CV macro-F1", "Test macro-F1", "Test accuracy"]})
st.caption("Ranked by **CV macro-F1**, the score used to choose, which comes from the "
           "training weeks only. The test columns are shown for comparison and were "
           f"not used to pick. **Bold** is the model shown below ({ctx['name']}); "
           "switch it in the sidebar.")
st.divider()

# ---- per class -----------------------------------------------------------------
st.subheader("2. Which classes does it get right?")
left, right = st.columns([5, 4])
with left:
    norm = st.toggle("Show as % of each true class", value=True)
    cm = c.confusion(ctx)
    shown = cm / cm.sum(axis=1, keepdims=True) if norm else cm
    fig = go.Figure(go.Heatmap(
        z=shown, x=names, y=names, colorscale=c.BLUE_RAMP, showscale=False,
        text=[[f"{v:.0%}" if norm else f"{v:,}" for v in row] for row in shown],
        texttemplate="%{text}", textfont=dict(size=16), customdata=cm,
        xgap=3, ygap=3,
        hovertemplate="True: %{y}<br>Predicted: %{x}<br>%{customdata:,} minutes"
                      "<extra></extra>"))
    fig.update_layout(xaxis_title="Predicted class", yaxis_title="True class",
                      yaxis_autorange="reversed")
    st.plotly_chart(c.style(fig, 380), width="stretch")
with right:
    st.markdown("**How to read it:** each row is the true class, and each column is "
                "what the model said. The diagonal shows correct answers. Everything "
                "off the diagonal is a mistake.")
    st.dataframe(c.per_class(ctx), hide_index=True, width="stretch",
                 column_config={
                     **{k: st.column_config.ProgressColumn(k, format="%.2f",
                                                           min_value=0, max_value=1)
                        for k in ["Recall", "Precision", "F1"]},
                     "Minutes": st.column_config.NumberColumn(format="%d")})
    st.caption("**Recall**: of the minutes that really are this class, how many were "
               "found. **Precision**: when the model says this class, how often it "
               "is right.")

# ---- per scenario ----------------------------------------------------------------
st.divider()
st.subheader("3. Which scenarios are hard?")
ps = c.per_scenario(ctx)
fig = go.Figure()
for cls in c.CLASSES:
    d = ps[ps["label"] == cls]
    fig.add_trace(go.Bar(
        x=d["scenario"], y=d["accuracy"], name=c.CLASS_NAME[cls],
        marker=dict(color=c.CLASS_COLOR[cls], cornerradius=4),
        text=[f"{v:.0%}" for v in d["accuracy"]], textposition="outside",
        hovertemplate="%{x}: %{y:.1%} correct<extra></extra>"))
fig.update_layout(yaxis=dict(range=[0, 1.12], tickformat=".0%", title="Minutes correct"),
                  bargap=0.3, legend=dict(orientation="h", y=1.12, x=0))
st.plotly_chart(c.style(fig, 380), width="stretch")
st.caption("A pattern: **the bigger the fault, the easier it is.** A damper stuck at "
           "25-100 % or a ±4 bias is caught most reliably. Small faults (10 %, ±2) "
           "and normal operation look alike, so they get confused with each other. "
           "The Timeline explorer shows *when* during the day this happens.")

# ---- features --------------------------------------------------------------------
st.divider()
st.subheader("4. What does the model rely on?")
imp = c.importance(ctx)
top = imp.head(10)[::-1]
fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h",
                       marker=dict(color=c.INK, cornerradius=4),
                       hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
fig.update_layout(xaxis_title="Drop in macro-F1 when the feature is shuffled")
left, right = st.columns([3, 2])
with left:
    st.plotly_chart(c.style(fig, 360), width="stretch")
with right:
    pos = imp.clip(lower=0)
    resid_share = pos[[i for i in pos.index if "resid" in i]].sum() / pos.sum()
    st.markdown(
        "**How it's measured:** shuffle one feature's values so it carries no "
        "information, then see how much the score drops. A bigger drop means the "
        "model leans on that feature more. This works the same way for every model "
        "type.\n\n"
        f"The **residual features** (and their rolling stats) account for "
        f"**{resid_share:.0%}** of the total drop, which shows the 'is vs. should be' "
        "idea works.\n\n"
        "- `damper_resid*` near the top → detects the **stuck damper**\n"
        "- `sa_resid*` / `SA_TEMP` → detect the **sensor bias**")
    st.caption("Compare the *order* of features between models, not the size of "
               "the bars. A model whose features back each other up (like a Random "
               "Forest) loses little when one is shuffled, so its bars are short.")
    with st.expander("All features"):
        st.dataframe(imp.rename("importance").rename_axis("feature").reset_index(),
                     hide_index=True, width="stretch")
