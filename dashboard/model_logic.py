"""Page 4 - How the model decides: the top of the tuned Decision Tree."""
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.tree import plot_tree

from dashboard import common as c

c.page_header("How the model decides",
              "A decision tree is a list of yes/no questions about the features",
              eyebrow="04 · Interpretability")

if "decision_tree" not in c.model_files():
    st.info("Run `python notebooks/model_trees.py` to train the Decision Tree.")
    st.stop()

tree_bundle = c.load_bundle("decision_tree")
tree = tree_bundle["model"]
feats = tree_bundle["features"]
tr = tree.tree_
root_f, root_t = feats[tr.feature[0]], tr.threshold[0]

# what the first question achieves, computed from the tree itself
value = tr.value[:, 0, :] / tr.value[:, 0, :].sum(axis=1, keepdims=True)
weight = tr.weighted_n_node_samples
right = tr.children_right[0]
top_cls = list(tree.classes_)[value[right].argmax()]
k = list(tree.classes_).index(top_cls)
share = value[right, k] * weight[right] / (value[0, k] * weight[0])

c.takeaway(f"The first question the tree asks is **\"is `{root_f}` ≤ {root_t:.3f}?\"**. "
           f"Roughly: is the damper open no more than it was told? If the answer is "
           f"**no**, the minute is {value[right, k]:.0%} **{c.CLASS_NAME[top_cls]}**. "
           f"This one question already catches {share:.0%} of all "
           f"{c.CLASS_NAME[top_cls].lower()} minutes.")

depth = st.segmented_control("Levels to show", [2, 3], default=2,
                             format_func=lambda d: f"Top {d} levels") or 2
fig, ax = plt.subplots(figsize=(20 if depth == 2 else 26, 4.5 + 2 * depth))
nodes = plot_tree(tree, max_depth=depth, feature_names=feats,
                  class_names=list(tree.classes_), impurity=False, proportion=True,
                  precision=2, rounded=True, fontsize=11 if depth == 2 else 10, ax=ax)
fig.patch.set_alpha(0)          # let the page colour show through
# recolour each box with its majority class colour, to match the rest of the app
# (neutral grey when no class clearly wins, e.g. the perfectly balanced root)
for node in nodes:
    text = node.get_text()
    if "value = [" not in text:
        continue
    vals = sorted(float(v) for v in text.split("value = [")[1].split("]")[0].split(","))
    for cls in c.CLASSES:
        if f"class = {cls}" in text:
            tie = vals[-1] - vals[-2] < 0.02
            node.get_bbox_patch().set_facecolor(c.MAUVE if tie else c.CLASS_TINT[cls])
            node.get_bbox_patch().set_edgecolor(c.BERRY_MID if tie else c.CLASS_COLOR[cls])
st.pyplot(fig, width="stretch")
plt.close(fig)
c.class_legend()

st.markdown(
    "**How to read a box:** the top line is the question. Go **left if yes** and "
    "**right if no**. `samples` is the share of training minutes that reach the box, "
    "and `value` is how they split across the three classes. The box colour is the "
    "class the tree would answer if it stopped there.")

best = c.load_bundle(c.best_model())
with st.container(border=True, key="glass_compare"):
    st.markdown(
        f"**This tree vs. the other models.** This single tree "
        f"({', '.join(f'{k}={v}' for k, v in tree_bundle['settings'].items())}) is easy "
        f"to read, and it scored a CV macro-F1 of {tree_bundle['cv_macro_f1']:.3f}. "
        f"The best model by CV is **{best['name']}** ({best['cv_macro_f1']:.3f}).\n\n"
        "- **Random Forest** trains many trees like this on random parts of the data "
        "and lets them vote.\n"
        "- **Gradient Boosting** builds trees one after another, each one fixing the "
        "mistakes of the trees before it.\n"
        "- **Logistic Regression** doesn't use trees. It draws straight-line "
        "boundaries through the scaled features.\n\n"
        "The ensembles can't be drawn as one picture, but they are usually more "
        "accurate than one tree. The Results page shows *which features* each model "
        "relies on.")

full = c.RESULTS / "decision_tree.png"
if full.exists():
    with st.expander("Show the full tree"):
        st.image(str(full), width="stretch")
