# ============================================================
# FIXIFAI - LOGISTIC REGRESSION BASELINE
# Air Handling System Fault Detection
#
# Loading, cross validation, testing and saving are shared
# with the other models: see common.py
# ============================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save the graph to a file, no window needed
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression

from common import SEED, COI_CLASS, run_model, add_to_config


# ============================================================
# MODEL + HYPERPARAMETER GRID
# ============================================================

result = run_model(
    name="Logistic Regression",
    slug="logistic_regression",
    classifier=LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=SEED
    ),
    # tuning the regularization parameter C
    param_grid={
        "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0]
    },
    scale=True
)


# ============================================================
# COI-FOCUSED PROBABILITY GRAPH (logistic regression only)
# ============================================================

print("\nGenerating Logistic Regression Probability Graph...")

logistic_model = result["model"]
metrics = result["metrics"]
X_train = result["data"]["X_train"]

classifier = logistic_model.named_steps["classifier"]

# the feature with the largest coefficient for the COI class
coi_index = list(classifier.classes_).index(COI_CLASS)
feature_index = int(np.argmax(np.abs(classifier.coef_[coi_index])))
selected_feature = X_train.columns[feature_index]
print("Most influential COI feature:", selected_feature)

feature_values = X_train.iloc[:, feature_index].to_numpy()
x_min, x_max = np.percentile(feature_values, [1, 99])
if x_min == x_max:
    x_min, x_max = np.min(feature_values), np.max(feature_values)
x_values = np.linspace(x_min, x_max, 200)

# hold every other feature at its median, vary only the selected one
X_plot = pd.DataFrame(
    np.tile(X_train.median().to_numpy(), (len(x_values), 1)),
    columns=X_train.columns
)
X_plot.iloc[:, feature_index] = x_values

probabilities = logistic_model.predict_proba(X_plot)

fig, ax = plt.subplots(figsize=(11, 7))

for class_index, class_name in enumerate(classifier.classes_):
    ax.plot(
        x_values,
        probabilities[:, class_index],
        linewidth=3 if class_name == COI_CLASS else 2,
        label=class_name
    )

ax.set_title(
    "FIXIFAI - Logistic Regression\n"
    "Cooling Coil Bias Probability Analysis",
    fontsize=15,
    fontweight="bold"
)
ax.set_xlabel(selected_feature, fontsize=12)
ax.set_ylabel("Predicted Probability", fontsize=12)
ax.set_ylim(0, 1)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(title="Fault Classification", loc="upper right")

ax.text(
    0.03, 0.95,
    f"Test Accuracy: {metrics['accuracy']:.2%}\n"
    f"Macro Precision: {metrics['macro_precision']:.2%}\n"
    f"COI Precision: {metrics['coi_precision']:.2%}",
    transform=ax.transAxes,
    fontsize=10,
    verticalalignment="top",
    bbox={"boxstyle": "round,pad=0.6", "facecolor": "white",
          "edgecolor": "gray", "alpha": 0.9}
)

plt.tight_layout()
graph_path = f"{result['results_dir']}/logistic_regression_probability_curve.png"
plt.savefig(graph_path, dpi=200, bbox_inches="tight")
plt.close()

add_to_config(result, visualized_feature=selected_feature)

print("Probability graph saved:", graph_path)