# %% [markdown]
# # Person A - Decision Tree and Random Forest
# Data: May 2018 (data/may_combined.csv) - fault-free, damper stuck, sensor bias (coi_bias).
# Run this from the repo's main folder. It uses src/prepare_data.py so that
# both teammates train on exactly the same train/test data.
#
# Model selection uses the TRAINING data only (grouped cross-validation).
# The test set is used ONCE, at the end, on the chosen model.

# %% Step 1: Import libraries
import os
import sys
sys.path.append("src")            # lets Python find src/prepare_data.py

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, accuracy_score)

from prepare_data import load_split, SEED
from common import save_bundle    # notebooks/common.py - same save format for all models

os.makedirs("results", exist_ok=True)

# %% Step 2: Load the shared train / test data
X_train, y_train, X_test, y_test, info_train, info_test = load_split()

class_names = ["fault_free", "damper_stuck", "sensor_bias"]

print("X_train:", X_train.shape, " X_test:", X_test.shape)

# ======================= PART 1: MODEL SELECTION (training data only) =======

# %% Step 3: Set up grouped cross-validation (used for BOTH models)
# Groups = blocks of ~5 days. Each fold holds out whole blocks of time, so
# minutes next to each other never end up in both train and validation.
# (We group by time, not by scenario: fault_free has only one scenario,
#  so leaving a scenario out would remove a whole class.)
groups = info_train["Datetime"].dt.day // 5   # May 1-4, 5-9, 10-14, 15-19, 20-23

# every 5th minute only, to keep tuning fast
X_small = X_train.iloc[::5]
y_small = y_train.iloc[::5]
groups_small = groups.iloc[::5]

cv = GroupKFold(n_splits=5)

# %% Step 4: Tune the Decision Tree (kept shallow so it stays readable)
tree_grid = GridSearchCV(
    DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
    {"max_depth": [3, 4, 5, 6], "min_samples_leaf": [1, 20, 100]},
    scoring="f1_macro",
    cv=cv,
)
tree_grid.fit(X_small, y_small, groups=groups_small)

print("Decision Tree best settings:", tree_grid.best_params_)
print("Decision Tree CV macro-F1:", round(tree_grid.best_score_, 3))

# %% Step 5: Tune the Random Forest with the same cross-validation
rf_grid = GridSearchCV(
    RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
    # max_depth goes past 20 (and None = no limit) so the best value is not
    # stuck at the edge of the grid
    {"n_estimators": [50, 100], "max_depth": [5, 10, 20, 30, None],
     "min_samples_leaf": [1, 5]},
    scoring="f1_macro",
    cv=cv,
)
rf_grid.fit(X_small, y_small, groups=groups_small)

print("Random Forest best settings:", rf_grid.best_params_)
print("Random Forest CV macro-F1:", round(rf_grid.best_score_, 3))

# %% Step 6: Compare the CV scores and choose the model (NO test data used)
cv_table = pd.DataFrame([
    {"model": "Decision Tree", "settings": str(tree_grid.best_params_),
     "cv_macro_f1": round(tree_grid.best_score_, 3)},
    {"model": "Random Forest", "settings": str(rf_grid.best_params_),
     "cv_macro_f1": round(rf_grid.best_score_, 3)},
])
print(cv_table)
cv_table.to_csv("results/cv_scores_person_a.csv", index=False)

if rf_grid.best_score_ >= tree_grid.best_score_:
    chosen_name = "Random Forest"
    chosen_model = RandomForestClassifier(**rf_grid.best_params_, class_weight="balanced",
                                          random_state=SEED, n_jobs=-1)
    chosen_settings = rf_grid.best_params_
    chosen_cv = rf_grid.best_score_
else:
    chosen_name = "Decision Tree"
    chosen_model = DecisionTreeClassifier(**tree_grid.best_params_, class_weight="balanced",
                                          random_state=SEED)
    chosen_settings = tree_grid.best_params_
    chosen_cv = tree_grid.best_score_

print("Chosen model:", chosen_name, chosen_settings)

# %% Step 7: Train the chosen model on ALL training data
chosen_model.fit(X_train, y_train)

# %% Step 8 (optional): Draw the tuned Decision Tree for the report
# Uses training data only, so it does not affect model selection.
tree = DecisionTreeClassifier(**tree_grid.best_params_, class_weight="balanced",
                              random_state=SEED)
tree.fit(X_train, y_train)

plt.figure(figsize=(22, 9))
plot_tree(tree, feature_names=list(X_train.columns), class_names=tree.classes_,
          filled=True, fontsize=8)
plt.savefig("results/decision_tree.png", dpi=150, bbox_inches="tight")
plt.show()

# ======================= PART 2: FINAL TEST (used once) =====================

# %% Step 9: Evaluate the chosen model on the test set
test_pred = chosen_model.predict(X_test)

print(classification_report(y_test, test_pred, labels=class_names, zero_division=0))

test_cm = confusion_matrix(y_test, test_pred, labels=class_names)
print(pd.DataFrame(test_cm, index=class_names, columns=class_names))

ConfusionMatrixDisplay(test_cm, display_labels=class_names).plot()
plt.title(f"{chosen_name} - confusion matrix (test set)")
plt.savefig("results/confusion_chosen_model.png", dpi=150, bbox_inches="tight")
plt.show()

# %% Step 10: Which features matter most?
importances = pd.Series(chosen_model.feature_importances_, index=X_train.columns)
importances = importances.sort_values(ascending=False)
print(importances.head(10))

importances.to_csv("results/feature_importance_chosen_model.csv", header=["importance"])

# %% Step 11: Accuracy for each scenario (which fault levels are hard?)
scenario_check = info_test.copy()
scenario_check["true"] = y_test.values
scenario_check["pred"] = test_pred
scenario_check["correct"] = scenario_check["true"] == scenario_check["pred"]

per_scenario = scenario_check.groupby("scenario")["correct"].mean().round(3)
print(per_scenario)

per_scenario.to_csv("results/per_scenario_accuracy_chosen_model.csv", header=["accuracy"])

# %% Step 12: Save the final results
report = classification_report(y_test, test_pred, labels=class_names,
                               output_dict=True, zero_division=0)
row = {"model": f"{chosen_name} {chosen_settings}",
       "cv_macro_f1": chosen_cv,
       "test_macro_f1": f1_score(y_test, test_pred, average="macro"),
       "test_accuracy": accuracy_score(y_test, test_pred)}
for c in class_names:
    row[f"test_precision_{c}"] = report[c]["precision"]
    row[f"test_recall_{c}"] = report[c]["recall"]

results_table = pd.DataFrame([row]).round(3)
print(results_table.T)

# Person A writes their own file so it never clashes with Person B's file.
results_table.to_csv("results/results_person_a.csv", index=False)

# %% Step 13: Save both tuned models (the Streamlit app loads these)
# Same format as the other model scripts: see notebooks/common.py.
# Both are trained on ALL training data with their best CV settings.
if chosen_name == "Random Forest":
    forest = chosen_model                      # already trained in Step 7
else:
    forest = RandomForestClassifier(**rf_grid.best_params_, class_weight="balanced",
                                    random_state=SEED, n_jobs=-1)
    forest.fit(X_train, y_train)

save_bundle(forest, "Random Forest", "random_forest", rf_grid.best_params_,
            rf_grid.best_score_, X_train.columns)
save_bundle(tree, "Decision Tree", "decision_tree", tree_grid.best_params_,
            tree_grid.best_score_, X_train.columns)