# ============================================================
# FIXIFAI - GRADIENT BOOSTING BASELINE
# Air Handling System Fault Detection
#
# Loading, cross validation, testing and saving are shared
# with the other models: see common.py
# ============================================================

from sklearn.ensemble import HistGradientBoostingClassifier

from common import SEED, run_model


# ============================================================
# MODEL + HYPERPARAMETER GRID
# ============================================================

run_model(
    name="Gradient Boosting",
    slug="gradient_boosting",
    classifier=HistGradientBoostingClassifier(
        class_weight="balanced",
        random_state=SEED
    ),
    # tuning learning rate, number of iterations and max depth
    param_grid={
        "classifier__learning_rate": [0.05, 0.1, 0.2],
        "classifier__max_iter": [100, 200],
        "classifier__max_depth": [3, 5, 10]
    },
    scale=True,  # kept from the original script
    # HistGradientBoosting already uses all CPU cores by itself; running
    # the grid search in parallel as well overloads the machine.
    grid_jobs=1
)