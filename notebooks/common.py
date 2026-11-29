# ============================================================
# FIXIFAI - SHARED TRAINING & EVALUATION STEPS
#
# The model scripts in this folder (logistic_regression.py,
# gradient_boosting.py, and the saving step of model_trees.py)
# use the functions in this file, so all models are loaded,
# tuned, tested and saved the same way.
#
#   tune_model()      model selection on TRAINING data only
#   finalize_model()  train on all training data, test ONCE, save
#   run_model()       both steps, for a script with one model
#   save_bundle()     save a model in the format app.py loads
#
# Run the scripts from the repo's main folder, e.g.
#   python notebooks/logistic_regression.py
#
# Random Seed: SEED from prepare_data.py
# Cross Validation: GroupKFold (Time-block grouped CV)
# ============================================================

import os
import sys
import json
import joblib
import pandas as pd

from joblib import parallel_backend
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

sys.path.append("src")            # lets Python find src/prepare_data.py
from prepare_data import load_split, SEED, DATA_FILE  # noqa: E402,F401


# ============================================================
# CONFIGURATION (change paths here, once, for all models)
# ============================================================

RESULTS_ROOT = "results"          # csv / json / png outputs, one folder per model
MODEL_DIR = "results"             # trained models: results/model_<slug>.joblib

CLASS_NAMES = [
    "fault_free",
    "damper_stuck",
    "sensor_bias"
]

# The coi_bias fault is stored under this class name
COI_CLASS = "sensor_bias"

N_SPLITS = 5          # GroupKFold folds
GROUP_DAYS = 5        # days per time block
SUBSAMPLE_STEP = 5    # tune on every 5th row


# ============================================================
# STEP 1: LOAD THE SHARED TRAIN / TEST SPLIT
# ============================================================

def load_data(data_file=DATA_FILE):
    """Load the prepared split once. Returns a dict used by the steps below."""
    print("Loading prepared training and testing data...")

    X_train, y_train, X_test, y_test, info_train, info_test = load_split(
        data_file
    )

    print("\nDataset Information")
    print("-------------------")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)

    print("\nTraining Classes:")
    print(y_train.value_counts())

    print("\nTesting Classes:")
    print(y_test.value_counts())

    return {
        "X_train": X_train, "y_train": y_train,
        "X_test": X_test, "y_test": y_test,
        "info_train": info_train, "info_test": info_test,
    }


# ============================================================
# STEP 2: MODEL SELECTION (training data only)
# ============================================================

def build_pipeline(classifier, scale):
    """Pipeline with a 'classifier' step, plus a 'scaler' step if scale."""
    steps = []
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def tune_model(name, slug, classifier, param_grid, scale, data, grid_jobs=-1):
    """Grouped cross-validation grid search. Uses NO test data.

    name        display name, e.g. "Logistic Regression"
    slug        file/folder name, e.g. "logistic_regression"
    classifier  the sklearn estimator (not yet fitted)
    param_grid  GridSearchCV grid; keys start with "classifier__"
    scale       True to put a StandardScaler before the classifier
    data        result of load_data()
    grid_jobs   parallel grid-search jobs. Use 1 for models that already
                use all CPU cores themselves (gradient boosting), so the
                two levels of parallelism do not fight each other

    Returns a "candidate" dict to pass to finalize_model().
    """
    results_dir = f"{RESULTS_ROOT}/{slug}"
    os.makedirs(results_dir, exist_ok=True)

    # Groups = blocks of ~5 days (May 1-4, 5-9, 10-14, 15-19, 20-23).
    # Each fold holds out whole blocks of time, so minutes next to each
    # other never end up in both train and validation.
    # (Same groups and subsample as model_trees.py, so scores compare.)
    groups = data["info_train"]["Datetime"].dt.day // GROUP_DAYS

    # every 5th minute only, to keep tuning fast
    X_small = data["X_train"].iloc[::SUBSAMPLE_STEP]
    y_small = data["y_train"].iloc[::SUBSAMPLE_STEP]
    groups_small = groups.iloc[::SUBSAMPLE_STEP]

    print(f"\nRunning GridSearchCV with GroupKFold for {name}...")
    grid = GridSearchCV(
        estimator=build_pipeline(classifier, scale),
        param_grid=param_grid,
        scoring="f1_macro",
        cv=GroupKFold(n_splits=N_SPLITS),
        n_jobs=grid_jobs
    )
    with parallel_backend("threading"):
        grid.fit(X_small, y_small, groups=groups_small)

    print(f"{name} Best Settings:", grid.best_params_)
    print(f"{name} CV Macro-F1:", round(grid.best_score_, 4))

    pd.DataFrame(grid.cv_results_).to_csv(
        f"{results_dir}/{slug}_cv_results.csv", index=False
    )
    pd.DataFrame([{
        "model": name,
        "best_settings": str(grid.best_params_),
        "cv_macro_f1": round(grid.best_score_, 4)
    }]).to_csv(f"{results_dir}/{slug}_cv_summary.csv", index=False)

    return {
        "name": name, "slug": slug, "scale": scale,
        "grid": grid, "data": data, "results_dir": results_dir,
    }


# ============================================================
# STEP 3: TEST SET EVALUATION
# ============================================================

def evaluate(model, X_test, y_test):
    """Predict the test set and return all metrics in one dict."""
    y_pred = model.predict(X_test)

    report_dict = classification_report(
        y_test, y_pred, labels=CLASS_NAMES,
        output_dict=True, zero_division=0
    )
    print(classification_report(
        y_test, y_pred, labels=CLASS_NAMES, zero_division=0
    ))

    macro = {"labels": CLASS_NAMES, "average": "macro", "zero_division": 0}

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_precision": precision_score(y_test, y_pred, **macro),
        "macro_recall": recall_score(y_test, y_pred, **macro),
        "macro_f1": f1_score(y_test, y_pred, **macro),
        "coi_precision": report_dict[COI_CLASS]["precision"],
        "report": report_dict,
        "y_pred": y_pred,
    }

    print("\nFinal Test Performance")
    print("----------------------")
    print("Accuracy:", round(metrics["accuracy"], 4))
    print("Macro Precision:", round(metrics["macro_precision"], 4))
    print("Macro Recall:", round(metrics["macro_recall"], 4))
    print("Macro F1:", round(metrics["macro_f1"], 4))
    print("COI Precision:", round(metrics["coi_precision"], 4))

    return metrics


# ============================================================
# SAVING (one format for every model, read by app.py)
# ============================================================

def save_bundle(model, name, slug, settings, cv_macro_f1, features):
    """Save a trained model plus what the dashboard needs to use it.

    settings     best hyperparameters (the "classifier__" prefix is dropped)
    cv_macro_f1  grouped-CV score from model selection (training data only)
    """
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = f"{MODEL_DIR}/model_{slug}.joblib"
    joblib.dump({
        "model": model, "name": name, "slug": slug,
        "settings": {k.replace("classifier__", ""): v for k, v in settings.items()},
        "cv_macro_f1": float(cv_macro_f1), "features": list(features),
        "classes": CLASS_NAMES, "seed": SEED,
    }, path, compress=3)
    print("Saved", name, "->", path)
    return path


# ============================================================
# STEP 4: FINAL TRAINING + FINAL TEST (test set used once)
# ============================================================

def finalize_model(candidate):
    """Train the tuned model on ALL training data, test it once, save it.

    Returns a dict: model, grid, metrics, data, results_dir,
    model_path, config_path, name, slug.
    """
    name, slug = candidate["name"], candidate["slug"]
    grid, data = candidate["grid"], candidate["data"]
    results_dir = candidate["results_dir"]

    print(f"\nTraining Final {name} Model on Full Training Data...")
    model = grid.best_estimator_
    model.fit(data["X_train"], data["y_train"])
    print("Training completed!")

    print("\nPredicting Test Dataset...")
    metrics = evaluate(model, data["X_test"], data["y_test"])

    result_row = {
        "model": f"{name} {grid.best_params_}",
        "cv_macro_f1": grid.best_score_,
        "accuracy": metrics["accuracy"],
        "precision_macro": metrics["macro_precision"],
        "recall_macro": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
    }
    for class_name in CLASS_NAMES:
        result_row[f"precision_{class_name}"] = \
            metrics["report"][class_name]["precision"]
        result_row[f"recall_{class_name}"] = \
            metrics["report"][class_name]["recall"]

    test_results = pd.DataFrame([result_row])
    test_results.to_csv(
        f"{results_dir}/{slug}_test_results.csv", index=False
    )
    print("\nFinal Test Results:")
    print(test_results.round(4).to_string(index=False))

    model_path = save_bundle(model, name, slug, grid.best_params_,
                             grid.best_score_, data["X_train"].columns)

    config_path = f"{results_dir}/{slug}_config.json"
    configuration = {
        "model": name,
        "best_hyperparameters": grid.best_params_,
        "random_state": SEED,
        "cross_validation":
            f"GroupKFold (n_splits={N_SPLITS}, day // {GROUP_DAYS} blocks)",
        "scaling": "StandardScaler" if candidate["scale"] else "none",
        "class_weight": "balanced",
        "classes": CLASS_NAMES,
        "fault_scenario": "Cooling Coil Bias (COI)",
        "test_accuracy": metrics["accuracy"],
        "test_macro_precision": metrics["macro_precision"],
        "test_macro_f1": metrics["macro_f1"],
        "test_coi_precision": metrics["coi_precision"],
    }
    with open(config_path, "w") as file:
        json.dump(configuration, file, indent=4, default=str)

    print("\n================================================")
    print(f"{name.upper()} TRAINING COMPLETED")
    print("================================================")
    print("CV Results:", f"{results_dir}/{slug}_cv_summary.csv")
    print("Test Results:", f"{results_dir}/{slug}_test_results.csv")
    print("Trained Model:", model_path)
    print("================================================")

    return {
        "name": name, "slug": slug,
        "model": model, "grid": grid, "metrics": metrics, "data": data,
        "results_dir": results_dir, "model_path": model_path,
        "config_path": config_path,
    }


def run_model(name, slug, classifier, param_grid, scale, data=None,
              grid_jobs=-1):
    """Tune, train, test and save one model (for one-model scripts)."""
    if data is None:
        data = load_data()
    return finalize_model(
        tune_model(name, slug, classifier, param_grid, scale, data,
                   grid_jobs=grid_jobs)
    )


def add_to_config(result, **extra):
    """Add extra fields to a model's saved config JSON."""
    with open(result["config_path"]) as file:
        configuration = json.load(file)
    configuration.update(extra)
    with open(result["config_path"], "w") as file:
        json.dump(configuration, file, indent=4, default=str)
