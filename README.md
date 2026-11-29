# fixifai-classifier

Classifies minutes of air-handling-unit (AHU) data as **fault-free**, **damper stuck**
or **sensor bias**, using a Decision Tree and a Random Forest trained on the
LBNL FDD dataset (single-duct AHU, May 2018,
1-minute resolution). Includes a Streamlit dashboard for exploring the results.

## Setup

```bash
pip install -r requirements.txt     # or use Anaconda, which already has most of these
```

Run every command from this folder (the repo's main folder).

## 1. Build the data

`data/may_combined.csv` is not in git (it is ~114 MB). Rebuild it from the raw
LBNL `*_annual.csv` files:

```bash
python src/build_data.py --raw <folder with the LBNL SDAHU csv files>
```

It keeps May 2018 from 9 scenarios: fault-free, damper stuck at 10/25/75/100 %,
and `coi_bias` at -4/-2/+2/+4.

Check the train/test split:

```bash
python src/prepare_data.py
```

| Part  | Dates      | Use                                   |
|-------|------------|---------------------------------------|
| Train | May 1-23   | model fitting + grouped cross-validation |
| Gap   | May 24     | dropped, so rolling windows can't leak |
| Test  | May 25-31  | used once, on the chosen model         |

## 2. Train the models

```bash
python notebooks/model_trees.py           # Decision Tree + Random Forest
python notebooks/logistic_regression.py   # Logistic Regression (scaled)
python notebooks/gradient_boosting.py     # HistGradientBoosting
```

Every script tunes its model with the **same grouped (time-block) cross-validation**
on the training data (`notebooks/common.py`), so the CV scores compare fairly. Each
then trains on all training data, evaluates once on the test week, and saves
`results/model_<name>.joblib` plus score tables and plots. The dashboard picks
up every saved model automatically and ranks them by CV score.

## 3. Open the dashboard

```bash
streamlit run app.py
```

| Page                      | Shows                                                       |
|---------------------------|-------------------------------------------------------------|
| 1. Overview               | The problem, the three classes, headline scores, key takeaways |
| 2. Data & method          | Pipeline, scenarios, features, time split, model selection  |
| 3. Results                | Model comparison, confusion matrix, accuracy per scenario, feature importance |
| 4. How the model decides  | Top of the tuned Decision Tree, explained                   |
| Timeline explorer         | Signals for any scenario + true vs. predicted class, with quick examples |
| Inspect a minute          | Model confidence for one minute vs. normal values           |

Switch between the models in the sidebar (it opens on the best CV score). The
takeaway sentences are computed from the results, so they stay correct after
retraining.

## Layout

```
src/build_data.py        raw LBNL files -> data/may_combined.csv
src/prepare_data.py      features + time-block train/test split (shared)
notebooks/common.py      shared tuning / testing / saving for every model
notebooks/model_trees.py Decision Tree + Random Forest
notebooks/logistic_regression.py, notebooks/gradient_boosting.py
app.py                   Streamlit entry point (navigation + sidebar)
dashboard/common.py      shared data/model loading, colours, helpers
dashboard/*.py           one file per dashboard page
.streamlit/config.toml   dashboard theme (fonts, colours, dark sidebar)
assets/                  logo for the sidebar
results/                 outputs (csv/joblib are git-ignored)
```
