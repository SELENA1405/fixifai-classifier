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
python src/build_app_data.py    # small test-week files the dashboard reads
streamlit run app.py
```

`build_app_data.py` saves the test week with its features already built
(`data/app_test.parquet`, ~10 MB) so the dashboard runs without the full CSV.
Run it again after rebuilding the data. The trained models
(`results/model_*.joblib`, ~5 MB) are committed for the same reason.

| Page                      | Shows                                                       |
|---------------------------|-------------------------------------------------------------|
| 1. Overview               | The problem, the three classes, headline scores, key takeaways |
| 2. Data & method          | Pipeline, scenarios, features, time split, model selection  |
| 3. Results                | Model comparison, confusion matrix, accuracy per scenario, feature importance |
| 4. How the model decides  | Top of the tuned Decision Tree, explained                   |
| Make a prediction         | Upload 1-minute sensor readings (or use an example) and get a class + confidence for every minute |
| Timeline explorer         | Signals for any scenario + true vs. predicted class, with quick examples |
| Inspect a minute          | Model confidence for one minute vs. normal values           |

Switch between the models in the sidebar (it opens on the best CV score). The
takeaway sentences are computed from the results, so they stay correct after
retraining.

## Put it online (Streamlit Community Cloud)

The repo already has everything the dashboard needs (`data/*.parquet`, the
trained models, and pinned versions in `requirements.txt`).

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. **Create app** → pick this repo, the branch, and `app.py` as the main file.
3. Under **Advanced settings** choose **Python 3.13** (the models were saved
   with scikit-learn 1.7.2 on Python 3.13), then **Deploy**.

After retraining, commit the new `results/model_*.joblib` (and re-run
`src/build_app_data.py` if the data changed); the app redeploys on push.

## Layout

```
src/build_data.py        raw LBNL files -> data/may_combined.csv
src/build_app_data.py    data/may_combined.csv -> small data/*.parquet for the app
src/prepare_data.py      features + time-block train/test split (shared)
notebooks/common.py      shared tuning / testing / saving for every model
notebooks/model_trees.py Decision Tree + Random Forest
notebooks/logistic_regression.py, notebooks/gradient_boosting.py
app.py                   Streamlit entry point (navigation + sidebar)
dashboard/common.py      shared data/model loading, colours, helpers
dashboard/*.py           one file per dashboard page
.streamlit/config.toml   dashboard theme (fonts, berry & mauve colours)
assets/                  logo for the sidebar
results/                 outputs (csv/joblib are git-ignored)
```
