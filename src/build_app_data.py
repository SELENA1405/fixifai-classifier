"""
build_app_data.py - the small data files the dashboard needs, so it can run
without the full 114 MB CSV (for example on Streamlit Community Cloud).

    python src/build_app_data.py

Writes (both are committed to git):
    data/app_test.parquet          test week (May 25-31), features already built
    data/app_train_counts.parquet  training minutes per scenario (for one table)

Run it again whenever data/may_combined.csv or the features change.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import (DATA_FILE, GAP_START, TEST_START,  # noqa: E402
                          add_features, feature_columns, load_raw)

ROOT = Path(__file__).resolve().parents[1]
APP_TEST = ROOT / "data" / "app_test.parquet"
APP_COUNTS = ROOT / "data" / "app_train_counts.parquet"
META = ["Datetime", "fault_type", "fault_level", "scenario", "label"]


def split_for_app(df):
    """From the featured data: (test-week rows, training minutes per scenario)."""
    test = df.loc[df["Datetime"] >= TEST_START, META + feature_columns(df)]
    counts = (df[df["Datetime"] < GAP_START]
              .groupby(["fault_type", "fault_level"]).size()
              .rename("train_minutes").reset_index())
    return test.reset_index(drop=True), counts


if __name__ == "__main__":
    test, counts = split_for_app(add_features(load_raw(ROOT / DATA_FILE)))
    test.to_parquet(APP_TEST, index=False, compression="zstd")
    counts.to_parquet(APP_COUNTS, index=False)
    print(f"{APP_TEST.relative_to(ROOT)}: {len(test):,} rows, "
          f"{APP_TEST.stat().st_size / 1e6:.1f} MB")
    print(f"{APP_COUNTS.relative_to(ROOT)}: {len(counts)} scenarios")
