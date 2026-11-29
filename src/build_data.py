"""
build_data.py - rebuild data/may_combined.csv from the raw LBNL SDAHU files.

The raw dataset (LBNL FDD Data Sets, single-duct AHU) has one CSV per fault
scenario, each covering all of 2018 at 1-minute resolution. This script keeps
May only, tags every row with its fault_type / fault_level, and stacks the
nine scenarios into one file that src/prepare_data.py reads.

    python src/build_data.py --raw <folder with the LBNL *_annual.csv files>

Run it from the repo's main folder. By default it refuses to overwrite an
existing output file; pass --force to replace it.
"""
import argparse
import os
import sys

import pandas as pd

DEFAULT_RAW = "../LBNL_FDD_Data_Sets_SDAHU_all_3/LBNL_FDD_Dataset_SDAHU"
DEFAULT_OUT = "data/may_combined.csv"
MONTH = 5   # May

# raw file -> (fault_type, fault_level)
SCENARIOS = [
    ("AHU_annual.csv",                    "normal",       0.0),
    ("damper_stuck_010_annual.csv",       "damper_stuck", 0.10),
    ("damper_stuck_025_annual.csv",       "damper_stuck", 0.25),
    ("damper_stuck_075_annual.csv",       "damper_stuck", 0.75),
    ("damper_stuck_100_annual_short.csv", "damper_stuck", 1.00),
    ("coi_bias_-4_annual.csv",            "coi_bias",    -4.0),
    ("coi_bias_-2_annual.csv",            "coi_bias",    -2.0),
    ("coi_bias_2_annual.csv",             "coi_bias",     2.0),
    ("coi_bias_4_annual.csv",             "coi_bias",     4.0),
]


def build(raw_dir: str, month: int = MONTH) -> pd.DataFrame:
    parts = []
    for fname, fault_type, level in SCENARIOS:
        path = os.path.join(raw_dir, fname)
        if not os.path.exists(path):
            sys.exit(f"Missing raw file: {path}")
        d = pd.read_csv(path, parse_dates=["Datetime"])
        d = d[d["Datetime"].dt.month == month].copy()
        d.insert(1, "fault_type", fault_type)
        d.insert(2, "fault_level", level)
        print(f"  {fname:36s} {len(d):6d} rows")
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--raw", default=DEFAULT_RAW, help="folder with the raw LBNL CSVs")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output CSV path")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output")
    args = ap.parse_args()

    if os.path.exists(args.out) and not args.force:
        sys.exit(f"{args.out} already exists - pass --force to overwrite it.")

    df = build(args.raw)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows x {df.shape[1]} columns -> {args.out}")
