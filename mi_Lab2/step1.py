# load_features.py
# Step 1: Load raw EEG channel features from features_raw.csv
# Input:  features_raw.csv (8,064 rows x 32 EEG channels)
# Output: results/features_clean.csv

import os
import pandas as pd

INPUT_FILE = "features_raw.csv"
OUT_DIR = "results"

# 32 EEG channels found in features_raw.csv
EEG_CHANNELS = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "Pz",
    "Fp2", "AF4", "Fz", "F4", "F8", "FC6", "FC2", "Cz",
    "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2",
]


def load_one_file(path):
    # Read CSV and drop trailing empty columns (e.g., 'Unnamed: 32' from trailing comma)
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    # Keep expected channels if present
    available_cols = [col for col in EEG_CHANNELS if col in df.columns]
    df = df[available_cols].copy()

    # Ensure numeric values
    for col in available_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def clean_features(df):
    # Drop completely empty rows if any exist
    df = df.dropna(how="all").reset_index(drop=True)
    return df


def load_all_data(input_path=INPUT_FILE):
    raw_df = load_one_file(input_path)
    print("Loaded file:", input_path, "| Raw shape:", raw_df.shape)

    df = clean_features(raw_df)
    print("Cleaned shape:", df.shape, "| Channels:", len(df.columns))
    print("Missing values total:", int(df.isna().sum().sum()))
    return df


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_all_data(INPUT_FILE)
    print("Data shape:", df.shape)
    print(df.describe().T[["count", "mean", "std", "min", "max"]].head())

    out_path = os.path.join(OUT_DIR, "features_clean.csv")
    df.to_csv(out_path, index=False)
    print("Saved ->", out_path)
