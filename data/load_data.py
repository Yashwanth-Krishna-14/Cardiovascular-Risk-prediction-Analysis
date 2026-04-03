"""
data/load_data.py
-----------------
Handles downloading and loading the UCI Cleveland Heart Disease dataset.

The dataset contains 303 patient records with 13 clinical features and a
target variable indicating presence (1) or absence (0) of heart disease.
"""

import os
import requests
import pandas as pd
import numpy as np
from typing import Tuple

# ── Constants ────────────────────────────────────────────────────────────────
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DATA_PATH = os.path.join(DATA_DIR, "cleveland.csv")

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope",
    "ca", "thal", "target",
]

# Categorical features that need special encoding
CATEGORICAL_FEATURES = ["cp", "restecg", "slope", "thal"]

# Numeric features to be scaled
NUMERIC_FEATURES = [
    "age", "sex", "trestbps", "chol", "fbs",
    "thalach", "exang", "oldpeak", "ca",
]


def download_data(url: str = DATA_URL, save_path: str = DATA_PATH) -> None:
    """
    Downloads the UCI Cleveland dataset from the given URL and saves it locally.

    Args:
        url: Direct URL to the processed.cleveland.data file.
        save_path: Local path where the CSV will be saved.

    Raises:
        requests.HTTPError: If the download fails.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    print(f"Downloading dataset from {url} ...")
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    with open(save_path, "w") as f:
        f.write(response.text)
    print(f"Dataset saved to {save_path}")


def load_data(data_path: str = DATA_PATH) -> pd.DataFrame:
    """
    Loads the UCI Cleveland Heart Disease dataset, applying cleaning steps:
      - Replaces '?' with NaN (the UCI format uses '?' for missing values)
      - Enforces numeric dtypes
      - Binarises the target: 0 = no disease, 1 = disease (original values 1–4)

    Args:
        data_path: Path to the local CSV file.

    Returns:
        A clean pandas DataFrame with proper dtypes and a binary target column.
    """
    if not os.path.exists(data_path):
        download_data(save_path=data_path)

    df = pd.read_csv(data_path, header=None, names=COLUMN_NAMES, na_values="?")

    # ── Enforce numeric dtypes ────────────────────────────────────────────────
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── Binarise target: original dataset encodes 0=no disease, 1–4=disease ──
    # Clinically, any stenosis (values 1–4) counts as "disease present"
    df["target"] = (df["target"] > 0).astype(int)

    # ── Diagnostic output ─────────────────────────────────────────────────────
    print(f"\nDataset shape: {df.shape}")
    print(f"Missing values per column:\n{df.isnull().sum()}")
    class_counts = df["target"].value_counts().sort_index()
    print(
        f"Class distribution: "
        f"No disease={class_counts.get(0, 0)}, "
        f"Disease={class_counts.get(1, 0)}"
    )

    return df


def get_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Splits a loaded DataFrame into feature matrix X and binary target y.

    Args:
        df: Clean DataFrame returned by load_data().

    Returns:
        X: Feature DataFrame (13 columns).
        y: Binary target Series.
    """
    X = df.drop(columns=["target"])
    y = df["target"]
    return X, y