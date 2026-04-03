"""
preprocessing/pipeline.py
--------------------------
Builds the full sklearn preprocessing pipeline for the UCI Cleveland dataset.

Pipeline steps:
  1. Median imputation for all features (handles the ~6 missing values in ca/thal)
  2. StandardScaler for numeric features
  3. OneHotEncoder for categorical features (cp, restecg, slope, thal)

Note: SMOTE is NOT applied here — it is applied inside the training loop on
each cross-validation fold to prevent data leakage.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from data.load_data import CATEGORICAL_FEATURES, NUMERIC_FEATURES

# ── Constants ────────────────────────────────────────────────────────────────
TEST_SIZE = 0.20       # 80/20 train-test split
RANDOM_STATE = 42
CV_FOLDS = 5


def build_preprocessor() -> ColumnTransformer:
    """
    Constructs a ColumnTransformer that applies:
      - Median imputation + StandardScaler to numeric features
      - Median imputation + OneHotEncoder to categorical features

    Median imputation is clinically safer than mean when distributions are
    skewed (e.g., cholesterol, oldpeak).

    Returns:
        A ColumnTransformer (not yet fitted).
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """
    Extracts human-readable feature names after the ColumnTransformer is fitted.

    Args:
        preprocessor: A fitted ColumnTransformer.

    Returns:
        List of feature name strings (numeric names + OHE category names).
    """
    ohe = preprocessor.named_transformers_["cat"]["encoder"]
    cat_feature_names = list(
        ohe.get_feature_names_out(CATEGORICAL_FEATURES)
    )
    return NUMERIC_FEATURES + cat_feature_names


def prepare_data(
    X: pd.DataFrame,
    y: pd.Series,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, ColumnTransformer]:
    """
    Performs a stratified train/test split and returns raw (unscaled) splits
    plus an unfitted preprocessor.

    SMOTE and preprocessing fitting happen inside the cross-validation loop
    in models/train.py to avoid any leakage.

    Args:
        X: Feature DataFrame.
        y: Binary target Series.

    Returns:
        X_train, X_test, y_train, y_test, preprocessor (unfitted)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    preprocessor = build_preprocessor()
    return X_train, X_test, y_train, y_test, preprocessor