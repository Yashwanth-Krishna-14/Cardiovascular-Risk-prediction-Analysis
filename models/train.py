"""
models/train.py
---------------
Training loop with stratified 5-fold cross-validation, SMOTE oversampling,
and final model fitting on the full training set.

Design decisions:
  - Preprocessing (imputation + scaling) is fitted on the TRAINING fold only
    to prevent data leakage into the validation fold.
  - SMOTE is applied AFTER preprocessing and only to the training fold,
    so synthetic samples are in the transformed feature space.
  - Out-of-fold (OOF) predictions are concatenated to form unbiased
    probability estimates for evaluation.
  - A final model is trained on the entire training set for deployment.
"""

import numpy as np
import pandas as pd
import streamlit as st
from typing import Dict, Any, Tuple

from sklearn.model_selection import StratifiedKFold
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE

from models.classifiers import get_classifiers, MODEL_ORDER
from preprocessing.pipeline import CV_FOLDS

# ── Constants ────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
SMOTE_K_NEIGHBORS = 5   # k for SMOTE; reduce if minority class is very small


def _compute_class_ratio(y: pd.Series) -> float:
    """
    Computes the negative-to-positive class ratio for XGBoost's
    scale_pos_weight parameter.

    Args:
        y: Binary target series.

    Returns:
        Float ratio (n_negatives / n_positives).
    """
    counts = y.value_counts()
    return float(counts.get(0, 1)) / float(counts.get(1, 1))


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    preprocessor: ColumnTransformer,
) -> Dict[str, Dict[str, Any]]:
    """
    Trains all 4 classifiers using stratified K-fold CV + SMOTE, then fits
    final models on the full training set.

    Args:
        X_train: Raw training feature DataFrame.
        y_train: Training target Series.
        X_test:  Raw test feature DataFrame.
        y_test:  Test target Series.
        preprocessor: Unfitted ColumnTransformer (fitted per fold).

    Returns:
        results: Dict keyed by model name, each value containing:
            - "oof_probs":    np.ndarray of out-of-fold predicted probabilities
            - "oof_labels":   np.ndarray of corresponding true labels
            - "test_probs":   np.ndarray of probabilities on the held-out test set
            - "test_labels":  np.ndarray of true test labels
            - "final_model":  Classifier fitted on all of X_train (preprocessed)
            - "preprocessor": ColumnTransformer fitted on all of X_train
    """
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    class_ratio = _compute_class_ratio(y_train)
    classifiers = get_classifiers(class_ratio)

    # Initialise storage
    oof_probs  = {name: np.zeros(len(y_train)) for name in MODEL_ORDER}
    oof_labels = {name: np.zeros(len(y_train)) for name in MODEL_ORDER}

    X_train_arr = X_train.values
    y_train_arr = y_train.values

    total_steps = CV_FOLDS * len(MODEL_ORDER)
    step = 0

    progress_bar = st.progress(0, text="Training models…")

    # ── Cross-validation loop ─────────────────────────────────────────────────
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train_arr, y_train_arr)):
        X_fold_train, X_fold_val = X_train_arr[train_idx], X_train_arr[val_idx]
        y_fold_train, y_fold_val = y_train_arr[train_idx], y_train_arr[val_idx]

        # Fit preprocessor on this fold's training data only
        import copy
        fold_prep = copy.deepcopy(preprocessor)
        X_fold_train_t = fold_prep.fit_transform(
            pd.DataFrame(X_fold_train, columns=X_train.columns)
        )
        X_fold_val_t = fold_prep.transform(
            pd.DataFrame(X_fold_val, columns=X_train.columns)
        )

        # Apply SMOTE to the transformed training fold
        # k_neighbors is capped to avoid errors on very small minority classes
        minority_count = int(np.sum(y_fold_train == 1))
        k = min(SMOTE_K_NEIGHBORS, minority_count - 1) if minority_count > 1 else 1
        if minority_count > 1:
            smote = SMOTE(k_neighbors=k, random_state=RANDOM_STATE)
            X_resampled, y_resampled = smote.fit_resample(X_fold_train_t, y_fold_train)
        else:
            X_resampled, y_resampled = X_fold_train_t, y_fold_train

        for name in MODEL_ORDER:
            clf = get_classifiers(class_ratio)[name]  # fresh instance per fold
            clf.fit(X_resampled, y_resampled)

            # Predict probabilities; fall back to decision_function if needed
            if hasattr(clf, "predict_proba"):
                fold_probs = clf.predict_proba(X_fold_val_t)[:, 1]
            else:
                fold_probs = clf.decision_function(X_fold_val_t)

            oof_probs[name][val_idx]  = fold_probs
            oof_labels[name][val_idx] = y_fold_val

            step += 1
            progress_bar.progress(
                step / total_steps,
                text=f"Fold {fold_idx + 1}/{CV_FOLDS} — {name}",
            )

    progress_bar.progress(1.0, text="Fitting final models on full training set…")

    # ── Final models on full training set ────────────────────────────────────
    import copy
    final_prep = copy.deepcopy(preprocessor)
    X_train_full_t = final_prep.fit_transform(X_train)
    X_test_t       = final_prep.transform(X_test)

    # Apply SMOTE to full training set
    minority_count_full = int(np.sum(y_train_arr == 1))
    k_full = min(SMOTE_K_NEIGHBORS, minority_count_full - 1)
    if minority_count_full > 1:
        smote_full = SMOTE(k_neighbors=k_full, random_state=RANDOM_STATE)
        X_train_sm, y_train_sm = smote_full.fit_resample(X_train_full_t, y_train_arr)
    else:
        X_train_sm, y_train_sm = X_train_full_t, y_train_arr

    results = {}
    for name in MODEL_ORDER:
        clf_final = get_classifiers(class_ratio)[name]
        clf_final.fit(X_train_sm, y_train_sm)

        if hasattr(clf_final, "predict_proba"):
            test_probs = clf_final.predict_proba(X_test_t)[:, 1]
        else:
            test_probs = clf_final.decision_function(X_test_t)

        results[name] = {
            "oof_probs":    oof_probs[name],
            "oof_labels":   oof_labels[name],
            "test_probs":   test_probs,
            "test_labels":  y_test.values,
            "final_model":  clf_final,
            "preprocessor": final_prep,
        }

    progress_bar.progress(1.0, text="✅ All models trained!")
    return results