"""
models/classifiers.py
---------------------
Defines all four classifier configurations used in the CV risk tool.

Clinical context:
  - Logistic Regression: interpretable baseline; coefficients map directly
    to log-odds of disease, making it popular in clinical scoring systems.
  - Random Forest: handles non-linear interactions (e.g., age × cholesterol);
    robust to outliers common in lab values.
  - XGBoost: gradient boosting captures complex feature interactions;
    scale_pos_weight compensates for class imbalance without SMOTE alone.
  - Neural Network: can learn latent representations but requires more data;
    early stopping prevents overfitting on the small Cleveland dataset.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from typing import Dict, Any


def get_classifiers(class_ratio: float) -> Dict[str, Any]:
    """
    Returns a dictionary of instantiated (but untrained) classifiers.

    Args:
        class_ratio: Ratio of negative to positive samples (n_neg / n_pos).
                     Used to set scale_pos_weight in XGBoost, which is
                     equivalent to class_weight='balanced' in sklearn.

    Returns:
        Dict mapping model name → sklearn-compatible classifier instance.
    """
    classifiers = {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            scale_pos_weight=class_ratio,   # compensates for imbalance
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        ),
        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(64, 32, 16),
            activation="relu",
            learning_rate_init=0.001,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
        ),
    }
    return classifiers


# Canonical display order for consistent UI layout
MODEL_ORDER = ["Logistic Regression", "Random Forest", "XGBoost", "Neural Network"]

# Color palette for plots — one distinct color per model
MODEL_COLORS = {
    "Logistic Regression": "#636EFA",
    "Random Forest":       "#EF553B",
    "XGBoost":             "#00CC96",
    "Neural Network":      "#FFA15A",
}