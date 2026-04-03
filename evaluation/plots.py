"""
evaluation/plots.py
--------------------
All Plotly chart generation functions for the CV Risk tool dashboard.

Uses Plotly (not matplotlib) so charts are interactive in Streamlit.
Each function returns a go.Figure that can be passed to st.plotly_chart().
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, Any, List, Optional

from evaluation.metrics import (
    compute_roc, compute_pr, compute_calibration,
    compute_threshold_metrics, bootstrap_auc_ci,
    delong_test,
)
from models.classifiers import MODEL_ORDER, MODEL_COLORS

# ── Constants ────────────────────────────────────────────────────────────────
PLOT_HEIGHT = 450
DIAGONAL_COLOR = "rgba(150,150,150,0.6)"
GRID_COLOR = "rgba(200,200,200,0.3)"


def _base_layout(title: str, xaxis_title: str, yaxis_title: str) -> dict:
    """Returns a consistent Plotly layout dict for all charts."""
    return dict(
        title=dict(text=title, font=dict(size=16)),
        xaxis=dict(title=xaxis_title, gridcolor=GRID_COLOR, range=[0, 1]),
        yaxis=dict(title=yaxis_title, gridcolor=GRID_COLOR, range=[0, 1]),
        height=PLOT_HEIGHT,
        legend=dict(x=0.01, y=0.01, bgcolor="rgba(255,255,255,0.8)"),
        paper_bgcolor="white",
        plot_bgcolor="rgba(248,248,255,0.5)",
        margin=dict(l=60, r=20, t=50, b=60),
    )


def plot_roc_comparison(results: Dict[str, Dict[str, Any]]) -> go.Figure:
    """
    Plots ROC curves for all 4 models with 95% bootstrap CI bands.

    Args:
        results: Training results dict from train_all_models().

    Returns:
        Plotly Figure with one trace per model + diagonal reference line.
    """
    fig = go.Figure()

    # Diagonal reference line (random classifier)
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        line=dict(color=DIAGONAL_COLOR, dash="dash", width=1.5),
        name="Random (AUC=0.50)",
        showlegend=True,
    ))

    for name in MODEL_ORDER:
        if name not in results:
            continue
        r = results[name]
        labels = r["oof_labels"]
        probs  = r["oof_probs"]
        fpr, tpr, thresholds, auc_score = compute_roc(labels, probs)
        ci_lo, ci_hi = bootstrap_auc_ci(labels, probs, n_bootstrap=500)
        color = MODEL_COLORS[name]

        # CI band (shaded area)
        # Approximate CI band by slightly widening the TPR envelope
        tpr_lo = np.clip(tpr - (auc_score - ci_lo), 0, 1)
        tpr_hi = np.clip(tpr + (ci_hi - auc_score), 0, 1)

        # Convert hex to rgba for transparency support in all Plotly versions
        if color.startswith("#"):
            r_c = int(color[1:3], 16)
            g_c = int(color[3:5], 16)
            b_c = int(color[5:7], 16)
            fill_color = f"rgba({r_c}, {g_c}, {b_c}, 0.15)"
        else:
            fill_color = color.replace(")", ",0.15)").replace("rgb", "rgba")

        fig.add_trace(go.Scatter(
            x=np.concatenate([fpr, fpr[::-1]]),
            y=np.concatenate([tpr_hi, tpr_lo[::-1]]),
            fill="toself",
            fillcolor=fill_color,
            line=dict(color="rgba(0,0,0,0)"),
            showlegend=False,
            hoverinfo="skip",
            name=f"{name} CI",
        ))

        # Main ROC curve
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode="lines",
            name=f"{name} (AUC={auc_score:.3f}, 95%CI [{ci_lo:.3f}–{ci_hi:.3f}])",
            line=dict(color=color, width=2.5),
        ))

    fig.update_layout(**_base_layout(
        "ROC Curves — All Models",
        "False Positive Rate (1 - Specificity)",
        "True Positive Rate (Sensitivity)",
    ))
    return fig


def plot_pr_comparison(
    results: Dict[str, Dict[str, Any]],
    prevalence: float,
) -> go.Figure:
    """
    Plots Precision-Recall curves for all 4 models.

    A horizontal baseline at the dataset prevalence represents the no-skill
    classifier (always predicts positive).

    Args:
        results:    Training results dict.
        prevalence: Positive class prevalence (n_pos / n_total).

    Returns:
        Plotly Figure.
    """
    fig = go.Figure()

    # Baseline (no-skill)
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[prevalence, prevalence],
        mode="lines",
        line=dict(color=DIAGONAL_COLOR, dash="dash", width=1.5),
        name=f"No-skill (AP={prevalence:.2f})",
    ))

    for name in MODEL_ORDER:
        if name not in results:
            continue
        r = results[name]
        precision, recall, _, ap_score = compute_pr(r["oof_labels"], r["oof_probs"])
        color = MODEL_COLORS[name]

        fig.add_trace(go.Scatter(
            x=recall, y=precision,
            mode="lines",
            name=f"{name} (AP={ap_score:.3f})",
            line=dict(color=color, width=2.5),
        ))

    fig.update_layout(**_base_layout(
        "Precision-Recall Curves — All Models",
        "Recall (Sensitivity)",
        "Precision (PPV)",
    ))
    return fig


def plot_calibration_comparison(results: Dict[str, Dict[str, Any]]) -> go.Figure:
    """
    Plots calibration curves (reliability diagrams) for all 4 models.

    A perfectly calibrated model lies on the diagonal. Curves above the
    diagonal are under-confident; curves below are over-confident.

    Args:
        results: Training results dict.

    Returns:
        Plotly Figure.
    """
    fig = go.Figure()

    # Perfect calibration diagonal
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        line=dict(color=DIAGONAL_COLOR, dash="dash", width=1.5),
        name="Perfect calibration",
    ))

    for name in MODEL_ORDER:
        if name not in results:
            continue
        r = results[name]
        frac_pos, mean_pred = compute_calibration(r["oof_labels"], r["oof_probs"])
        color = MODEL_COLORS[name]

        fig.add_trace(go.Scatter(
            x=mean_pred, y=frac_pos,
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=2),
            marker=dict(size=7),
        ))

    fig.update_layout(**_base_layout(
        "Calibration Curves (Reliability Diagram)",
        "Mean Predicted Probability",
        "Fraction of Positives",
    ))
    return fig


def plot_feature_importance(
    model: Any,
    feature_names: List[str],
    model_name: str,
) -> go.Figure:
    """
    Plots feature importances as a horizontal bar chart.

    Method depends on model type:
      - Random Forest / XGBoost: feature_importances_ attribute
      - Logistic Regression:     absolute coefficient values
      - Neural Network:          not available (returns message figure)

    Args:
        model:         Fitted model object.
        feature_names: List of feature name strings.
        model_name:    Name of the model (for display and method selection).

    Returns:
        Plotly Figure.
    """
    fig = go.Figure()

    if model_name == "Neural Network":
        fig.add_annotation(
            text="Feature importance is not available for Neural Networks.<br>"
                 "Consider using SHAP values on the Prediction page.",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(size=14),
        )
        fig.update_layout(height=300)
        return fig

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        importances = np.zeros(len(feature_names))

    # Sort by importance descending
    sorted_idx = np.argsort(importances)
    sorted_names = [feature_names[i] for i in sorted_idx]
    sorted_imp   = importances[sorted_idx]

    # Show top 20 to keep chart readable
    top_n = min(20, len(sorted_names))
    sorted_names = sorted_names[-top_n:]
    sorted_imp   = sorted_imp[-top_n:]

    fig.add_trace(go.Bar(
        x=sorted_imp,
        y=sorted_names,
        orientation="h",
        marker_color=MODEL_COLORS.get(model_name, "#636EFA"),
    ))

    x_label = (
        "Absolute Coefficient Value" if model_name == "Logistic Regression"
        else "Feature Importance (Gini / Gain)"
    )
    fig.update_layout(
        title=f"Feature Importance — {model_name}",
        xaxis_title=x_label,
        yaxis_title="Feature",
        height=max(350, top_n * 22),
        margin=dict(l=160, r=20, t=50, b=50),
        paper_bgcolor="white",
        plot_bgcolor="rgba(248,248,255,0.5)",
    )
    return fig


def plot_threshold_analysis(
    labels: np.ndarray,
    probs: np.ndarray,
    model_name: str,
) -> go.Figure:
    """
    Shows how Sensitivity, Specificity, PPV, and NPV vary across
    decision thresholds from 0 to 1.

    Args:
        labels:     True binary labels.
        probs:      Predicted probabilities.
        model_name: For the chart title.

    Returns:
        Plotly Figure with four metric lines.
    """
    thresholds = np.linspace(0.01, 0.99, 100)
    sens, spec, ppv, npv = [], [], [], []

    for t in thresholds:
        m = compute_threshold_metrics(labels, probs, t)
        sens.append(m["sensitivity"])
        spec.append(m["specificity"])
        ppv.append(m["ppv"])
        npv.append(m["npv"])

    fig = go.Figure()
    metrics_data = [
        ("Sensitivity (Recall)", sens, "#EF553B"),
        ("Specificity",          spec, "#636EFA"),
        ("PPV (Precision)",      ppv,  "#00CC96"),
        ("NPV",                  npv,  "#FFA15A"),
    ]
    for label, values, color in metrics_data:
        fig.add_trace(go.Scatter(
            x=thresholds, y=values,
            mode="lines", name=label,
            line=dict(color=color, width=2.2),
        ))

    fig.update_layout(
        title=f"Threshold Analysis — {model_name}",
        xaxis=dict(title="Decision Threshold", gridcolor=GRID_COLOR),
        yaxis=dict(title="Metric Value", gridcolor=GRID_COLOR, range=[0, 1]),
        height=PLOT_HEIGHT,
        legend=dict(x=0.01, y=0.01, bgcolor="rgba(255,255,255,0.8)"),
        paper_bgcolor="white",
        plot_bgcolor="rgba(248,248,255,0.5)",
        margin=dict(l=60, r=20, t=50, b=60),
    )
    return fig


def plot_confusion_matrix(
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    model_name: str = "",
) -> go.Figure:
    """
    Plots a confusion matrix heatmap at the specified threshold.

    Args:
        labels:     True binary labels.
        probs:      Predicted probabilities.
        threshold:  Decision boundary.
        model_name: For the chart title.

    Returns:
        Plotly heatmap Figure.
    """
    m = compute_threshold_metrics(labels, probs, threshold)
    matrix = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])

    annotations = [
        [f"TN<br>{m['tn']}", f"FP<br>{m['fp']}"],
        [f"FN<br>{m['fn']}", f"TP<br>{m['tp']}"],
    ]

    fig = go.Figure(go.Heatmap(
        z=matrix,
        x=["Predicted: No Disease", "Predicted: Disease"],
        y=["Actual: No Disease", "Actual: Disease"],
        colorscale="Blues",
        showscale=False,
        text=annotations,
        texttemplate="%{text}",
        textfont=dict(size=16),
    ))

    fig.update_layout(
        title=f"Confusion Matrix — {model_name} (threshold={threshold:.2f})",
        height=350,
        margin=dict(l=120, r=20, t=50, b=80),
        paper_bgcolor="white",
    )
    return fig


def plot_delong_heatmap(
    results: Dict[str, Dict[str, Any]],
) -> go.Figure:
    """
    Plots a 4×4 heatmap of pairwise DeLong test p-values.

    p < 0.05 suggests a statistically significant difference between two models.

    Args:
        results: Training results dict.

    Returns:
        Plotly heatmap Figure.
    """
    names = [n for n in MODEL_ORDER if n in results]
    n = len(names)
    p_matrix = np.ones((n, n))

    for i in range(n):
        for j in range(n):
            if i != j:
                p_val = delong_test(
                    results[names[i]]["oof_labels"],
                    results[names[i]]["oof_probs"],
                    results[names[j]]["oof_probs"],
                    n_bootstrap=500,
                )
                p_matrix[i, j] = p_val

    text_vals = [
        [f"{p_matrix[i, j]:.3f}" if i != j else "—" for j in range(n)]
        for i in range(n)
    ]

    fig = go.Figure(go.Heatmap(
        z=p_matrix,
        x=names, y=names,
        colorscale="RdYlGn_r",
        zmin=0, zmax=0.2,
        text=text_vals,
        texttemplate="%{text}",
        textfont=dict(size=13),
        showscale=True,
        colorbar=dict(title="p-value"),
    ))

    fig.update_layout(
        title="Pairwise DeLong Test p-values (AUC comparison)",
        height=380,
        margin=dict(l=140, r=20, t=50, b=120),
        paper_bgcolor="white",
        xaxis=dict(tickangle=-30),
    )
    return fig