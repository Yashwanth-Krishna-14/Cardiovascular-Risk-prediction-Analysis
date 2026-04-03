"""
ui/dashboard.py
---------------
Comparative model performance dashboard with 4 tabs:
  1. ROC & PR Curves
  2. Calibration Analysis
  3. Feature Importance
  4. Threshold Analysis

All charts are interactive Plotly figures.
"""

import numpy as np
import pandas as pd
import streamlit as st
from typing import Dict, Any, List

from evaluation.metrics import (
    compute_roc, compute_pr, compute_brier_score,
    compute_youden_threshold, bootstrap_auc_ci,
    compute_threshold_metrics,
)
from evaluation.plots import (
    plot_roc_comparison, plot_pr_comparison,
    plot_calibration_comparison, plot_feature_importance,
    plot_threshold_analysis, plot_confusion_matrix,
    plot_delong_heatmap,
)
from models.classifiers import MODEL_ORDER, MODEL_COLORS


def render_dashboard(
    results: Dict[str, Dict[str, Any]],
    feature_names: List[str],
) -> None:
    """
    Renders the full comparison dashboard inside Streamlit tabs.

    Args:
        results:       Training results dict from train_all_models().
        feature_names: List of feature names after preprocessing.
    """
    st.title("📊 Model Comparison Dashboard")
    st.markdown(
        "Compare all 4 classifiers on out-of-fold predictions to get "
        "unbiased performance estimates."
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 ROC & PR Curves",
        "🎯 Calibration",
        "🔍 Feature Importance",
        "⚙️ Threshold Analysis",
    ])

    # ── Tab 1: ROC & PR ───────────────────────────────────────────────────────
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                plot_roc_comparison(results),
                use_container_width=True,
            )
        with col2:
            # Compute prevalence from first model's OOF labels
            first_name = next(iter(results))
            prevalence = float(np.mean(results[first_name]["oof_labels"]))
            st.plotly_chart(
                plot_pr_comparison(results, prevalence),
                use_container_width=True,
            )

        st.subheader("Summary Metrics Table")
        _render_metrics_table(results)

        st.subheader("DeLong Test — Pairwise AUC Comparison")
        st.markdown(
            "**p < 0.05** indicates a statistically significant difference "
            "between two models' AUC scores."
        )
        with st.spinner("Computing pairwise DeLong tests (bootstrap)…"):
            st.plotly_chart(
                plot_delong_heatmap(results),
                use_container_width=True,
            )

    # ── Tab 2: Calibration ────────────────────────────────────────────────────
    with tab2:
        st.plotly_chart(
            plot_calibration_comparison(results),
            use_container_width=True,
        )
        st.subheader("Brier Scores")
        st.markdown(
            "Lower Brier score = better probability calibration. "
            "A naïve classifier scores ~0.23 on this dataset."
        )
        brier_cols = st.columns(len(MODEL_ORDER))
        for col, name in zip(brier_cols, MODEL_ORDER):
            if name in results:
                bs = compute_brier_score(
                    results[name]["oof_labels"],
                    results[name]["oof_probs"],
                )
                col.metric(label=name, value=f"{bs:.4f}")

    # ── Tab 3: Feature Importance ─────────────────────────────────────────────
    with tab3:
        for name in MODEL_ORDER:
            if name not in results:
                continue
            st.subheader(name)
            fig = plot_feature_importance(
                results[name]["final_model"],
                feature_names,
                name,
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── Tab 4: Threshold Analysis ─────────────────────────────────────────────
    with tab4:
        selected_model = st.selectbox(
            "Select model",
            [n for n in MODEL_ORDER if n in results],
            key="thresh_model_select",
        )
        threshold = st.slider(
            "Decision Threshold",
            min_value=0.01, max_value=0.99, value=0.50, step=0.01,
            key="thresh_slider",
        )

        r = results[selected_model]
        labels = r["oof_labels"]
        probs  = r["oof_probs"]

        # Live metrics at chosen threshold
        m = compute_threshold_metrics(labels, probs, threshold)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sensitivity", f"{m['sensitivity']:.3f}")
        c2.metric("Specificity", f"{m['specificity']:.3f}")
        c3.metric("PPV",         f"{m['ppv']:.3f}")
        c4.metric("NPV",         f"{m['npv']:.3f}")

        col_left, col_right = st.columns(2)
        with col_left:
            st.plotly_chart(
                plot_threshold_analysis(labels, probs, selected_model),
                use_container_width=True,
            )
        with col_right:
            st.plotly_chart(
                plot_confusion_matrix(labels, probs, threshold, selected_model),
                use_container_width=True,
            )


def _render_metrics_table(results: Dict[str, Dict[str, Any]]) -> None:
    """
    Renders a styled summary table with AUC-ROC, 95% CI, AUPRC, and Brier Score
    for each model.

    Args:
        results: Training results dict.
    """
    rows = []
    for name in MODEL_ORDER:
        if name not in results:
            continue
        r = results[name]
        labels, probs = r["oof_labels"], r["oof_probs"]

        _, _, _, auc_score = compute_roc(labels, probs)
        ci_lo, ci_hi       = bootstrap_auc_ci(labels, probs, n_bootstrap=500)
        _, _, _, ap_score  = compute_pr(labels, probs)
        bs                 = compute_brier_score(labels, probs)

        rows.append({
            "Model":        name,
            "AUC-ROC":      f"{auc_score:.4f}",
            "95% CI":       f"[{ci_lo:.3f} – {ci_hi:.3f}]",
            "AUPRC":        f"{ap_score:.4f}",
            "Brier Score":  f"{bs:.4f}",
        })

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)