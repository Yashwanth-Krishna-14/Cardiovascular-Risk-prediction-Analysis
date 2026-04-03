import numpy as np
import pandas as pd
import streamlit as st
from typing import Dict, Any

def _get_risk_label(prob: float, threshold: float) -> tuple:
    """Returns risk label and CSS color based on threshold."""
    if prob >= threshold:
        return "HIGH RISK", "#e74c3c" # Red
    elif prob >= threshold - 0.15:
        return "BORDERLINE", "#f1c40f" # Yellow
    else:
        return "LOW RISK", "#2ecc71" # Green

def render_prediction_page(
    results: Dict[str, Dict[str, Any]],
    patient_input: Dict[str, Any],
) -> None:
    st.markdown("""
        <style>
        .patient-card {
            background-color: #ffffff;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            margin-bottom: 20px;
            border-top: 4px solid #3498db;
        }
        .model-card {
            background-color: #ffffff;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
            margin-bottom: 15px;
            text-align: center;
        }
        .ensemble-card {
            background-color: #f0f8ff;
            border-radius: 10px;
            padding: 24px;
            border: 2px solid #2980b9;
            text-align: center;
            margin-top: 20px;
        }
        </style>
    """, unsafe_allow_html=True)

    st.title("Cardiovascular Risk Prediction System")
    st.markdown("### Clinical Decision Support Tool (Research Use Only)")
    st.markdown("---")
    
    # ── Error handling for invalid input ──────────────────────────────────────
    if not isinstance(patient_input, dict):
        st.error("Invalid patient input")
        return
        
    expected_cols = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"]
    missing = [c for c in expected_cols if c not in patient_input]
    if missing:
        st.error("Invalid patient input")
        return

    # ── Transform patient input ───────────────────────────────────────────────
    first_model_name = next(iter(results))
    preprocessor = results[first_model_name]["preprocessor"]
    patient_df = pd.DataFrame([patient_input])

    try:
        patient_transformed = preprocessor.transform(patient_df)
    except Exception as e:
        st.error("Preprocessing failed due to feature mismatch.")
        st.write(f"**Expected columns:** {expected_cols}")
        st.write(f"**Received columns:** {list(patient_input.keys())}")
        return

    # ── Layout ────────────────────────────────────────────────────────────────
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("<div class='patient-card'>", unsafe_allow_html=True)
        st.markdown("#### Patient Summary")
        st.write(f"**Age:** {patient_input['age']} years")
        st.write(f"**Sex:** {'Male' if patient_input['sex']==1 else 'Female'}")
        st.write(f"**Blood Pressure:** {patient_input['trestbps']} mmHg")
        st.write(f"**Cholesterol:** {patient_input['chol']} mg/dL")
        st.write(f"**Max Heart Rate:** {patient_input['thalach']} bpm")
        st.write(f"**Diabetes status (fbs):** {'Yes' if patient_input['fbs']==1 else 'No'}")
        st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("### Decision Threshold")
        threshold = st.slider(
            "Classification Threshold",
            min_value=0.0, max_value=1.0, value=0.50, step=0.01,
            help="Threshold for HIGH RISK classification."
        )

    with col2:
        st.markdown("#### Model Predictions")
        
        # ── Compute per-model probabilities ───────────────────────────────────
        probs = {}
        for name in ["Logistic Regression", "Random Forest", "XGBoost", "Neural Net"]:
            if name not in results:
                continue
            model = results[name]["final_model"]
            try:
                if hasattr(model, "predict_proba"):
                    p = float(model.predict_proba(patient_transformed)[0, 1])
                else:
                    p = float(model.decision_function(patient_transformed)[0])
                probs[name] = np.clip(p, 0.0, 1.0)
            except Exception:
                probs[name] = 0.5
                
        if not probs:
            st.warning("No models found to predict.")
            return

        # Display models in grid
        model_cols = st.columns(2)
        for i, (name, prob) in enumerate(probs.items()):
            label, color = _get_risk_label(prob, threshold)
            with model_cols[i % 2]:
                st.markdown(f"""
                <div class='model-card'>
                    <h5 style='margin:0;color:#34495e'>{name}</h5>
                    <h2 style='margin:10px 0;color:{color};font-weight:bold;'>{prob*100:.2f}%</h2>
                    <div style='background-color:{color}22; padding:5px; border-radius:5px;'>
                        <strong style='color:{color}'>{label}</strong>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        
        # ── Ensemble Output ───────────────────────────────────────────────────
        ensemble_prob = float(np.mean(list(probs.values())))
        ens_label, ens_color = _get_risk_label(ensemble_prob, threshold)

        st.markdown(f"""
        <div class='ensemble-card'>
            <h4 style='margin:0;color:#2980b9'>Final Recommendation (Ensemble)</h4>
            <div style='display:flex; justify-content:center; align-items:center; gap:20px; margin-top:15px;'>
                <div>
                    <span style='font-size:14px; color:#7f8c8d'>Risk Probability</span>
                    <h1 style='margin:0;color:{ens_color}'>{ensemble_prob*100:.2f}%</h1>
                </div>
                <div style='border-left:2px solid #bdc3c7; height:50px;'></div>
                <div>
                    <span style='font-size:14px; color:#7f8c8d'>Classification</span>
                    <h2 style='margin:0;color:{ens_color}'>{ens_label}</h2>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Disclaimer ────────────────────────────────────────────────────────────
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("⚠️ **Disclaimer:** This tool is for academic research only. It is not approved for clinical diagnosis.")