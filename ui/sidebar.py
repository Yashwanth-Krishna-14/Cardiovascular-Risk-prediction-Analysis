import streamlit as st
from typing import Dict, Any

CHEST_PAIN_MAP = {
    "Typical angina":    0,
    "Atypical angina":   1,
    "Non-anginal pain":  2,
    "Asymptomatic":      3,
}
RESTECG_MAP = {
    "Normal":            0,
    "ST-T abnormality":  1,
    "LV hypertrophy":    2,
}
SLOPE_MAP = {
    "Upsloping":         0,
    "Flat":              1,
    "Downsloping":       2,
}
THAL_MAP = {
    "Normal":            3,
    "Fixed defect":      6,
    "Reversible defect": 7,
}

def render_patient_form() -> None:
    st.sidebar.header("🫀 Patient Parameters")
    st.sidebar.markdown("Adjust values to match the patient's clinical profile.")

    with st.sidebar.expander("Demographics", expanded=True):
        age = st.number_input("Age (years)", min_value=29, max_value=77, value=54, step=1)
        sex_label = st.selectbox("Sex", ["Female", "Male"], index=1)
        sex = 1 if sex_label == "Male" else 0

    with st.sidebar.expander("Cardiac Symptoms", expanded=True):
        cp_label = st.selectbox("Chest Pain Type", list(CHEST_PAIN_MAP.keys()), index=0)
        cp = CHEST_PAIN_MAP[cp_label]
        exang_val = st.checkbox("Exercise-induced angina", value=False)
        exang = 1 if exang_val else 0
        oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=6.2, value=1.0, step=0.1)
        slope_label = st.selectbox("Slope of peak ST segment", list(SLOPE_MAP.keys()), index=0)
        slope = SLOPE_MAP[slope_label]

    with st.sidebar.expander("Vitals & Labs", expanded=True):
        trestbps = st.number_input("Resting Blood Pressure (mmHg)", min_value=94, max_value=200, value=130, step=1)
        chol = st.number_input("Serum Cholesterol (mg/dL)", min_value=126, max_value=564, value=246, step=1)
        fbs_val = st.checkbox("Fasting Blood Sugar > 120 mg/dL", value=False)
        fbs = 1 if fbs_val else 0
        thalach = st.number_input("Max Heart Rate Achieved", min_value=71, max_value=202, value=150, step=1)

    with st.sidebar.expander("Diagnostic Tests", expanded=True):
        restecg_label = st.selectbox("Resting ECG Results", list(RESTECG_MAP.keys()), index=0)
        restecg = RESTECG_MAP[restecg_label]
        ca = st.number_input("Number of Major Vessels (0–3)", min_value=0, max_value=3, value=0, step=1)
        thal_label = st.selectbox("Thalassemia", list(THAL_MAP.keys()), index=0)
        thal = THAL_MAP[thal_label]

    if st.sidebar.button("🫀 Predict Risk"):
        patient = {
            "age":      age,
            "sex":      sex,
            "cp":       cp,
            "trestbps": trestbps,
            "chol":     chol,
            "fbs":      fbs,
            "restecg":  restecg,
            "thalach":  thalach,
            "exang":    exang,
            "oldpeak":  oldpeak,
            "slope":    slope,
            "ca":       ca,
            "thal":     thal,
        }
        st.session_state["patient_input"] = patient
        st.session_state["predict_clicked"] = True