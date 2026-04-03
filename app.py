import streamlit as st
import pandas as pd
import numpy as np

# ── Page config must be the FIRST Streamlit call ──────────────────────────────
st.set_page_config(
    page_title="CV Risk Classifier",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

from data.load_data import load_data, get_features_and_target
from preprocessing.pipeline import prepare_data, get_feature_names
from models.train import train_all_models
from ui.sidebar import render_patient_form
from ui.dashboard import render_dashboard
from ui.predict import render_prediction_page


@st.cache_resource(show_spinner=False)
def load_and_train():
    with st.spinner("📥 Loading UCI Cleveland dataset…"):
        df = load_data()
        X, y = get_features_and_target(df)

    with st.spinner("⚙️  Preprocessing data…"):
        X_train, X_test, y_train, y_test, preprocessor = prepare_data(X, y)

    with st.spinner("🏋️  Training models…"):
        results = train_all_models(X_train, y_train, X_test, y_test, preprocessor)

    feature_names = get_feature_names(results[next(iter(results))]["preprocessor"])

    return results, feature_names, y_train

def render_about() -> None:
    st.title("ℹ️ About This Tool")
    st.markdown("""
    ## Cardiovascular Risk Prediction Tool
    This application uses machine learning to estimate the probability of 
    coronary artery disease (CAD) based on 13 clinical and diagnostic features.
    
    ### ⚠️ Disclaimer
    > **This tool is for research and educational purposes only.**
    > It has NOT been validated for clinical use, is NOT a medical device,
    > and must NOT be used to make clinical decisions.
    """)

def main() -> None:
    st.sidebar.title("🫀 CV Risk Tool")
    page = st.sidebar.radio(
        "Navigate to",
        ["Patient Prediction", "Model Comparison", "About"],
        index=0,
    )

    results, feature_names, y_train = load_and_train()
    
    if not results:
        st.warning("Models not trained yet.")
        st.stop()
        
    # Render sidebar form
    render_patient_form()

    if page == "Patient Prediction":
        if st.session_state.get("predict_clicked", False) and "patient_input" in st.session_state:
            render_prediction_page(results, st.session_state["patient_input"])
        else:
            st.info("👈 Please adjust the patient parameters in the sidebar and click **Predict Risk**.")
            
    elif page == "Model Comparison":
        render_dashboard(results, feature_names)

    elif page == "About":
        render_about()


if __name__ == "__main__":
    main()