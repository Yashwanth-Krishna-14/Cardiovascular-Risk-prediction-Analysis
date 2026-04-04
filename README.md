# 🫀 Cardiovascular Risk Prediction & Classifier Comparison Tool

A **Streamlit-based clinical decision support dashboard** for predicting cardiovascular disease (CVD) risk using machine learning.  
This application trains and evaluates multiple classifiers on the **UCI Cleveland Heart Disease dataset**, providing side-by-side comparisons using:

* **ROC curves (AUC-ROC)**
* **Precision-Recall curves (AUPRC)**
* **Calibration plots**
* **Threshold analysis**
* **Interactive patient-level risk prediction**
---

## 📌 Key Features

### ✅ Patient Risk Prediction (Interactive)
* **Manual patient input form:** Type clinical values directly into the UI.
* **Multi-model Probability:** Predicts CVD risk using:
    * Logistic Regression
    * Random Forest
    * XGBoost
    * Neural Network (MLP)
* **Ensemble prediction:** Calculates the average risk across all models.
* **Adjustable decision threshold:** Real-time slider to observe how threshold changes impact classification.
* **Risk Labeling:** Outputs final status per model: **LOW RISK**, **BORDERLINE**, or **HIGH RISK**.

### 📊 Model Evaluation & Comparison Dashboard
* **Performance Curves:** ROC Curve (AUC-ROC) and Precision-Recall Curve (AUPRC) comparison.
* **Reliability Analysis:** Calibration curves and Brier score computation.
* **Clinical Metrics:** Threshold analysis (Sensitivity vs. Specificity) and Confusion Matrix visualization.
* **Explainability:** Feature importance visualization to understand model drivers.

---

## 🏗️ Project Structure

```bash
cv_risk_tool/
├── app.py                  # Main Streamlit app entry point
├── requirements.txt        # Dependencies (pinned versions)
├── README.md               # Project documentation
├── data/
│   └── load_data.py        # Auto-download + load dataset
├── preprocessing/
│   └── pipeline.py         # Preprocessing pipeline
├── models/
│   ├── train.py            # Cross-validation training + SMOTE
│   └── classifiers.py      # Classifier definitions
├── evaluation/
│   ├── metrics.py          # Metrics + statistical tests
│   └── plots.py            # Plotly visualizations
└── ui/
    ├── sidebar.py          # Patient input form
    ├── dashboard.py        # Model comparison dashboard
    └── predict.py          # Patient prediction page

```bash
## 📂 Dataset Information

This project uses the **UCI Cleveland Heart Disease Dataset**.

- **Source:** UCI Machine Learning Repository  
- **Dataset Name:** Heart Disease (Cleveland)  
- **URL:** https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data  

The dataset contains clinical and diagnostic attributes used to classify whether a patient has cardiovascular disease.

---

## 🎯 Target Encoding

The original dataset target values range from **0–4**.

This project converts it into a **binary classification** problem:

- **0 → No Disease**
- **1 → Disease** *(original target values 1–4 mapped to 1)*

---

## 🧾 Features Used

The model uses the following **13 features**:

| Feature   | Description |
|----------|-------------|
| age      | Age of patient |
| sex      | Gender (1 = male, 0 = female) |
| cp       | Chest pain type |
| trestbps | Resting blood pressure (mmHg) |
| chol     | Serum cholesterol (mg/dL) |
| fbs      | Fasting blood sugar > 120 mg/dL |
| restecg  | Resting ECG results |
| thalach  | Maximum heart rate achieved |
| exang    | Exercise-induced angina |
| oldpeak  | ST depression induced by exercise |
| slope    | Slope of peak exercise ST segment |
| ca       | Number of major vessels (0–3) |
| thal     | Thalassemia defect type |

---
