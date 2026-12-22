"""Streamlit interface for the trained customer churn model."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "churn_pipeline.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="wide")
st.title("📊 AI-Powered Customer Churn Prediction")
st.caption("An educational machine-learning demonstration for customer retention analytics.")

if not MODEL_PATH.exists():
    st.warning("Model not found. Run `python src/train.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)
with open(METRICS_PATH, encoding="utf-8") as f:
    metrics = json.load(f)

with st.sidebar:
    st.header("Customer profile")
    tenure = st.slider("Tenure (months)", 0, 72, 18)
    monthly = st.number_input("Monthly charges", min_value=10.0, max_value=200.0, value=75.0)
    contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    support = st.selectbox("Tech support", ["Yes", "No"])
    payment = st.selectbox("Payment method", ["Electronic check", "Credit card", "Bank transfer", "Mailed check"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    senior = st.selectbox("Senior citizen", ["Yes", "No"])
    run = st.button("Predict churn risk", type="primary", use_container_width=True)

left, right = st.columns([1.2, 1])
with left:
    st.subheader("Prediction")
    if run:
        sample = pd.DataFrame([{
            "tenure_months": tenure, "monthly_charges": monthly, "contract_type": contract,
            "internet_service": internet, "tech_support": support, "payment_method": payment,
            "paperless_billing": paperless, "senior_citizen": senior
        }])
        risk = float(model.predict_proba(sample)[0, 1])
        st.metric("Estimated churn probability", f"{risk:.1%}")
        if risk >= 0.65:
            st.error("Higher predicted churn risk. Consider a retention review.")
        elif risk >= 0.35:
            st.warning("Moderate predicted churn risk. Monitor this customer.")
        else:
            st.success("Lower predicted churn risk.")
        st.progress(min(max(risk, 0.0), 1.0))
        st.caption("This is a model estimate, not a certainty or a decision about an individual.")
    else:
        st.info("Choose a customer profile in the sidebar, then select **Predict churn risk**.")

with right:
    st.subheader("Model evaluation")
    st.write(f"Selected model: **{metrics['best_model']}**")
    result = metrics["results"][metrics["best_model"]]
    c1, c2 = st.columns(2)
    c1.metric("ROC-AUC", f"{result['roc_auc']:.3f}")
    c2.metric("F1 score", f"{result['f1']:.3f}")
    st.caption("Evaluation metrics are illustrative because the bundled demo data is synthetic.")

st.divider()
st.subheader("About this project")
st.write("""
The system uses customer tenure, charges, contract details, service choices and
billing preferences to estimate churn probability. It includes preprocessing,
model comparison and an interactive prediction interface. Use real, appropriately
licensed customer data and validate the model before any business deployment.
""")
