from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "fraud_model.joblib"

st.set_page_config(page_title="Fraud Detection Demo", page_icon="💳")
st.title("💳 Credit Card Fraud Detection")
st.caption("Educational demonstration only — not a payment or banking decision system.")

if not MODEL_PATH.exists():
    st.warning("Train the model first: `python -m src.train` (requires data/creditcard.csv).")
    st.stop()

artifact = joblib.load(MODEL_PATH)
model, threshold, features = artifact["model"], artifact["threshold"], artifact["feature_columns"]
st.write(f"Model decision threshold: `{threshold:.5f}`")
st.info("Enter feature values from a transaction row. The dataset's V1–V28 features are PCA-transformed; this demo is intended for technical exploration.")

values = {}
cols = st.columns(3)
for i, feature in enumerate(features):
    with cols[i % 3]:
        values[feature] = st.number_input(feature, value=0.0, format="%.6f", key=feature)

if st.button("Analyze transaction", type="primary"):
    row = pd.DataFrame([values], columns=features)
    probability = float(model.predict_proba(row)[0, 1])
    st.metric("Estimated fraud probability", f"{probability:.2%}")
    if probability >= threshold:
        st.error("Flagged by the model for review.")
    else:
        st.success("Not flagged by the model at this threshold.")
    st.caption("A model score is not proof of fraud. Human review and calibrated operational thresholds are essential.")
