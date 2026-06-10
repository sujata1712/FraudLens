import streamlit as st
import pandas as pd
import joblib

from src.preprocess import preprocess_single

# -------------------------------------------------- App Config --------------------------------------------------
st.set_page_config(
    page_title="FraudLens",
    page_icon="🛡️",
    layout="wide"
)

# -------------------------------------------------- Load Model Files --------------------------------------------------
model = joblib.load("models/best_fraud_detection_model.pkl")
scaler = joblib.load("models/feature_scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

# -------------------------------------------------- App Title --------------------------------------------------
st.title("🛡️ FraudLens")
st.subheader("Financial Fraud Detection & Behavioral Analytics")
st.markdown("---")

# -------------------------------------------------- User Inputs --------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    transaction_type = st.selectbox("Transaction Type",
        ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    )
    amount = st.number_input("Amount", min_value=0.0)
    step   = st.number_input("Step", min_value=0)

with col2:
    oldbalanceOrg  = st.number_input("Old Balance Origin",      min_value=0.0)
    newbalanceOrig = st.number_input("New Balance Origin",      min_value=0.0)
    oldbalanceDest = st.number_input("Old Balance Destination", min_value=0.0)
    newbalanceDest = st.number_input("New Balance Destination", min_value=0.0)

# -------------------------------------------------- Prediction --------------------------------------------------
if st.button("Predict Fraud"):

    transaction = {
        "step":           step,
        "type":           transaction_type,
        "amount":         amount,
        "oldbalanceOrg":  oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest
    }

    processed_data   = preprocess_single(transaction, feature_columns)
    processed_scaled = scaler.transform(processed_data)

    # Fraud probability
    fraud_probability = model.predict_proba(processed_scaled)[0][1]

    # Custom threshold
    threshold  = 0.30
    prediction = 1 if fraud_probability >= threshold else 0

    st.markdown("---")

    if prediction == 1:
        st.error(f"Fraud Detected\n\nProbability: {fraud_probability:.2%}")
    else:
        st.success(f"Legitimate Transaction\n\nProbability: {fraud_probability:.2%}")