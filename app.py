import streamlit as st
import pickle
import pandas as pd

# Load pipeline
model = pickle.load(open("fraud_pipeline.pkl", "rb"))

st.title("💳 Fraud Detection Web App")

# Inputs
amount = st.number_input("Transaction Amount")
time_hour = st.slider("Transaction Hour", 0, 23)

transaction_type = st.selectbox("Transaction Type", ["online", "POS", "ATM"])
location = st.selectbox("Location", ["Chennai", "Bangalore", "Hyderabad", "Mumbai", "Delhi", "Unknown"])
device = st.selectbox("Device Type", ["mobile", "desktop"])

is_foreign = 1 if location == "Unknown" else 0
is_high_risk = 1 if location == "Unknown" else 0

if st.button("Check Fraud"):

    input_data = pd.DataFrame([{
        "amount": amount,
        "time_hour": time_hour,
        "transaction_type": transaction_type,
        "location": location,
        "device_type": device,
        "is_foreign": is_foreign,
        "is_high_risk_country": is_high_risk
    }])

    result = model.predict(input_data)[0]

    if result == 1:
        st.error("⚠️ Fraud Detected")
    else:
        st.success("✅ Safe Transaction")