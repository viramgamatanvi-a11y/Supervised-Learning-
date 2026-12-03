

















from pathlib import Path
import json

import pandas as pd
import streamlit as st

from utils import CATEGORIES, load_artifact, predict_probability

# Streamlit Cloud runs the app from the repository root.
# Using this file's directory keeps model/results/images paths reliable.
APP_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Risk Alert Classifier",
    page_icon="🚨",
    layout="wide",
)


@st.cache_resource
def get_artifact():
    return load_artifact()


try:
    art = get_artifact()
except Exception as error:
    st.error("The model could not be loaded or rebuilt.")
    st.exception(error)
    st.stop()

st.title("🚨 Risk Alert Classifier")
st.caption(
    "Early-warning system that flags high-risk digital-banking customers "
    "(possible default / fraud)."
)

tab1, tab2 = st.tabs(["🔍 Predict customer risk", "📊 Model performance"])

with tab1:
    st.sidebar.header("⚙️ Settings")
    threshold = st.sidebar.slider(
        "Alert threshold (probability ≥ threshold → High Risk)",
        0.05,
        0.95,
        float(art["threshold"]),
        0.05,
    )
    st.sidebar.info(
        f"Model: **{art['model_name']}**\n\n"
        "Lower threshold = fewer missed risky customers "
        "(fewer false negatives) but more false alarms."
    )

    st.subheader("Customer details")
    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.number_input("Age", 18, 90, 36)
        gender = st.selectbox("Gender", CATEGORIES["gender"])
        region = st.selectbox("Region", CATEGORIES["region"])
        employment_type = st.selectbox(
            "Employment type", CATEGORIES["employment_type"]
        )
        annual_income_inr = st.number_input(
            "Annual income (INR)", 0, 500000, 40000, step=1000
        )
        credit_score = st.number_input("Credit score", 300, 850, 680)

    with c2:
        credit_utilization_ratio = st.slider(
            "Credit utilization ratio", 0.0, 1.0, 0.35, 0.01
        )
        missed_payments_12m = st.number_input(
            "Missed payments (last 12 months)", 0, 20, 1
        )
        avg_late_payment_days = st.number_input(
            "Average late-payment days", 0.0, 100.0, 4.0, step=0.5
        )
        monthly_transaction_count = st.number_input(
            "Monthly transaction count", 0, 300, 60
        )
        monthly_spend_inr = st.number_input(
            "Monthly spend (INR)", 0, 200000, 20000, step=500
        )

    with c3:
        cash_advance_count_6m = st.number_input(
            "Cash advances (last 6 months)", 0, 20, 1
        )
        complaints_last_6m = st.number_input(
            "Complaints (last 6 months)", 0, 20, 1
        )
        failed_login_attempts_3m = st.number_input(
            "Failed login attempts (last 3 months)", 0, 30, 2
        )
