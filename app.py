import streamlit as st
import numpy as np
import pandas as pd
import pickle
import json
import tensorflow as tf

# Page config
st.set_page_config(
    page_title="Credit Card Default Predictor",
    page_icon="💳",
    layout="centered",
)

# ── Load artefacts ───────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    model = tf.keras.models.load_model("credit_default_model.keras")
    with open("best_threshold.json", "r") as f:
        best_threshold = json.load(f)["threshold"]
    return preprocessor, model, best_threshold

try:
    preprocessor, model, BEST_THRESHOLD = load_artifacts()
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    load_error = str(e)

# UI
st.title("💳 Credit Card Default Predictor")
st.markdown(
    "Enter a cardholder's account details below to check whether they are "
    "**likely to default** on their next payment or **not**."
)

if not artifacts_loaded:
    st.error(
        f"⚠️ Could not load model artefacts. "
        f"Make sure `preprocessor.pkl`, `credit_default_model.keras`, and "
        f"`best_threshold.json` are in the same directory as this script.\n\n`{load_error}`"
    )
    st.stop()

st.divider()

BILL_COLS = ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
PAY_AMT_COLS = ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]
PAY_STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

# Input form
with st.form("credit_form"):
    st.subheader("Account & Demographic Details")

    col1, col2 = st.columns(2)

    with col1:
        limit_bal = st.number_input(
            "Credit Limit (LIMIT_BAL)", min_value=0.0, value=200000.0, step=1000.0,
            help="Amount of given credit (NT dollar)"
        )
        age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
        sex = st.selectbox("Sex", ["M", "F"])

    with col2:
        education = st.selectbox(
            "Education",
            ["graduate school", "university", "high school", "others"],
        )
        marriage = st.selectbox("Marriage", ["married", "single", "others"])

    st.subheader("Repayment Status (last 6 months)")
    st.caption("−2/−1/0 = paid on time or no consumption · 1–9 = months delayed")
    pc1, pc2, pc3 = st.columns(3)
    with pc1:
        pay_0 = st.number_input("PAY_0 (most recent)", min_value=-2, max_value=9, value=0, step=1)
        pay_2 = st.number_input("PAY_2", min_value=-2, max_value=9, value=0, step=1)
    with pc2:
        pay_3 = st.number_input("PAY_3", min_value=-2, max_value=9, value=0, step=1)
        pay_4 = st.number_input("PAY_4", min_value=-2, max_value=9, value=0, step=1)
    with pc3:
        pay_5 = st.number_input("PAY_5", min_value=-2, max_value=9, value=0, step=1)
        pay_6 = st.number_input("PAY_6", min_value=-2, max_value=9, value=0, step=1)

    st.subheader("Bill Amounts (last 6 months)")
    bc1, bc2, bc3 = st.columns(3)
    with bc1:
        bill_amt1 = st.number_input("BILL_AMT1 (most recent)", value=50000.0, step=100.0)
        bill_amt2 = st.number_input("BILL_AMT2", value=48000.0, step=100.0)
    with bc2:
        bill_amt3 = st.number_input("BILL_AMT3", value=46000.0, step=100.0)
        bill_amt4 = st.number_input("BILL_AMT4", value=44000.0, step=100.0)
    with bc3:
        bill_amt5 = st.number_input("BILL_AMT5", value=42000.0, step=100.0)
        bill_amt6 = st.number_input("BILL_AMT6", value=40000.0, step=100.0)

    st.subheader("Payment Amounts (last 6 months)")
    pa1, pa2, pa3 = st.columns(3)
    with pa1:
        pay_amt1 = st.number_input("PAY_AMT1 (most recent)", min_value=0.0, value=2000.0, step=100.0)
        pay_amt2 = st.number_input("PAY_AMT2", min_value=0.0, value=2000.0, step=100.0)
    with pa2:
        pay_amt3 = st.number_input("PAY_AMT3", min_value=0.0, value=2000.0, step=100.0)
        pay_amt4 = st.number_input("PAY_AMT4", min_value=0.0, value=2000.0, step=100.0)
    with pa3:
        pay_amt5 = st.number_input("PAY_AMT5", min_value=0.0, value=2000.0, step=100.0)
        pay_amt6 = st.number_input("PAY_AMT6", min_value=0.0, value=2000.0, step=100.0)

    threshold = st.slider(
        "Decision Threshold",
        min_value=0.1, max_value=0.9, value=float(BEST_THRESHOLD), step=0.01,
        help="Lower threshold → more sensitive (catches more defaulters but more false positives). "
             f"Model's tuned best threshold is {BEST_THRESHOLD:.2f}."
    )

    submitted = st.form_submit_button("🔍 Analyse Account", use_container_width=True)

# Prediction
if submitted:
    raw = {
        "LIMIT_BAL": limit_bal, "AGE": age, "SEX": sex,
        "EDUCATION": education, "MARRIAGE": marriage,
        "PAY_0": pay_0, "PAY_2": pay_2, "PAY_3": pay_3,
        "PAY_4": pay_4, "PAY_5": pay_5, "PAY_6": pay_6,
        "BILL_AMT1": bill_amt1, "BILL_AMT2": bill_amt2, "BILL_AMT3": bill_amt3,
        "BILL_AMT4": bill_amt4, "BILL_AMT5": bill_amt5, "BILL_AMT6": bill_amt6,
        "PAY_AMT1": pay_amt1, "PAY_AMT2": pay_amt2, "PAY_AMT3": pay_amt3,
        "PAY_AMT4": pay_amt4, "PAY_AMT5": pay_amt5, "PAY_AMT6": pay_amt6,
    }

    row = pd.DataFrame([raw])

    # Engineered features (must mirror training notebook exactly)
    row["Avg_Bill_Amt"] = row[BILL_COLS].mean(axis=1)
    row["Avg_Pay_Amt"] = row[PAY_AMT_COLS].mean(axis=1)
    row["Pay_to_Bill_Ratio"] = row["Avg_Pay_Amt"] / (row["Avg_Bill_Amt"].abs() + 1)
    row["Months_Delayed"] = (row[PAY_STATUS_COLS] > 0).sum(axis=1)

    try:
        X_transformed = preprocessor.transform(row)
        prob = float(model.predict(X_transformed, verbose=0).ravel()[0])
        prediction = int(prob >= threshold)

        st.divider()
        st.subheader("Result")

        col_r1, col_r2 = st.columns(2)
        with col_r1:
            st.metric("Default Probability", f"{prob:.1%}")
        with col_r2:
            st.metric("Months Delayed (of 6)", int(row["Months_Delayed"].iloc[0]))

        if prediction == 1:
            st.error(
                f"🚨 **HIGH RISK** — This account is flagged as likely to "
                f"default (probability: {prob:.1%}).",
                icon="🚨",
            )
        else:
            st.success(
                f"✅ **LOW RISK** — This account appears unlikely to default "
                f"(probability: {prob:.1%}).",
                icon="✅",
            )

        # Feature summary
        with st.expander("View computed features"):
            st.dataframe(row, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# Footer
st.divider()
st.caption(
    "Model: Optuna-tuned feed-forward neural network trained on the "
    "Credit Card Defaulter Prediction dataset with class-weighted loss."
)