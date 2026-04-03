import streamlit as st
import joblib
import numpy as np
from pathlib import Path

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="Credit Risk App", layout="centered")

st.title("💳 Credit Risk Prediction System")

# -------------------------------
# LOAD MODEL SAFELY (NO HARD PATHS)
# -------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
model_path = BASE_DIR / "models" / "credit_model.pkl"
scaler_path = BASE_DIR / "models" / "scaler.pkl"

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

# -------------------------------
# INPUT SECTION
# -------------------------------
st.subheader("Enter Applicant Details")

col1, col2 = st.columns(2)

with col1:
    income = st.number_input("Income", min_value=0.0)
    credit = st.number_input("Credit Amount", min_value=0.0)
    annuity = st.number_input("Annuity", min_value=0.0)
    goods = st.number_input("Goods Price", min_value=0.0)
    age = st.number_input("Age (years)", min_value=18.0)

with col2:
    employment = st.number_input("Employment Years", min_value=0.0)
    children = st.number_input("Children", min_value=0)
    family = st.number_input("Family Members", min_value=1)
    ext1 = st.number_input("EXT_SOURCE_1", min_value=0.0, max_value=1.0)
    ext2 = st.number_input("EXT_SOURCE_2", min_value=0.0, max_value=1.0)
    ext3 = st.number_input("EXT_SOURCE_3", min_value=0.0, max_value=1.0)

# -------------------------------
# PREDICTION
# -------------------------------
if st.button("🔍 Predict Credit Risk"):

    try:
        ratio = income / credit if credit != 0 else 0

        features = np.array([[income, credit, annuity, goods,
                              age, employment, children, family,
                              ext1, ext2, ext3, ratio]])

        features = scaler.transform(features)

        pred = model.predict(features)[0]
        prob = model.predict_proba(features)[0][1]

        st.subheader("📊 Result")

        if pred == 0:
            st.success(f"✅ Good Credit (Low Risk)\n\nRisk Score: {round(prob*100,2)}%")
        else:
            st.error(f"❌ Bad Credit (High Risk)\n\nRisk Score: {round(prob*100,2)}%")

    except Exception as e:
        st.error(f"⚠️ Prediction Error: {e}")