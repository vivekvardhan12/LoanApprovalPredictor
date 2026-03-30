"""
==================================================
  LOAN APPROVAL PREDICTOR - Streamlit Web App
  Run: streamlit run app.py
==================================================
"""

import streamlit as st
import pickle
import numpy as np
import pandas as pd

# ── Page Config ──────────────────────────────────
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="centered"
)

# ── Load Model & Scaler ───────────────────────────
@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

try:
    model, scaler = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False

# ── Header ────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 20px 0 10px 0;'>
    <h1 style='color:#1a73e8;'>🏦 Loan Approval Predictor</h1>
    <p style='color:#555; font-size:16px;'>ML Lab Project | 22CS604PC</p>
    <hr style='border: 1px solid #e0e0e0;'>
</div>
""", unsafe_allow_html=True)

if not model_loaded:
    st.error("❌ Model not found! Please run `train_model.py` first.")
    st.code("python generate_dataset.py\npython train_model.py")
    st.stop()

# ── Input Form ────────────────────────────────────
st.markdown("### 📋 Enter Applicant Details")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["No", "Yes"])

with col2:
    applicant_income = st.number_input("Applicant Monthly Income (₹)",
                                        min_value=0, max_value=100000,
                                        value=5000, step=500)
    coapplicant_income = st.number_input("Co-Applicant Monthly Income (₹)",
                                          min_value=0, max_value=50000,
                                          value=0, step=500)
    loan_amount = st.number_input("Loan Amount (thousands ₹)",
                                   min_value=9, max_value=700,
                                   value=150, step=10)
    loan_term = st.selectbox("Loan Term (months)",
                              [360, 180, 480, 300, 84, 120, 240, 36, 60])
    credit_history = st.selectbox("Credit History",
                                   ["Good (1.0)", "Bad (0.0)"])
    property_area = st.selectbox("Property Area",
                                  ["Urban", "Semiurban", "Rural"])

# ── Encode Inputs ─────────────────────────────────
def encode_inputs():
    gender_enc = 1 if gender == "Male" else 0
    married_enc = 1 if married == "Yes" else 0
    dep_map = {"0": 0, "1": 1, "2": 2, "3+": 3}
    dep_enc = dep_map[dependents]
    edu_enc = 0 if education == "Graduate" else 1
    se_enc = 1 if self_employed == "Yes" else 0
    credit_enc = 1.0 if credit_history == "Good (1.0)" else 0.0
    area_map = {"Rural": 0, "Semiurban": 1, "Urban": 2}
    area_enc = area_map[property_area]

    return np.array([[gender_enc, married_enc, dep_enc, edu_enc, se_enc,
                      applicant_income, coapplicant_income, loan_amount,
                      loan_term, credit_enc, area_enc]])

# ── Predict Button ────────────────────────────────
st.markdown("---")
col_btn = st.columns([1, 2, 1])
with col_btn[1]:
    predict_btn = st.button("🔍 Predict Loan Approval", use_container_width=True,
                             type="primary")

if predict_btn:
    input_data = encode_inputs()
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]

    st.markdown("---")
    st.markdown("### 📊 Prediction Result")

    if prediction == 1:
        st.success(f"""
        ### ✅ Loan APPROVED!
        **Approval Confidence:** {probability[1]*100:.1f}%
        
        Congratulations! Based on the provided details, this loan application
        is likely to be **approved**.
        """)
    else:
        st.error(f"""
        ### ❌ Loan REJECTED
        **Rejection Confidence:** {probability[0]*100:.1f}%
        
        Based on the provided details, this loan application is likely to be
        **rejected**. Consider improving credit history or reducing loan amount.
        """)

    # Show input summary
    with st.expander("📋 View Input Summary"):
        summary = {
            "Gender": gender, "Married": married,
            "Dependents": dependents, "Education": education,
            "Self Employed": self_employed,
            "Applicant Income": f"₹{applicant_income:,}",
            "Co-Applicant Income": f"₹{coapplicant_income:,}",
            "Loan Amount": f"₹{loan_amount}K",
            "Loan Term": f"{loan_term} months",
            "Credit History": credit_history,
            "Property Area": property_area,
        }
        st.table(pd.DataFrame(summary.items(), columns=["Feature", "Value"]))

    # Confidence bar
    st.markdown("**Prediction Confidence:**")
    col_a, col_b = st.columns(2)
    col_a.metric("✅ Approved", f"{probability[1]*100:.1f}%")
    col_b.metric("❌ Rejected", f"{probability[0]*100:.1f}%")
    st.progress(float(probability[1]))

# ── Footer ────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#999; font-size:13px;'>
    Built with ❤️ using Python · scikit-learn · Streamlit<br>
    ML Lab Project | 22CS604PC
</div>
""", unsafe_allow_html=True)
