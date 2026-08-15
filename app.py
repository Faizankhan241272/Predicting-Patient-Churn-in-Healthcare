import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Patient Churn Predictor",
    page_icon="🏥",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #f0f4f8 0%, #e6ecf5 100%);
}

.main-title {
    font-family: 'Poppins', sans-serif;
    font-size: 2.4rem;
    font-weight: 700;
    text-align: center;
    background: linear-gradient(90deg, #0f766e, #14b8a6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 1rem;
    margin-bottom: 2rem;
}

.card {
    background: #ffffff;
    border-radius: 18px;
    padding: 1.8rem 2rem;
    box-shadow: 0 8px 24px rgba(15, 118, 110, 0.08);
    border: 1px solid #e2e8f0;
    margin-bottom: 1.5rem;
}

.section-header {
    font-family: 'Poppins', sans-serif;
    font-size: 1.05rem;
    font-weight: 600;
    color: #0f766e;
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

div.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #0f766e, #14b8a6);
    color: white;
    font-family: 'Poppins', sans-serif;
    font-weight: 600;
    font-size: 1.05rem;
    border: none;
    border-radius: 12px;
    padding: 0.75rem 0;
    margin-top: 0.5rem;
    transition: all 0.25s ease;
    box-shadow: 0 4px 14px rgba(15, 118, 110, 0.35);
}

div.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(15, 118, 110, 0.45);
}

.result-box {
    border-radius: 16px;
    padding: 1.6rem;
    text-align: center;
    margin-top: 1.5rem;
    animation: fadeIn 0.5s ease-in;
}

.result-churn {
    background: linear-gradient(135deg, #fef2f2, #fee2e2);
    border: 2px solid #f87171;
}

.result-stay {
    background: linear-gradient(135deg, #f0fdf4, #dcfce7);
    border: 2px solid #4ade80;
}

.result-title {
    font-family: 'Poppins', sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
    margin-bottom: 0.3rem;
}

.result-sub {
    color: #475569;
    font-size: 0.95rem;
}

.prob-bar-bg {
    background: #e2e8f0;
    border-radius: 20px;
    height: 14px;
    width: 100%;
    margin-top: 0.8rem;
    overflow: hidden;
}

.prob-bar-fill {
    height: 100%;
    border-radius: 20px;
    transition: width 0.6s ease;
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

footer {visibility: hidden;}
#MainMenu {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown('<div class="main-title">🏥 Patient Churn Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Predict whether a patient is likely to leave the hospital, based on their profile & visit history.</div>', unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return joblib.load("final_model.pkl")

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"⚠️ Could not load 'final_model.pkl'. Make sure it's in the same folder as this app. ({e})")

# ---------------- INPUT FORM ----------------
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">👤 Patient Demographics</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        age = st.slider("Age", 18, 90, 45)
    with c2:
        gender = st.selectbox("Gender", ["Male", "Female"])
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">🩺 Medical & Insurance Info</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        chronic_disease = st.selectbox("Chronic Disease", ["Yes", "No"])
    with c2:
        insurance_type = st.selectbox("Insurance Type", ["Government", "Private"])
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">📊 Visit & Billing History</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        tenure_months = st.slider("Tenure (Months)", 1, 120, 24)
        visits_last_year = st.slider("Visits Last Year", 0, 20, 5)
        missed_appointments = st.slider("Missed Appointments", 0, 10, 2)
    with c2:
        satisfaction_score = st.slider("Satisfaction Score", 1.0, 100.0, 60.0)
        total_bill_amount = st.number_input("Total Bill Amount (Rs.)", min_value=0.0, value=15000.0, step=500.0)
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- PREDICT ----------------
if st.button("🔍 Predict Churn Risk"):
    if not model_loaded:
        st.warning("Model not loaded — please add 'final_model.pkl' next to app.py.")
    else:
        input_df = pd.DataFrame([{
            "Age": age,
            "Gender": gender,
            "Tenure_Months": tenure_months,
            "Visits_Last_Year": visits_last_year,
            "Chronic_Disease": chronic_disease,
            "Insurance_Type": insurance_type,
            "Satisfaction_Score": satisfaction_score,
            "Total_Bill_Amount": total_bill_amount,
            "Missed_Appointments": missed_appointments
        }])

        prediction = model.predict(input_df)[0]

        try:
            proba = model.predict_proba(input_df)[0][1]
        except Exception:
            proba = None

        if prediction == 1:
            st.markdown(f"""
            <div class="result-box result-churn">
                <div class="result-title">⚠️ High Risk of Churn</div>
                <div class="result-sub">This patient is likely to leave the hospital.</div>
                {f'<div class="prob-bar-bg"><div class="prob-bar-fill" style="width:{proba*100:.1f}%; background:#f87171;"></div></div><div class="result-sub" style="margin-top:0.4rem;">Churn Probability: {proba*100:.1f}%</div>' if proba is not None else ''}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-box result-stay">
                <div class="result-title">✅ Likely to Stay</div>
                <div class="result-sub">This patient is unlikely to churn.</div>
                {f'<div class="prob-bar-bg"><div class="prob-bar-fill" style="width:{proba*100:.1f}%; background:#4ade80;"></div></div><div class="result-sub" style="margin-top:0.4rem;">Churn Probability: {proba*100:.1f}%</div>' if proba is not None else ''}
            </div>
            """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="subtitle" style="font-size:0.8rem;">Built with ❤️ using Streamlit</div>', unsafe_allow_html=True)
