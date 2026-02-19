import streamlit as st
import pickle
import joblib
import numpy as np
import pandas as pd

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="wide",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

  /* ── Hide Streamlit chrome ── */
  #MainMenu, header, footer,
  [data-testid="stToolbar"],
  [data-testid="stDecoration"],
  [data-testid="stHeader"] { display: none !important; visibility: hidden !important; }

  /* ── Full-page animated gradient background ── */
  html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    font-family: 'Inter', sans-serif !important;
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e) !important;
    min-height: 100vh;
  }

  /* Animated moving gradient overlay */
  [data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed;
    inset: 0;
    background: radial-gradient(ellipse at 20% 50%, rgba(255,60,90,0.15) 0%, transparent 60%),
                radial-gradient(ellipse at 80% 20%, rgba(100,60,255,0.18) 0%, transparent 55%),
                radial-gradient(ellipse at 60% 80%, rgba(0,200,255,0.10) 0%, transparent 50%);
    pointer-events: none;
    z-index: 0;
  }

  /* ── Sidebar ── */
  [data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04) !important;
    border-right: 1px solid rgba(255,255,255,0.08) !important;
  }

  /* ── Main block padding ── */
  .block-container {
    padding: 2rem 2.5rem 3rem !important;
    max-width: 1100px !important;
    position: relative;
    z-index: 1;
  }

  /* ── Hero banner ── */
  .hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    animation: fadeSlideDown 0.7s ease both;
  }
  .hero-icon { font-size: 3.6rem; line-height:1; }
  .hero-title {
    font-size: 3rem;
    font-weight: 900;
    background: linear-gradient(135deg, #ff6b6b, #ee0979, #a855f7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0.4rem 0 0.5rem;
    letter-spacing: -1px;
  }
  .hero-sub {
    font-size: 1.05rem;
    color: rgba(255,255,255,0.50);
    font-weight: 400;
    margin-bottom: 0;
  }

  /* ── Glassmorphism card ── */
  .glass-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 20px;
    padding: 2rem 2.2rem 1.8rem;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    box-shadow: 0 24px 60px rgba(0,0,0,0.35), 0 1px 0 rgba(255,255,255,0.08) inset;
    animation: fadeUp 0.6s ease 0.15s both;
  }

  /* ── Section label ── */
  .section-label {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: rgba(255,255,255,0.35);
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: rgba(255,255,255,0.08);
  }

  /* ── Streamlit widget label overrides ── */
  label, .stSelectbox label, .stSlider label,
  .stNumberInput label, [data-testid="stWidgetLabel"] p {
    color: rgba(255,255,255,0.75) !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.3px !important;
  }

  /* ── Input fields ── */
  .stSelectbox > div > div,
  .stNumberInput input,
  [data-testid="stNumberInputContainer"] input {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.14) !important;
    border-radius: 10px !important;
    color: #fff !important;
    font-family: 'Inter', sans-serif !important;
  }
  .stSelectbox > div > div:hover,
  .stNumberInput input:hover {
    border-color: rgba(255,100,130,0.5) !important;
  }
  .stSelectbox > div > div:focus-within,
  .stNumberInput input:focus {
    border-color: #ee0979 !important;
    box-shadow: 0 0 0 3px rgba(238,9,121,0.18) !important;
  }

  /* Slider track */
  .stSlider [data-baseweb="slider"] div[role="slider"] {
    background: linear-gradient(135deg, #ff6b6b, #ee0979) !important;
  }
  .stSlider [data-baseweb="slider"] div[data-testid="stThumbValue"] {
    color: #fff !important;
  }

  /* ── Predict button ── */
  div[data-testid="stFormSubmitButton"] > button {
    width: 100%;
    padding: 0.85rem 2rem !important;
    background: linear-gradient(135deg, #ee0979, #ff6b6b, #a855f7) !important;
    background-size: 200% auto !important;
    color: #fff !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.5px !important;
    border: none !important;
    border-radius: 12px !important;
    box-shadow: 0 8px 25px rgba(238,9,121,0.40) !important;
    transition: all 0.3s ease !important;
    cursor: pointer !important;
  }
  div[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 14px 35px rgba(238,9,121,0.55) !important;
    background-position: right center !important;
  }

  /* ── Result cards ── */
  .result-box {
    border-radius: 16px;
    padding: 1.8rem 1.5rem;
    text-align: center;
    margin-top: 1.2rem;
    animation: popIn 0.5s cubic-bezier(0.34,1.56,0.64,1) both;
  }
  .result-high {
    background: linear-gradient(135deg, rgba(185,28,28,0.25), rgba(239,68,68,0.12));
    border: 1px solid rgba(239,68,68,0.35);
  }
  .result-low {
    background: linear-gradient(135deg, rgba(22,163,74,0.25), rgba(34,197,94,0.12));
    border: 1px solid rgba(34,197,94,0.35);
  }
  .result-label-high { font-size: 1.7rem; font-weight: 800; color: #f87171; }
  .result-label-low  { font-size: 1.7rem; font-weight: 800; color: #4ade80; }
  .result-pct { font-size: 1rem; color: rgba(255,255,255,0.55); margin-top: 4px; }

  /* ── Progress bar ── */
  .stProgress > div > div > div > div {
    background: linear-gradient(90deg, #4ade80, #ee0979) !important;
    border-radius: 99px !important;
  }
  .stProgress > div > div {
    background: rgba(255,255,255,0.08) !important;
    border-radius: 99px !important;
  }

  /* ── Error / info ── */
  .stAlert { border-radius: 12px !important; }

  /* ── Divider ── */
  hr { border-color: rgba(255,255,255,0.08) !important; }

  /* ── Animations ── */
  @keyframes fadeSlideDown {
    from { opacity:0; transform: translateY(-24px); }
    to   { opacity:1; transform: translateY(0); }
  }
  @keyframes fadeUp {
    from { opacity:0; transform: translateY(20px); }
    to   { opacity:1; transform: translateY(0); }
  }
  @keyframes popIn {
    from { opacity:0; transform: scale(0.85); }
    to   { opacity:1; transform: scale(1); }
  }
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
model = None
scaler = None
model_loaded = False
load_errors = []

def _try_pickle(path):
    try:
        return pickle.load(open(path, "rb"))
    except Exception as e:
        load_errors.append((path, "pickle", repr(e)))
        return None

def _try_joblib(path):
    try:
        return joblib.load(path)
    except Exception as e:
        load_errors.append((path, "joblib", repr(e)))
        return None

for fname in ("model.pkl", "logistic.pkl"):
    if model is not None:
        break
    res = _try_pickle(fname) or _try_joblib(fname)
    if res is not None:
        if isinstance(res, tuple):
            model, scaler = res
        else:
            model, scaler = res, None
        model_loaded = True
        break

if not model_loaded:
    st.error("⚠️ Could not load model from model.pkl or logistic.pkl.")
    for p, method, err in load_errors:
        st.write(f"- `{p}` via {method}: {err}")

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-icon">❤️</div>
  <div class="hero-title">Heart Disease Predictor</div>
  <div class="hero-sub">Estimate your 10‑year coronary heart disease risk with AI</div>
</div>
""", unsafe_allow_html=True)

# ── Main glass card ───────────────────────────────────────────────────────────
st.markdown('<div class="glass-card">', unsafe_allow_html=True)

with st.form(key="main_form"):

    # Personal info
    st.markdown('<div class="section-label">👤 Personal Information</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])
    with c2:
        age = st.slider("Age", 20, 100, 50)
    with c3:
        BMI = st.number_input("BMI", 10.0, 60.0, 25.0, step=0.1)

    st.markdown("<br>", unsafe_allow_html=True)

    # Lifestyle
    st.markdown('<div class="section-label">🚬 Lifestyle</div>', unsafe_allow_html=True)
    c4, c5 = st.columns(2)
    with c4:
        currentSmoker = st.selectbox("Current Smoker", [0, 1], format_func=lambda x: "Yes" if x else "No")
    with c5:
        cigsPerDay = st.number_input("Cigarettes Per Day", 0, 100, 0)

    st.markdown("<br>", unsafe_allow_html=True)

    # Medical history
    st.markdown('<div class="section-label">🏥 Medical History</div>', unsafe_allow_html=True)
    c6, c7, c8, c9 = st.columns(4)
    with c6:
        BPMeds = st.selectbox("BP Medication", [0, 1], format_func=lambda x: "Yes" if x else "No")
    with c7:
        prevalentStroke = st.selectbox("Stroke History", [0, 1], format_func=lambda x: "Yes" if x else "No")
    with c8:
        prevalentHyp = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "Yes" if x else "No")
    with c9:
        diabetes = st.selectbox("Diabetes", [0, 1], format_func=lambda x: "Yes" if x else "No")

    st.markdown("<br>", unsafe_allow_html=True)

    # Vitals
    st.markdown('<div class="section-label">💊 Clinical Vitals</div>', unsafe_allow_html=True)
    c10, c11, c12, c13, c14 = st.columns(5)
    with c10:
        totChol = st.number_input("Total Cholesterol", 100, 700, 200)
    with c11:
        sysBP = st.number_input("Systolic BP", 80, 300, 120)
    with c12:
        diaBP = st.number_input("Diastolic BP", 50, 160, 80)
    with c13:
        heartRate = st.number_input("Heart Rate", 40, 200, 75)
    with c14:
        glucose = st.number_input("Glucose", 50, 500, 90)

    st.markdown("<br>", unsafe_allow_html=True)
    submitted = st.form_submit_button("🔍 Predict Risk")

st.markdown('</div>', unsafe_allow_html=True)

# ── Prediction ────────────────────────────────────────────────────────────────
if submitted:
    if not model_loaded:
        st.error("Model not loaded — predictions are disabled.")
    else:
        male = 1 if gender == "Male" else 0
        FEATURES = ['male','age','currentSmoker','cigsPerDay','BPMeds',
                    'prevalentStroke','prevalentHyp','diabetes','totChol',
                    'sysBP','diaBP','BMI','heartRate','glucose']
        input_df = pd.DataFrame([[male, age, currentSmoker, cigsPerDay,
                                  BPMeds, prevalentStroke, prevalentHyp,
                                  diabetes, totChol, sysBP, diaBP,
                                  BMI, heartRate, glucose]], columns=FEATURES)
        if scaler is not None:
            input_scaled = scaler.transform(input_df)
        else:
            input_scaled = input_df.values

        prediction = model.predict(input_scaled)
        probability = float(model.predict_proba(input_scaled)[0][1]) if hasattr(model, "predict_proba") else 0.0
        pct = round(probability * 100, 2)

        if prediction[0] == 1:
            st.markdown(f"""
            <div class="result-box result-high">
              <div class="result-label-high">⚠️ High Risk</div>
              <div class="result-pct">Estimated 10‑year CHD risk: <strong>{pct}%</strong></div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-box result-low">
              <div class="result-label-low">✅ Low Risk</div>
              <div class="result-pct">Estimated 10‑year CHD risk: <strong>{pct}%</strong></div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.progress(int(probability * 100))
        st.caption(f"Risk probability: {pct}%")