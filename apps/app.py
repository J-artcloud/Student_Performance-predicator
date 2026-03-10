import streamlit as st
import joblib
import pandas as pd
import time
from pathlib import Path

# ---------------- PAGE CONFIG (MUST BE FIRST STREAMLIT COMMAND) ----------------
st.set_page_config(
    page_title="AI Performance Predictor",
    page_icon="📊",
    layout="wide"
)

# ---------------- PATH TO MODEL ----------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "models" / "model.joblib"

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    return model

model = load_model()

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700&family=Poppins:wght@300;400;600&display=swap" rel="stylesheet">

<style>

/* ---------- GLOBAL FONT ---------- */
html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

/* ---------- APP BACKGROUND ---------- */
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: white;
}

/* ---------- TITLE ---------- */
.title {
    font-family: 'Orbitron', sans-serif;
    font-size: 40px;
    text-align: center;
    color: #00FFD1;
    letter-spacing: 2px;
    animation: glow 2s infinite alternate;
}

@keyframes glow {
    from { text-shadow: 0 0 10px #00ffd1; }
    to { text-shadow: 0 0 25px #00ffd1; }
}

/* ---------- WELCOME TEXT ---------- */
#welcome-text {
    text-align: center;
    font-size: 18px;
    padding: 15px;
    background: rgba(255,255,255,0.05);
    border-radius: 12px;
    backdrop-filter: blur(8px);
}

/* ---------- SIDEBAR ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #141e30, #243b55);
}

/* ---------- BUTTON ---------- */
.stButton > button {
    background: linear-gradient(90deg, #00FFD1, #00C9FF);
    color: black;
    border-radius: 12px;
    border: none;
    font-weight: 600;
    padding: 10px 20px;
    transition: 0.3s;
}

.stButton > button:hover {
    transform: scale(1.05);
    box-shadow: 0px 0px 15px #00FFD1;
}

/* ---------- DATAFRAME CARD ---------- */
[data-testid="stDataFrame"] {
    background-color: rgba(255,255,255,0.05);
    border-radius: 12px;
    padding: 10px;
}

/* ---------- PREDICTION RESULT ---------- */
.prediction-result {
    font-size: 28px;
    font-weight: bold;
    text-align: center;
    padding: 20px;
    margin-top: 20px;
    border-radius: 15px;
    background: linear-gradient(90deg, #00FFD1, #00C9FF);
    color: black;
    animation: fadeIn 1s ease-in-out;
}

@keyframes fadeIn {
    from {opacity: 0; transform: translateY(20px);}
    to {opacity: 1; transform: translateY(0);}
}

</style>
""", unsafe_allow_html=True)

# ---------------- UI ----------------
st.markdown(
    "<h2 style='text-align:center;'>📊 AI Performance Predictor</h2>",
    unsafe_allow_html=True
)

st.markdown(
    """
    <div style="text-align:center;">
    This app predicts <strong>if a student has passed(1) or failed(0)</strong>
    based on academic features.
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# ---------------- SIDEBAR ----------------
st.sidebar.header("Check your chance of success!")
st.sidebar.subheader("Input Features")

def user_input_features():

    studytime = st.sidebar.slider("Study Time", 0, 5, 1)
    absences = st.sidebar.slider("Absences", 0, 30, 2)
    failures = st.sidebar.slider("Failures", 0, 4, 0)
    G2 = st.sidebar.slider("Second-term Mark", 0, 20, 10)

    data = {
        "studytime": studytime,
        "abscences": absences,   # keep SAME spelling as training data
        "failures": failures,
        "G2": G2
    }

    return pd.DataFrame([data])

input_df = user_input_features()

# ---------------- DISPLAY INPUTS ----------------
st.header("Your Inputs")
st.dataframe(input_df)

# ---------------- PREDICTION ----------------
if st.sidebar.button("🔮 Predict Performance"):

    with st.spinner("Predicting..."):
        time.sleep(2)  # animation feeling

        prediction = model.predict(input_df)[0]
        st.markdown(
    f"<div class='prediction-result'>Predicted Class: {prediction: }</div>",
    unsafe_allow_html=True
)
       