# Diabetes Prediction Web App
# Built with Streamlit

import streamlit as st
import pandas as pd
import numpy as np
import pickle

# --- Page Configuration ---
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="centered"
)

# --- Load Model ---
@st.cache_resource
def load_model():
    try:
        model = pickle.load(open('diabetes_model.pkl', 'rb'))
        return model
    except FileNotFoundError:
        st.error("Model file not found!")
        return None

model = load_model()

# --- CSS Styling ---
st.markdown("""
<style>
    .stButton > button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        padding: 14px;
        font-size: 18px;
        border-radius: 10px;
        border: none;
    }
    .stButton > button:hover {
        background-color: #45a049;
    }
</style>
""", unsafe_allow_html=True)

# --- App Title ---
st.title("🩺 Diabetes Risk Predictor")
st.markdown("---")
st.write("Enter your health information below to check your diabetes risk.")

# --- Input Form ---
col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
    glucose = st.number_input("Glucose (mg/dL)", min_value=0, max_value=300, value=100)
    blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=200, value=70)
    skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20)

with col2:
    insulin = st.number_input("Insulin (mu U/mL)", min_value=0, max_value=900, value=80)
    bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
    diabetes_pedigree = st.number_input("Diabetes Pedigree", min_value=0.0, max_value=2.5, value=0.5, step=0.01)
    age = st.number_input("Age (years)", min_value=0, max_value=120, value=30)

# --- Predict Button ---
st.markdown("---")
if st.button("🔮 Predict Risk"):
    if model is not None:
        input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                                insulin, bmi, diabetes_pedigree, age]])
        
        prediction = model.predict(input_data)
        prob = model.predict_proba(input_data)[0][1]
        
        st.markdown("## 📊 Result")
        
        if prediction[0] == 1:
            st.error(f"⚠️ HIGH RISK DETECTED (Probability: {prob*100:.1f}%)")
            st.warning("Please consult a healthcare provider.")
        else:
            st.success(f"✅ Low Risk - No Diabetes (Probability: {(1-prob)*100:.1f}%)")

st.markdown("---")
st.caption("Built for educational purposes only. Not medical advice.")