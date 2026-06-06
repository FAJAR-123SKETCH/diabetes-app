# ============================================
# 🩺 Diabetes Risk Predictor Web App
# Fixed Version - Better Visibility
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle

# --- Page Configuration ---
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="wide"
)

# --- Load Model ---
@st.cache_resource
def load_model():
    try:
        model = pickle.load(open('diabetes_model.pkl', 'rb'))
        return model
    except FileNotFoundError:
        st.error("❌ Model file not found!")
        return None

model = load_model()

# --- CSS Styling ---
st.markdown("""
<style>
    /* Main Background - Light Blue */
    .stApp {
        background-color: #f0f8ff;
    }
    
    /* Titles - Dark Blue */
    h1 {
        color: #1a5276 !important;
    }
    h2 {
        color: #2874a6 !important;
    }
    h3 {
        color: #2e86c1 !important;
    }
    
    /* Paragraph Text - Dark Gray */
    p {
        color: #2c3e50 !important;
        font-size: 18px !important;
    }
    
    /* Labels - Dark */
    .stNumberInput label, .stSelectbox label {
        color: #1a252f !important;
        font-weight: bold !important;
    }
    
    /* Input Fields */
    .stNumberInput > div > div > input {
        background-color: white;
        border: 2px solid #3498db;
        color: #1a252f;
    }
    
    /* Hero Section - Blue Background */
    .hero {
        background: linear-gradient(135deg, #1a5276, #2874a6);
        padding: 40px;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 30px;
    }
    .hero h1 {
        color: white !important;
        font-size: 42px;
    }
    .hero p {
        color: #d5d8dc !important;
        font-size: 20px;
    }
    
    /* Feature Cards - White with Border */
    .feature-card {
        background: white;
        border: 2px solid #3498db;
        padding: 25px;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    .feature-card h3 {
        color: #1a5276;
    }
    .feature-card p {
        color: #566573 !important;
    }
    
    /* Buttons - Green */
    .stButton > button {
        background: linear-gradient(45deg, #27ae60, #2ecc71);
        color: white !important;
        padding: 15px 30px;
        font-size: 20px;
        font-weight: bold;
        border-radius: 25px;
        border: none;
        width: 100%;
    }
    
    /* Warning Boxes - Red */
    .stAlert {
        background-color: #fadbd8;
        border: 2px solid #e74c3c;
    }
    
    /* Success Boxes - Green */
    .stSuccess {
        background-color: #d5f5e3;
        border: 2px solid #27ae60;
    }
    
    /* Info Boxes - Blue */
    .info-box {
        background: white;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #3498db;
        margin: 15px 0;
    }
    .info-box h3 {
        color: #1a5276;
    }
    .info-box p {
        color: #2c3e50 !important;
    }
    
    /* Tables */
    .dataframe {
        background: white;
    }
</style>
""", unsafe_allow_html=True)

# --- Navigation Function ---
def main():
    # Sidebar
    st.sidebar.title("🩺 Diabetes Predictor")
    st.sidebar.markdown("---")
    
    menu = st.sidebar.radio("Go to:", ["🏠 Home", "🔮 Predict", "ℹ️ About", "📊 Statistics"])
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Built with Python & Streamlit**")

    # --- ROUTING ---
    if menu == "🏠 Home":
        show_home_page()
    elif menu == "🔮 Predict":
        show_predict_page()
    elif menu == "ℹ️ About":
        show_about_page()
    elif menu == "📊 Statistics":
        show_statistics_page()

# ============================================
# HOME PAGE
# ============================================
def show_home_page():
    # Hero Section
    st.markdown("""
    <div class="hero">
        <h1>💙 Diabetes Risk Predictor</h1>
        <p>Predict your diabetes risk with AI-Powered Machine Learning</p>
        <p style="color: #2ecc71 !important;">Using Naive Bayes Algorithm • 76.62% Accuracy</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature Cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>⚡ Fast Results</h3>
            <p>Get your prediction in less than 1 second</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>🔒 Private & Secure</h3>
            <p>Your data stays on your device</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card">
            <h3>📱 Easy to Use</h3>
            <p>Simple form with instant results</p>
        </div>
        """, unsafe_allow_html=True)
    
    # CTA Button
    st.markdown("---")
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🚀 Start Prediction Now"):
        show_predict_page()
    
    # Info Section
    st.markdown("---")
    st.markdown("""
    <div class="info-box">
        <h3>📌 What is Diabetes?</h3>
        <p>Diabetes is a chronic disease that occurs when the body cannot properly use insulin. It affects millions of people worldwide. Early detection can help prevent complications.</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================
# PREDICT PAGE
# ============================================
def show_predict_page():
    st.markdown("""
    <div class="hero" style="padding: 30px;">
        <h1>🔮 Predict Your Diabetes Risk</h1>
        <p>Fill in your health information below</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Input Form
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📝 Personal Information")
        pregnancies = st.number_input("Number of Pregnancies", min_value=0, max_value=20, value=1)
        age = st.number_input("Your Age (years)", min_value=0, max_value=120, value=30)
        bmi = st.number_input("BMI (Body Mass Index)", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
        diabetes_pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=2.5, value=0.5, step=0.01)
    
    with col2:
        st.markdown("### 🩸 Medical Test Results")
        glucose = st.number_input("Glucose Level (mg/dL)", min_value=0, max_value=300, value=100)
        blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=200, value=70)
        skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20)
        insulin = st.number_input("Insulin Level (mu U/mL)", min_value=0, max_value=900, value=80)
    
    st.markdown("---")
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Predict Button
    if st.button("🎯 PREDICT NOW"):
        if model is not None:
            # Prepare data
            input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                                    insulin, bmi, diabetes_pedigree, age]])
            
            # Predict
            prediction = model.predict(input_data)
            prob = model.predict_proba(input_data)[0][1]
            
            st.markdown("---")
            st.markdown("## 📊 YOUR RESULT")
            
            if prediction[0] == 1:
                st.error(f"⚠️ **HIGH RISK DETECTED**")
                st.markdown(f"### Probability: **{prob*100:.1f}%**")
                st.warning("### ⚡ Recommendations:\n\n1. Consult with a healthcare provider\n2. Monitor blood sugar regularly\n3. Maintain healthy diet\n4. Exercise daily")
            else:
                st.success(f"✅ **LOW RISK - No Diabetes Detected**")
                st.markdown(f"### Probability: **{(1-prob)*100:.1f}%**")
                st.info("### 💪 Keep it up!\n\n1. Maintain healthy lifestyle\n2. Exercise regularly\n3. Eat balanced diet")
        else:
            st.error("❌ Model not loaded!")

# ============================================
# ABOUT PAGE
# ============================================
def show_about_page():
    st.markdown("""
    <div class="hero" style="padding: 30px;">
        <h1>ℹ️ About This Project</h1>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
        <h3>🎓 Project Overview</h3>
        <p>This is a machine learning project designed to predict diabetes risk using the Pima Indians Diabetes Database. Multiple ML algorithms were tested to find the best performer.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
        <h3>🧠 Models Tested</h3>
        <p>1. Naive Bayes (Best: 76.62%)<br>
        2. Logistic Regression (75.32%)<br>
        3. Decision Tree (74.68%)<br>
        4. Random Forest (72.08%)<br>
        5. KNN (69.48%)</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
        <h3>🔧 Technologies Used</h3>
        <p>Python • Scikit-Learn • Streamlit • Pandas • NumPy • Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================
# STATISTICS PAGE
# ============================================
def show_statistics_page():
    st.markdown("""
    <div class="hero" style="padding: 30px;">
        <h1>📊 Model Statistics</h1>
    </div>
    """, unsafe_allow_html=True)
    
    # Model comparison table
    data = {
        'Model': ['🏆 Naive Bayes', 'Logistic Regression', 'Decision Tree', 'Random Forest', 'KNN'],
        'Accuracy': ['76.62%', '75.32%', '74.68%', '72.08%', '69.48%'],
        'Status': ['✅ Best', '•', '•', '•', '•']
    }
    df = pd.DataFrame(data)
    
    st.table(df)
    
    st.success("🏆 Best Model: **Naive Bayes** with **76.62%** accuracy")

# --- Run App ---
if __name__ == "__main__":
    main()