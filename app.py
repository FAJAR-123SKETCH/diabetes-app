# ============================================
# 🩺 Diabetes Risk Predictor Web App
# Professional Version with Landing Page
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
from PIL import Image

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
        st.error("❌ Model file not found! Please upload 'diabetes_model.pkl'")
        return None

model = load_model()

# --- CSS Styling ---
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Navigation Bar */
    .nav-section {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    
    /* Hero Section */
    .hero {
        text-align: center;
        padding: 50px 20px;
        background: white;
        border-radius: 20px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        margin-bottom: 30px;
    }
    .hero h1 {
        color: #2c3e50;
        font-size: 48px;
        margin-bottom: 10px;
    }
    .hero p {
        color: #7f8c8d;
        font-size: 20px;
    }
    
    /* Feature Cards */
    .feature-card {
        background: white;
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .feature-card h3 {
        color: #3498db;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(45deg, #3498db, #2ecc71);
        color: white;
        padding: 15px 30px;
        font-size: 18px;
        border-radius: 25px;
        border: none;
        width: 100%;
        transition: transform 0.3s;
    }
    .stButton > button:hover {
        transform: scale(1.05);
    }
    
    /* Prediction Result Boxes */
    .high-risk {
        background: linear-gradient(135deg, #ff6b6b, #ee5a5a);
        color: white;
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(255, 107, 107, 0.4);
    }
    .low-risk {
        background: linear-gradient(135deg, #2ecc71, #27ae60);
        color: white;
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(46, 204, 113, 0.4);
    }
    
    /* Info Sections */
    .info-box {
        background: white;
        padding: 25px;
        border-radius: 15px;
        border-left: 5px solid #3498db;
        margin: 15px 0;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 20px;
        color: #7f8c8d;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)

# --- Navigation Function ---
def main():
    # Sidebar Navigation
    st.sidebar.title("🩺 Diabetes Predictor")
    st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2966/2966486.png", width=80)
    
    menu = st.sidebar.radio("Navigation", ["🏠 Home", "🔮 Predict", "ℹ️ About", "📊 Statistics"])
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📌 Quick Links")
    st.sidebar.markdown("- [GitHub Repository](#)")
    st.sidebar.markdown("- [Model Documentation](#)")
    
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
        <h1>🩺 Diabetes Risk Predictor</h1>
        <p>Predict your diabetes risk with AI-Powered Machine Learning</p>
        <p style="font-size: 16px; color: #3498db;">Using Naive Bayes Algorithm • 76.62% Accuracy</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature Cards Row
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
            <h3>🔒 Private</h3>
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
    if st.button("🚀 Start Prediction"):
        show_predict_page()
    
    # Info Section
    st.markdown("---")
    st.markdown("""
    <div class="info-box">
        <h3>📌 What is Diabetes?</h3>
        <p>Diabetes is a chronic disease that occurs when the pancreas no longer produces enough insulin or when the body cannot effectively use the insulin it produces.</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================
# PREDICT PAGE
# ============================================
def show_predict_page():
    st.markdown("""
    <div class="hero" style="padding: 30px;">
        <h2>🔮 Predict Your Diabetes Risk</h2>
        <p>Fill in your health information below</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Input Form
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📝 Personal Information")
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
        age = st.number_input("Age (years)", min_value=0, max_value=120, value=30)
        bmi = st.number_input("BMI (Body Mass Index)", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
        diabetes_pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=2.5, value=0.5, step=0.01)
    
    with col2:
        st.markdown("### 🩸 Medical Information")
        glucose = st.number_input("Glucose Level (mg/dL)", min_value=0, max_value=300, value=100)
        blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=200, value=70)
        skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20)
        insulin = st.number_input("Insulin Level (mu U/mL)", min_value=0, max_value=900, value=80)
    
    st.markdown("---")
    
    # Predict Button
    if st.button("🎯 Predict Now"):
        if model is not None:
            # Prepare data
            input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                                    insulin, bmi, diabetes_pedigree, age]])
            
            # Predict
            prediction = model.predict(input_data)
            prob = model.predict_proba(input_data)[0][1]
            
            # Display Result
            st.markdown("## 📊 Your Result")
            
            if prediction[0] == 1:
                st.markdown(f"""
                <div class="high-risk">
                    <h2>⚠️ HIGH RISK DETECTED</h2>
                    <p style="font-size: 24px;">Probability: {prob*100:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
                st.warning("""
                ### ⚡ Recommendations:
                - Consult with a healthcare provider immediately
                - Monitor your blood sugar levels regularly
                - Maintain a healthy diet and exercise routine
                """)
            else:
                st.markdown(f"""
                <div class="low-risk">
                    <h2>✅ LOW RISK - No Diabetes</h2>
                    <p style="font-size: 24px;">Probability: {(1-prob)*100:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
                st.success("""
                ### 💪 Keep It Up!
                - Maintain a healthy lifestyle
                - Exercise regularly
                - Eat a balanced diet
                """)
        else:
            st.error("❌ Model not loaded! Please check the model file.")

# ============================================
# ABOUT PAGE
# ============================================
def show_about_page():
    st.markdown("""
    <div class="hero" style="padding: 30px;">
        <h2>ℹ️ About This Project</h2>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
        <h3>🎓 Project Overview</h3>
        <p>This is a machine learning project designed to predict the risk of diabetes based on various health metrics. The model uses the Pima Indians Diabetes Database.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
        <h3>🧠 Machine Learning Models Used</h3>
        <ul>
            <li>Naive Bayes (Best: 76.62% accuracy)</li>
            <li>Logistic Regression (75.32%)</li>
            <li>Decision Tree (74.68%)</li>
            <li>Random Forest (72.08%)</li>
            <li>KNN (69.48%)</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
        <h3>🔧 Technologies Used</h3>
        <p>Python • Scikit-Learn • Streamlit • Pandas • NumPy</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================
# STATISTICS PAGE
# ============================================
def show_statistics_page():
    st.markdown("""
    <div class="hero" style="padding: 30px;">
        <h2>📊 Model Statistics</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # Show model comparison table
    data = {
        'Model': ['Naive Bayes', 'Logistic Regression', 'Decision Tree', 'Random Forest', 'KNN'],
        'Accuracy': [0.7662, 0.7532, 0.7468, 0.7208, 0.6948]
    }
    df = pd.DataFrame(data)
    
    # Display as table
    st.table(df)
    
    # Best model highlight
    st.success(f"🏆 Best Model: **Naive Bayes** with **{data['Accuracy'][0]*100:.2f}%** accuracy")

# --- Run App ---
if __name__ == "__main__":
    main()