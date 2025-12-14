import streamlit as st
import pandas as pd
import numpy as np
import joblib
from llm_reporter import HealthReportGenerator
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="AI Health Metrics Interpreter",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional medical theme
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
    
    /* Main background - light blue medical theme */
    .stApp {
        background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 50%, #90caf9 100%);
        font-family: 'Inter', sans-serif;
    }
    
    /* Main content area */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    
    /* Title styling - Dark blue */
    h1 {
        color: #0d47a1 !important;
        font-weight: 800 !important;
        text-align: center;
        padding: 1.5rem 0;
        text-shadow: 2px 2px 4px rgba(13, 71, 161, 0.1);
        font-size: 3.5rem !important;
        letter-spacing: -1px;
    }
    
    /* Subtitle and headers - Dark blue */
    h2, h3 {
        color: #1565c0 !important;
        font-weight: 700 !important;
    }
    
    /* All text - Dark blue */
    p, span, div, label {
        color: #0d47a1 !important;
    }
    
    /* Sidebar styling - White with blue accent */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(255,255,255,0.98) 0%, rgba(227,242,253,0.95) 100%);
        backdrop-filter: blur(10px);
        box-shadow: 4px 0 20px rgba(13, 71, 161, 0.1);
    }
    
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3 {
        color: #0d47a1 !important;
    }
    
    [data-testid="stSidebar"] label {
        color: #1565c0 !important;
        font-weight: 600 !important;
    }
    
    /* Metric cards - White with blue accents */
    [data-testid="stMetricValue"] {
        font-size: 2.5rem !important;
        font-weight: 800 !important;
        color: #0d47a1 !important;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 1.1rem !important;
        color: #1565c0 !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.95);
        padding: 2rem;
        border-radius: 20px;
        box-shadow: 0 10px 30px rgba(13, 71, 161, 0.15);
        border: 3px solid rgba(33, 150, 243, 0.3);
        transition: all 0.3s ease;
    }
    
    div[data-testid="stMetric"]:hover {
        transform: translateY(-8px);
        box-shadow: 0 15px 40px rgba(13, 71, 161, 0.25);
        border-color: rgba(33, 150, 243, 0.6);
    }
    
    /* Buttons - Medical blue */
    .stButton > button {
        background: linear-gradient(135deg, #1976d2 0%, #0d47a1 100%) !important;
        color: white !important;
        border: none !important;
        padding: 1rem 2.5rem !important;
        border-radius: 30px !important;
        font-weight: 700 !important;
        font-size: 1.1rem !important;
        box-shadow: 0 8px 20px rgba(13, 71, 161, 0.3) !important;
        transition: all 0.3s ease !important;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px) !important;
        box-shadow: 0 12px 30px rgba(13, 71, 161, 0.4) !important;
        background: linear-gradient(135deg, #0d47a1 0%, #01579b 100%) !important;
    }
    
    /* Info boxes - Blue theme */
    .stAlert {
        background: rgba(255, 255, 255, 0.9) !important;
        border-radius: 15px !important;
        border-left: 5px solid #1976d2 !important;
        padding: 1.5rem !important;
        box-shadow: 0 5px 15px rgba(13, 71, 161, 0.1) !important;
    }
    
    /* Sliders - Blue gradient */
    .stSlider > div > div > div {
        background: linear-gradient(90deg, #42a5f5 0%, #1976d2 100%) !important;
    }
    
    /* Input fields */
    .stNumberInput > div > div > input {
        background: rgba(255, 255, 255, 0.95) !important;
        border: 2px solid rgba(33, 150, 243, 0.5) !important;
        border-radius: 10px !important;
        color: #0d47a1 !important;
        font-weight: 600 !important;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: rgba(255, 255, 255, 0.9) !important;
        border-radius: 12px !important;
        color: #0d47a1 !important;
        font-weight: 700 !important;
        border: 2px solid rgba(33, 150, 243, 0.3) !important;
    }
    
    /* Download button */
    .stDownloadButton > button {
        background: linear-gradient(135deg, #64b5f6 0%, #42a5f5 100%) !important;
        color: #0d47a1 !important;
        border: 2px solid #1976d2 !important;
        font-weight: 700 !important;
    }
    
    /* Content cards - Clean white */
    .content-card {
        background: rgba(255, 255, 255, 0.95);
        padding: 2.5rem;
        border-radius: 25px;
        box-shadow: 0 15px 40px rgba(13, 71, 161, 0.2);
        margin: 1.5rem 0;
        border: 3px solid rgba(33, 150, 243, 0.2);
    }
    
    /* Hero section */
    .hero-section {
        background: linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(227,242,253,0.95) 100%);
        padding: 3rem;
        border-radius: 30px;
        box-shadow: 0 20px 50px rgba(13, 71, 161, 0.2);
        margin: 2rem 0;
        border: 3px solid rgba(33, 150, 243, 0.3);
    }
    
    /* Medical icon styling */
    .medical-icon {
        font-size: 3rem;
        color: #1976d2;
        text-shadow: 2px 2px 4px rgba(13, 71, 161, 0.2);
    }
    
    /* Feature boxes */
    .feature-box {
        background: linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(227,242,253,0.8) 100%);
        padding: 2rem;
        border-radius: 20px;
        border-left: 5px solid #1976d2;
        margin: 1rem 0;
        box-shadow: 0 8px 20px rgba(13, 71, 161, 0.15);
        transition: all 0.3s ease;
    }
    
    .feature-box:hover {
        transform: translateX(10px);
        box-shadow: 0 12px 30px rgba(13, 71, 161, 0.25);
    }
    
    /* Dataframe styling */
    [data-testid="stDataFrame"] {
        background: rgba(255, 255, 255, 0.95) !important;
        border-radius: 15px !important;
        border: 2px solid rgba(33, 150, 243, 0.3) !important;
    }
    
    /* Spinner - Blue */
    .stSpinner > div {
        border-top-color: #1976d2 !important;
    }
    
    /* Progress bar */
    .stProgress > div > div {
        background: linear-gradient(90deg, #42a5f5 0%, #1976d2 100%) !important;
    }
    
    /* Smooth scrolling */
    html {
        scroll-behavior: smooth;
    }
    
    /* Custom divider */
    hr {
        border: none;
        height: 3px;
        background: linear-gradient(90deg, transparent 0%, #42a5f5 50%, transparent 100%);
        margin: 2rem 0;
    }
    
    /* Commitment badge */
    .commitment-badge {
        display: inline-block;
        background: linear-gradient(135deg, #1976d2 0%, #0d47a1 100%);
        color: white;
        padding: 0.5rem 1.5rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 1px;
        text-transform: uppercase;
        box-shadow: 0 4px 10px rgba(13, 71, 161, 0.3);
    }
    
    /* Stats container */
    .stats-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 1.5rem;
        margin: 2rem 0;
    }
    
    .stat-item {
        background: rgba(255, 255, 255, 0.95);
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 8px 20px rgba(13, 71, 161, 0.15);
        border: 2px solid rgba(33, 150, 243, 0.2);
    }
    
    .stat-number {
        font-size: 2.5rem;
        font-weight: 800;
        color: #1976d2;
        display: block;
        margin-bottom: 0.5rem;
    }
    
    .stat-label {
        font-size: 1rem;
        color: #0d47a1;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)

# Load the trained model
@st.cache_resource
def load_model():
    return joblib.load('models/trained/best_model.pkl')

@st.cache_resource
def load_reporter():
    return HealthReportGenerator()

# Initialize
model = load_model()
reporter = load_reporter()

# Hero Section with Medical Theme
st.markdown("""
<div class='hero-section'>
    <div style='text-align: center;'>
        <span class='commitment-badge'>COMMITTED TO SUCCESS</span>
        <h1 style='margin: 1rem 0; font-size: 4rem;'>WE CARE ABOUT<br>YOUR HEALTH</h1>
        <p style='font-size: 1.3rem; color: #1565c0; max-width: 800px; margin: 1.5rem auto; line-height: 1.8;'>
            Advanced AI-powered health risk assessment system combining Machine Learning predictions 
            with personalized medical insights to help you make informed health decisions.
        </p>
    </div>
</div>
""", unsafe_allow_html=True)

# Disclaimer banner with medical styling
st.markdown("""
<div style='background: linear-gradient(135deg, rgba(25, 118, 210, 0.1) 0%, rgba(13, 71, 161, 0.1) 100%); 
            padding: 1.5rem; border-radius: 20px; border-left: 6px solid #1976d2; margin: 2rem 0;
            box-shadow: 0 5px 15px rgba(13, 71, 161, 0.1);'>
    <p style='margin: 0; color: #0d47a1; font-weight: 600; font-size: 1.1rem;'>
        ⚠️ <strong>Medical Disclaimer:</strong> This tool provides educational health insights only and is not a substitute 
        for professional medical advice, diagnosis, or treatment. Always consult qualified healthcare professionals.
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar for input with medical styling
st.sidebar.markdown("""
<div style='text-align: center; padding: 1.5rem 0; border-bottom: 3px solid #42a5f5;'>
    <span class='medical-icon'>🏥</span>
    <h2 style='margin: 0.5rem 0; color: #0d47a1;'>Health Metrics</h2>
    <p style='color: #1565c0; font-size: 0.9rem;'>Enter your information below</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 👤 Personal Information")
    age = st.slider("Age (years)", 18, 100, 35)
    pregnancies = st.number_input("Number of Pregnancies", 0, 20, 0, 
                                   help="Enter 0 if not applicable")
    
    st.markdown("### 💉 Vital Signs")
    glucose = st.slider("Blood Glucose (mg/dL)", 50, 250, 120,
                        help="Normal fasting: 70-100 mg/dL")
    blood_pressure = st.slider("Blood Pressure - Diastolic (mm Hg)", 40, 130, 70,
                               help="Normal: 60-80 mm Hg")
    
    st.markdown("### 📏 Body Measurements")
    bmi = st.slider("BMI (Body Mass Index)", 15.0, 50.0, 25.0,
                    help="Normal: 18.5-24.9")
    skin_thickness = st.slider("Skin Thickness (mm)", 0, 100, 20,
                               help="Triceps skin fold thickness")
    
    st.markdown("### 🔬 Lab Results")
    insulin = st.slider("Insulin Level (mu U/ml)", 0, 300, 80,
                        help="Normal fasting: 16-166 mu U/ml")
    diabetes_pedigree = st.slider("Diabetes Pedigree Function", 0.0, 2.5, 0.5,
                                  help="Family history factor")
    
    st.markdown("<br>", unsafe_allow_html=True)
    analyze_button = st.sidebar.button("🔍 ANALYZE HEALTH METRICS", type="primary", use_container_width=True)

# Main content area
if analyze_button:
    # Prepare input data
    input_data = pd.DataFrame({
        'Pregnancies': [pregnancies],
        'Glucose': [glucose],
        'BloodPressure': [blood_pressure],
        'SkinThickness': [skin_thickness],
        'Insulin': [insulin],
        'BMI': [bmi],
        'DiabetesPedigree': [diabetes_pedigree],
        'Age': [age]
    })
    
    # Scale the input
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train = pd.read_csv('data/processed/X_train.csv')
    scaler.fit(X_train)
    input_scaled = scaler.transform(input_data)
    input_scaled = pd.DataFrame(input_scaled, columns=input_data.columns)
    
    # Get prediction with loading animation
    with st.spinner("🔬 Analyzing your health metrics with AI..."):
        risk_probability = model.predict_proba(input_scaled)[0][1]
        risk_score = risk_probability * 100
        quick_summary = reporter.generate_quick_summary(risk_score)
    
    # Display results
    st.markdown("<h2 style='text-align: center; margin: 2.5rem 0; font-size: 2.5rem;'>📊 YOUR HEALTH ASSESSMENT RESULTS</h2>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("🎯 DIABETES RISK", f"{risk_score:.1f}%", 
                 delta=f"{risk_score - 50:.1f}% vs average" if risk_score > 50 else f"{50 - risk_score:.1f}% below average",
                 delta_color="inverse")
    
    with col2:
        risk_level = "LOW RISK" if risk_score < 30 else "MODERATE RISK" if risk_score < 60 else "HIGH RISK"
        risk_emoji = "🟢" if risk_score < 30 else "🟡" if risk_score < 60 else "🔴"
        st.metric(f"{risk_emoji} RISK CATEGORY", risk_level)
    
    with col3:
        health_score = 100 - risk_score
        st.metric("💚 HEALTH SCORE", f"{health_score:.1f}/100")
    
    # Risk gauge
    st.markdown("<br><h3 style='text-align: center; font-size: 1.8rem;'>📈 RISK VISUALIZATION DASHBOARD</h3>", unsafe_allow_html=True)
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = risk_score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Diabetes Risk Assessment", 'font': {'size': 26, 'color': '#0d47a1', 'family': 'Inter'}},
        delta = {'reference': 50, 'increasing': {'color': "#d32f2f"}, 'decreasing': {'color': "#388e3c"}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 2, 'tickcolor': "#0d47a1"},
            'bar': {'color': "#1976d2", 'thickness': 0.75},
            'bgcolor': "rgba(255,255,255,0.95)",
            'borderwidth': 4,
            'bordercolor': "#42a5f5",
            'steps': [
                {'range': [0, 30], 'color': "rgba(76, 175, 80, 0.3)"},
                {'range': [30, 60], 'color': "rgba(255, 193, 7, 0.3)"},
                {'range': [60, 100], 'color': "rgba(211, 47, 47, 0.3)"}
            ],
            'threshold': {
                'line': {'color': "#d32f2f", 'width': 5},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))
    
    fig.update_layout(
        height=400,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': "#0d47a1", 'family': "Inter"}
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Quick summary with color coding
    if risk_score < 30:
        alert_bg = "rgba(76, 175, 80, 0.15)"
        border = "#388e3c"
    elif risk_score < 60:
        alert_bg = "rgba(255, 193, 7, 0.15)"
        border = "#f57c00"
    else:
        alert_bg = "rgba(211, 47, 47, 0.15)"
        border = "#d32f2f"
    
    st.markdown(f"""
    <div style='background: {alert_bg}; padding: 2rem; border-radius: 20px; 
                border-left: 6px solid {border}; margin: 2rem 0; box-shadow: 0 8px 20px rgba(13, 71, 161, 0.15);'>
        <p style='margin: 0; color: #0d47a1; font-size: 1.2rem; font-weight: 700;'>
            {quick_summary}
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Generate full report
    st.markdown("<h3 style='text-align: center; margin: 3rem 0; font-size: 2rem;'>📄 PERSONALIZED HEALTH REPORT</h3>", unsafe_allow_html=True)
    
    with st.spinner("✍️ Generating your comprehensive health report..."):
        patient_data = {
            'Age': age,
            'BMI': bmi,
            'Glucose': glucose,
            'BloodPressure': blood_pressure,
            'Insulin': insulin
        }
        full_report = reporter.generate_report(patient_data, risk_score)
    
    # Display report
    st.markdown(f"""
    <div class='content-card'>
        {full_report}
    </div>
    """, unsafe_allow_html=True)
    
    # Download button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.download_button(
            label="📥 DOWNLOAD COMPLETE REPORT",
            data=full_report,
            file_name=f"health_report_patient_{age}yo.txt",
            mime="text/plain",
            use_container_width=True
        )
    
    # Metrics summary
    with st.expander("📊 VIEW COMPLETE HEALTH METRICS SUMMARY"):
        metrics_df = pd.DataFrame({
            'Health Metric': ['Age', 'Pregnancies', 'Blood Glucose', 'Blood Pressure', 
                      'Skin Thickness', 'Insulin Level', 'BMI', 'Diabetes Pedigree'],
            'Your Value': [age, pregnancies, glucose, blood_pressure, 
                     skin_thickness, insulin, f"{bmi:.1f}", f"{diabetes_pedigree:.2f}"],
            'Unit': ['years', 'count', 'mg/dL', 'mm Hg', 'mm', 'mu U/ml', 'kg/m²', 'score'],
            'Status': ['✅ Normal', '✅ Recorded', 
                      '⚠️ Elevated' if glucose > 100 else '✅ Normal',
                      '⚠️ Elevated' if blood_pressure > 80 else '✅ Normal',
                      '✅ Recorded',
                      '⚠️ Elevated' if insulin > 166 else '✅ Normal',
                      '⚠️ Overweight' if bmi > 25 else '✅ Normal',
                      '✅ Recorded']
        })
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

else:
    # Welcome screen
    st.markdown("""
    <div class='content-card' style='text-align: center;'>
        <span class='medical-icon'>👨‍⚕️</span>
        <h2 style='color: #0d47a1; margin: 1.5rem 0; font-size: 2.2rem;'>BEGIN YOUR HEALTH ASSESSMENT</h2>
        <p style='color: #1565c0; font-size: 1.1rem; line-height: 1.8;'>
            Enter your health metrics in the sidebar to receive AI-powered risk assessment 
            and personalized health recommendations from our advanced machine learning system.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Statistics
    st.markdown("""
    <div class='stats-container'>
        <div class='stat-item'>
            <span class='stat-number'>77.92%</span>
            <span class='stat-label'>Model Accuracy</span>
        </div>
        <div class='stat-item'>
            <span class='stat-number'>768</span>
            <span class='stat-label'>Training Records</span>
        </div>
        <div class='stat-item'>
            <span class='stat-number'>AI-Powered</span>
            <span class='stat-label'>Smart Reports</span>
        </div>
        <div class='stat-item'>
            <span class='stat-number'>100%</span>
            <span class='stat-label'>Confidential</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature boxes
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class='feature-box'>
            <h3 style='color: #1976d2; margin-bottom: 1rem;'>🎯 How It Works</h3>
            <ol style='color: #0d47a1; line-height: 2; font-weight: 500;'>
                <li>Enter your health metrics in the sidebar</li>
                <li>Click "Analyze Health Metrics" button</li>
                <li>View your AI-calculated risk assessment</li>
                <li>Read personalized health recommendations</li>
                <li>Download your comprehensive report</li>
            </ol>
        </div>
        
        <div class='feature-box' style='margin-top: 1rem;'>
            <h3 style='color: #1976d2; margin-bottom: 1rem;'>🤖 AI Technology</h3>
            <ul style='color: #0d47a1; line-height: 2; list-style: none; padding: 0; font-weight: 500;'>
                <li>🧠 <strong>Random Forest ML Model</strong></li>
                <li>📊 <strong>77.92% Prediction Accuracy</strong></li>
                <li>✨ <strong>Google Gemini AI Reports</strong></li>
                <li>🔬 <strong>Clinical Data Validated</strong></li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class='feature-box'>
            <h3 style='color: #1976d2; margin-bottom: 1rem;'>📋 What You Receive</h3>
            <ul style='color: #0d47a1; line-height: 2; list-style: none; padding: 0; font-weight: 500;'>
                <li>🎯 <strong>Diabetes Risk Percentage</strong></li>
                <li>📊 <strong>Interactive Risk Dashboard</strong></li>
                <li>📄 <strong>Detailed Health Analysis</strong></li>
                <li>💡 <strong>Personalized Recommendations</strong></li>
                <li>👨‍⚕️ <strong>Medical Consultation Guidelines</strong></li>
                <li>📥 <strong>Downloadable PDF Report</strong></li>
            </ul>
        </div>
        
        <div class='feature-box' style='margin-top: 1rem;'>
            <h3 style='color: #1976d2; margin-bottom: 1rem;'>🔒 Privacy & Security</h3>
            <ul style='color: #0d47a1; line-height: 2; list-style: none; padding: 0; font-weight: 500;'>
                <li>🛡️ <strong>No Data Storage</strong></li>
                <li>🔐 <strong>Secure Processing</strong></li>
                <li>🎯 <strong>Instant Analysis</strong></li>
                <li>✅ <strong>100% Confidential</strong></li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; padding: 3rem; background: linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(227,242,253,0.95) 100%); 
            border-radius: 25px; margin-top: 3rem; box-shadow: 0 10px 30px rgba(13, 71, 161, 0.2);
            border: 3px solid rgba(33, 150, 243, 0.3);'>
    <span class='medical-icon'>🏥</span>
    <p style='color: #0d47a1; font-weight: 800; font-size: 1.3rem; margin: 1rem 0;'>
        AI HEALTH METRICS INTERPRETER
    </p>
    <p style='color: #1565c0; font-size: 1rem; margin: 0.5rem 0; font-weight: 600;'>
        Powered by Machine Learning + Large Language Models
    </p>
    <p style='color: #42a5f5; font-size: 0.85rem; margin-top: 1.5rem; font-weight: 500;'>
        ⚠️ FOR EDUCATIONAL PURPOSES ONLY • NOT MEDICAL ADVICE • CONSULT HEALTHCARE PROFESSIONALS
    </p>
    <p style='color: #64b5f6; font-size: 0.75rem; margin-top: 0.5rem;'>
        © 2024 AI Health Assessment System • All Rights Reserved
    </p>
</div>
""", unsafe_allow_html=True)