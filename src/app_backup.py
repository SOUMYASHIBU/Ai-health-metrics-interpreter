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
    layout="wide"
)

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

# Title and description
st.title("🏥 AI Health Metrics Interpreter")
st.markdown("""
### Your Personal Health Risk Assessment Tool
This AI-powered system analyzes your health metrics and provides personalized insights.

**⚠️ Disclaimer:** This tool is for educational purposes only and does not replace professional medical advice.
""")

# Sidebar for input
st.sidebar.header("📝 Enter Your Health Metrics")

with st.sidebar:
    st.markdown("### Personal Information")
    age = st.slider("Age (years)", 18, 100, 35)
    pregnancies = st.number_input("Number of Pregnancies", 0, 20, 0, 
                                   help="Enter 0 if not applicable")
    
    st.markdown("### Vital Signs")
    glucose = st.slider("Blood Glucose (mg/dL)", 50, 250, 120,
                        help="Normal fasting: 70-100 mg/dL")
    blood_pressure = st.slider("Blood Pressure - Diastolic (mm Hg)", 40, 130, 70,
                               help="Normal: 60-80 mm Hg")
    
    st.markdown("### Body Measurements")
    bmi = st.slider("BMI (Body Mass Index)", 15.0, 50.0, 25.0,
                    help="Normal: 18.5-24.9")
    skin_thickness = st.slider("Skin Thickness (mm)", 0, 100, 20,
                               help="Triceps skin fold thickness")
    
    st.markdown("### Lab Results")
    insulin = st.slider("Insulin Level (mu U/ml)", 0, 300, 80,
                        help="Normal fasting: 16-166 mu U/ml")
    diabetes_pedigree = st.slider("Diabetes Pedigree Function", 0.0, 2.5, 0.5,
                                  help="Family history factor")
    
    analyze_button = st.sidebar.button("🔍 Analyze Health Metrics", type="primary")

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
    
    # Scale the input (using same scaling as training)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    
    # Load original training data to fit scaler
    X_train = pd.read_csv('data/processed/X_train.csv')
    scaler.fit(X_train)
    
    # Scale new input
    input_scaled = scaler.transform(input_data)
    input_scaled = pd.DataFrame(input_scaled, columns=input_data.columns)
    
    # Get prediction
    with st.spinner("🤖 Analyzing your health metrics..."):
        risk_probability = model.predict_proba(input_scaled)[0][1]
        risk_score = risk_probability * 100
        
        # Get quick summary
        quick_summary = reporter.generate_quick_summary(risk_score)
    
    # Display results in columns
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("🎯 Diabetes Risk Score", f"{risk_score:.1f}%")
    
    with col2:
        risk_level = "Low" if risk_score < 30 else "Moderate" if risk_score < 60 else "High"
        st.metric("📊 Risk Level", risk_level)
    
    with col3:
        health_score = 100 - risk_score
        st.metric("💚 Health Score", f"{health_score:.1f}/100")
    
    # Risk gauge visualization
    st.markdown("### 📈 Risk Visualization")
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = risk_score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Diabetes Risk Score"},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 30], 'color': "lightgreen"},
                {'range': [30, 60], 'color': "yellow"},
                {'range': [60, 100], 'color': "lightcoral"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))
    
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)
    
    # Quick summary
    st.info(quick_summary)
    
    # Generate full report
    st.markdown("### 📄 Personalized Health Report")
    
    with st.spinner("✍️ Generating your personalized health report..."):
        patient_data = {
            'Age': age,
            'BMI': bmi,
            'Glucose': glucose,
            'BloodPressure': blood_pressure,
            'Insulin': insulin
        }
        
        full_report = reporter.generate_report(patient_data, risk_score)
    
    st.markdown(full_report)
    
    # Download report
    st.download_button(
        label="📥 Download Report",
        data=full_report,
        file_name=f"health_report_{age}yo.txt",
        mime="text/plain"
    )
    
    # Your metrics summary
    with st.expander("📊 Your Input Metrics Summary"):
        metrics_df = pd.DataFrame({
            'Metric': ['Age', 'Pregnancies', 'Glucose', 'Blood Pressure', 
                      'Skin Thickness', 'Insulin', 'BMI', 'Diabetes Pedigree'],
            'Value': [age, pregnancies, glucose, blood_pressure, 
                     skin_thickness, insulin, bmi, diabetes_pedigree],
            'Unit': ['years', 'count', 'mg/dL', 'mm Hg', 'mm', 'mu U/ml', 'kg/m²', 'score']
        })
        st.dataframe(metrics_df, use_container_width=True)

else:
    # Welcome screen
    st.markdown("## 👈 Get Started")
    st.markdown("""
    ### How to use this tool:
    
    1. **Enter your health metrics** in the sidebar on the left
    2. Click the **"Analyze Health Metrics"** button
    3. View your **risk score** and **personalized report**
    4. Download your report for future reference
    
    ### What you'll get:
    - 🎯 **Risk Score**: AI-calculated diabetes risk percentage
    - 📊 **Visual Dashboard**: Easy-to-understand risk gauge
    - 📄 **Detailed Report**: Personalized health insights and recommendations
    - 💡 **Action Items**: Specific steps to improve your health
    
    ### About the AI:
    - **ML Model**: Random Forest classifier (77.92% accuracy)
    - **Training Data**: 768 patient records
    - **Report Generator**: Google Gemini AI
    
    ---
    
    **Ready?** Fill in your information and click "Analyze"! ⬅️
    """)
    
    # Show sample metrics visualization
    st.markdown("### 📊 Sample Health Metrics")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Sample Patient", "35 years old")
        st.metric("BMI", "25.0")
    
    with col2:
        st.metric("Glucose", "120 mg/dL")
        st.metric("Blood Pressure", "70 mm Hg")
    
    with col3:
        st.metric("Risk Score", "45%")
        st.metric("Status", "Moderate Risk")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p><strong>AI Health Metrics Interpreter</strong> | Built with ML + LLM Technology</p>
    <p style='color: gray; font-size: 12px;'>⚠️ This tool is for educational purposes only. Always consult healthcare professionals for medical advice.</p>
</div>
""", unsafe_allow_html=True)