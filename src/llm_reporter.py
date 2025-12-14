import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class HealthReportGenerator:
    def __init__(self):
        api_key = os.getenv('GOOGLE_API_KEY')
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in .env file")
    
        genai.configure(api_key=api_key)
    
    # Try gemini-pro first, fallback to gemini-1.5-flash
        try:
            self.model = genai.GenerativeModel('gemini-flash-latest')
        except:
            self.model = genai.GenerativeModel('gemini-pro')
    
        print("✅ Gemini API initialized")
    
    def create_report_prompt(self, patient_data, risk_score):
        """Create a detailed prompt for health report generation"""
        
        prompt = f"""
You are a compassionate health AI assistant. Generate a personalized health report.

**Patient Health Metrics:**
- Age: {patient_data.get('Age', 'N/A')} years
- BMI: {patient_data.get('BMI', 'N/A')}
- Blood Glucose: {patient_data.get('Glucose', 'N/A')} mg/dL
- Blood Pressure: {patient_data.get('BloodPressure', 'N/A')} mm Hg
- Insulin Level: {patient_data.get('Insulin', 'N/A')} mu U/ml

**AI Risk Assessment:**
- Diabetes Risk Score: {risk_score:.1f}%

**Please provide:**

1. **Health Status Summary** (2-3 sentences)
   - Overall assessment of current health metrics

2. **Risk Level Interpretation**
   - What does a {risk_score:.1f}% risk score mean?
   - Is this low, moderate, or high risk?

3. **Key Concerns** (if any)
   - Which metrics are concerning?
   - Why are they concerning?

4. **Personalized Recommendations** (5 specific actions)
   - Diet suggestions
   - Exercise recommendations
   - Lifestyle changes
   - Monitoring advice

5. **When to See a Doctor**
   - Specific conditions that warrant medical consultation

**Important:** Use clear, empathetic, non-alarming language. This is educational information, not a medical diagnosis.
"""
        return prompt
    
    def generate_report(self, patient_data, risk_score):
        """Generate health report using Gemini"""
        
        print("\n🤖 Generating AI Health Report...")
        
        try:
            # Create prompt
            prompt = self.create_report_prompt(patient_data, risk_score)
            
            # Generate content
            response = self.model.generate_content(prompt)
            report = response.text
            
            print("✅ Report generated successfully!\n")
            return report
            
        except Exception as e:
            return f"Error generating report: {str(e)}"
    
    def generate_quick_summary(self, risk_score):
        """Generate a quick risk summary"""
        if risk_score < 30:
            return "🟢 Low Risk - Your metrics look good! Keep up the healthy habits."
        elif risk_score < 60:
            return "🟡 Moderate Risk - Some areas need attention. Consider lifestyle improvements."
        else:
            return "🔴 High Risk - Important health concerns detected. Consult a healthcare provider."

# Test the report generator
if __name__ == "__main__":
    import pandas as pd
    import joblib
    
    print("="*50)
    print("TESTING LLM REPORT GENERATOR")
    print("="*50 + "\n")
    
    # Load test data and model
    X_test = pd.read_csv('data/processed/X_test.csv')
    model = joblib.load('models/trained/best_model.pkl')
    
    # Get a sample patient
    sample_patient = X_test.iloc[0:1]
    
    # Create patient data dictionary
    patient_data = {
        'Age': int(sample_patient['Age'].values[0] * 11.76 + 33.24),  # Unscale
        'BMI': float(sample_patient['BMI'].values[0] * 7.88 + 31.99),
        'Glucose': int(sample_patient['Glucose'].values[0] * 31.97 + 120.89),
        'BloodPressure': int(sample_patient['BloodPressure'].values[0] * 19.36 + 69.11),
        'Insulin': int(sample_patient['Insulin'].values[0] * 115.24 + 79.80)
    }
    
    # Predict risk
    risk_score = model.predict_proba(sample_patient)[0][1] * 100
    
    print(f"Patient Data: {patient_data}")
    print(f"Risk Score: {risk_score:.2f}%\n")
    
    # Generate report
    reporter = HealthReportGenerator()
    
    # Quick summary
    summary = reporter.generate_quick_summary(risk_score)
    print(f"Quick Summary: {summary}\n")
    
    # Full report
    report = reporter.generate_report(patient_data, risk_score)
    print("="*50)
    print("FULL HEALTH REPORT")
    print("="*50)
    print(report)


