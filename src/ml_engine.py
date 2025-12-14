import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib
import os

class HealthRiskPredictor:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        
    def train_models(self, X_train, y_train):
        """Train multiple ML models"""
        print("\n" + "="*50)
        print("TRAINING ML MODELS")
        print("="*50 + "\n")
        
        # Model 1: Logistic Regression
        print("Training Logistic Regression...")
        lr_model = LogisticRegression(max_iter=1000, random_state=42)
        lr_model.fit(X_train, y_train)
        self.models['Logistic Regression'] = lr_model
        print("✅ Logistic Regression trained")
        
        # Model 2: Random Forest
        print("\nTraining Random Forest...")
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)
        self.models['Random Forest'] = rf_model
        print("✅ Random Forest trained")
        
        print("\n" + "="*50)
        print("MODEL TRAINING COMPLETE!")
        print("="*50)
        
    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models"""
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50 + "\n")
        
        results = {}
        best_accuracy = 0
        
        for name, model in self.models.items():
            print(f"\n--- {name} ---")
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            
            results[name] = {
                'accuracy': accuracy,
                'roc_auc': roc_auc,
                'predictions': y_pred
            }
            
            print(f"Accuracy: {accuracy:.4f}")
            print(f"ROC-AUC Score: {roc_auc:.4f}")
            print("\nClassification Report:")
            print(classification_report(y_test, y_pred))
            
            # Track best model
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                self.best_model = model
                self.best_model_name = name
        
        print("\n" + "="*50)
        print(f"🏆 BEST MODEL: {self.best_model_name}")
        print(f"   Accuracy: {best_accuracy:.4f}")
        print("="*50)
        
        return results
    
    def save_best_model(self, filepath='models/trained/best_model.pkl'):
        """Save the best model to disk"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.best_model, filepath)
        
        # Also save model name
        with open('models/trained/best_model_name.txt', 'w') as f:
            f.write(self.best_model_name)
        
        print(f"\n✅ Best model saved to {filepath}")
        
    def load_model(self, filepath='models/trained/best_model.pkl'):
        """Load a trained model"""
        self.best_model = joblib.load(filepath)
        print(f"✅ Model loaded from {filepath}")
        return self.best_model
    
    def predict_risk_score(self, patient_data):
        """
        Predict diabetes risk for a single patient
        Returns risk score (0-100)
        """
        if self.best_model is None:
            raise ValueError("No model loaded. Train or load a model first.")
        
        # Get prediction probability
        risk_probability = self.best_model.predict_proba(patient_data)[0][1]
        risk_score = risk_probability * 100
        
        return risk_score
    
    def get_feature_importance(self):
        """Get feature importance from Random Forest model"""
        if 'Random Forest' in self.models:
            rf_model = self.models['Random Forest']
            feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                           'Insulin', 'BMI', 'DiabetesPedigree', 'Age']
            
            importances = rf_model.feature_importances_
            feature_imp = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importances
            }).sort_values('Importance', ascending=False)
            
            return feature_imp
        return None

# Test the ML engine
if __name__ == "__main__":
    # Load processed data
    print("Loading processed data...")
    X_train = pd.read_csv('data/processed/X_train.csv')
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').values.ravel()
    y_test = pd.read_csv('data/processed/y_test.csv').values.ravel()
    
    # Initialize predictor
    predictor = HealthRiskPredictor()
    
    # Train models
    predictor.train_models(X_train, y_train)
    
    # Evaluate models
    results = predictor.evaluate_models(X_test, y_test)
    
    # Save best model
    predictor.save_best_model()
    
    # Show feature importance
    print("\n" + "="*50)
    print("FEATURE IMPORTANCE (Random Forest)")
    print("="*50)
    feature_imp = predictor.get_feature_importance()
    print(feature_imp)
    
    # Test prediction on one sample
    print("\n" + "="*50)
    print("TESTING PREDICTION ON SAMPLE PATIENT")
    print("="*50)
    sample_patient = X_test.iloc[[0]]
    risk_score = predictor.predict_risk_score(sample_patient)
    print(f"\nPatient Risk Score: {risk_score:.2f}%")
    print(f"Actual Outcome: {'Diabetes' if y_test[0] == 1 else 'No Diabetes'}")