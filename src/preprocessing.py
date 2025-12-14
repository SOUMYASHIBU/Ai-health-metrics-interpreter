import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

class HealthDataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        
    def load_data(self, filepath):
        """Load the diabetes dataset"""
        df = pd.read_csv(filepath, 
                        names=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                               'Insulin', 'BMI', 'DiabetesPedigree', 'Age', 'Outcome'])
        print(f"✅ Loaded {len(df)} records")
        return df
    
    def handle_zero_values(self, df):
        """Replace zero values with median (except Pregnancies and Outcome)"""
        # These columns shouldn't have zeros
        zero_columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        
        for col in zero_columns:
            # Replace 0 with NaN
            df[col] = df[col].replace(0, np.nan)
            # Fill NaN with median
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            
        print(f"✅ Handled zero values in {len(zero_columns)} columns")
        return df
    
    def create_risk_categories(self, df):
        """Create risk category features"""
        # Age categories
        df['age_category'] = pd.cut(df['Age'], 
                                    bins=[0, 30, 45, 60, 100],
                                    labels=['Young', 'Middle', 'Senior', 'Elderly'])
        
        # BMI categories
        df['bmi_category'] = pd.cut(df['BMI'],
                                    bins=[0, 18.5, 25, 30, 100],
                                    labels=['Underweight', 'Normal', 'Overweight', 'Obese'])
        
        # Blood pressure categories
        df['bp_category'] = pd.cut(df['BloodPressure'],
                                   bins=[0, 80, 90, 120, 200],
                                   labels=['Normal', 'Elevated', 'High', 'Very High'])
        
        print("✅ Created risk categories")
        return df
    
    def prepare_features(self, df):
        """Prepare features for ML model"""
        # Select features for model
        feature_columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                          'Insulin', 'BMI', 'DiabetesPedigree', 'Age']
        
        X = df[feature_columns]
        y = df['Outcome']
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=feature_columns)
        
        print(f"✅ Prepared {len(feature_columns)} features")
        return X_scaled, y
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"✅ Split data: {len(X_train)} train, {len(X_test)} test samples")
        return X_train, X_test, y_train, y_test
    
    def process_pipeline(self, filepath):
        """Complete preprocessing pipeline"""
        print("\n" + "="*50)
        print("STARTING DATA PREPROCESSING")
        print("="*50 + "\n")
        
        # Load data
        df = self.load_data(filepath)
        
        # Handle zeros
        df = self.handle_zero_values(df)
        
        # Create categories
        df = self.create_risk_categories(df)
        
        # Prepare features
        X, y = self.prepare_features(df)
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(X, y)
        
        print("\n" + "="*50)
        print("PREPROCESSING COMPLETE!")
        print("="*50 + "\n")
        
        return X_train, X_test, y_train, y_test, df

# Test the preprocessor
if __name__ == "__main__":
    preprocessor = HealthDataPreprocessor()
    X_train, X_test, y_train, y_test, df = preprocessor.process_pipeline('data/raw/diabetes.csv')
    
    print("Train set shape:", X_train.shape)
    print("Test set shape:", X_test.shape)
    print("\nSample processed data:")
    print(X_train.head())
    # Save processed data
    X_train.to_csv('data/processed/X_train.csv', index=False)
    X_test.to_csv('data/processed/X_test.csv', index=False)
    y_train.to_csv('data/processed/y_train.csv', index=False)
    y_test.to_csv('data/processed/y_test.csv', index=False)
    
    print("\n✅ Saved processed data to data/processed/")