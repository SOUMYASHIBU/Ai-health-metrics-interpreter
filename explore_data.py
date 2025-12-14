import pandas as pd

# Load the dataset
df = pd.read_csv('data/raw/diabetes.csv', 
                 names=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                        'Insulin', 'BMI', 'DiabetesPedigree', 'Age', 'Outcome'])

print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)
print(f"\nTotal records: {len(df)}")
print(f"\nColumn names:\n{df.columns.tolist()}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nDataset Info:")
print(df.info())
print(f"\nBasic Statistics:")
print(df.describe())
print(f"\nMissing values:")
print(df.isnull().sum())
print(f"\nOutcome distribution (0=No Diabetes, 1=Diabetes):")
print(df['Outcome'].value_counts())