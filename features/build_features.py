import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

def engineer_features(df):
    """Processes raw data into model-ready features."""
    print("Engineering features...")
    
    # Separate features and target
    X = df.drop(columns=['customer_id', 'churn'])
    y = df['churn']
    
    # Encode categorical variables
    le = LabelEncoder()
    X['contract_type'] = le.fit_transform(X['contract_type'])
    
    # Scale numerical features
    scaler = StandardScaler()
    X[['tenure_months', 'monthly_charges']] = scaler.fit_transform(X[['tenure_months', 'monthly_charges']])
    
    return X, y, le, scaler
