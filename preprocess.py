import pandas as pd
import numpy as np
import json

def load_data(path="/content/data/telco_churn.csv"):
    df = pd.read_csv(path)
    return df

def preprocess(df):
    df = df.copy()

    # Drop customerID — not a feature
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)

    # Fix TotalCharges — it's stored as string with spaces
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

    # Encode target
    if 'Churn' in df.columns:
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # Binary columns
    binary_map = {
        'Yes': 1, 'No': 0,
        'Male': 1, 'Female': 0,
        'No phone service': 0,
        'No internet service': 0
    }
    binary_cols = [
        'gender', 'Partner', 'Dependents', 'PhoneService',
        'PaperlessBilling', 'MultipleLines'
    ]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map(binary_map).fillna(0).astype(int)

    # One-hot encode multi-value columns
    multi_cols = [
        'InternetService', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV',
        'StreamingMovies', 'Contract', 'PaymentMethod'
    ]
    existing = [c for c in multi_cols if c in df.columns]
    df = pd.get_dummies(df, columns=existing, drop_first=False)

    # Convert all bool columns to int
    bool_cols = df.select_dtypes(include='bool').columns
    df[bool_cols] = df[bool_cols].astype(int)

    return df

def get_features_and_target(df):
    feature_cols = [c for c in df.columns if c != 'Churn']
    X = df[feature_cols]
    y = df['Churn'] if 'Churn' in df.columns else None
    return X, y, feature_cols

def align_columns(df, feature_cols):
    """Ensures prediction input matches training columns exactly."""
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    return df[feature_cols]
