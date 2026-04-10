import pandas as pd
import numpy as np
from sklearn.datasets import fetch_kddcup99
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

def load_data(percent10=True):
    """
    Fetches the KDD Cup 99 dataset using scikit-learn.
    Returns features (X) and targets (y) as pandas DataFrames/Series.
    """
    print(f"Loading KDD Cup 99 Dataset (10% subset: {percent10})...")
    data = fetch_kddcup99(percent10=percent10, as_frame=True)
    X = data.data
    y = data.target
    
    # KDD Cup targets are byte strings, converting them to standard strings
    y = y.apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else x)
    # Binary classification: 'normal.' vs any attack
    y = y.apply(lambda x: 'Normal' if x == 'normal.' else 'Attack')
    
    # Decode byte string features in X if they exist
    for col in X.select_dtypes([object]).columns:
        X[col] = X[col].apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else x)
        
    print("Data loaded successfully.")
    return X, y

def preprocess_data(X, y=None):
    """
    Preprocesses the data:
    - Handles missing values
    - Removes duplicates
    - Label encodes categorical features
    - Min-Max scales numerical features
    """
    print("Starting Data Preprocessing...")
    
    # 1. Handle missing values
    X = X.ffill().bfill()
    
    # 2. Encode categorical features
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le
    
    # 3. Min-Max Scaling
    scaler = MinMaxScaler()
    numerical_cols = X.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    
    print("Data Preprocessing completed.")
    return X, y, scaler, encoders
