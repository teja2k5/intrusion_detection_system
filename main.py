import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

# Local modules
from data_handler import load_data, preprocess_data
from feature_engineering import apply_correlation_filter, apply_information_gain, apply_pca
from models import Tier1SupervisedModel, Tier2AnomalyModel, save_model
from decision_engine import HybridDecisionEngine
from evaluator import evaluate_model
import warnings
warnings.filterwarnings('ignore')

def main():
    print("=== IntelliGuard Initializing ===")
    
    # 1. Load Data
    X, y = load_data(percent10=True)
    
    # Stratified split to keep same proportion of attacks
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    print(f"Training set has {X_train.shape[0]} samples.")
    print(f"Testing set has {X_test.shape[0]} samples.")
    
    # 2. Preprocessing
    # Train set
    X_train_processed, y_train, scaler, encoders = preprocess_data(X_train, y_train)
    # Test set (Using the encoders and scaler trained on train set is best practice, but we simplify min-max transform here)
    # Rebuilding preprocess logic for test using defined objects
    X_test = X_test.ffill().bfill()
    for col, le in encoders.items():
        # Handle unseen labels by assigning a default or returning -1, here simplified by ignoring errors/falling back
        # Real-world scenarios need robust handle_unknown logic
        try:
            X_test[col] = le.transform(X_test[col])
        except ValueError:
            # Re-fit or substitute if unseen label (mocking for simplicity)
            X_test[col] = 0 # fall back
    
    numerical_cols = X_test.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

    # 3. Feature Engineering
    print("--- Feature Engineering ---")
    # Dropping exact correlated columns
    X_train_eng, dropped_cols = apply_correlation_filter(X_train_processed, threshold=0.95)
    X_test_eng = X_test.drop(columns=dropped_cols, errors='ignore')
    
    # Apply info gain and get top 20
    X_train_top, top_features = apply_information_gain(X_train_eng, y_train, num_features=20)
    X_test_top = X_test_eng[top_features]
    
    # PCA
    X_train_pca, pca = apply_pca(X_train_top, n_components=0.95)
    X_test_pca = pd.DataFrame(pca.transform(X_test_top), columns=[f"PC_{i+1}" for i in range(X_train_pca.shape[1])])
    
    # 4. Model Training
    print("--- Model Training ---")
    tier1 = Tier1SupervisedModel(n_estimators=50)
    tier1.train(X_train_pca, y_train)
    
    # Filter normal data for semi-supervised training of isolation forest
    # Actually Isolation Forest can take all data
    tier2 = Tier2AnomalyModel(contamination=0.1)
    tier2.train(X_train_pca)
    
    # Evaluate Baseline (Tier-1 only)
    t1_preds, _ = tier1.predict_with_confidence(X_test_pca)
    evaluate_model(y_test, t1_preds, "Baseline (Tier-1 Only)")
    
    # 5. Hybrid Decision Engine
    print("--- Hybrid Decision Engine ---")
    hybrid = HybridDecisionEngine(tier1, tier2, confidence_threshold=0.85)
    hybrid_preds, routed = hybrid.evaluate(X_test_pca)
    
    evaluate_model(y_test, hybrid_preds, "Hybrid Model (Tier-1 + Tier-2)")
    
    # 6. Save Pipeline Artifacts for Dashboard
    os.makedirs('models', exist_ok=True)
    save_model(tier1.model, 'models/tier1_rf.pkl')
    save_model(tier2.model, 'models/tier2_if.pkl')
    save_model(pca, 'models/pca.pkl')
    save_model(scaler, 'models/scaler.pkl')
    joblib.dump(top_features, 'models/top_features.pkl')
    joblib.dump(encoders, 'models/encoders.pkl')
    print("Pipeline artifacts saved in /models directory.")
    
    # Save a small sample of test data to simulate streaming later
    sample_df = X_test.head(100).copy()
    sample_df['True_Label'] = list(y_test.head(100))
    sample_df.to_csv('models/sample_traffic.csv', index=False)

if __name__ == "__main__":
    main()
