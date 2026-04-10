import pandas as pd
import numpy as np

class HybridDecisionEngine:
    """
    Routes predictions through Tier-1 and Tier-2 based on confidence scores.
    """
    def __init__(self, tier1_model, tier2_model, confidence_threshold=0.85):
        self.tier1_model = tier1_model
        self.tier2_model = tier2_model
        self.confidence_threshold = confidence_threshold
        
    def evaluate(self, X):
        """
        Evaluates a batch of requests.
        Returns the final predictions and whether the request was routed to Tier-2.
        """
        final_predictions = []
        routed_to_tier2 = []
        
        # Get Tier-1 predictions and confidences
        t1_preds, t1_confs = self.tier1_model.predict_with_confidence(X)
        
        # We need to process row by row, but batch computation is faster.
        # Finding indices that fail confidence check:
        low_confidence_indices = np.where(t1_confs < self.confidence_threshold)[0]
        
        final_predictions = list(t1_preds)
        routed_to_tier2 = [False] * len(X)
        
        if len(low_confidence_indices) > 0:
            print(f"{len(low_confidence_indices)} out of {len(X)} samples routed to Tier-2 (Anomaly Detection).")
            # Extract low confidence data row indices
            # Handle if X is DataFrame or Numpy array
            if isinstance(X, pd.DataFrame):
                X_low_conf = X.iloc[low_confidence_indices]
            else:
                X_low_conf = X[low_confidence_indices]
            
            # Predict using Tier-2
            t2_preds = self.tier2_model.predict(X_low_conf)
            
            # Overwrite the low confidence Tier-1 predictions with Tier-2 predictions
            for i, idx in enumerate(low_confidence_indices):
                final_predictions[idx] = t2_preds[i]
                routed_to_tier2[idx] = True
        
        return np.array(final_predictions), np.array(routed_to_tier2)
