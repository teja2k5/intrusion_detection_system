import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.decomposition import PCA

def apply_correlation_filter(X, threshold=0.9):
    """
    Removes redundant features that have a correlation higher than the threshold.
    """
    print(f"Applying correlation filter with threshold: {threshold}...")
    corr_matrix = X.corr().abs()
    
    # Select upper triangle of correlation matrix
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    # Find features with correlation greater than threshold
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    
    print(f"Dropped {len(to_drop)} highly correlated features.")
    X_reduced = X.drop(columns=to_drop)
    return X_reduced, to_drop

def apply_information_gain(X, y, num_features=20):
    """
    Selects top features based on Information Gain (Mutual Information).
    """
    print(f"Calculating Mutual Information to select top {num_features} features...")
    
    # Encode target to numerical for mutual_info_classif
    y_encoded = pd.Series(y).apply(lambda val: 0 if val == 'Normal' else 1)
    
    mi_scores = mutual_info_classif(X, y_encoded, random_state=42)
    mi_scores = pd.Series(mi_scores, name="MI_Scores", index=X.columns)
    mi_scores = mi_scores.sort_values(ascending=False)
    
    top_features = mi_scores.head(num_features).index.tolist()
    print(f"Top features selected: {top_features}")
    
    return X[top_features], top_features

def apply_pca(X, n_components=0.95):
    """
    Applies PCA to reduce dimensionality while preserving n_components variance.
    """
    print(f"Applying PCA (retaining {n_components*100}% variance)...")
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X)
    print(f"Reduced features from {X.shape[1]} to {X_pca.shape[1]} using PCA.")
    
    # Convert back to DataFrame for generic structural compatibility down the pipeline
    columns = [f"PC_{i+1}" for i in range(X_pca.shape[1])]
    return pd.DataFrame(X_pca, columns=columns), pca
