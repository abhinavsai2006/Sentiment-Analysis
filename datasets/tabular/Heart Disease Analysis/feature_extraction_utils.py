# Feature Extraction Utilities for Heart Disease Analysis
# Provides PCA-based feature extraction for dimensionality reduction on tabular data.

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def apply_pca(X_train, X_test, n_components=0.95, random_state=42):
    """
    Apply PCA feature extraction to reduce dimensionality while preserving variance.
    
    Parameters:
    -----------
    X_train : array-like - Training features (already preprocessed/scaled)
    X_test : array-like - Testing features (already preprocessed/scaled)
    n_components : float or int
        If float (0 < n < 1): percentage of variance to retain (default 95%)
        If int: exact number of components to keep
    random_state : int - Random state for reproducibility
    
    Returns:
    --------
    X_train_pca : ndarray - PCA-transformed training features
    X_test_pca : ndarray - PCA-transformed testing features
    pca : PCA object - Fitted PCA transformer (for future use)
    """
    # Convert to numpy arrays if needed
    if hasattr(X_train, 'values'):
        X_train_arr = X_train.values
    else:
        X_train_arr = np.array(X_train)
    
    if hasattr(X_test, 'values'):
        X_test_arr = X_test.values
    else:
        X_test_arr = np.array(X_test)
    
    # Apply PCA
    pca = PCA(n_components=n_components, random_state=random_state)
    X_train_pca = pca.fit_transform(X_train_arr)
    X_test_pca = pca.transform(X_test_arr)
    
    return X_train_pca, X_test_pca, pca


def print_feature_extraction_report(pca, original_feature_count, model_name=""):
    """
    Print a detailed report about PCA feature extraction results.
    
    Parameters:
    -----------
    pca : PCA object - Fitted PCA transformer
    original_feature_count : int - Number of features before PCA
    model_name : str - Name of the model for display
    """
    print(f"\n{'='*60}")
    print(f"FEATURE EXTRACTION REPORT (PCA)")
    if model_name:
        print(f"Model: {model_name}")
    print(f"{'='*60}")
    print(f"Original number of features: {original_feature_count}")
    print(f"PCA components retained: {pca.n_components_}")
    print(f"Dimensionality reduction: {original_feature_count} → {pca.n_components_} features")
    print(f"Reduction ratio: {(1 - pca.n_components_ / original_feature_count) * 100:.1f}%")
    print(f"Total variance explained: {sum(pca.explained_variance_ratio_) * 100:.2f}%")
    
    # Show top components
    print(f"\nTop Principal Components (by explained variance):")
    n_show = min(10, pca.n_components_)
    cumulative = 0
    for i in range(n_show):
        cumulative += pca.explained_variance_ratio_[i]
        print(f"  PC{i+1}: {pca.explained_variance_ratio_[i]*100:.2f}% "
              f"(cumulative: {cumulative*100:.2f}%)")
    
    if pca.n_components_ > n_show:
        print(f"  ... ({pca.n_components_ - n_show} more components)")
    
    print(f"{'='*60}\n")


def get_pca_feature_names(pca):
    """Get PCA feature names for reference."""
    return [f'PC{i+1}' for i in range(pca.n_components_)]
