# NLP Feature Extraction Utilities
# Provides TruncatedSVD (Latent Semantic Analysis) for dimensionality reduction on TF-IDF features.
# Used by: Airline Sentiment, IMDB, Stock Sentiment, Twitter Analysis

import numpy as np
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import issparse


def apply_truncated_svd(X_train, X_test, n_components=300, random_state=42):
    """
    Apply TruncatedSVD (Latent Semantic Analysis) for feature extraction on sparse TF-IDF data.
    
    TruncatedSVD performs dimensionality reduction by projecting TF-IDF features into a
    lower-dimensional semantic space, capturing latent topic structures in the text data.
    Unlike PCA, it works directly on sparse matrices without centering.
    
    Parameters:
    -----------
    X_train : sparse matrix or array - Training TF-IDF features
    X_test : sparse matrix or array - Testing TF-IDF features
    n_components : int - Number of SVD components to retain (default 300)
    random_state : int - Random state for reproducibility
    
    Returns:
    --------
    X_train_svd : ndarray - SVD-transformed training features
    X_test_svd : ndarray - SVD-transformed testing features
    svd : TruncatedSVD object - Fitted SVD transformer
    """
    # Ensure n_components doesn't exceed feature count
    max_components = min(n_components, X_train.shape[1] - 1)
    
    svd = TruncatedSVD(n_components=max_components, random_state=random_state)
    X_train_svd = svd.fit_transform(X_train)
    X_test_svd = svd.transform(X_test)
    
    return X_train_svd, X_test_svd, svd


def print_svd_feature_extraction_report(svd, original_feature_count, model_name=""):
    """
    Print a detailed report about TruncatedSVD feature extraction results.
    
    Parameters:
    -----------
    svd : TruncatedSVD object - Fitted SVD transformer
    original_feature_count : int - Number of features before SVD
    model_name : str - Name of the model for display
    """
    print(f"\n{'='*60}")
    print(f"FEATURE EXTRACTION REPORT (TruncatedSVD / LSA)")
    if model_name:
        print(f"Model: {model_name}")
    print(f"{'='*60}")
    print(f"Original TF-IDF features: {original_feature_count}")
    print(f"SVD components retained: {svd.n_components}")
    print(f"Dimensionality reduction: {original_feature_count} → {svd.n_components} features")
    print(f"Reduction ratio: {(1 - svd.n_components / original_feature_count) * 100:.1f}%")
    print(f"Total variance explained: {sum(svd.explained_variance_ratio_) * 100:.2f}%")
    
    # Show top components
    print(f"\nTop Latent Semantic Components (by explained variance):")
    n_show = min(10, svd.n_components)
    cumulative = 0
    for i in range(n_show):
        cumulative += svd.explained_variance_ratio_[i]
        print(f"  LSA-{i+1}: {svd.explained_variance_ratio_[i]*100:.2f}% "
              f"(cumulative: {cumulative*100:.2f}%)")
    
    if svd.n_components > n_show:
        print(f"  ... ({svd.n_components - n_show} more components)")
    
    print(f"\nBenefit: TruncatedSVD captures latent semantic topics from TF-IDF,")
    print(f"reducing noise and improving generalization for downstream ML models.")
    print(f"{'='*60}\n")
