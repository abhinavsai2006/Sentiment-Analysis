# KNN Model for Weather Data Classification
# This script builds a classifier using KNN on the Combined12.csv dataset.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from feature_extraction_utils import apply_pca, print_feature_extraction_report

def load_data():
    # Load from Combined12.csv
    df = pd.read_csv('data/Combined12.csv')
    features = df.drop('normalized_label', axis=1)
    labels = df['normalized_label'].values
    return features.values, labels

# Load data
X, y = load_data()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Feature Extraction using PCA (retain 95% variance)
original_feature_count = X_train_scaled.shape[1]
X_train_scaled, X_test_scaled, pca = apply_pca(X_train_scaled, X_test_scaled, n_components=0.95)
print(f"Feature Extraction (PCA): {original_feature_count} → {pca.n_components_} features")
print(f"Variance retained: {sum(pca.explained_variance_ratio_)*100:.2f}%")

# Build and train model
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train_scaled, y_train)

# Predict
y_pred = model.predict(X_test_scaled)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f'KNN Accuracy: {accuracy:.2f}')
print(classification_report(y_test, y_pred))