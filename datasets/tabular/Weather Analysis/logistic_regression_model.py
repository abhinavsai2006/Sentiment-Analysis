# Logistic Regression Model for Weather Data Classification
# This script builds a classifier using Logistic Regression on the Combined12.csv dataset.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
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
model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

# Predict
y_pred = model.predict(X_test_scaled)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
from sklearn.metrics import precision_recall_fscore_support
precision, recall, f1, support = precision_recall_fscore_support(y_test, y_pred, average=None)

print("\n=== LOGISTIC REGRESSION MODEL DETAILED REPORT ===")
print("How the model works:")
print("- Logistic Regression predicts weather classes using standardized features.")
print("- Multi-class classification with one-vs-rest strategy.")
print(f"- Parameters: random_state=42")
print(f"- Features: scaled with StandardScaler")

print(f"\nOverall Accuracy: {accuracy:.4f}")

print("\nPer-Class Metrics:")
classes = [f'Class {i}' for i in range(len(precision))]
for i, cls in enumerate(classes):
    print(f"{cls}: Precision={precision[i]:.4f}, Recall={recall[i]:.4f}, F1-Score={f1[i]:.4f}, Support={support[i]}")

print(f"\nMacro Average: Precision={precision.mean():.4f}, Recall={recall.mean():.4f}, F1-Score={f1.mean():.4f}")
print(f"Weighted Average: Precision={(precision * support).sum() / support.sum():.4f}, Recall={(recall * support).sum() / support.sum():.4f}, F1-Score={(f1 * support).sum() / support.sum():.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))