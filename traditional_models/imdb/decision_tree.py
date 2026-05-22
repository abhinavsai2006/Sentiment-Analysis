"""
Decision Tree for IMDB Sentiment Analysis
==========================================
Binary classification (Negative/Positive) using TF-IDF features
with a single decision tree classifier.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
from sklearn.tree import DecisionTreeClassifier
from utils import load_data, prepare_tfidf, compute_all_metrics, save_report, print_summary

DATASET = 'imdb'
MODEL_NAME = 'Decision Tree'

if __name__ == '__main__':
    # Load dataset
    print(f'Loading {DATASET} dataset...')
    texts, labels, label_names = load_data(DATASET)
    print(f'Loaded {len(texts)} samples')

    # Prepare TF-IDF features
    print('Preparing TF-IDF features...')
    X_train, X_test, y_train, y_test, vectorizer = prepare_tfidf(texts, labels)
    print(f'TF-IDF features: {X_train.shape[1]}')

    # Train model
    print(f'Training {MODEL_NAME}...')
    model = DecisionTreeClassifier(
        max_depth=20, class_weight='balanced', random_state=42
    )
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    # Predict
    t0 = time.time()
    y_pred = model.predict(X_test)
    infer_time = time.time() - t0

    # Evaluate and save
    metrics = compute_all_metrics(y_test, y_pred, label_names)
    print_summary(MODEL_NAME, metrics, train_time)
    save_report(MODEL_NAME, DATASET, metrics,
        model_params={
            'max_depth': 20, 'class_weight': 'balanced', 'random_state': 42
        },
        train_time=train_time, infer_time=infer_time,
        n_train=X_train.shape[0], n_test=X_test.shape[0],
        extra_info={'TF-IDF features': X_train.shape[1], 'ngram_range': '(1, 2)'})
