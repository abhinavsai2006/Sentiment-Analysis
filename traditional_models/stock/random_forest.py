"""
Random Forest — Stock Sentiment Analysis
==========================================
Model: RandomForestClassifier(n_estimators=200, max_depth=30,
       class_weight='balanced', random_state=42, n_jobs=-1)
Features: TF-IDF
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
from sklearn.ensemble import RandomForestClassifier
from utils import load_data, prepare_tfidf, compute_all_metrics, save_report, print_summary

DATASET = 'stock'
MODEL_NAME = 'Random Forest'

if __name__ == '__main__':
    # Load data
    texts, labels, label_names = load_data(DATASET)

    # Prepare TF-IDF features
    X_train, X_test, y_train, y_test, vec = prepare_tfidf(texts, labels)

    # Build model
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=30,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    # Train
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    # Predict
    t0 = time.time()
    y_pred = model.predict(X_test)
    infer_time = time.time() - t0

    # Evaluate
    metrics = compute_all_metrics(y_test, y_pred, label_names)
    print_summary(MODEL_NAME, metrics, train_time)

    # Save report
    save_report(
        MODEL_NAME, DATASET, metrics,
        model_params={'n_estimators': 200, 'max_depth': 30,
                      'class_weight': 'balanced', 'random_state': 42},
        train_time=train_time,
        infer_time=infer_time,
        n_train=X_train.shape[0],
        n_test=X_test.shape[0],
        extra_info={'TF-IDF features': X_train.shape[1]}
    )
