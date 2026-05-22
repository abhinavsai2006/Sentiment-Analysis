"""
Logistic Regression for Twitter Sentiment Analysis
====================================================
Model: LogisticRegression with TF-IDF features
Dataset: Twitter (2 classes: Negative, Positive)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
from sklearn.linear_model import LogisticRegression
from utils import load_data, prepare_tfidf, compute_all_metrics, save_report, print_summary

# ── Configuration ──────────────────────────────────────────────────────────────
DATASET = 'twitter'
MODEL_NAME = 'Logistic Regression'

if __name__ == '__main__':
    # 1. Load data
    texts, labels, label_names = load_data(DATASET)

    # 2. Prepare TF-IDF features
    X_train, X_test, y_train, y_test, vec = prepare_tfidf(texts, labels)

    # 3. Build model
    model = LogisticRegression(
        C=1.0,
        max_iter=2000,
        class_weight='balanced',
        solver='lbfgs',
        random_state=42,
        n_jobs=-1
    )

    # 4. Train
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    # 5. Predict
    t0 = time.time()
    y_pred = model.predict(X_test)
    infer_time = time.time() - t0

    # 6. Evaluate
    metrics = compute_all_metrics(y_test, y_pred, label_names)
    print_summary(MODEL_NAME, metrics, train_time)

    # 7. Save report
    save_report(
        MODEL_NAME, DATASET, metrics,
        model_params={'C': 1.0, 'max_iter': 2000, 'class_weight': 'balanced',
                      'solver': 'lbfgs', 'random_state': 42},
        train_time=train_time,
        infer_time=infer_time,
        n_train=X_train.shape[0],
        n_test=X_test.shape[0],
        extra_info={'TF-IDF features': X_train.shape[1]}
    )
