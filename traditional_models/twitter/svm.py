"""
Support Vector Machine for Twitter Sentiment Analysis
======================================================
Model: CalibratedClassifierCV(LinearSVC) with TF-IDF features
Dataset: Twitter (2 classes: Negative, Positive)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from utils import load_data, prepare_tfidf, compute_all_metrics, save_report, print_summary

# ── Configuration ──────────────────────────────────────────────────────────────
DATASET = 'twitter'
MODEL_NAME = 'SVM (LinearSVC)'

if __name__ == '__main__':
    # 1. Load data
    texts, labels, label_names = load_data(DATASET)

    # 2. Prepare TF-IDF features
    X_train, X_test, y_train, y_test, vec = prepare_tfidf(texts, labels)

    # 3. Build model
    base_svc = LinearSVC(
        C=1.0,
        max_iter=3000,
        class_weight='balanced',
        random_state=42
    )
    model = CalibratedClassifierCV(base_svc, cv=3)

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
        model_params={'C': 1.0, 'max_iter': 3000, 'class_weight': 'balanced',
                      'random_state': 42, 'calibration_cv': 3},
        train_time=train_time,
        infer_time=infer_time,
        n_train=X_train.shape[0],
        n_test=X_test.shape[0],
        extra_info={'TF-IDF features': X_train.shape[1]}
    )
