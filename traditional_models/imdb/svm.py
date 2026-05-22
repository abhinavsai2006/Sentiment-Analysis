"""
Support Vector Machine for IMDB Sentiment Analysis
===================================================
Binary classification (Negative/Positive) using TF-IDF features
with LinearSVC wrapped in CalibratedClassifierCV for probability support.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from utils import load_data, prepare_tfidf, compute_all_metrics, save_report, print_summary

DATASET = 'imdb'
MODEL_NAME = 'SVM'

if __name__ == '__main__':
    # Load dataset
    print(f'Loading {DATASET} dataset...')
    texts, labels, label_names = load_data(DATASET)
    print(f'Loaded {len(texts)} samples')

    # Prepare TF-IDF features
    print('Preparing TF-IDF features...')
    X_train, X_test, y_train, y_test, vectorizer = prepare_tfidf(texts, labels)
    print(f'TF-IDF features: {X_train.shape[1]}')

    # Train model — LinearSVC with calibration for probability estimates
    print(f'Training {MODEL_NAME}...')
    base_svm = LinearSVC(
        C=1.0, max_iter=3000, class_weight='balanced', random_state=42
    )
    model = CalibratedClassifierCV(base_svm, cv=3)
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
            'C': 1.0, 'max_iter': 3000, 'class_weight': 'balanced',
            'random_state': 42, 'calibration_cv': 3
        },
        train_time=train_time, infer_time=infer_time,
        n_train=X_train.shape[0], n_test=X_test.shape[0],
        extra_info={'TF-IDF features': X_train.shape[1], 'ngram_range': '(1, 2)'})
