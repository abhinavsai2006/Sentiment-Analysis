# SVM (Linear) Sentiment Analysis Model
# Uses research-grade preprocessing: negation handling, emoji scoring, punctuation emphasis,
# ALL-CAPS boost, elongation detection, bigram scoring, NOT_ compound TF-IDF tokens.
# Includes feature selection (Chi-Square, Mutual Information, ANOVA F-value, L1/Lasso).

import sys, os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif, f_classif
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from feature_extraction_utils import apply_truncated_svd, print_svd_feature_extraction_report


# Import research-grade preprocessing
from research_bridge import (
    advanced_preprocess_text, advanced_preprocess_full,
    get_scorer, rule_based_predict, run_ablation, run_error_analysis,
    print_preprocessing_report, get_preprocessing_info,
    run_feature_selection, get_feature_selection_report,
)


def preprocess_text(text):
    """
    Research-grade preprocessing with:
      - Contraction expansion (can\'t -> can not)
      - Negation scope marking (4-token window, alpha=0.9)
      - NOT_ compound tokens for TF-IDF
      - Emoji extraction & scoring
      - Punctuation intensity analysis (!!!, ?!)
      - ALL-CAPS detection (AMAZING -> x1.5 boost)
      - Elongation normalization (soooo -> so, x1.3)
      - Bigram construction for phrase-level scoring
    """
    return advanced_preprocess_text(text)



def load_data():
    """Load Airline Sentiment dataset."""
    path = os.path.join(os.path.dirname(__file__), 'data', 'Tweets.csv')
    df = pd.read_csv(path)
    df = df.dropna(subset=['text', 'airline_sentiment'])

    def map_sentiment(row):
        s = row['airline_sentiment']
        c = row.get('airline_sentiment_confidence', 0.5)
        if s == 'negative':
            return -2 if c > 0.8 else -1
        elif s == 'positive':
            return 2 if c > 0.8 else 1
        else:
            return 0
    df['label'] = df.apply(map_sentiment, axis=1)
    return df['text'].tolist(), df['label'].tolist()



if __name__ == "__main__":
    # Show advanced preprocessing features
    print_preprocessing_report()

    print("Loading dataset...")
    reviews, labels = load_data()
    print(f"Loaded {len(reviews)} reviews")

    print("Applying research-grade preprocessing (negation + emoji + punctuation + CAPS)...")
    preprocessed_reviews = [preprocess_text(str(review)) for review in reviews]

    # Research-grade TF-IDF: ngram_range=(1,3) captures NOT_ negation patterns
    vectorizer = TfidfVectorizer(
        max_features=20000, ngram_range=(1, 3),
        sublinear_tf=True, min_df=2, max_df=0.95
    )
    X = vectorizer.fit_transform(preprocessed_reviews)
    y = labels

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print(f"Training {X_train.shape[0]} samples, Testing {X_test.shape[0]} samples")
    print(f"TF-IDF features (before selection): {X_train.shape[1]}")

    # Feature Selection (Chi-Square)
    print("\nApplying Feature Selection (Chi-Square, k=10000)...")
    fs_k = min(10000, X_train.shape[1])
    feature_selector = SelectKBest(chi2, k=fs_k)
    X_train = feature_selector.fit_transform(X_train, y_train)
    X_test = feature_selector.transform(X_test)
    print(f"Selected features: {X_train.shape[1]} (from {fs_k} requested)")

    # Feature Extraction using TruncatedSVD (Latent Semantic Analysis)
    print("\nApplying Feature Extraction (TruncatedSVD / LSA, n_components=300)...")
    svd_components = min(300, X_train.shape[1] - 1)
    X_train_svd, X_test_svd, svd = apply_truncated_svd(X_train, X_test, n_components=svd_components)
    print_svd_feature_extraction_report(svd, X_train.shape[1], model_name="SVM (Linear)")
    X_train = X_train_svd
    X_test = X_test_svd

    # Feature selection report
    fs_report = get_feature_selection_report(
        feature_selector, vectorizer.get_feature_names_out(), top_n=20
    )
    print("\nTop-20 Features by Chi-Square Score:")
    for i, (feat, score) in enumerate(fs_report['top_features'], 1):
        print(f"  {i:3d}. {feat:25s}  score={score:.4f}")

    model = CalibratedClassifierCV(LinearSVC(max_iter=3000, class_weight='balanced', random_state=42), cv=3)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, average=None, labels=[-2, -1, 0, 1, 2]
    )

    print("\n" + "=" * 80)
    print("SVM (Linear) MODEL -- DETAILED REPORT")
    print("=" * 80)

    print("\nResearch-Grade Preprocessing Applied:")
    info = get_preprocessing_info()
    for feat in info['features']:
        print(f"  [+] {feat}")

    print(f"\nOverall Accuracy: {accuracy:.4f}")

    print("\nPer-Class Metrics:")
    classes = ['Strong Neg (-2)', 'Light Neg (-1)', 'Neutral (0)', 'Light Pos (1)', 'Strong Pos (2)']
    for i, cls in enumerate(classes):
        if i < len(precision):
            print(f"  {cls}: Precision={precision[i]:.4f}, Recall={recall[i]:.4f}, F1={f1[i]:.4f}, Support={support[i]}")

    print(f"\n  Macro Avg:    P={precision.mean():.4f}, R={recall.mean():.4f}, F1={f1.mean():.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=classes, labels=[-2, -1, 0, 1, 2]))

    # Rule-based comparison
    print("\n" + "-" * 80)
    print("RULE-BASED vs SVM (Linear) COMPARISON")
    print("-" * 80)
    _, raw_test, _, y_test_raw = train_test_split(reviews, labels, test_size=0.2, random_state=42)
    rb_preds, _ = rule_based_predict([str(t) for t in raw_test])
    rb_label_map = {1: max([-2, -1, 0, 1, 2]), -1: min([-2, -1, 0, 1, 2]), 0: 0}
    rb_preds_mapped = [rb_label_map.get(p, 0) for p in rb_preds]
    rb_acc = accuracy_score(y_test_raw, rb_preds_mapped)
    print(f"  Rule-Based Accuracy:   {rb_acc:.4f}")
    print(f"  SVM (Linear) Accuracy: {accuracy:.4f}")
    print(f"  Improvement:           {accuracy - rb_acc:+.4f}")

    # Ablation study
    print("\n" + "-" * 80)
    print("ABLATION STUDY (Component Contribution)")
    print("-" * 80)
    ablation_df = run_ablation([str(t) for t in reviews], labels, max_samples=2000)
    print(ablation_df.to_string(index=False))
    # Feature Selection Comparison
    print("\n" + "-" * 80)
    print("FEATURE SELECTION COMPARISON")
    print("-" * 80)
    fs_comparison = run_feature_selection([str(t) for t in reviews], labels, k=10000)
    print(fs_comparison.to_string(index=False))
