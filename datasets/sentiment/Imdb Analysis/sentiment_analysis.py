# IMDb Sentiment Analysis - Main Script
# Research-grade preprocessing with full feature pipeline

import sys, os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

from research_bridge import (
    advanced_preprocess_text, rule_based_predict,
    run_ablation, print_preprocessing_report, get_preprocessing_info,
    run_feature_selection, get_feature_selection_report,
)

def preprocess_text(text):
    return advanced_preprocess_text(text)

def load_data():
    path = os.path.join(os.path.dirname(__file__), 'data', 'IMDB Dataset.csv')
    if os.path.exists(path):
        df = pd.read_csv(path, nrows=5000)
        return df['review'].tolist(), [2 if l == 'positive' else -2 for l in df['sentiment']]
    else:
        import nltk
        nltk.download('movie_reviews', quiet=True)
        from nltk.corpus import movie_reviews
        fids = movie_reviews.fileids()
        return [movie_reviews.raw(f) for f in fids], [2 if f.startswith('pos') else -2 for f in fids]

if __name__ == '__main__':
    print_preprocessing_report()
    reviews, labels = load_data()
    print(f'Loaded {len(reviews)} reviews')
    preprocessed = [preprocess_text(str(r)) for r in reviews]
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,3), sublinear_tf=True)
    X = vectorizer.fit_transform(preprocessed)
    y = np.array(labels)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    # Feature Selection
    feature_names = vectorizer.get_feature_names_out()
    k = min(10000, X_train.shape[1])
    X_train, X_test, fs_sel = run_feature_selection(X_train, X_test, y_train, method='chi2', k=k)
    fs_rpt = get_feature_selection_report(fs_sel, feature_names, top_n=10)
    print(f'Feature Selection: {fs_rpt["n_selected"]} features selected (Chi-Square)')
    model = MultinomialNB(alpha=0.5)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f'\nNaive Bayes Accuracy: {acc:.4f}')
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))
    # Rule-based comparison
    _, raw_test, _, yrt = train_test_split(reviews, labels, test_size=0.2, random_state=42)
    rb, _ = rule_based_predict([str(t) for t in raw_test])
    rb_map = {1: 2, -1: -2, 0: 0}
    rb_acc = accuracy_score(yrt, [rb_map.get(p,0) for p in rb])
    print(f'\nRule-Based Accuracy: {rb_acc:.4f}')
    print(f'NB Improvement: {acc - rb_acc:+.4f}')
    print('\nTop-10 Features (Chi-Square):')
    for i, (feat, score) in enumerate(fs_rpt['top_features'][:10], 1):
        print(f'  {i:2d}. {feat:<25s} score={score:.4f}')
    print('\nABLATION STUDY')
    abl = run_ablation([str(t) for t in reviews], labels, max_samples=2000)
    print(abl.to_string(index=False))
