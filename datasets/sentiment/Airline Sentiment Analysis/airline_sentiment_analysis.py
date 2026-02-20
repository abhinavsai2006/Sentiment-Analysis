# Airline Sentiment Analysis - Main Script
# Research-grade preprocessing with full feature pipeline

import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from research_bridge import (
    advanced_preprocess_text, rule_based_predict,
    run_ablation, print_preprocessing_report,
    run_feature_selection, get_feature_selection_report,
)

def load_data():
    path = os.path.join(os.path.dirname(__file__), 'data', 'Tweets.csv')
    df = pd.read_csv(path)
    df = df.dropna(subset=['text', 'airline_sentiment'])
    return df

if __name__ == '__main__':
    print_preprocessing_report()
    df = load_data()
    print(f'Loaded {len(df)} tweets')

    # EDA
    print('\nSentiment Distribution:')
    print(df['airline_sentiment'].value_counts())
    print('\nAirline Distribution:')
    print(df['airline'].value_counts())

    # Map to 5-class labels
    def map_sent(row):
        s = row['airline_sentiment']
        c = row.get('airline_sentiment_confidence', 0.5)
        if s == 'negative': return -2 if c > 0.8 else -1
        elif s == 'positive': return 2 if c > 0.8 else 1
        else: return 0
    df['label'] = df.apply(map_sent, axis=1)
    reviews = df['text'].tolist()
    labels = df['label'].tolist()

    print('\nApplying research-grade preprocessing...')
    preprocessed = [advanced_preprocess_text(str(r)) for r in reviews]

    # Quick NB classifier
    from sklearn.naive_bayes import MultinomialNB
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
    print(classification_report(y_test, y_pred))

    # Rule-based comparison
    _, raw_test, _, yrt = train_test_split(reviews, labels, test_size=0.2, random_state=42)
    rb, _ = rule_based_predict([str(t) for t in raw_test])
    rb_map = {1: 2, -1: -2, 0: 0}
    rb_acc = accuracy_score(yrt, [rb_map.get(p,0) for p in rb])
    print(f'Rule-Based Accuracy: {rb_acc:.4f}')
    print(f'NB Improvement: {acc - rb_acc:+.4f}')
    print('\nTop-10 Features (Chi-Square):')
    for i, (feat, score) in enumerate(fs_rpt['top_features'][:10], 1):
        print(f'  {i:2d}. {feat:<25s} score={score:.4f}')

    print('\nABLATION STUDY')
    abl = run_ablation([str(t) for t in reviews], labels, max_samples=2000)
    print(abl.to_string(index=False))
