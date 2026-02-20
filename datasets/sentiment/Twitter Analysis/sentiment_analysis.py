# Twitter Sentiment Analysis - Main Script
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
    run_ablation, print_preprocessing_report,
    run_feature_selection, get_feature_selection_report,
)

def preprocess_text(text):
    return advanced_preprocess_text(text)

def load_data():
    path = os.path.join(os.path.dirname(__file__), 'data', 'training.1600000.processed.noemoticon.csv')
    col_names = ['target', 'id', 'date', 'flag', 'user', 'text']
    df = pd.read_csv(path, encoding='latin-1', header=None, names=col_names, nrows=50000)
    df = df.dropna(subset=['text', 'target'])
    label_map = {0: -2, 4: 2}
    return df['text'].astype(str).tolist(), [label_map.get(l, 0) for l in df['target']]

if __name__ == '__main__':
    print_preprocessing_report()
    reviews, labels = load_data()
    print(f'Loaded {len(reviews)} tweets')
    preprocessed = [preprocess_text(str(r)) for r in reviews]
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,3), sublinear_tf=True)
    X = vectorizer.fit_transform(preprocessed)
    y = np.array(labels)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = MultinomialNB(alpha=0.5)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f'\nNaive Bayes Accuracy: {acc:.4f}')
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))
    _, raw_test, _, yrt = train_test_split(reviews, labels, test_size=0.2, random_state=42)
    rb, _ = rule_based_predict([str(t) for t in raw_test])
    rb_map = {1: 2, -1: -2, 0: 0}
    rb_acc = accuracy_score(yrt, [rb_map.get(p,0) for p in rb])
    print(f'\nRule-Based Accuracy: {rb_acc:.4f}')
    print(f'NB Improvement: {acc - rb_acc:+.4f}')
    print('\nABLATION STUDY')
    abl = run_ablation([str(t) for t in reviews], labels, max_samples=2000)
    print(abl.to_string(index=False))
