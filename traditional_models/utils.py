"""
================================================================================
SHARED UTILITIES — Traditional Models Pipeline
================================================================================
Standard ML pipeline utilities:
  - Data loading for all 4 sentiment datasets
  - Basic text preprocessing (lowercase, remove URLs, strip punctuation)
  - TF-IDF vectorization
  - Vocabulary + sequence conversion (for DL models)
  - Comprehensive metrics computation
  - Detailed report generation
================================================================================
"""

import os
import re
import time
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix,
    matthews_corrcoef, balanced_accuracy_score,
)
from collections import Counter

# ── Project Paths ──
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR = os.path.join(PROJECT_ROOT, "datasets", "sentiment")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "traditional_models", "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)


# ==============================================================================
# 1. BASIC TEXT PREPROCESSING (Standard — no custom lexicons)
# ==============================================================================

def basic_preprocess(text):
    """
    Standard text preprocessing:
      - Lowercase
      - Remove URLs
      - Remove @mentions
      - Remove special characters (keep letters, numbers, spaces)
      - Remove extra whitespace
    """
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'@\w+', ' ', text)
    text = re.sub(r'#(\w+)', r'\1', text)  # keep hashtag text
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ==============================================================================
# 2. DATA LOADING
# ==============================================================================

def load_airline_data(max_samples=None):
    """Load Airline Sentiment dataset → (texts, labels, label_names)."""
    path = os.path.join(DATASETS_DIR, "Airline Sentiment Analysis", "data", "Tweets.csv")
    df = pd.read_csv(path)
    df = df.dropna(subset=['text', 'airline_sentiment'])
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)
    texts = df['text'].astype(str).tolist()
    label_map = {'negative': 0, 'neutral': 1, 'positive': 2}
    labels = [label_map[s] for s in df['airline_sentiment']]
    label_names = ['Negative', 'Neutral', 'Positive']
    return texts, labels, label_names


def load_imdb_data(max_samples=10000):
    """Load IMDB dataset → (texts, labels, label_names)."""
    path = os.path.join(DATASETS_DIR, "Imdb Analysis", "data", "IMDB Dataset.csv")
    nrows = max_samples if max_samples else None
    df = pd.read_csv(path, nrows=nrows)
    df = df.dropna(subset=['review', 'sentiment'])
    texts = df['review'].astype(str).tolist()
    labels = [1 if s == 'positive' else 0 for s in df['sentiment']]
    label_names = ['Negative', 'Positive']
    return texts, labels, label_names


def load_stock_data(max_samples=None):
    """Load Stock Sentiment dataset → (texts, labels, label_names)."""
    path = os.path.join(DATASETS_DIR, "Stock Sentiment Analysis", "data", "stock_data.csv")
    df = pd.read_csv(path)
    text_col = 'Text' if 'Text' in df.columns else df.columns[0]
    label_col = 'Sentiment' if 'Sentiment' in df.columns else df.columns[-1]
    df = df.dropna(subset=[text_col, label_col])
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)
    texts = df[text_col].astype(str).tolist()
    labels = [1 if int(l) > 0 else 0 for l in df[label_col]]
    label_names = ['Negative', 'Positive']
    return texts, labels, label_names


def load_twitter_data(max_samples=20000):
    """Load Twitter Sentiment140 dataset → (texts, labels, label_names)."""
    path = os.path.join(DATASETS_DIR, "Twitter Analysis", "data",
                        "training.1600000.processed.noemoticon.csv")
    if not os.path.exists(path):
        path = os.path.join(DATASETS_DIR, "Twitter Analysis", "data", "data",
                            "training.1600000.processed.noemoticon.csv")
    col_names = ['target', 'id', 'date', 'flag', 'user', 'text']
    
    # Read the full dataset (238MB, fast with pandas) and select balanced samples
    df = pd.read_csv(path, encoding='latin-1', header=None, names=col_names)
    df = df.dropna(subset=['text', 'target'])
    
    df_neg = df[df['target'] == 0]
    df_pos = df[df['target'] == 4]
    
    if max_samples:
        n_per_class = max_samples // 2
        df_neg = df_neg.sample(n=min(n_per_class, len(df_neg)), random_state=42)
        df_pos = df_pos.sample(n=min(n_per_class, len(df_pos)), random_state=42)
        
    df_sampled = pd.concat([df_neg, df_pos]).sample(frac=1.0, random_state=42)
    
    texts = df_sampled['text'].astype(str).tolist()
    labels = [1 if t == 4 else 0 for t in df_sampled['target']]
    label_names = ['Negative', 'Positive']
    return texts, labels, label_names


# Dispatcher
LOADERS = {
    'airline': load_airline_data,
    'imdb': load_imdb_data,
    'stock': load_stock_data,
    'twitter': load_twitter_data,
}

def load_data(dataset_name, max_samples=None):
    """Load dataset by name → (texts, labels, label_names)."""
    loader = LOADERS[dataset_name]
    if max_samples is not None:
        return loader(max_samples=max_samples)
    return loader()


# ==============================================================================
# 3. FEATURE PREPARATION (TF-IDF for Classical ML)
# ==============================================================================

def prepare_tfidf(texts, labels, max_features=20000, test_size=0.2):
    """
    Standard TF-IDF pipeline:
      1. Basic preprocess all texts
      2. TF-IDF vectorize
      3. Train/test split

    Returns: X_train, X_test, y_train, y_test, vectorizer
    """
    cleaned = [basic_preprocess(t) for t in texts]
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
    )
    X = vectorizer.fit_transform(cleaned)
    y = np.array(labels)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test, vectorizer


# ==============================================================================
# 4. SEQUENCE PREPARATION (for Deep Learning models)
# ==============================================================================

def build_vocab(texts, max_vocab=25000):
    """Build word vocabulary from texts."""
    word_counts = Counter()
    for text in texts:
        word_counts.update(text.lower().split())
    most_common = word_counts.most_common(max_vocab - 2)
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in most_common:
        vocab[word] = len(vocab)
    return vocab


def texts_to_sequences(texts, vocab, max_len=200):
    """Convert texts to padded integer sequences."""
    sequences = []
    for text in texts:
        tokens = text.lower().split()
        seq = [vocab.get(t, 1) for t in tokens[:max_len]]
        seq += [0] * (max_len - len(seq))
        sequences.append(seq)
    return np.array(sequences)


def prepare_sequences(texts, labels, max_len=200, max_vocab=25000, test_size=0.2):
    """
    Standard sequence pipeline for DL models:
      1. Basic preprocess
      2. Build vocabulary
      3. Convert to padded sequences
      4. Train/test split

    Returns: X_train, X_test, y_train, y_test, vocab, label2id, id2label
    """
    cleaned = [basic_preprocess(t) for t in texts]
    vocab = build_vocab(cleaned, max_vocab)

    X = texts_to_sequences(cleaned, vocab, max_len)
    y = np.array(labels)

    unique_labels = sorted(set(labels))
    label2id = {l: i for i, l in enumerate(unique_labels)}
    id2label = {i: l for l, i in label2id.items()}

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test, vocab, label2id, id2label


# ==============================================================================
# 5. METRICS COMPUTATION
# ==============================================================================

def compute_all_metrics(y_true, y_pred, label_names=None):
    """
    Compute comprehensive classification metrics.

    Returns dict with:
      accuracy, precision/recall/f1 (macro & weighted), MCC, balanced_accuracy,
      per-class metrics, confusion matrix, classification report
    """
    accuracy = accuracy_score(y_true, y_pred)

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )

    mcc = matthews_corrcoef(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    labels = sorted(set(y_true) | set(y_pred))
    prec_per, rec_per, f1_per, sup_per = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    if label_names is None:
        label_names = [str(l) for l in labels]

    report_str = classification_report(
        y_true, y_pred, labels=labels, target_names=label_names, zero_division=0
    )

    return {
        'accuracy': round(accuracy, 4),
        'precision_macro': round(prec_macro, 4),
        'recall_macro': round(rec_macro, 4),
        'f1_macro': round(f1_macro, 4),
        'precision_weighted': round(prec_weighted, 4),
        'recall_weighted': round(rec_weighted, 4),
        'f1_weighted': round(f1_weighted, 4),
        'mcc': round(mcc, 4),
        'balanced_accuracy': round(bal_acc, 4),
        'per_class_precision': prec_per.tolist(),
        'per_class_recall': rec_per.tolist(),
        'per_class_f1': f1_per.tolist(),
        'support': sup_per.tolist(),
        'confusion_matrix': cm.tolist(),
        'classification_report': report_str,
        'labels': labels,
        'label_names': label_names,
    }


# ==============================================================================
# 6. REPORT GENERATION
# ==============================================================================

def save_report(model_name, dataset_name, metrics, model_params=None,
                train_time=None, infer_time=None, n_train=None, n_test=None,
                extra_info=None):
    """
    Save a detailed text report for a trained model.

    Report is saved to: traditional_models/reports/{dataset}_{model}.txt
    """
    safe_name = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
    filename = f"{dataset_name}_{safe_name}.txt"
    filepath = os.path.join(REPORTS_DIR, filename)

    lines = []
    lines.append("=" * 80)
    lines.append(f"  MODEL REPORT: {model_name}")
    lines.append(f"  Dataset: {dataset_name.upper()}")
    lines.append("=" * 80)
    lines.append("")

    # Dataset info
    lines.append("-" * 80)
    lines.append("  DATASET INFORMATION")
    lines.append("-" * 80)
    if n_train is not None:
        lines.append(f"  Training samples:  {n_train}")
    if n_test is not None:
        lines.append(f"  Testing samples:   {n_test}")
    lines.append(f"  Number of classes: {len(metrics['labels'])}")
    lines.append(f"  Class names:       {', '.join(metrics['label_names'])}")
    lines.append("")

    # Model parameters
    if model_params:
        lines.append("-" * 80)
        lines.append("  MODEL PARAMETERS")
        lines.append("-" * 80)
        for k, v in model_params.items():
            lines.append(f"  {k}: {v}")
        lines.append("")

    # Extra info (TF-IDF features, vocab size, device, etc.)
    if extra_info:
        lines.append("-" * 80)
        lines.append("  PIPELINE INFORMATION")
        lines.append("-" * 80)
        for k, v in extra_info.items():
            lines.append(f"  {k}: {v}")
        lines.append("")

    # Overall metrics
    lines.append("-" * 80)
    lines.append("  OVERALL METRICS")
    lines.append("-" * 80)
    lines.append(f"  Accuracy:           {metrics['accuracy']:.4f}")
    lines.append(f"  Balanced Accuracy:  {metrics['balanced_accuracy']:.4f}")
    lines.append(f"  MCC:                {metrics['mcc']:.4f}")
    lines.append(f"  Precision (macro):  {metrics['precision_macro']:.4f}")
    lines.append(f"  Recall (macro):     {metrics['recall_macro']:.4f}")
    lines.append(f"  F1 Score (macro):   {metrics['f1_macro']:.4f}")
    lines.append(f"  Precision (weighted): {metrics['precision_weighted']:.4f}")
    lines.append(f"  Recall (weighted):    {metrics['recall_weighted']:.4f}")
    lines.append(f"  F1 Score (weighted):  {metrics['f1_weighted']:.4f}")
    lines.append("")

    # Per-class metrics
    lines.append("-" * 80)
    lines.append("  PER-CLASS METRICS")
    lines.append("-" * 80)
    lines.append(f"  {'Class':<20s} {'Precision':>10s} {'Recall':>10s} {'F1-Score':>10s} {'Support':>10s}")
    lines.append(f"  {'-'*60}")
    for i, name in enumerate(metrics['label_names']):
        if i < len(metrics['per_class_precision']):
            lines.append(
                f"  {name:<20s} {metrics['per_class_precision'][i]:>10.4f} "
                f"{metrics['per_class_recall'][i]:>10.4f} "
                f"{metrics['per_class_f1'][i]:>10.4f} "
                f"{metrics['support'][i]:>10d}"
            )
    lines.append("")

    # Confusion Matrix
    lines.append("-" * 80)
    lines.append("  CONFUSION MATRIX")
    lines.append("-" * 80)
    cm = metrics['confusion_matrix']
    header = "  " + " " * 15 + "  ".join(f"{n:>10s}" for n in metrics['label_names'])
    lines.append(f"  {'Predicted ->':>15s}")
    lines.append(header)
    for i, row in enumerate(cm):
        name = metrics['label_names'][i] if i < len(metrics['label_names']) else str(i)
        row_str = "  ".join(f"{v:>10d}" for v in row)
        lines.append(f"  {name:<15s} {row_str}")
    lines.append("")

    # Classification Report
    lines.append("-" * 80)
    lines.append("  CLASSIFICATION REPORT (sklearn)")
    lines.append("-" * 80)
    lines.append(metrics['classification_report'])
    lines.append("")

    # Training performance
    if train_time is not None or infer_time is not None:
        lines.append("-" * 80)
        lines.append("  TRAINING PERFORMANCE")
        lines.append("-" * 80)
        if train_time is not None:
            lines.append(f"  Training time:     {train_time:.2f} seconds")
        if infer_time is not None:
            lines.append(f"  Inference time:    {infer_time:.4f} seconds")
        if infer_time is not None and n_test is not None and infer_time > 0:
            lines.append(f"  Inference speed:   {n_test / infer_time:.0f} samples/sec")
        lines.append("")

    lines.append("=" * 80)
    lines.append(f"  END OF REPORT — {model_name} on {dataset_name.upper()}")
    lines.append("=" * 80)

    report_text = "\n".join(lines)

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(report_text)

    print(f"  Report saved: {filepath}")
    return filepath, report_text


def print_summary(model_name, metrics, train_time=None):
    """Print a quick summary to console."""
    print(f"\n{'='*60}")
    print(f"  {model_name}")
    print(f"{'='*60}")
    print(f"  Accuracy:     {metrics['accuracy']:.4f}")
    print(f"  F1 (macro):   {metrics['f1_macro']:.4f}")
    print(f"  F1 (weighted):{metrics['f1_weighted']:.4f}")
    print(f"  MCC:          {metrics['mcc']:.4f}")
    if train_time:
        print(f"  Train time:   {train_time:.2f}s")
    print(f"{'='*60}")
