# LSTM (BiLSTM+Attention) Sentiment Analysis Model
# Uses research-grade preprocessing: negation handling, emoji scoring, punctuation emphasis,
# ALL-CAPS boost, elongation detection, bigram scoring, NOT_ compound tokens.
# Includes feature selection comparison report.

import sys, os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Import research-grade preprocessing
from research_bridge import (
    advanced_preprocess_text, advanced_preprocess_full,
    get_scorer, rule_based_predict, run_ablation, run_error_analysis,
    print_preprocessing_report, get_preprocessing_info,
    run_feature_selection,
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def preprocess_text(text):
    """Research-grade preprocessing with negation + emoji + punctuation + CAPS."""
    return advanced_preprocess_text(text)



class SentimentModel(nn.Module):
    """Bidirectional LSTM with Attention for sentiment classification."""
    def __init__(self, vocab_size, embed_dim=200, hidden_dim=256, num_classes=2, dropout=0.4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=2, batch_first=True,
                           bidirectional=True, dropout=dropout)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        lstm_out, _ = self.lstm(embedded)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        return self.classifier(context)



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



def build_vocab(texts, max_vocab=25000):
    """Build vocabulary from preprocessed texts."""
    from collections import Counter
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


if __name__ == "__main__":
    print_preprocessing_report()
    print(f"Using device: {device}")

    print("Loading dataset...")
    reviews, labels = load_data()
    print(f"Loaded {len(reviews)} reviews")

    print("Applying research-grade preprocessing (negation + emoji + punctuation + CAPS)...")
    preprocessed_reviews = [preprocess_text(str(review)) for review in reviews]

    # Build vocabulary from preprocessed text (includes NOT_ compounds)
    vocab = build_vocab(preprocessed_reviews)
    print(f"Vocabulary size: {len(vocab)}")

    # Convert to sequences
    max_len = 200
    X = texts_to_sequences(preprocessed_reviews, vocab, max_len)
    # Map labels to 0-indexed
    unique_labels = sorted(set(labels))
    label2id = {l: i for i, l in enumerate(unique_labels)}
    id2label = {i: l for l, i in label2id.items()}
    y = np.array([label2id[l] for l in labels])
    num_classes = len(unique_labels)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.long)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.long)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=64)

    # Build model
    model = SentimentModel(len(vocab), num_classes=num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    print(f"Training LSTM (BiLSTM+Attention) model...")
    for epoch in range(10):
        model.train()
        total_loss = 0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            output = model(batch_X)
            loss = criterion(output, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        print(f"  Epoch {epoch+1}/10, Loss: {total_loss/len(train_loader):.4f}")

    # Evaluate
    model.eval()
    all_preds, all_labels_list = [], []
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            output = model(batch_X)
            preds = output.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels_list.extend(batch_y.numpy())

    # Map back to original labels
    y_pred_orig = [id2label[p] for p in all_preds]
    y_test_orig = [id2label[l] for l in all_labels_list]

    accuracy = accuracy_score(y_test_orig, y_pred_orig)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test_orig, y_pred_orig, average=None, labels=[-2, -1, 0, 1, 2]
    )

    print("\n" + "=" * 80)
    print("LSTM (BiLSTM+Attention) MODEL -- DETAILED REPORT")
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
            print(f"  {cls}: Precision={precision[i]:.4f}, Recall={recall[i]:.4f}, F1={f1[i]:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test_orig, y_pred_orig, labels=[-2, -1, 0, 1, 2]))

    # Rule-based comparison
    print("\n" + "-" * 80)
    print("RULE-BASED vs LSTM (BiLSTM+Attention) COMPARISON")
    print("-" * 80)
    _, raw_test, _, y_test_raw = train_test_split(reviews, labels, test_size=0.2, random_state=42)
    rb_preds, _ = rule_based_predict([str(t) for t in raw_test])
    rb_label_map = {1: max([-2, -1, 0, 1, 2]), -1: min([-2, -1, 0, 1, 2]), 0: 0}
    rb_preds_mapped = [rb_label_map.get(p, 0) for p in rb_preds]
    rb_acc = accuracy_score(y_test_raw, rb_preds_mapped)
    print(f"  Rule-Based Accuracy:  {rb_acc:.4f}")
    print(f"  LSTM (BiLSTM+Attention) Accuracy: {accuracy:.4f}")
    print(f"  Improvement:          {accuracy - rb_acc:+.4f}")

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