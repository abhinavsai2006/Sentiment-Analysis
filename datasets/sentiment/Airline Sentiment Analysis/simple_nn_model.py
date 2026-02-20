# Simple Neural Network - Airline Sentiment Analysis
# Research-grade preprocessing: negation, emoji, punctuation, CAPS, elongation

import sys, os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from research_bridge import (
    advanced_preprocess_text, rule_based_predict,
    run_ablation, print_preprocessing_report, get_preprocessing_info,
    run_feature_selection, get_feature_selection_report,
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def preprocess_text(text):
    return advanced_preprocess_text(text)

class SimpleNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, num_classes=5, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
    def forward(self, x):
        embedded = self.embedding(x)
        pooled = embedded.mean(dim=1)
        return self.classifier(pooled)

def load_data():
    path = os.path.join(os.path.dirname(__file__), 'data', 'Tweets.csv')
    df = pd.read_csv(path)
    df = df.dropna(subset=['text', 'airline_sentiment'])
    def map_sentiment(row):
        s = row['airline_sentiment']
        c = row.get('airline_sentiment_confidence', 0.5)
        if s == 'negative': return -2 if c > 0.8 else -1
        elif s == 'positive': return 2 if c > 0.8 else 1
        else: return 0
    df['label'] = df.apply(map_sentiment, axis=1)
    return df['text'].tolist(), df['label'].tolist()

def build_vocab(texts, max_vocab=25000):
    from collections import Counter
    wc = Counter()
    for t in texts: wc.update(t.lower().split())
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for w, _ in wc.most_common(max_vocab - 2):
        vocab[w] = len(vocab)
    return vocab

def texts_to_sequences(texts, vocab, max_len=100):
    seqs = []
    for t in texts:
        tokens = t.lower().split()
        s = [vocab.get(w, 1) for w in tokens[:max_len]]
        s += [0] * (max_len - len(s))
        seqs.append(s)
    return np.array(seqs)

if __name__ == '__main__':
    print_preprocessing_report()
    print(f'Using device: {device}')
    reviews, labels = load_data()
    print(f'Loaded {len(reviews)} tweets')
    preprocessed = [preprocess_text(str(r)) for r in reviews]
    vocab = build_vocab(preprocessed)
    X = texts_to_sequences(preprocessed, vocab)
    unique_labels = sorted(set(labels))
    label2id = {l: i for i, l in enumerate(unique_labels)}
    id2label = {i: l for l, i in label2id.items()}
    y = np.array([label2id[l] for l in labels])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.long), torch.tensor(y_train, dtype=torch.long)), batch_size=64, shuffle=True)
    test_loader = DataLoader(TensorDataset(torch.tensor(X_test, dtype=torch.long), torch.tensor(y_test, dtype=torch.long)), batch_size=64)
    model = SimpleNN(len(vocab), num_classes=len(unique_labels)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    print('Training Simple NN...')
    for epoch in range(10):
        model.train()
        total_loss = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f'  Epoch {epoch+1}/10, Loss: {total_loss/len(train_loader):.4f}')
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            out = model(bx.to(device))
            all_preds.extend(out.argmax(1).cpu().numpy())
            all_labels.extend(by.numpy())
    y_pred_orig = [id2label[p] for p in all_preds]
    y_test_orig = [id2label[l] for l in all_labels]
    acc = accuracy_score(y_test_orig, y_pred_orig)
    print(f'\nSimple NN Accuracy: {acc:.4f}')
    print(classification_report(y_test_orig, y_pred_orig))
    print('\nRULE-BASED vs Simple NN')
    _, raw_test, _, yrt = train_test_split(reviews, labels, test_size=0.2, random_state=42)
    rb_preds, _ = rule_based_predict([str(t) for t in raw_test])
    rb_map = {1: 2, -1: -2, 0: 0}
    rb_acc = accuracy_score(yrt, [rb_map.get(p, 0) for p in rb_preds])
    print(f'  Rule-Based: {rb_acc:.4f}')
    print(f'  Simple NN:  {acc:.4f}')
    print(f'  Improvement: {acc - rb_acc:+.4f}')
    print('\nABLATION STUDY')
    abl = run_ablation([str(t) for t in reviews], labels, max_samples=2000)
    print(abl.to_string(index=False))
