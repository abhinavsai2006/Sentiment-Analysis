"""
Bidirectional LSTM with Attention for Twitter Sentiment Analysis
=================================================================
Model: Embedding → BiLSTM(200,256,2) → Attention(512,1) → weighted sum
       → FC(512,256) → ReLU → Drop → FC(256,C)
Dataset: Twitter (2 classes: Negative, Positive)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import numpy as np
from utils import load_data, prepare_sequences, compute_all_metrics, save_report, print_summary

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# ── Configuration ──────────────────────────────────────────────────────────────
DATASET = 'twitter'
MODEL_NAME = 'BiLSTM + Attention'
EPOCHS = 10
BATCH_SIZE = 64
MAX_LEN = 200
EMBED_DIM = 200


class Attention(nn.Module):
    """Simple additive attention over BiLSTM outputs."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_out):
        # lstm_out: (batch, seq_len, hidden_dim*2)
        scores = self.attn(lstm_out).squeeze(-1)   # (batch, seq_len)
        weights = F.softmax(scores, dim=1)          # (batch, seq_len)
        weighted = torch.bmm(
            weights.unsqueeze(1), lstm_out          # (batch,1,seq) x (batch,seq,hid)
        ).squeeze(1)                                # (batch, hidden_dim*2)
        return weighted


class SentimentModel(nn.Module):
    """BiLSTM + Attention:
       Embedding → nn.LSTM(200,256,2,bidirectional=True,dropout=0.4)
       → Attention(512,1) → weighted sum → FC(512,256) → ReLU → Drop
       → FC(256,C)"""

    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers,
                 num_classes, dropout=0.4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True, dropout=dropout
        )
        self.attention = Attention(hidden_dim * 2)
        self.fc1 = nn.Linear(hidden_dim * 2, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        emb = self.embedding(x)                     # (batch, seq_len, embed_dim)
        lstm_out, _ = self.lstm(emb)                 # (batch, seq_len, hidden*2)
        attn_out = self.attention(lstm_out)           # (batch, hidden*2)
        out = self.drop(self.relu(self.fc1(attn_out)))
        out = self.fc2(out)
        return out


if __name__ == '__main__':
    if not HAS_TORCH:
        print('ERROR: PyTorch not found. Install with: pip install torch')
        sys.exit(1)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # 1. Load data
    texts, labels, label_names = load_data(DATASET)
    num_classes = len(label_names)

    # 2. Prepare sequences
    X_train, X_test, y_train, y_test, vocab, l2i, i2l = prepare_sequences(
        texts, labels, max_len=MAX_LEN
    )

    # 3. Create DataLoaders
    train_ds = TensorDataset(
        torch.LongTensor(X_train), torch.LongTensor(y_train)
    )
    test_ds = TensorDataset(
        torch.LongTensor(X_test), torch.LongTensor(y_test)
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    # 4. Build model
    vocab_size = len(vocab) + 1
    model = SentimentModel(
        vocab_size, EMBED_DIM, hidden_dim=256, num_layers=2,
        num_classes=num_classes, dropout=0.4
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # 5. Train
    t0 = time.time()
    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        avg_loss = total_loss / len(train_ds)
        print(f'  Epoch {epoch+1}/{EPOCHS} — Loss: {avg_loss:.4f}')
    train_time = time.time() - t0

    # 6. Predict
    model.eval()
    all_preds = []
    t0 = time.time()
    with torch.no_grad():
        for xb, _ in test_loader:
            xb = xb.to(device)
            logits = model(xb)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
    infer_time = time.time() - t0
    y_pred = np.array(all_preds)

    # 7. Evaluate
    metrics = compute_all_metrics(y_test, y_pred, label_names)
    print_summary(MODEL_NAME, metrics, train_time)

    # 8. Save report
    save_report(
        MODEL_NAME, DATASET, metrics,
        model_params={
            'embed_dim': EMBED_DIM, 'hidden_dim': 256, 'num_layers': 2,
            'bidirectional': True, 'attention': 'additive',
            'dropout': 0.4, 'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
            'optimizer': 'Adam', 'lr': 1e-3
        },
        train_time=train_time,
        infer_time=infer_time,
        n_train=len(X_train),
        n_test=len(X_test),
        extra_info={'vocab_size': vocab_size, 'max_len': MAX_LEN,
                    'device': str(device)}
    )
