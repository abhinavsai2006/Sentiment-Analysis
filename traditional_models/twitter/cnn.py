"""
Convolutional Neural Network (CNN) for Twitter Sentiment Analysis
==================================================================
Model: Embedding → Conv1d(k=3,4,5) → MaxPool → cat → FC(384,128) → ReLU → Drop → FC(128,C)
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
MODEL_NAME = 'CNN (Multi-Kernel)'
EPOCHS = 10
BATCH_SIZE = 64
MAX_LEN = 200
EMBED_DIM = 200


class SentimentModel(nn.Module):
    """CNN: Embedding → Conv1d(200,128,k=3) + Conv1d(200,128,k=4) +
       Conv1d(200,128,k=5) → MaxPool → cat → FC(384,128) → ReLU →
       Drop(0.4) → FC(128,C)"""

    def __init__(self, vocab_size, embed_dim, num_classes, dropout=0.4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # Three parallel conv layers with different kernel sizes
        self.conv3 = nn.Conv1d(embed_dim, 128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(embed_dim, 128, kernel_size=4, padding=1)
        self.conv5 = nn.Conv1d(embed_dim, 128, kernel_size=5, padding=2)

        self.fc1 = nn.Linear(128 * 3, 128)  # 384 → 128
        self.fc2 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        emb = self.embedding(x)           # (batch, seq_len, embed_dim)
        emb = emb.permute(0, 2, 1)        # (batch, embed_dim, seq_len) for Conv1d

        # Apply convolutions + ReLU + global max pool
        c3 = F.relu(self.conv3(emb))       # (batch, 128, seq_len)
        c3 = c3.max(dim=2)[0]             # (batch, 128)

        c4 = F.relu(self.conv4(emb))       # (batch, 128, seq_len-1)
        c4 = c4.max(dim=2)[0]             # (batch, 128)

        c5 = F.relu(self.conv5(emb))       # (batch, 128, seq_len)
        c5 = c5.max(dim=2)[0]             # (batch, 128)

        # Concatenate all conv outputs
        cat = torch.cat([c3, c4, c5], dim=1)  # (batch, 384)

        out = self.drop(self.relu(self.fc1(cat)))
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
        vocab_size, EMBED_DIM, num_classes=num_classes, dropout=0.4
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
            'embed_dim': EMBED_DIM, 'kernel_sizes': [3, 4, 5],
            'num_filters': 128, 'dropout': 0.4,
            'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
            'optimizer': 'Adam', 'lr': 1e-3
        },
        train_time=train_time,
        infer_time=infer_time,
        n_train=len(X_train),
        n_test=len(X_test),
        extra_info={'vocab_size': vocab_size, 'max_len': MAX_LEN,
                    'device': str(device)}
    )
